# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
import contextlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import random_problem

pytest.importorskip("warp")

import warp as wp

from tiltax import NotPositiveDefiniteError, TruncatedMVN, TruncatedMVT, _tilting, _warp_setup

# Off GPUs, Warp runs the kernel's blocks as cooperative CPU fibers.
wp.config.enable_cpu_blocks = True

TOL = {jnp.float32: 2e-6, jnp.float64: 1e-13}  # relative to the largest entry


JITTED = (_tilting.prepare_jit, _tilting.prepare_searched, _tilting.prepare_t_jit, _tilting.prepare_t_searched)


@contextlib.contextmanager
def setup_kernel(mode):
    previous = _tilting.SETUP_KERNEL
    _tilting.SETUP_KERNEL = mode
    for f in JITTED:
        f.clear_cache()
    try:
        yield
    finally:
        _tilting.SETUP_KERNEL = previous
        for f in JITTED:
            f.clear_cache()


def create(mode, *args, **kw):
    with setup_kernel(mode):
        return TruncatedMVN.create(*args, **kw)


def assert_close(a, b, dtype, name="", tol=None):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    np.testing.assert_array_equal(np.isfinite(a), np.isfinite(b), err_msg=name)
    finite = np.isfinite(a)
    np.testing.assert_array_equal(a[~finite], b[~finite], err_msg=name)
    scale = np.max(np.abs(a[finite]), initial=1.0)
    np.testing.assert_allclose(a[finite], b[finite], rtol=0, atol=(tol or TOL[dtype]) * scale, err_msg=name)


def problems():
    yield "orthant", (np.zeros(40), 0.5 * np.eye(40) + 0.5, np.ones(40), np.full(40, np.inf))
    yield "singular", (np.zeros(3), np.array([[1.0, 1.0, 0.3], [1.0, 1.0, 0.3], [0.3, 0.3, 1.0]]), -np.ones(3),
                       np.ones(3))
    mean, cov, lower, upper = random_problem(9, seed=5)
    lower = np.where(np.isinf(lower), -1.0, lower)
    yield "narrow", (mean, cov, lower, lower + 1e-7)
    yield "unbounded", (np.zeros(4), np.eye(4) + 0.3, np.array([-np.inf, 0.0, -np.inf, 1.0]),
                        np.array([np.inf, np.inf, 0.5, 2.0]))
    t = np.linspace(0, 1, 120)
    r = np.abs(t[:, None] - t[None]) / 0.4
    yield "matern", (np.full(120, -5.0), (1 + np.sqrt(3) * r) * np.exp(-np.sqrt(3) * r) + 1e-10 * np.eye(120),
                     np.zeros(120), np.full(120, 10.0))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("d,panel", [(1, None), (2, None), (7, None), (33, None), (64, 16), (130, None), (200, 64)])
@pytest.mark.parametrize("reorder", [True, False])
def test_kernel_matches_cholperm(d, panel, reorder, dtype):
    for seed in range(2):
        mean, cov, lower, upper = random_problem(d, seed=seed)
        args = [jnp.asarray(a, dtype) for a in (cov, lower - mean, upper - mean)]
        with jax.default_matmul_precision("highest"):
            ref = jax.jit(lambda *a: _tilting.cholperm(*a, reorder))(*args)
        out = jax.jit(lambda *a: _warp_setup.cholperm(*a, reorder, panel))(*args)
        np.testing.assert_array_equal(out[3], ref[3])
        for name, a, b in zip(["chol", "lower", "upper", "", "min_pivot", "z"], out, ref):
            if name:
                assert a.dtype == b.dtype
                assert_close(a, b, dtype, name)


@pytest.mark.parametrize("threads", [32, 64])
def test_kernel_with_several_rows_per_thread(monkeypatch, threads):
    # Above MAX_THREADS (1024) rows, each thread owns several; here with fewer threads, also not dividing d.
    monkeypatch.setattr(_warp_setup, "MAX_THREADS", threads)
    for d, panel in [(100, None), (150, 64), (200, 32)]:
        mean, cov, lower, upper = random_problem(d, seed=d)
        args = [jnp.asarray(a) for a in (cov, lower - mean, upper - mean)]
        with jax.default_matmul_precision("highest"):
            ref = jax.jit(_tilting.cholperm)(*args)
        out = jax.jit(lambda *a, panel=panel: _warp_setup.cholperm(*a, True, panel))(*args)
        np.testing.assert_array_equal(out[3], ref[3])
        assert_close(out[0], ref[0], jnp.float64, "chol")
        assert_close(out[5], ref[5], jnp.float64, "z")


@pytest.mark.parametrize("name,problem", list(problems()))
def test_create_with_kernel_matches_create_without(name, problem):
    ref, out = create("never", *problem), create("always", *problem)
    np.testing.assert_array_equal(out.perm, ref.perm)
    assert bool(out.converged) == bool(ref.converged)
    for field in ("chol", "factor", "scaled_lower", "scaled_upper"):
        # rounding errors grow with the condition number (about 1e10 for the Matern grid)
        assert_close(getattr(out, field), getattr(ref, field), jnp.float64, field, 1e-9 if name == "matern" else None)
    # The tilt is the root of a Newton solve to the tolerance beyond its rounding error, which is large for very narrow
    # intervals; the bound psi* is stationary there and agrees to rounding.
    np.testing.assert_allclose(out.tilt, ref.tilt, rtol=1e-6 if name == "narrow" else 1e-11, atol=1e-12)
    np.testing.assert_allclose(out.log_bound, ref.log_bound, rtol=1e-10 if name == "narrow" else 1e-13)


def test_create_with_kernel_in_float32_and_a_given_order():
    problem = [np.asarray(a, np.float32) for a in random_problem(20, seed=1)]
    ref, out = create("never", *problem), create("always", *problem)
    np.testing.assert_array_equal(out.perm, ref.perm)
    assert_close(out.factor, ref.factor, jnp.float32)
    np.testing.assert_allclose(out.log_bound, ref.log_bound, rtol=1e-6)
    order = np.arange(12)[::-1].copy()
    problem = random_problem(12, seed=3)
    ref, out = create("never", *problem, ordering=order), create("always", *problem, ordering=order)
    np.testing.assert_array_equal(out.perm, order)
    assert_close(out.factor, ref.factor, jnp.float64)
    np.testing.assert_allclose(out.log_bound, ref.log_bound, rtol=1e-13)


def test_search_ordering_and_student_t_with_kernel():
    problem = random_problem(12, seed=4)
    ref, out = create("never", *problem, ordering="search"), create("always", *problem, ordering="search")
    np.testing.assert_array_equal(out.perm, ref.perm)
    np.testing.assert_allclose(out.log_bound, ref.log_bound, rtol=1e-13)
    with setup_kernel("never"):
        ref = TruncatedMVT.create(*problem, df=4.0)
    with setup_kernel("always"):
        out = TruncatedMVT.create(*problem, df=4.0)
    np.testing.assert_array_equal(out.perm, ref.perm)
    assert_close(out.factor, ref.factor, jnp.float64)
    np.testing.assert_allclose(out.tilt, ref.tilt, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(out.log_bound, ref.log_bound, rtol=1e-13)


def test_gradients_through_create_agree():
    # Reverse and forward mode through the kernel give the derivatives of cholperm in the order found.
    mean, cov, lower, upper = random_problem(6, seed=2)

    def f(loc, cov):
        return TruncatedMVN.create(loc, cov, lower, upper).log_normalizer(jax.random.key(1), 4096)[0]

    grads = {}
    for mode in ("never", "always"):
        with setup_kernel(mode):
            rev = jax.grad(f, argnums=(0, 1))(jnp.asarray(mean), jnp.asarray(cov))
            fwd = jax.jacfwd(f)(jnp.asarray(mean), jnp.asarray(cov))
        np.testing.assert_allclose(fwd, rev[0], rtol=1e-10)
        grads[mode] = rev
    for a, b in zip(grads["always"], grads["never"]):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12)
    # and per problem under vmap
    with setup_kernel("always"):
        batched = jax.vmap(jax.grad(f, argnums=(0, 1)))(jnp.stack([mean, mean + 0.2]), jnp.stack([cov, cov]))
    np.testing.assert_allclose(batched[0][0], grads["never"][0], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(batched[1][0], grads["never"][1], rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("name", ["random", "singular", "matern"])
def test_tangents_are_those_of_cholperm_in_the_order_found(name):
    # The closed-form tangent of the kernel's factor (with the raised pivot of the singular case held fixed) against
    # the recurrence's, and the tangents of the permuted bounds.
    if name == "random":
        mean, cov, lower, upper = random_problem(30, seed=7)
    elif name == "singular":
        cov = np.array([[1.0, 1.0, 0.3, 0.2], [1.0, 1.0, 0.3, 0.2], [0.3, 0.3, 1.0, 0.1], [0.2, 0.2, 0.1, 2.0]])
        mean, lower, upper = np.zeros(4), -np.ones(4), np.ones(4)
    else:
        t = np.linspace(0, 1, 40)
        r = np.abs(t[:, None] - t[None]) / 0.4
        cov = (1 + np.sqrt(3) * r) * np.exp(-np.sqrt(3) * r) + 1e-8 * np.eye(40)
        mean, lower, upper = np.full(40, -1.0), np.zeros(40), np.full(40, 3.0)
    d = len(mean)
    rng = np.random.default_rng(0)
    dcov = rng.standard_normal((d, d))
    primals = [jnp.asarray(a) for a in (cov, lower - mean, upper - mean)]
    tangents = [jnp.asarray(a) for a in (dcov + dcov.T, rng.standard_normal(d), rng.standard_normal(d))]
    out, dout = jax.jvp(lambda *a: _tilting._kernel_cholperm(*a, True), primals, tangents)
    perm = out[3]
    with jax.default_matmul_precision("highest"):
        fixed = lambda c, l, u: _tilting.cholperm(c[perm][:, perm], l[perm], u[perm], reorder=False)
        ref, dref = jax.jvp(fixed, primals, tangents)
    tol = 1e-10 if name == "matern" else 1e-13
    for i in (0, 1, 2):
        assert_close(dout[i], dref[i], jnp.float64, str(i), tol)


def test_vmap_with_kernel_matches_single_problems():
    problems = [random_problem(11, seed=s) for s in range(4)]
    stacked = [np.stack(a) for a in zip(*problems)]
    with setup_kernel("always"):
        batched = jax.jit(jax.vmap(TruncatedMVN.create))(*stacked)
        for i, problem in enumerate(problems):
            single = TruncatedMVN.create(*problem)
            np.testing.assert_array_equal(batched.perm[i], single.perm)
            np.testing.assert_allclose(batched.factor[i], single.factor, rtol=1e-13, atol=1e-15)
            np.testing.assert_allclose(batched.log_bound[i], single.log_bound, rtol=1e-13)


def test_indefinite_covariance_with_kernel():
    cov = np.array([[1.0, 2.0], [2.0, 1.0]])
    with setup_kernel("always"):
        with pytest.raises(NotPositiveDefiniteError):
            TruncatedMVN.create(np.zeros(2), cov, -np.ones(2), np.ones(2))
        t = jax.jit(TruncatedMVN.create)(np.zeros(2), cov, -np.ones(2), np.ones(2))
        assert not bool(t.converged) and np.isnan(float(t.log_bound))


def test_pilot_with_the_warp_walk(monkeypatch):
    # On GPUs the pilot walks with the Warp kernel: the same acceptance rate to rounding, and no derivatives (the
    # kernel has no forward mode), also when create is differentiated.
    from tiltax import _engine

    problem = random_problem(9, seed=6)
    ref = TruncatedMVN.create(*problem)
    monkeypatch.setattr(_engine, "fast_backend", lambda owner: "warp" if "warp" in owner._backends else "jax")
    out = TruncatedMVN.create(*problem)
    np.testing.assert_allclose(out.acceptance_rate, ref.acceptance_rate, rtol=1e-10)
    mean, cov, lower, upper = problem
    f = lambda m: TruncatedMVN.create(m, cov, lower, upper).log_normalizer(jax.random.key(0), 2048)[0]
    np.testing.assert_allclose(jax.jacfwd(f)(jnp.asarray(mean)), jax.grad(f)(jnp.asarray(mean)), rtol=1e-10)
