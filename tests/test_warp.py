# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.stats as st
from conftest import random_problem
from jax.scipy.special import logsumexp

pytest.importorskip("warp")

from tiltax import TruncatedMVN, _warp
from tiltax._univariate import open_uniforms
from tiltax._walk import tilted_walk

TOL = {jnp.float32: dict(z=(5e-5, 1e-4), w=(1e-3, 1e-4)), jnp.float64: dict(z=(1e-12, 1e-12), w=(1e-10, 1e-12))}
WALKS = {"dispatch": None, "fused": True, "per-block": False}  # the choice of _warp._plan, or either walk


def warp_walk(t, v, walk):
    return _warp.tilted_walk(t.factor, t.scaled_lower, t.scaled_upper, t.tilt, v, None, t.narrow, WALKS[walk])


def jax_walk(t, v):
    return tilted_walk(t.factor, t.scaled_lower, t.scaled_upper, t.tilt, v, narrow=t.narrow)


def assert_close(dtype, z, w, z_ref, w_ref):
    (za, zr), (wa, wr) = TOL[dtype]["z"], TOL[dtype]["w"]
    np.testing.assert_allclose(z, z_ref, atol=za, rtol=zr)
    np.testing.assert_allclose(w, w_ref, atol=wa, rtol=wr)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("d", [1, 7, 32, 50, 300])
@pytest.mark.parametrize("walk", WALKS)
def test_warp_walk_matches_jax_walk(d, dtype, walk):
    t = TruncatedMVN.create(*random_problem(d, seed=d)).astype(dtype)
    v = open_uniforms(jax.random.key(0), (d, 2000), dtype)
    with jax.default_matmul_precision("highest"):
        z_jax, w_jax = jax_walk(t, v)
        z_warp, w_warp = jax.jit(lambda v: warp_walk(t, v, walk))(v)
    assert_close(dtype, z_warp, w_warp, z_jax, w_jax)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("d", [5, 40])
@pytest.mark.parametrize("fused", [True, False])
def test_warp_uniforms_are_those_of_jax(d, dtype, fused):
    # The kernel's Threefry stream is that of open_uniforms: the same key gives the same proposals.
    t = TruncatedMVN.create(*random_problem(d, seed=d)).astype(dtype)
    args = (t.factor, t.scaled_lower, t.scaled_upper, t.tilt)
    key, n = jax.random.key(3), 3001
    with jax.default_matmul_precision("highest"):
        z_jax, w_jax = jax_walk(t, open_uniforms(key, (d, n), dtype))
        z_warp, w_warp = jax.jit(lambda k: _warp.tilted_walk_from_key(*args, k, n, None, t.narrow, fused))(key)
    assert_close(dtype, z_warp, w_warp, z_jax, w_jax)


def test_warp_sampler_is_exact():
    sd = np.array([1.0, 0.5, 2.0])
    lower, upper = np.array([-1.0, 2.0, -np.inf]), np.array([0.5, np.inf, -6.0])
    t = TruncatedMVN.create(np.zeros(3), np.diag(sd**2), lower, upper).astype(jnp.float32)
    x = np.asarray(t.sample(jax.random.key(0), 20_000, backend="warp"), np.float64)
    for i in range(3):
        assert st.kstest(x[:, i], st.truncnorm(lower[i] / sd[i], upper[i] / sd[i], 0, sd[i]).cdf).pvalue > 1e-3


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_warp_samples_are_those_of_jax(dtype):
    # Same key, same uniforms: the same proposals and accept decisions, so the same samples up to rounding.
    t = TruncatedMVN.create(*random_problem(20, seed=1)).astype(dtype)
    x_jax = np.asarray(t.sample(jax.random.key(5), 5000))
    x_warp = np.asarray(t.sample(jax.random.key(5), 5000, backend="warp"))
    same = np.all(np.abs(x_warp - x_jax) <= 1e-4 * (1 + np.abs(x_jax)), axis=1)
    assert same.mean() > 0.99


def test_warp_gradient_is_that_of_jax():
    t = TruncatedMVN.create(*random_problem(12, seed=2))
    grad = lambda backend: jax.grad(lambda t: t.log_normalizer(jax.random.key(1), 4000, backend=backend)[0],
                                    allow_int=True)(t)
    g_jax, g_warp = grad("jax"), grad("warp")
    for a, b in zip(jax.tree.leaves(g_jax), jax.tree.leaves(g_warp)):
        if jnp.issubdtype(a.dtype, jnp.floating):
            np.testing.assert_allclose(b, a, rtol=1e-8, atol=1e-10)


def test_warp_weighted_sample_gradient_is_that_of_jax():
    # weighted_sample draws its uniforms in the kernel; the backward pass redraws them in JAX.
    mean, cov, lower, upper = random_problem(9, seed=5)

    def loss(loc, backend):
        t = TruncatedMVN.create(loc, cov, lower, upper, pilot=0)
        x, log_w = t.weighted_sample(jax.random.key(3), 2000, backend=backend)
        return jnp.sum(jnp.exp(log_w) * jnp.sum(x, axis=1))

    np.testing.assert_allclose(jax.grad(loss)(jnp.asarray(mean), "warp"), jax.grad(loss)(jnp.asarray(mean), "jax"),
                               rtol=1e-8, atol=1e-10)
    # Without the partitionable Threefry layout the kernel's stream would differ from jax.random.uniform's: the
    # uniforms are then drawn in JAX, and the gradient is still that of the JAX walk.
    with jax.threefry_partitionable(False):
        np.testing.assert_allclose(jax.grad(loss)(jnp.asarray(mean), "warp"),
                                   jax.grad(loss)(jnp.asarray(mean), "jax"), rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("walk", ["fused", "per-block"])
def test_warp_gradient_in_float32(walk):
    # The forward pass of the custom_vjp is traced outside the callers' matmul precision: the per-block walk's
    # products must not fall back to TF32 there (relative errors of 4e-4 at d = 100, against 1e-6 with them exact).
    t = TruncatedMVN.create(*random_problem(100, seed=4)).astype(jnp.float32)
    v = open_uniforms(jax.random.key(2), (100, 3000), jnp.float32)
    loss = lambda walk_fn: lambda L: logsumexp(walk_fn(L)[1])
    with jax.default_matmul_precision("highest"):
        g_jax = jax.grad(loss(lambda L: tilted_walk(L, t.scaled_lower, t.scaled_upper, t.tilt, v, narrow=t.narrow)))(
            t.factor)
    g_warp = jax.jit(jax.grad(loss(lambda L: _warp.tilted_walk(L, t.scaled_lower, t.scaled_upper, t.tilt, v, None,
                                                               t.narrow, WALKS[walk]))))(t.factor)
    assert float(jnp.max(jnp.abs(g_warp - g_jax)) / jnp.max(jnp.abs(g_jax))) < 1e-4


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("walk", WALKS)
def test_warp_narrow_intervals_match_jax(dtype, walk):
    # Intervals narrower than eps^(1/3) (the draw's branch) and eps^(1/4) (the log mass's branch), around 0 and away
    # from it, next to wide and unbounded ones: the kernel's narrow-interval branches against the JAX walk.
    lower = np.array([0.0, 1.0, -2.0, 0.3, -np.inf, 5.0, -0.5])
    upper = np.array([1e-6, 1.002, -1.9999, 1.3, np.inf, 5.00001, -0.49])
    d = lower.size
    t = TruncatedMVN.create(np.zeros(d), 0.5 * np.eye(d) + 0.5, lower, upper).astype(dtype)
    assert t.narrow and bool(t.converged)
    v = open_uniforms(jax.random.key(0), (d, 2000), dtype)
    with jax.default_matmul_precision("highest"):
        z_jax, w_jax = jax_walk(t, v)
        z_warp, w_warp = jax.jit(lambda v: warp_walk(t, v, walk))(v)
    assert np.all(np.isfinite(z_jax)) and np.all(np.isfinite(w_jax))
    za, zr, wa = (1e-6, 1e-5, 1e-4) if dtype == jnp.float32 else (1e-12, 1e-12, 1e-10)
    np.testing.assert_allclose(z_warp, z_jax, atol=za, rtol=zr)
    np.testing.assert_allclose(w_warp, w_jax, atol=wa, rtol=zr)


@pytest.mark.parametrize("d", [8, 40])
@pytest.mark.parametrize("fused", [True, False])
def test_warp_walk_under_vmap_matches_jax(d, fused):
    # A batch of problems is one launch (vmap_method="broadcast_all"): every thread finds its problem.
    parts = [np.stack(a) for a in zip(*(random_problem(d, seed=s) for s in range(3)))]
    t = jax.vmap(TruncatedMVN.create)(*parts).astype(jnp.float32)
    keys = jax.random.split(jax.random.key(4), 3)
    v = jax.vmap(lambda k: open_uniforms(k, (d, 777), jnp.float32))(keys)
    args = lambda t: (t.factor, t.scaled_lower, t.scaled_upper, t.tilt)
    with jax.default_matmul_precision("highest"):
        z_jax, w_jax = jax.vmap(jax_walk)(t, v)
        z_warp, w_warp = jax.jit(jax.vmap(lambda t, v: _warp.tilted_walk(*args(t), v, None, t.narrow, fused)))(t, v)
        z_key, w_key = jax.jit(jax.vmap(lambda t, k: _warp.tilted_walk_from_key(*args(t), k, 777, None, t.narrow,
                                                                               fused)))(t, keys)
    for z, w in ((z_warp, w_warp), (z_key, w_key)):
        assert_close(jnp.float32, z, w, z_jax, w_jax)


def test_warp_log_normalizer_matches_jax():
    # The estimator vmaps its walk over chunks of points: one launch for them.
    t = TruncatedMVN.create(*random_problem(30, seed=3))
    key = jax.random.key(6)
    np.testing.assert_allclose(t.log_normalizer(key, 6000, backend="warp")[0], t.log_normalizer(key, 6000)[0],
                               rtol=1e-10)


def test_warp_plan():
    assert _warp._plan(10, jnp.float32) == (10, True, 4)
    assert _warp._plan(100, jnp.float32)[:2] == (16, True)
    assert _warp._plan(1000, jnp.float32)[:2] == (32, False)
    assert _warp._plan(1000, jnp.float64)[:2] == (32, False)
