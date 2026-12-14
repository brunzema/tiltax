# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""The API's contracts: input handling, NaN on failure, batch guards, gradients of the setup, and edge regimes."""

import dataclasses
import os
import subprocess
import sys
import textwrap
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import random_problem
from scipy import stats

from tiltax import LinearTruncatedMVN, TruncatedMVN, TruncatedMVT, _tilting, mvn_box_log_prob, mvt_box_log_prob
from tiltax._univariate import truncated_normal_icdf


def test_lists_and_scalar_bounds():
    t = TruncatedMVN.create([0.0, 0.0], [[1.0, 0.5], [0.5, 1.0]], 0.0, np.inf)
    assert t.lower.shape == (2,) and t.loc.dtype == jnp.float64
    log_p, _ = t.log_normalizer(jax.random.key(0), 20_000)
    np.testing.assert_allclose(float(log_p), np.log(1 / 3), rtol=1e-3)  # orthant of rho = 1/2: 1/4 + asin(1/2)/(2 pi)


def test_covariance_is_symmetrized_and_its_gradient_is_symmetric():
    cov = np.array([[1.0, 0.9], [-0.9, 1.0]])  # read as its symmetric part, the identity
    with pytest.warns(RuntimeWarning, match="not symmetric"):
        lp, _ = mvn_box_log_prob(jax.random.key(0), np.zeros(2), cov, np.zeros(2), np.full(2, np.inf))
    np.testing.assert_allclose(float(lp), np.log(0.25), rtol=1e-6)
    sym = 0.5 * np.eye(2) + 0.5
    g = jax.grad(lambda c: mvn_box_log_prob(jax.random.key(0), np.zeros(2), c, np.zeros(2), np.full(2, 1.0))[0])(
        jnp.asarray(sym))
    np.testing.assert_allclose(g, g.T, atol=1e-12)


def test_batched_objects_need_vmap():
    means = np.zeros((3, 2))
    covs = np.repeat(np.eye(2)[None], 3, axis=0)
    batch = jax.vmap(lambda m, c: TruncatedMVN.create(m, c, 0.0, 1.0, pilot=0))(means, covs)
    assert "batch_shape=(3,)" in repr(batch)
    with pytest.raises(ValueError, match=r"jax\.vmap"):
        batch.sample(jax.random.key(0), 10)
    x = jax.vmap(lambda t, k: t.sample(k, 10))(batch, jax.random.split(jax.random.key(0), 3))
    assert x.shape == (3, 10, 2) and np.all(np.isfinite(np.asarray(x)))


@pytest.mark.parametrize("n", [0, 2.0, -1, True])
def test_n_must_be_a_positive_int(n):
    t = TruncatedMVN.create(np.zeros(2), np.eye(2), 0.0, 1.0)
    with pytest.raises(ValueError, match="positive Python int"):
        t.sample(jax.random.key(0), n)


def test_compact_repr():
    t = TruncatedMVN.create(np.zeros(5), np.eye(5), 0.0, 1.0)
    assert repr(t).startswith("TruncatedMVN(dim=5, dtype=float64, acceptance_rate=") and len(repr(t)) < 120


def test_tilt_not_converged_gives_nan_samples_but_valid_probabilities():
    mean, cov, lower, upper = random_problem(8, seed=3)
    with pytest.warns(RuntimeWarning, match="did not converge"):
        t = TruncatedMVN.create(mean, cov, lower, upper, max_iter=0)
    assert not bool(t.converged)
    x, info = t.sample(jax.random.key(0), 100, return_info=True)
    assert np.all(np.isnan(np.asarray(x))) and int(info["num_accepted"]) == 0
    ref = TruncatedMVN.create(mean, cov, lower, upper)
    lp, err = t.log_normalizer(jax.random.key(1), 100_000)
    lp_ref, err_ref = ref.log_normalizer(jax.random.key(1), 100_000)
    assert abs(float(lp) - float(lp_ref)) < 4 * np.hypot(float(err), float(err_ref))


def test_no_bound_violations_for_a_converged_setup(dtype):
    mean, cov, lower, upper = random_problem(30, seed=4)
    t = TruncatedMVN.create(mean, cov, lower, upper).astype(dtype)
    _, info = t.sample(jax.random.key(0), 5000, return_info=True)
    assert int(info["bound_violations"]) == 0


def test_narrow_intervals_converge_and_are_exact():
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no spurious "did not converge"
        t = TruncatedMVN.create(np.zeros(2), np.eye(2), np.array([0.2, 0.0]), np.array([0.2 + 1e-8, np.inf]))
    assert bool(t.converged)
    lp, _ = t.log_normalizer(jax.random.key(0), 10_000)
    np.testing.assert_allclose(float(lp), np.log((stats.norm.cdf(0.2 + 1e-8) - stats.norm.cdf(0.2)) * 0.5), rtol=1e-9)
    x = np.asarray(t.sample(jax.random.key(0), 1000))
    assert np.all((x[:, 0] >= 0.2) & (x[:, 0] <= 0.2 + 1e-8))


@pytest.mark.parametrize("lower,width", [(1e-6, 1e-6), (-1e-8, 2e-8), (1.0, 1e-3), (-3.0, 2e-3)])
def test_narrow_intervals_are_not_quantized_in_float32(lower, width):
    v = jax.random.uniform(jax.random.key(0), (20_000,), jnp.float32)
    x, _ = truncated_normal_icdf(jnp.float32(lower), jnp.float32(lower + width), v)
    x = np.asarray(x, np.float64)
    assert len(np.unique(x)) > 5000
    # nearly uniform on so short an interval
    p = stats.kstest((x - lower) / width, "uniform").pvalue
    assert p > 1e-3


@pytest.mark.parametrize("d", [2, 5])
@pytest.mark.slow
def test_analytic_gradient_and_jacobian_of_psi(d):
    mean, cov, lower, upper = random_problem(d, seed=d)
    lower, upper = np.where(np.isinf(lower), -2.0, lower), np.where(np.isinf(upper), 3.0, upper)  # autodiff: finite
    chol, perm, L, lt, ut, z, _ = _tilting._factorize(jnp.asarray(mean), jnp.asarray(cov), jnp.asarray(lower),
                                                     jnp.asarray(upper), None)
    y = jax.random.normal(jax.random.key(d), (2 * (d - 1),)) * 0.3
    g, jac = _tilting._grad_psi(y, L, lt, ut, True)
    np.testing.assert_allclose(g, jax.grad(_tilting.psi)(y, L, lt, ut), atol=1e-10)
    np.testing.assert_allclose(jac, jax.hessian(_tilting.psi)(y, L, lt, ut), atol=1e-9)
    df = 4.0
    yt = jnp.concatenate([y[: d - 1], jnp.ones(1), y[d - 1:], jnp.ones(1)])
    gt, jact = _tilting._grad_psi_t(yt, L, lt, ut, df, True)
    np.testing.assert_allclose(gt, jax.grad(_tilting.psi_t)(yt, L, lt, ut, df), atol=1e-10)
    np.testing.assert_allclose(jact, jax.hessian(_tilting.psi_t)(yt, L, lt, ut, df), atol=1e-9)


def test_fixed_orderings_under_vmap():
    mean, cov, lower, upper = random_problem(6, seed=6)
    perms = jnp.stack([jnp.arange(6), jnp.arange(6)[::-1]])
    ts = jax.vmap(lambda p: TruncatedMVN.create(mean, cov, lower, upper, ordering=p, pilot=0))(perms)
    lps, errs = jax.vmap(lambda t: t.log_normalizer(jax.random.key(0), 50_000))(ts)
    np.testing.assert_array_equal(ts.perm, perms)
    assert abs(float(lps[0] - lps[1])) < 4 * float(jnp.hypot(*errs))


@pytest.mark.slow
def test_astype_for_every_class():
    mean, cov, lower, upper = random_problem(4, seed=1)
    for t in (TruncatedMVT.create(mean, cov, lower, upper, df=5.0),
              LinearTruncatedMVN.create(mean, cov, np.eye(4)[:2], lower[:2], upper[:2])):
        t32 = t.astype(jnp.float32)
        x = t32.sample(jax.random.key(0), 100)
        assert x.dtype == jnp.float32 and np.all(np.isfinite(np.asarray(x)))


def test_student_t_far_tails():
    for df, a in [(3.0, 1e6), (5.0, 1e4), (1.0, 1e3)]:
        lp, err = mvt_box_log_prob(jax.random.key(0), np.zeros(1), np.eye(1), np.array([a]), np.inf, df=df)
        assert abs(float(lp) - stats.t.logsf(a, df)) < 5 * float(err) + 1e-9
    t = TruncatedMVT.create(np.zeros(1), np.eye(1), np.array([1e4]), np.inf, df=5.0)
    assert bool(t.converged)
    x = np.asarray(t.sample(jax.random.key(1), 4000))[:, 0]
    sf = lambda q: stats.t.sf(q, 5.0) / stats.t.sf(1e4, 5.0)
    assert stats.kstest(x, lambda q: 1 - sf(q)).pvalue > 1e-3


@pytest.mark.parametrize("df,match", [(np.inf, "finite"), (np.array([3.0, 4.0]), "scalar"), (0.5, "at least 1")])
def test_student_t_rejects_invalid_df(df, match):
    with pytest.raises(ValueError, match=match):
        TruncatedMVT.create(np.zeros(2), np.eye(2), 0.0, 1.0, df=df)


def test_linear_dependent_rows_and_zero_rows():
    d = 3
    cov = 0.5 * np.eye(d) + 0.5
    A = np.array([[1.0, 1.0, 0.0], [2.0, 2.0, 0.0], [0.0, 0.0, 0.0]])  # rank 1 and a zero row
    lo, up = np.array([0.0, -1.0, -1.0]), np.array([2.0, 3.0, 1.0])
    t = LinearTruncatedMVN.create(np.zeros(d), cov, A, lo, up)
    assert t.A.shape[0] == 1 and t.extra_A.shape[0] == 2
    x = np.asarray(t.sample(jax.random.key(0), 2000))
    ax = x @ A.T
    assert np.all(np.isfinite(x)) and np.all((ax >= lo - 1e-9) & (ax <= up + 1e-9))
    # P(0 <= x1 + x2 <= 1.5) for x1 + x2 ~ N(0, 3), the binding row
    lp, err = t.log_normalizer(jax.random.key(1), 20_000)
    truth = np.log(stats.norm.cdf(1.5, scale=np.sqrt(3)) - 0.5)
    assert abs(float(lp) - truth) < 5 * float(err) + 1e-6


def test_linear_constraints_hold_in_float32():
    d = 20
    x = np.linspace(0, 1, d)
    cov = np.exp(-0.5 * (x[:, None] - x[None]) ** 2 / 0.3**2) + 1e-4 * np.eye(d)
    A = np.diff(np.eye(d), axis=0)  # monotone
    t = LinearTruncatedMVN.create(np.zeros(d), cov, A, np.zeros(d - 1), np.full(d - 1, np.inf)).astype(jnp.float32)
    s = np.asarray(t.sample(jax.random.key(0), 5000))
    assert np.mean(np.diff(s, axis=1) < -1e-5) == 0


def test_linear_interface():
    mean, cov, lower, upper = random_problem(4, seed=2)
    t = LinearTruncatedMVN.create(mean, cov, np.eye(4)[:2], lower[:2], upper[:2])
    assert t.converged.dtype == bool and np.isfinite(float(t.log_bound)) and 0 < float(t.acceptance_rate) <= 1
    x, logw = t.weighted_sample(jax.random.key(0), 1000)
    assert x.shape == (1000, 4) and logw.shape == (1000,) and float(jnp.max(logw)) <= 1e-9
    with pytest.raises(TypeError):
        t.expectation(jax.random.key(0), lambda x: x, num_shift=3)
    assert "LinearTruncatedMVN(dim=4" in repr(t)


@pytest.mark.slow
def test_float32_end_to_end_without_x64():
    # The default JAX configuration (x64 off), in a fresh process: everything in float32.
    code = textwrap.dedent("""
        import jax, numpy as np
        from tiltax import TruncatedMVN, TruncatedMVT, mvn_box_log_prob
        d = 10
        cov = 0.5 * np.eye(d) + 0.5
        t = TruncatedMVN.create(np.zeros(d), cov, 0.0, np.inf)
        assert t.loc.dtype == np.float32 and bool(t.converged)
        x = np.asarray(t.sample(jax.random.key(0), 10_000))
        assert np.all(x >= 0) and np.isfinite(x).all()
        lp, err = mvn_box_log_prob(jax.random.key(1), np.zeros(d), cov, 0.0, np.inf, 100_000)
        assert abs(float(lp) - np.log(1 / (d + 1))) < 5 * float(err) + 1e-4, (float(lp), float(err))
        s = TruncatedMVT.create(np.zeros(3), np.eye(3), 1.0, np.inf, df=4.0).sample(jax.random.key(2), 1000)
        assert np.all(np.asarray(s) >= 1.0)
        print("ok")
    """)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**os.environ, "JAX_PLATFORMS": "cpu", "JAX_ENABLE_X64": "0"}, timeout=600)
    assert out.stdout.strip().endswith("ok"), out.stderr[-2000:]


@pytest.mark.parametrize("dtype,c,h", [("float32", 1.5e-6, 1e-6), ("float32", -3.0, 1e-5), ("float32", 30.0, 1e-3),
                                       ("float64", 0.2, 1e-8), ("float64", 3.0, 1e-5)])
def test_narrow_interval_log_mass(dtype, c, h):
    from tiltax import normal_box_log_prob

    lo, up = np.asarray(c - h / 2, dtype), np.asarray(c + h / 2, dtype)
    lo64, up64 = float(lo), float(up)  # the interval as represented
    truth = (stats.norm.logsf(lo64) + np.log(-np.expm1(stats.norm.logsf(up64) - stats.norm.logsf(lo64))) if lo64 > 0
             else np.log(stats.norm.cdf(up64) - stats.norm.cdf(lo64)))
    tol = 1e-5 if dtype == "float32" else 1e-11
    np.testing.assert_allclose(float(normal_box_log_prob(jnp.asarray(lo), jnp.asarray(up))), truth, atol=tol)


def test_student_t_with_large_df_tends_to_the_normal():
    args = (np.array([0.5, -0.3]), np.array([[2.0, -0.6], [-0.6, 1.0]]), np.array([-1.0, 0.0]), np.array([1.0, 2.0]))
    lp_n, err_n = mvn_box_log_prob(jax.random.key(0), *args, n=100_000)
    for df in [1e6, 1e12, 1e16]:
        lp, err = mvt_box_log_prob(jax.random.key(1), *args, n=100_000, df=df)
        assert abs(float(lp) - float(lp_n)) < 5 * float(np.hypot(err, err_n)) + 1e-6


def test_invalid_df_under_tracing_gives_nan():
    t = jax.jit(lambda df: TruncatedMVT.create(np.zeros(2), np.eye(2), 0.0, 1.0, df=df, pilot=0))(0.5)
    assert not bool(t.converged) and np.isnan(float(t.log_normalizer(jax.random.key(0), 1000)[0]))


def test_zero_rows_and_invalid_univariate_bounds():
    with pytest.raises(ValueError, match="no nonzero row"):
        LinearTruncatedMVN.create(np.zeros(2), np.eye(2), np.zeros((1, 2)), np.array([-1.0]), np.array([1.0]))
    from tiltax import truncated_normal

    assert np.all(np.isnan(np.asarray(truncated_normal(jax.random.key(0), 1.0, 0.0, (3,)))))


def test_samples_are_not_differentiable_but_estimates_are():
    f = lambda m: TruncatedMVN.create(m, np.eye(2), 0.0, 1.0).sample(jax.random.key(0), 5).sum()
    with pytest.raises(TypeError, match="not differentiable"):
        jax.grad(f)(jnp.zeros(2))
    with pytest.raises(TypeError, match="not differentiable"):
        jax.jvp(f, (jnp.zeros(2),), (jnp.ones(2),))
    t = TruncatedMVN.create(np.zeros(2), np.eye(2), 0.0, 1.0)
    assert float(jax.grad(lambda s: s * jnp.sum(t.sample(jax.random.key(0), 5)))(1.0)) > 0  # unrelated variable


def test_parameter_validation():
    t = TruncatedMVN.create(np.zeros(2), np.eye(2), 0.0, 1.0)
    with pytest.raises(ValueError, match="batch_size"):
        t.sample(jax.random.key(0), 5, batch_size=0)
    with pytest.raises(ValueError, match="num_shifts"):
        t.log_normalizer(jax.random.key(0), 100, num_shifts=1)
    with pytest.raises(ValueError, match="pilot"):
        TruncatedMVN.create(np.zeros(2), np.eye(2), 0.0, 1.0, pilot=-1)
    from tiltax import normal_box_log_prob

    np.testing.assert_allclose(float(normal_box_log_prob(0, 1)), np.log(0.5 - stats.norm.cdf(0) + 0.3413447460685429))


@pytest.mark.slow
def test_linear_rejection_rows_trace_with_precomputed_rows_but_are_not_differentiable():
    d = 4
    A = np.vstack([np.eye(d), np.diff(np.eye(d), axis=0)])
    lo, up = np.zeros(2 * d - 1), np.r_[np.ones(d), np.full(d - 1, np.inf)]
    cov, loc = 0.3 * np.eye(d) + 0.2, 0.5 * np.ones(d)
    rows = LinearTruncatedMVN.select_rows(loc, cov, A, lo, up)
    f = lambda m: LinearTruncatedMVN.create(m, cov, A, lo, up, rows=rows, pilot=0).log_normalizer(
        jax.random.key(0), 20_000)[0]
    ref = LinearTruncatedMVN.create(loc, cov, A, lo, up).log_normalizer(jax.random.key(0), 20_000)[0]
    batch = jax.vmap(f)(jnp.stack([jnp.asarray(loc), jnp.asarray(loc)]))  # traceable with precomputed rows
    np.testing.assert_allclose(batch, float(ref), rtol=1e-10)
    with pytest.raises(TypeError, match="not differentiable"):
        jax.grad(f)(jnp.asarray(loc))
    t = LinearTruncatedMVN.create(loc, cov, A, lo, up)
    with pytest.raises(ValueError, match="runs on the host"):
        jax.jit(lambda t: t.sample(jax.random.key(0), 5))(t)


def test_zero_variances_and_noise_free_conditioning():
    t = TruncatedMVN.create(np.zeros(2), np.diag([1.0, 0.0]), np.array([0.0, -1.0]), np.array([np.inf, 1.0]))
    assert bool(t.converged)
    np.testing.assert_allclose(float(t.log_normalizer(jax.random.key(0), 10_000)[0]), np.log(0.5), atol=1e-10)
    x = np.linspace(0, 1, 30)
    K = np.exp(-0.5 * (x[:, None] - x) ** 2 / 0.2**2) + 1e-8 * np.eye(30)
    S = K - np.outer(K[:, 10], K[10]) / K[10, 10]  # a GP after a noise-free observation at grid point 10
    assert bool(TruncatedMVN.create(np.zeros(30), S, -2.0, 2.0).converged)
    from tiltax import NotPositiveDefiniteError

    with pytest.raises(NotPositiveDefiniteError):
        TruncatedMVN.create(np.zeros(2), np.diag([1.0, -1e-3]), 0.0, 1.0)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("c", [0.0, 1e-9, 0.3, -2.0])
def test_narrow_interval_gradients(dtype, c):
    from tiltax import normal_box_log_prob

    h = {"float32": 2e-3, "float64": 4e-6}[dtype]  # inside both narrow branches
    lo, up = jnp.asarray(c - h / 2, dtype), jnp.asarray(c + h / 2, dtype)
    g = jax.grad(normal_box_log_prob, argnums=(0, 1))(lo, up)
    # d/du log P = phi(u) / P, d/dl log P = -phi(l) / P
    p = stats.norm.cdf(float(up)) - stats.norm.cdf(float(lo))
    np.testing.assert_allclose([float(g[0]), float(g[1])],
                               [-stats.norm.pdf(float(lo)) / p, stats.norm.pdf(float(up)) / p], rtol=1e-3)
    v = jnp.asarray([0.1, 0.5, 0.9], dtype)
    dx = jax.jacfwd(lambda lo: truncated_normal_icdf(lo, up, v)[0])(lo)
    # on so narrow an interval x is nearly l + (u - l) v, so dx/dl is close to 1 - v; the inverse CDF is decreasing in v
    # for intervals below 0 (it works on the reflected interval), where dx/dl is close to v
    expected = np.asarray(v) if c + h / 2 < 0 else 1.0 - np.asarray(v)
    np.testing.assert_allclose(dx, expected, atol=0.02)
    assert np.all(np.isfinite(np.asarray(dx)))


@pytest.mark.slow
def test_narrow_branch_flag():
    mean, cov, lower, upper = random_problem(12, seed=12)
    t = TruncatedMVN.create(mean, cov, lower, upper)
    assert not t.narrow  # no interval narrower than the threshold: the fast walk
    slow = dataclasses.replace(t, narrow=True)
    np.testing.assert_allclose(t.log_normalizer(jax.random.key(0), 10_000)[0],
                               slow.log_normalizer(jax.random.key(0), 10_000)[0], rtol=1e-12)
    np.testing.assert_allclose(t.sample(jax.random.key(1), 100), slow.sample(jax.random.key(1), 100), rtol=1e-12)
    assert TruncatedMVN.create(np.zeros(2), np.eye(2), np.array([0.2, 0.0]), np.array([0.2 + 1e-6, 1.0])).narrow
    assert jax.vmap(lambda m: TruncatedMVN.create(m, cov, lower, upper, pilot=0))(np.zeros((2, 12))).narrow
