# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.stats as st

from tiltax import LinearTruncatedMVT, TruncatedMVT


def problem(d, m, seed):
    rng = np.random.default_rng(seed)
    B = rng.standard_normal((d, d))
    shape = B @ B.T / d + 0.5 * np.eye(d)
    return rng, 0.3 * rng.standard_normal(d), shape, rng.standard_normal((m, d))


def naive(rng, loc, shape, df, A, lower, upper, size):
    """Draws of t_df(loc, shape) by the scale mixture, and the mask of those that satisfy the constraints."""
    z = rng.multivariate_normal(np.zeros(len(loc)), shape, size=size)
    x = loc + z * np.sqrt(df / rng.chisquare(df, size=size))[:, None]
    ax = x @ A.T
    return x, np.all((ax >= lower) & (ax <= upper), axis=1)


@pytest.mark.slow
def test_fewer_constraints_than_dimensions_matches_naive_rejection():
    rng, loc, shape, A = problem(5, 3, 0)
    df = 3.0
    lower, upper = np.array([0.3, -0.5, -np.inf]), np.array([np.inf, 1.0, 0.2])
    x_ref, ok = naive(rng, loc, shape, df, A, lower, upper, 2_000_000)
    ref = x_ref[ok][:30_000]

    t = LinearTruncatedMVT.create(loc, shape, A, lower, upper, df=df)
    x = np.asarray(t.sample(jax.random.key(1), 30_000))
    y = x @ A.T
    assert np.all((y >= lower - 1e-9) & (y <= upper + 1e-9))
    for proj in [*np.eye(5), np.ones(5)]:
        assert st.ks_2samp(x @ proj, ref @ proj).pvalue > 1e-3
    log_p, rel_err = t.log_normalizer(jax.random.key(2), 100_000)
    se = np.sqrt(ok.mean() * (1 - ok.mean()) / ok.size)
    assert abs(np.exp(float(log_p)) - ok.mean()) < 4 * (se + float(rel_err) * ok.mean())


@pytest.mark.slow
def test_identity_constraints_match_box():
    rng, loc, shape, _ = problem(4, 4, 1)
    lower, upper = np.array([-1.0, 0.0, -np.inf, -0.5]), np.array([1.0, np.inf, 0.5, 2.0])
    lin = LinearTruncatedMVT.create(loc, shape, np.eye(4), lower, upper, df=5.0)
    box = TruncatedMVT.create(loc, shape, lower, upper, df=5.0)
    np.testing.assert_allclose(float(lin.log_bound), float(box.log_bound), rtol=1e-10)
    x, y = np.asarray(lin.sample(jax.random.key(0), 10_000)), np.asarray(box.sample(jax.random.key(1), 10_000))
    assert all(st.ks_2samp(x[:, i], y[:, i]).pvalue > 1e-3 for i in range(4))


def test_more_constraints_than_dimensions():
    rng, loc, shape, A = problem(3, 5, 2)
    df = 4.0
    lower, upper = np.full(5, -1.0), np.full(5, 1.5)
    x_ref, ok = naive(rng, loc, shape, df, A, lower, upper, 2_000_000)
    ref = x_ref[ok][:10_000]
    t = LinearTruncatedMVT.create(loc, shape, A, lower, upper, df=df)
    assert t.extra_A.shape[0] == 2
    x = np.asarray(t.sample(jax.random.key(3), 10_000))
    assert all(st.ks_2samp(x[:, i], ref[:, i]).pvalue > 1e-3 for i in range(3))
    log_p, rel_err = t.log_normalizer(jax.random.key(4), 100_000)
    assert abs(np.exp(float(log_p)) / ok.mean() - 1) < 4 * float(rel_err) + 0.03


@pytest.mark.slow
def test_expectation_and_gradients():
    rng, loc, shape, A = problem(4, 2, 5)
    df = 6.0
    lower, upper = np.array([0.0, -1.0]), np.array([np.inf, 1.0])
    x_ref, ok = naive(rng, loc, shape, df, A, lower, upper, 2_000_000)
    t = LinearTruncatedMVT.create(loc, shape, A, lower, upper, df=df)
    est, se = t.expectation(jax.random.key(6), lambda x: x, 20_000)
    np.testing.assert_allclose(np.asarray(est), x_ref[ok].mean(0), atol=float(5 * np.max(se)) + 0.01)

    # The normalizer is that of the box-truncated t of Y = A X, gradient included; the estimate of the gradient
    # (tilt held fixed) agrees with finite differences of the estimate up to its Monte Carlo error.
    def log_p(nu):
        u = LinearTruncatedMVT.create(loc, shape, A, lower, upper, df=nu, pilot=0)
        return u.log_normalizer(jax.random.key(7), 50_000)[0]

    def log_p_box(nu):
        u = TruncatedMVT.create(A @ loc, A @ shape @ A.T, lower, upper, df=nu, pilot=0)
        return u.log_normalizer(jax.random.key(7), 50_000)[0]

    g = jax.grad(log_p)(6.0)
    np.testing.assert_allclose(float(g), float(jax.grad(log_p_box)(6.0)), rtol=1e-8)
    fd = (log_p(6.0 + 1e-3) - log_p(6.0 - 1e-3)) / 2e-3
    np.testing.assert_allclose(float(g), float(fd), rtol=0.03)

    def mean0(nu):
        u = LinearTruncatedMVT.create(loc, shape, A, lower, upper, df=nu, pilot=0)
        return u.expectation(jax.random.key(8), lambda x: x[0], 4096)[0]

    assert np.isfinite(float(jax.grad(mean0)(6.0)))


@pytest.mark.slow
def test_traces_under_vmap():
    _, loc, shape, A = problem(4, 2, 7)
    dfs = jnp.array([2.0, 5.0, 20.0])
    batch = jax.vmap(lambda nu: LinearTruncatedMVT.create(loc, shape, A, 0.0, np.inf, df=nu))(dfs)
    x = jax.vmap(lambda t, k: t.sample(k, 100))(batch, jax.random.split(jax.random.key(0), 3))
    assert x.shape == (3, 100, 4) and np.all(np.asarray(x) @ A.T >= -1e-9)


def test_rejects_small_df():
    with pytest.raises(ValueError, match="df"):
        LinearTruncatedMVT.create(np.zeros(2), np.eye(2), np.ones((1, 2)), 0.0, np.inf, df=0.5)
