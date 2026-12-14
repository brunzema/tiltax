# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.stats as st

from tiltax import LinearTruncatedMVN, LinearTruncatedMVT, TruncatedMVN, TruncatedMVT


def grid_integral(log_prob, lo, hi, k=400):
    """The integral of exp(log_prob) over the rectangle [lo, hi] in 2-d, by the midpoint rule."""
    a = [np.linspace(lo[i], hi[i], k + 1) for i in range(2)]
    mid = [(v[1:] + v[:-1]) / 2 for v in a]
    xx = np.stack(np.meshgrid(*mid, indexing="ij"), axis=-1)
    cell = np.prod([(hi[i] - lo[i]) / k for i in range(2)])
    return float(np.sum(np.exp(np.asarray(log_prob(xx)))) * cell)


def test_univariate_normal_and_t_match_scipy():
    x = np.linspace(-0.9, 2.4, 7)[:, None]
    t = TruncatedMVN.create(np.array([0.3]), np.array([[1.7]]), np.array([-1.0]), np.array([2.5]))
    log_p, _ = t.log_normalizer(jax.random.key(0))
    dist = st.truncnorm((-1.0 - 0.3) / np.sqrt(1.7), (2.5 - 0.3) / np.sqrt(1.7), 0.3, np.sqrt(1.7))
    np.testing.assert_allclose(np.asarray(t.log_prob(x, log_p)), dist.logpdf(x[:, 0]), rtol=1e-6)

    # The univariate t's normalizer is estimated (by the radial tilting), so the exact one is passed.
    t = TruncatedMVT.create(np.array([0.3]), np.array([[1.7]]), np.array([-1.0]), np.array([2.5]), df=3.0)
    dist = st.t(3.0, 0.3, np.sqrt(1.7))
    log_mass = np.log(dist.cdf(2.5) - dist.cdf(-1.0))
    np.testing.assert_allclose(np.asarray(t.log_prob(x, log_mass)), dist.logpdf(x[:, 0]) - log_mass, rtol=1e-10)


@pytest.mark.parametrize("make", ["normal", "t"])
def test_density_integrates_to_one_and_vanishes_outside(make):
    loc, cov = np.array([0.2, -0.1]), np.array([[1.0, 0.6], [0.6, 1.5]])
    lower, upper = np.array([-0.5, -1.0]), np.array([1.5, 0.8])
    if make == "normal":
        t = TruncatedMVN.create(loc, cov, lower, upper)
    else:
        t = TruncatedMVT.create(loc, cov, lower, upper, df=2.5)
    log_p, _ = t.log_normalizer(jax.random.key(1), 50_000)
    assert abs(grid_integral(lambda x: t.log_prob(x, log_p), lower, upper) - 1) < 1e-3
    assert np.all(np.isneginf(np.asarray(t.log_prob(np.array([[2.0, 0.0], [0.0, -1.5]]), log_p))))
    g = jax.grad(lambda x: t.log_prob(x, log_p))(jnp.array([0.1, 0.2]))
    assert np.all(np.isfinite(np.asarray(g)))


@pytest.mark.parametrize("cls", [LinearTruncatedMVN, LinearTruncatedMVT])
def test_linear_density_integrates_to_one(cls):
    loc, cov = np.array([0.2, -0.1]), np.array([[1.0, 0.3], [0.3, 0.8]])
    A = np.array([[1.0, 1.0], [1.0, -1.0]])  # a rotated box: |x1 + x2| and x1 - x2 bounded
    lower, upper = np.array([-1.0, -0.5]), np.array([1.0, 1.5])
    kwargs = {} if cls is LinearTruncatedMVN else dict(df=4.0)
    t = cls.create(loc, cov, A, lower, upper, **kwargs)
    log_p, _ = t.log_normalizer(jax.random.key(2), 50_000)
    # The rotated box lies within [-1.25, 1.25] x [-1.25, 0.75].
    assert abs(grid_integral(lambda x: t.log_prob(x, log_p), [-1.25, -1.25], [1.25, 0.75], 600) - 1) < 2e-3


@pytest.mark.parametrize("cls", [LinearTruncatedMVN, LinearTruncatedMVT])
def test_samples_have_finite_density(cls, dtype):
    rng = np.random.default_rng(3)
    d, m = 6, 3
    B = rng.standard_normal((d, d))
    cov = B @ B.T / d + 0.3 * np.eye(d)
    A = rng.standard_normal((m, d))
    kwargs = {} if cls is LinearTruncatedMVN else dict(df=3.0)
    t = cls.create(np.zeros(d), cov, A, np.array([0.5, -0.2, -np.inf]), np.array([np.inf, 0.3, 0.0]), **kwargs)
    t = t.astype(dtype)
    x = t.sample(jax.random.key(4), 2000)
    log_p, _ = t.log_normalizer(jax.random.key(5))
    assert np.all(np.isfinite(np.asarray(t.log_prob(x, log_p))))


def test_log_prob_checks_shape():
    t = TruncatedMVN.create(np.zeros(2), np.eye(2), -1.0, 1.0)
    with pytest.raises(ValueError, match="shape"):
        t.log_prob(np.zeros(3), 0.0)


@pytest.mark.parametrize("df", [1e3, 1e5, 1e7])
def test_t_density_for_large_df_in_float32(df):
    shape = np.array([[1.0, 0.3], [0.3, 1.5]])
    t = TruncatedMVT.create(np.zeros(2), shape, -1.0, 2.0, df=df).astype(jnp.float32)
    x = np.array([[0.3, -0.2], [1.5, 1.0]], np.float32)
    expected = st.multivariate_normal(np.zeros(2), shape).logpdf(x) if df > 1e6 else \
        st.multivariate_t(np.zeros(2), shape, df=df).logpdf(x)
    np.testing.assert_allclose(np.asarray(t._log_density(jnp.asarray(x))), expected, atol=2e-5 if df < 1e6 else 1e-4)


def test_linear_t_density_with_rows_checked_by_rejection():
    loc, shape = np.array([0.2, -0.1]), np.array([[1.0, 0.3], [0.3, 0.8]])
    A = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])  # three rows in two dimensions: one checked by rejection
    lower, upper = np.array([-1.0, -1.0, -0.5]), np.array([1.0, 1.0, 1.0])
    t = LinearTruncatedMVT.create(loc, shape, A, lower, upper, df=3.0)
    assert t.extra_A.shape[0] == 1
    log_p, _ = t.log_normalizer(jax.random.key(0), 100_000)
    assert abs(grid_integral(lambda x: t.log_prob(x, log_p), [-1.0, -1.0], [1.0, 1.0], 500) - 1) < 3e-3


def test_singular_covariance_has_no_density():
    t = TruncatedMVN.create(np.zeros(2), np.ones((2, 2)), -1.0, 1.0)
    assert np.all(np.isnan(np.asarray(t.log_prob(np.array([[0.1, 0.1], [0.2, -0.3]]), 0.0))))

