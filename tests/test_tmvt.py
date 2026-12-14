# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.stats as st
from conftest import random_problem
from scipy import integrate

from tiltax import TruncatedMVN, TruncatedMVT, mvt_box_log_prob


def equicorrelated_tail(d, rho, a, df):
    """P(T_i >= a for all i) for the equicorrelated t: a 2-d integral over the chi radius and the common factor."""
    w, gw = np.polynomial.hermite_e.hermegauss(200)  # nodes and weights for N(0, 1)
    gw = gw / gw.sum()

    def given_r(r):
        z = (a * r / np.sqrt(df) - np.sqrt(rho) * w) / np.sqrt(1 - rho)
        return np.sum(gw * st.norm.sf(z) ** d) * st.chi.pdf(r, df)

    return integrate.quad(given_r, 0, np.inf, epsabs=0, epsrel=1e-12, limit=500)[0]


def test_univariate_is_the_truncated_t():
    df, scale, loc = 3.5, 1.7, 0.4
    for lo, up in [(-1.0, 2.0), (3.0, np.inf), (-np.inf, -6.0), (8.0, 9.0)]:
        t = TruncatedMVT.create(np.array([loc]), np.array([[scale**2]]), np.array([lo]), np.array([up]), df=df)
        dist = st.t(df, loc, scale)
        mass = dist.cdf(up) - dist.cdf(lo)
        log_p, rel_err = t.log_normalizer(jax.random.key(0), 20_000)
        assert abs(np.exp(float(log_p)) / mass - 1) < 4 * float(rel_err) + 1e-6
        x = np.asarray(t.sample(jax.random.key(1), 20_000))[:, 0]
        assert st.kstest(x, lambda q, dist=dist, lo=lo, mass=mass: (dist.cdf(q) - dist.cdf(lo)) / mass).pvalue > 1e-3


@pytest.mark.parametrize("d,a,df", [(5, 1.0, 3.0), (20, 1.5, 7.0), (50, 1.0, 1.0)])
def test_equicorrelated_tail_probability(d, a, df):
    rho = 0.5
    truth = equicorrelated_tail(d, rho, a, df)
    cov = rho * np.ones((d, d)) + (1 - rho) * np.eye(d)
    log_p, rel_err = mvt_box_log_prob(jax.random.key(2), np.zeros(d), cov, np.full(d, a), np.full(d, np.inf), 100_000,
                                  df=df)
    assert abs(np.exp(float(log_p)) / truth - 1) < 4 * float(rel_err) + 1e-6
    assert float(rel_err) < 0.01


@pytest.mark.slow
def test_matches_naive_rejection_sampling(dtype):
    rng = np.random.default_rng(5)
    d, df = 4, 4.0
    A = rng.standard_normal((d, d))
    shape = A @ A.T / d + 0.3 * np.eye(d)
    loc = np.array([0.2, -0.1, 0.0, 0.3])
    lower, upper = np.full(d, -1.0), np.array([2.0, 1.5, np.inf, 2.5])
    z = st.multivariate_t(loc, shape, df=df, seed=rng).rvs(600_000)
    ref = z[np.all((z >= lower) & (z <= upper), axis=1)][:20_000]
    t = TruncatedMVT.create(*(jnp.asarray(a, dtype) for a in (loc, shape, lower, upper)), df=df)
    assert bool(t.converged)
    x = np.asarray(t.sample(jax.random.key(1), 20_000), np.float64)
    assert np.all((x >= lower) & (x <= upper))
    for proj in [*np.eye(d), np.ones(d), np.array([1.0, -1.0, 0.5, 2.0])]:
        assert st.ks_2samp(x @ proj, ref @ proj).pvalue > 1e-3


@pytest.mark.slow
def test_large_df_is_the_normal():
    mean, cov, lower, upper = random_problem(12, seed=3)
    lp_n, err_n = TruncatedMVN.create(mean, cov, lower, upper).log_normalizer(jax.random.key(0), 100_000)
    lp_t, err_t = mvt_box_log_prob(jax.random.key(1), mean, cov, lower, upper, 100_000, df=1e7)
    assert abs(float(lp_t - lp_n)) < 4 * np.hypot(float(err_n), float(err_t)) + 1e-4


@pytest.mark.slow
def test_expectation_matches_samples():
    loc, shape, lower, upper = random_problem(8, seed=8)
    t = TruncatedMVT.create(loc, shape, lower, upper, df=2.5)
    est, se = t.expectation(jax.random.key(0), lambda x: x, 100_000)
    x = np.asarray(t.sample(jax.random.key(1), 100_000))
    z = np.abs(np.asarray(est) - x.mean(0)) / np.hypot(np.asarray(se), x.std(0) / np.sqrt(len(x)))
    assert np.all(z < 5)


@pytest.mark.slow
def test_vmap_matches_single_problems():
    problems = [random_problem(6, seed=s) for s in range(4)]
    stacked = [jnp.asarray(np.stack(p)) for p in zip(*problems)]
    dfs = jnp.array([1.0, 2.0, 5.0, 30.0])
    batch = jax.jit(jax.vmap(lambda m, c, lo, up, df: TruncatedMVT.create(m, c, lo, up, df=df, pilot=0)))(
        *stacked, dfs)
    keys = jax.random.split(jax.random.key(0), 4)
    lp = jax.vmap(lambda t, k: t.log_normalizer(k, 4096)[0])(batch, keys)
    xs = jax.vmap(lambda t, k: t.sample(k, 200))(batch, keys)
    for i, p in enumerate(problems):
        single = TruncatedMVT.create(*p, df=float(dfs[i]), pilot=0)
        np.testing.assert_allclose(float(single.log_bound), float(batch.log_bound[i]), rtol=1e-10)
        np.testing.assert_allclose(float(single.log_normalizer(keys[i], 4096)[0]), float(lp[i]), rtol=1e-10)
        np.testing.assert_allclose(np.asarray(single.sample(keys[i], 200)), np.asarray(xs[i]), atol=1e-10)


def test_gradient_of_univariate_log_probability():
    # d log P / d(loc, lower, upper, df) against the closed form log(F(u) - F(l)) of the univariate t.
    def exact(loc, lo, up, df):
        return np.log(st.t.cdf(up, df, loc) - st.t.cdf(lo, df, loc))

    theta = np.array([0.3, -0.5, 1.2, 4.0])
    est = jax.grad(lambda th: mvt_box_log_prob(jax.random.key(0), th[:1], jnp.eye(1), th[1:2], th[2:3], 50_000,
                                           df=th[3])[0])(jnp.asarray(theta))
    h = 1e-5
    ref = [(exact(*(theta + h * e)) - exact(*(theta - h * e))) / (2 * h) for e in np.eye(4)]
    np.testing.assert_allclose(np.asarray(est), ref, rtol=2e-3, atol=2e-4)


@pytest.mark.slow
def test_infinite_bounds_give_finite_gradients():
    loc, shape, lower, upper = random_problem(5, seed=2)
    g = jax.grad(lambda m, df: mvt_box_log_prob(jax.random.key(0), m, shape, lower, upper, 4096, df=df)[0],
                 argnums=(0, 1))(jnp.asarray(loc), 3.0)
    assert np.all(np.isfinite(np.asarray(g[0]))) and np.isfinite(float(g[1]))


def test_rejects_df_below_one():
    with pytest.raises(ValueError, match="df"):
        TruncatedMVT.create(np.zeros(2), np.eye(2), np.zeros(2), np.ones(2), df=0.5)


def test_cauchy_bound_holds():
    # df = 1 (Cauchy): no proposal may exceed the bound, which would bias the sampler.
    loc, shape, lower, upper = random_problem(10, seed=1)
    t = TruncatedMVT.create(loc, shape, lower, upper, df=1.0)
    _, logw = t.weighted_sample(jax.random.key(0), 200_000)
    assert float(jnp.max(logw)) <= 1e-9


@pytest.mark.slow
def test_ordering_search_for_the_t():
    loc, shape, lower, upper = random_problem(10, seed=4)
    greedy = TruncatedMVT.create(loc, shape, lower, upper, df=3.0)
    searched = TruncatedMVT.create(loc, shape, lower, upper, df=3.0, ordering="search")
    assert float(searched.log_bound) <= float(greedy.log_bound) + 1e-9
    lp_g, err_g = greedy.log_normalizer(jax.random.key(0), 50_000)
    lp_s, err_s = searched.log_normalizer(jax.random.key(1), 50_000)
    assert abs(float(lp_g - lp_s)) < 4 * np.hypot(float(err_g), float(err_s))
