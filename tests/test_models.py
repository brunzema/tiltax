# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.integrate as si
import scipy.stats as st
from jax.scipy.stats import poisson
from scipy.special import gammaln

from tiltax import NotPositiveDefiniteError, TruncatedMVN, mvn_box_log_prob
from tiltax.models import (
    censored_log_likelihood,
    condition_on_observed,
    gaussian_copula_bounds,
    lognormal_bounds,
    multinomial_probit_constraints,
    ordinal_bounds,
    probit_bounds,
    rank_ordered_constraints,
)


def random_cov(d, seed):
    rng = np.random.default_rng(seed)
    B = rng.standard_normal((d, d))
    return rng, B @ B.T / d + 0.5 * np.eye(d)


def orthant_log_prob(key, loc, cov, A, lower, upper, n=20_000):
    return mvn_box_log_prob(key, A @ loc, A @ cov @ A.T, lower, upper, n)


# ------------------------------------------------------------------------------------------------------- probit family


def test_probit_bounds():
    y = np.array([[1, 0, 1], [0, 0, 1]])
    lower, upper = probit_bounds(y)
    assert lower.shape == upper.shape == y.shape
    np.testing.assert_array_equal(np.asarray(lower), np.where(y == 1, 0.0, -np.inf))
    np.testing.assert_array_equal(np.asarray(upper), np.where(y == 1, np.inf, 0.0))
    assert probit_bounds(True)[0].shape == ()
    with pytest.raises(ValueError, match="binary"):
        probit_bounds(np.array([0, 2]))


@pytest.mark.slow
def test_multivariate_probit_matches_scipy_under_vmap():
    rng, cov = random_cov(3, 0)
    sd = np.sqrt(np.diag(cov))
    R = cov / np.outer(sd, sd)
    N = 6
    mu = 0.6 * rng.standard_normal((N, 3))
    y = rng.integers(0, 2, (N, 3))

    @jax.jit
    def log_lik(mu, y, keys):
        return jax.vmap(lambda m, yi, k: mvn_box_log_prob(k, m, R, *probit_bounds(yi), 20_000))(mu, y, keys)

    keys = jax.random.split(jax.random.key(0), N)
    log_p, rel_err = log_lik(mu, y, keys)
    for i in range(N):
        s = 2.0 * y[i] - 1.0  # P(s * U > 0) = P(-s * U < 0)
        ref = st.multivariate_normal.cdf(np.zeros(3), -s * mu[i], R * np.outer(s, s), abseps=1e-9, releps=1e-7,
                                         rng=np.random.default_rng(1))
        assert abs(np.exp(float(log_p[i])) / ref - 1) < 4 * float(rel_err[i]) + 1e-5
        single, _ = mvn_box_log_prob(keys[i], mu[i], R, *probit_bounds(y[i]), 20_000)
        np.testing.assert_allclose(float(single), float(log_p[i]), rtol=1e-12)
    # the gradient of the summed log-likelihood with respect to the means, through vmap
    grad = jax.grad(lambda m: log_lik(m, y, keys)[0].sum())(jnp.asarray(mu))
    assert grad.shape == mu.shape and np.all(np.isfinite(np.asarray(grad)))
    assert np.all(np.sign(np.asarray(grad)) == 2 * y - 1)  # raising mu_j raises P(U_j > 0)


def bivariate_box_prob(lower, upper, mu, rho):
    """P(lower < U <= upper) for U ~ N(mu, [[1, rho], [rho, 1]]), by quadrature over the first coordinate."""
    s = np.sqrt(1 - rho**2)

    def f(x):
        m = mu[1] + rho * (x - mu[0])
        return st.norm.pdf(x - mu[0]) * (st.norm.cdf((upper[1] - m) / s) - st.norm.cdf((lower[1] - m) / s))

    return si.quad(f, lower[0], upper[0], epsabs=1e-14, epsrel=1e-12)[0]


@pytest.mark.slow
def test_ordinal_probit_probabilities_and_cutpoint_gradients():
    cut = np.array([[-0.8, 0.1, 0.9], [-1.2, -0.2, 0.7]])  # two outcomes with four categories each
    mu, rho = np.array([0.3, -0.2]), 0.55
    R = np.array([[1.0, rho], [rho, 1.0]])
    ys = np.array(list(itertools.product(range(4), repeat=2)))
    lower, upper = ordinal_bounds(ys, cut)
    edges = np.c_[np.full(2, -np.inf), cut, np.full(2, np.inf)]  # category k of outcome j: (edges[j, k], edges[j, k+1]]
    np.testing.assert_array_equal(np.asarray(lower), edges[[0, 1], ys])
    np.testing.assert_array_equal(np.asarray(upper), edges[[0, 1], ys + 1])

    keys = jax.random.split(jax.random.key(0), len(ys))
    log_p, rel_err = jax.vmap(lambda lo, up, k: mvn_box_log_prob(k, mu, R, lo, up, 20_000))(lower, upper, keys)
    p = np.exp(np.asarray(log_p))
    assert abs(p.sum() - 1) < 4 * np.sqrt(np.sum((p * np.asarray(rel_err)) ** 2)) + 1e-6
    ref = [bivariate_box_prob(lo, up, mu, rho) for lo, up in zip(np.asarray(lower), np.asarray(upper))]
    np.testing.assert_allclose(p, ref, rtol=1e-4)

    # gradient of log P(y) with respect to all cutpoints, vs central differences of the exact probability
    y = np.array([1, 2])
    grad = jax.grad(lambda c: mvn_box_log_prob(jax.random.key(1), mu, R, *ordinal_bounds(y, c), 100_000)[0])(
        jnp.asarray(cut))
    h, fd = 1e-5, np.zeros_like(cut)
    for idx in np.ndindex(cut.shape):
        e = np.zeros_like(cut)
        e[idx] = h
        lp = [np.log(bivariate_box_prob(*map(np.asarray, ordinal_bounds(y, cut + s * e)), mu, rho)) for s in (1, -1)]
        fd[idx] = (lp[0] - lp[1]) / (2 * h)
    np.testing.assert_allclose(np.asarray(grad), fd, rtol=2e-3, atol=1e-6)
    assert np.asarray(grad)[0, 2] == 0 and np.asarray(grad)[1, 0] == 0  # cutpoints that do not bound y

    with pytest.raises(ValueError, match="category"):
        ordinal_bounds(np.array([4]), cut[0])


def test_multinomial_probit_choice_probabilities():
    J = 4
    rng, cov = random_cov(J, 2)
    mu = np.array([0.4, 0.0, -0.3, 0.2])
    u = rng.multivariate_normal(mu, cov, size=2_000_000)
    freq = np.bincount(u.argmax(axis=1), minlength=J) / len(u)

    A, lower, upper = multinomial_probit_constraints(2, J)
    assert A.shape == (J - 1, J) and lower.shape == upper.shape == (J - 1,)
    np.testing.assert_array_equal(np.all(u[:1000] @ np.asarray(A).T > 0, axis=1), u[:1000].argmax(axis=1) == 2)

    @jax.jit
    def choice_log_prob(choice, key):  # the choice is traced
        return orthant_log_prob(key, mu, cov, *multinomial_probit_constraints(choice, J))

    keys = jax.random.split(jax.random.key(0), J)
    log_p, rel_err = jax.vmap(choice_log_prob)(jnp.arange(J), keys)
    p = np.exp(np.asarray(log_p))
    assert abs(p.sum() - 1) < 4 * np.sqrt(np.sum((p * np.asarray(rel_err)) ** 2)) + 1e-6
    np.testing.assert_allclose(p, freq, atol=5 * np.sqrt(freq * (1 - freq) / len(u)).max())
    # batch shapes without vmap give the same rows
    A_batch, _, _ = multinomial_probit_constraints(np.array([[0, 3], [1, 2]]), J)
    assert A_batch.shape == (2, 2, J - 1, J)
    np.testing.assert_array_equal(np.asarray(A_batch[1, 1]), np.asarray(A))
    np.testing.assert_array_equal(np.asarray(multinomial_probit_constraints(0, 2)[0]), [[1.0, -1.0]])
    with pytest.raises(ValueError, match="choice"):
        multinomial_probit_constraints(4, J)
    with pytest.raises(ValueError, match="num_alternatives"):
        multinomial_probit_constraints(0, 1)


def test_rank_ordered_probabilities_sum_to_one():
    J = 4
    rng, cov = random_cov(J, 3)
    mu = np.array([0.5, 0.0, -0.4, 0.1])
    rankings = np.array(list(itertools.permutations(range(J))))
    A, lower, upper = rank_ordered_constraints(rankings)
    assert A.shape == (24, J - 1, J)

    keys = jax.random.split(jax.random.key(0), len(rankings))
    log_p, rel_err = jax.jit(jax.vmap(lambda r, k: orthant_log_prob(k, mu, cov, *rank_ordered_constraints(r))))(
        jnp.asarray(rankings), keys)
    p = np.exp(np.asarray(log_p))
    assert abs(p.sum() - 1) < 4 * np.sqrt(np.sum((p * np.asarray(rel_err)) ** 2)) + 1e-6

    u = rng.multivariate_normal(mu, cov, size=2_000_000)
    order = np.argsort(-u, axis=1)  # best first
    code = order @ J ** np.arange(J)[::-1]
    freq = np.array([np.mean(code == r @ J ** np.arange(J)[::-1]) for r in rankings])
    np.testing.assert_allclose(p, freq, atol=5 * np.sqrt(freq * (1 - freq) / len(u)).max())
    with pytest.raises(ValueError, match="permutation"):
        rank_ordered_constraints(np.array([0, 0, 2]))


# ----------------------------------------------------------------------------------------------------------- censoring


def test_condition_on_observed_normal():
    d = 5
    rng, cov = random_cov(d, 4)
    loc = rng.standard_normal(d)
    observed = np.array([True, False, True, True, False])
    y = rng.standard_normal(d)
    c = condition_on_observed(loc, cov, observed, np.where(observed, y, np.nan))
    O, C = np.flatnonzero(observed), np.flatnonzero(~observed)
    K = cov[np.ix_(C, O)] @ np.linalg.inv(cov[np.ix_(O, O)])
    np.testing.assert_allclose(np.asarray(c.loc), loc[C] + K @ (y[O] - loc[O]), rtol=1e-12)
    np.testing.assert_allclose(np.asarray(c.cov), cov[np.ix_(C, C)] - K @ cov[np.ix_(O, C)], rtol=1e-12)
    assert c.df is None
    np.testing.assert_allclose(float(c.log_density), st.multivariate_normal(loc[O], cov[np.ix_(O, O)]).logpdf(y[O]),
                               rtol=1e-12)
    # joint density = marginal of the observed part times the conditional of the rest, at any values of the rest
    for y_c in rng.standard_normal((3, len(C))):
        x = y.copy()
        x[C] = y_c
        joint = st.multivariate_normal(loc, cov).logpdf(x)
        cond = st.multivariate_normal(np.asarray(c.loc), np.asarray(c.cov)).logpdf(y_c)
        np.testing.assert_allclose(float(c.log_density) + cond, joint, rtol=1e-12)


def test_condition_on_observed_student_t():
    d, df = 5, 3.5
    rng, shape = random_cov(d, 5)
    loc = rng.standard_normal(d)
    observed = np.array([False, True, True, False, True])
    y = 1.5 * rng.standard_normal(d)
    c = condition_on_observed(loc, shape, observed, np.where(observed, y, np.nan), df=df)
    O, C = np.flatnonzero(observed), np.flatnonzero(~observed)
    assert float(c.df) == df + len(O)
    np.testing.assert_allclose(float(c.log_density),
                               st.multivariate_t(loc[O], shape[np.ix_(O, O)], df=df).logpdf(y[O]), rtol=1e-12)
    # The conditional t is fixed by the identity joint = marginal * conditional at every value of the rest.
    for y_c in 2 * rng.standard_normal((4, len(C))):
        x = y.copy()
        x[C] = y_c
        joint = st.multivariate_t(loc, shape, df=df).logpdf(x)
        cond = st.multivariate_t(np.asarray(c.loc), np.asarray(c.cov), df=float(c.df)).logpdf(y_c)
        np.testing.assert_allclose(float(c.log_density) + cond, joint, rtol=1e-11)

    # No observed coordinate: the distribution itself; all observed: empty conditional.
    c0 = condition_on_observed(loc, shape, np.zeros(d, bool), y, df=df)
    np.testing.assert_allclose(np.asarray(c0.cov), shape, rtol=1e-14)
    assert float(c0.df) == df and float(c0.log_density) == 0
    c1 = condition_on_observed(loc, shape, np.ones(d, bool), y, df=df)
    assert c1.loc.shape == (0,) and c1.cov.shape == (0, 0)
    np.testing.assert_allclose(float(c1.log_density), st.multivariate_t(loc, shape, df=df).logpdf(y), rtol=1e-12)


def censored_reference(loc, cov, y0, lower, upper, df=None):
    """f(y_0, Y_1 in [l_1, u_1], Y_2 in [l_2, u_2]) by quadrature of the joint density (d = 3, coordinate 0
    observed)."""
    prec, logdet = np.linalg.inv(cov), np.linalg.slogdet(cov)[1]
    if df is None:
        const = -0.5 * (logdet + 3 * np.log(2 * np.pi))
        log_f = lambda q: const - 0.5 * q
    else:
        const = gammaln(0.5 * (df + 3)) - gammaln(0.5 * df) - 1.5 * np.log(df * np.pi) - 0.5 * logdet
        log_f = lambda q: const - 0.5 * (df + 3) * np.log1p(q / df)

    def f(y2, y1):
        r = np.array([y0, y1, y2]) - loc
        return np.exp(log_f(r @ prec @ r))

    return si.dblquad(f, lower[1], upper[1], lower[2], upper[2], epsabs=1e-13, epsrel=1e-10)[0]


@pytest.mark.parametrize("df", [None, 4.0])
@pytest.mark.slow
def test_censored_likelihood_matches_quadrature(df):
    _, cov = random_cov(3, 6)
    loc = np.array([0.2, -0.1, 0.4])
    observed = np.array([True, False, False])
    lower, upper = np.array([np.nan, -np.inf, -0.5]), np.array([np.nan, 0.3, 1.0])  # left- and interval-censored
    values = np.array([0.7, np.nan, np.nan])

    def log_lik(loc, cov, df):
        return censored_log_likelihood(jax.random.key(0), loc, cov, values, lower, upper, observed, df=df, n=50_000)

    est, rel_err = log_lik(loc, cov, df)
    ref = np.log(censored_reference(loc, cov, 0.7, lower, upper, df))
    assert abs(float(est) - ref) < 4 * float(rel_err) + 1e-6

    # gradients with respect to the means (and df), vs central differences of the quadrature
    grad = jax.grad(lambda m: log_lik(m, cov, df)[0])(jnp.asarray(loc))
    h = 1e-4
    for i in range(3):
        e = h * np.eye(3)[i]
        fd = (np.log(censored_reference(loc + e, cov, 0.7, lower, upper, df))
              - np.log(censored_reference(loc - e, cov, 0.7, lower, upper, df))) / (2 * h)
        np.testing.assert_allclose(float(grad[i]), fd, rtol=2e-3, atol=5e-5)
    if df is not None:
        g_df = jax.grad(lambda v: log_lik(loc, cov, v)[0])(df)
        fd = (np.log(censored_reference(loc, cov, 0.7, lower, upper, df + h))
              - np.log(censored_reference(loc, cov, 0.7, lower, upper, df - h))) / (2 * h)
        np.testing.assert_allclose(float(g_df), fd, rtol=5e-3, atol=1e-5)
    # NaN values of censored coordinates do not reach the gradient with respect to the values
    g_values = jax.grad(lambda v: censored_log_likelihood(jax.random.key(0), loc, cov, v, lower, upper, observed,
                                                          df=df)[0])(jnp.asarray(values))
    assert np.isfinite(float(g_values[0])) and np.all(np.asarray(g_values[1:]) == 0)


def test_censored_likelihood_jit_vmap_and_edge_cases():
    rng, cov = random_cov(4, 7)
    loc = np.zeros(4)
    observed = np.array([True, False, True, False])
    values = rng.standard_normal((5, 4))

    @jax.jit
    def batch(values, keys):  # observations that share a censoring pattern
        return jax.vmap(lambda v, k: censored_log_likelihood(k, loc, cov, v, -np.inf, 0.0, observed, n=4096))(
            values, keys)

    keys = jax.random.split(jax.random.key(0), 5)
    log_lik, rel_err = batch(values, keys)
    for i in range(5):
        single, _ = censored_log_likelihood(keys[i], loc, cov, values[i], -np.inf, 0.0, observed, n=4096)
        np.testing.assert_allclose(float(single), float(log_lik[i]), rtol=1e-10)

    # nothing censored: the density alone; nothing observed: the box probability
    full, err = censored_log_likelihood(keys[0], loc, cov, values[0], -np.inf, 0.0, np.ones(4, bool))
    assert float(err) == 0
    np.testing.assert_allclose(float(full), st.multivariate_normal(loc, cov).logpdf(values[0]), rtol=1e-12)
    none, _ = censored_log_likelihood(keys[0], loc, cov, values[0], -np.inf, 0.0, np.zeros(4, bool))
    ref, _ = mvn_box_log_prob(keys[0], loc, cov, -np.inf, 0.0)
    np.testing.assert_allclose(float(none), float(ref), rtol=1e-12)

    with pytest.raises(ValueError, match="static"):
        jax.jit(lambda m: condition_on_observed(loc, cov, m, values[0]))(jnp.asarray(observed))
    with pytest.raises(ValueError, match="mask"):
        condition_on_observed(loc, cov, observed[:3], values[0])
    with pytest.raises(NotPositiveDefiniteError):
        condition_on_observed(loc, np.ones((4, 4)), observed, values[0])


# ------------------------------------------------------------------------------------------------- monotone transforms


def test_gaussian_copula_bounds_tails_and_derivatives():
    lower, upper = gaussian_copula_bounds(np.array([0.0, 1e-300, 0.3]), np.array([1.0, 1e-200, 0.999]))
    np.testing.assert_array_equal(np.asarray(lower)[0], -np.inf)
    np.testing.assert_array_equal(np.asarray(upper)[0], np.inf)
    np.testing.assert_allclose(np.asarray(lower)[1:], st.norm.ppf([1e-300, 0.3]), rtol=1e-14)
    np.testing.assert_allclose(np.asarray(upper)[1:], st.norm.ppf([1e-200, 0.999]), rtol=1e-14)
    assert np.isnan(float(gaussian_copula_bounds(np.nan, 0.5)[0]))
    # Far in the upper tail, the survival probabilities give the bounds: P(X >= l) = 1e-250, P(X > u) = 1e-260.
    a, b = gaussian_copula_bounds(1e-260, 1e-250)
    np.testing.assert_allclose([-float(b), -float(a)], [st.norm.isf(1e-250), st.norm.isf(1e-260)], rtol=1e-14)
    g = jax.grad(lambda p: sum(gaussian_copula_bounds(p, p)))
    assert float(g(0.0)) == 0 and float(g(1.0)) == 0
    np.testing.assert_allclose(float(g(0.3)), 2 / st.norm.pdf(st.norm.ppf(0.3)), rtol=1e-12)


def poisson_copula_problem():
    rates, rho = np.array([1.5, 2.5]), 0.6
    R = np.array([[1.0, rho], [rho, 1.0]])
    return rates, R


def copula_log_pmf(x, rates, R, key, n=4096):
    lower, upper = gaussian_copula_bounds(poisson.cdf(x - 1, rates), poisson.cdf(x, rates))
    return mvn_box_log_prob(key, jnp.zeros(2), R, lower, upper, n)


@pytest.mark.slow
def test_poisson_copula_pmf_sums_to_one_and_matches_monte_carlo():
    rates, R = poisson_copula_problem()
    K = 20  # P(X_i > 20) < 1e-12 for both margins
    grid = np.array(list(itertools.product(range(K + 1), repeat=2)))
    keys = jax.random.split(jax.random.key(0), len(grid))
    log_pmf, rel_err = jax.jit(jax.vmap(lambda x, k: copula_log_pmf(x, rates, R, k)))(grid, keys)
    pmf = np.exp(np.asarray(log_pmf)).reshape(K + 1, K + 1)
    se = (pmf.ravel() * np.asarray(rel_err)).reshape(pmf.shape)  # standard errors of the cells
    assert abs(pmf.sum() - 1) < 4 * np.sqrt(np.sum(se**2))
    # the copula keeps the margins
    np.testing.assert_allclose(pmf.sum(axis=1), st.poisson.pmf(np.arange(K + 1), rates[0]),
                               atol=4 * np.sqrt(np.sum(se**2, axis=1)).max())
    np.testing.assert_allclose(pmf.sum(axis=0), st.poisson.pmf(np.arange(K + 1), rates[1]),
                               atol=4 * np.sqrt(np.sum(se**2, axis=0)).max())
    # the cells above 1e-8 vs the exact bivariate probability (quadrature, to an absolute error of about 1e-14),
    # within a Bonferroni bound for the t distribution of the error with 11 degrees of freedom
    cells = pmf.ravel() > 1e-8
    lower, upper = gaussian_copula_bounds(st.poisson.cdf(grid - 1, rates), st.poisson.cdf(grid, rates))
    exact = np.array([bivariate_box_prob(lo, up, np.zeros(2), R[0, 1])
                      for lo, up in zip(np.asarray(lower)[cells], np.asarray(upper)[cells])])
    z = (pmf.ravel()[cells] - exact) / se.ravel()[cells]
    assert np.abs(z).max() < st.t.isf(1e-3 / (2 * cells.sum()), 11) and np.mean(z**2) < 2.5

    rng = np.random.default_rng(0)
    y = rng.multivariate_normal(np.zeros(2), R, size=2_000_000)
    x = st.poisson.ppf(st.norm.cdf(y), rates).astype(int)
    freq = np.zeros((K + 1, K + 1))
    np.add.at(freq, (np.minimum(x[:, 0], K), np.minimum(x[:, 1], K)), 1 / len(x))
    np.testing.assert_allclose(pmf, freq, atol=5 * np.sqrt(freq.max() / len(x)))

    # gradients with respect to the rates, also through cells at 0 (lower bound -inf)
    g = jax.grad(lambda r: copula_log_pmf(np.array([0, 3]), r, R, jax.random.key(1), 20_000)[0])(jnp.asarray(rates))
    h, fd = 1e-5, []
    for i in range(2):
        e = h * np.eye(2)[i]
        lp = [bivariate_box_prob(*map(np.asarray, gaussian_copula_bounds(st.poisson.cdf(np.array([0, 3]) - 1, r),
                                                                         st.poisson.cdf(np.array([0, 3]), r))),
                                 np.zeros(2), R[0, 1]) for r in (rates + e, rates - e)]
        fd.append((np.log(lp[0]) - np.log(lp[1])) / (2 * h))
    np.testing.assert_allclose(np.asarray(g), fd, rtol=1e-3)


def test_truncated_lognormal_matches_rejection():
    rng, cov = random_cov(3, 8)
    mu = np.array([0.0, 0.3, -0.2])
    lower_x, upper_x = np.array([0.8, 0.0, -1.0]), np.array([2.0, 1.5, np.inf])
    lower, upper = lognormal_bounds(lower_x, upper_x)
    np.testing.assert_allclose(np.asarray(lower), [np.log(0.8), -np.inf, -np.inf])
    np.testing.assert_allclose(np.asarray(upper), [np.log(2.0), np.log(1.5), np.inf])

    t = TruncatedMVN.create(mu, cov, lower, upper)
    x = np.exp(np.asarray(t.sample(jax.random.key(0), 20_000)))
    assert np.all((x >= lower_x) & (x <= upper_x))
    naive = np.exp(rng.multivariate_normal(mu, cov, size=2_000_000))
    ok = np.all((naive >= lower_x) & (naive <= upper_x), axis=1)
    for proj in [*np.eye(3), np.ones(3)]:
        assert st.ks_2samp(x @ proj, naive[ok][:20_000] @ proj).pvalue > 1e-3
    log_p, rel_err = t.log_normalizer(jax.random.key(1), 50_000)
    assert abs(np.exp(float(log_p)) / ok.mean() - 1) < 4 * float(rel_err) + 5 * np.sqrt((1 - ok.mean()) / ok.sum())
    np.testing.assert_array_equal(np.asarray(lognormal_bounds(np.nan, -1.0)), [np.nan, -np.inf])
    assert float(jax.grad(lambda v: lognormal_bounds(v, 1.0)[0])(0.0)) == 0
