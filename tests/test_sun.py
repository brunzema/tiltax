# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.stats as st

from tiltax import UnifiedSkewNormal, UnifiedSkewT


def test_univariate_skew_normal_matches_scipy():
    xi, omega, alpha = 0.4, 1.3, 3.0
    delta = alpha / np.sqrt(1 + alpha**2)
    sun = UnifiedSkewNormal.create(np.array([xi]), np.array([[omega**2]]), delta, 0.0, 1.0)
    dist = st.skewnorm(alpha, xi, omega)
    log_p, rel_err = sun.log_normalizer(jax.random.key(0))
    np.testing.assert_allclose(float(log_p), np.log(0.5), atol=1e-6)
    x = np.linspace(-1.0, 4.0, 9)[:, None]
    np.testing.assert_allclose(np.asarray(sun.log_prob(x, np.log(0.5))), dist.logpdf(x[:, 0]), rtol=1e-8)
    samples = np.asarray(sun.sample(jax.random.key(1), 20_000))[:, 0]
    assert st.kstest(samples, dist.cdf).pvalue > 1e-3


def joint_problem(seed, d=3, m=2):
    rng = np.random.default_rng(seed)
    B = rng.standard_normal((d + m, d + m))
    joint = B @ B.T / (d + m) + 0.3 * np.eye(d + m)
    Gamma, cross, cov = joint[:m, :m], joint[m:, :m], joint[m:, m:]
    Delta = cross / np.sqrt(np.diag(cov))[:, None]
    return rng, 0.3 * rng.standard_normal(d), cov, Delta, rng.normal(size=m) * 0.5, Gamma, joint


def test_truncated_sun_matches_naive_selection():
    rng, loc, cov, Delta, gamma, Gamma, joint = joint_problem(0)
    m, d = 2, 3
    lower, upper = np.array([-0.5, -np.inf, -1.0]), np.array([np.inf, np.inf, 1.0])
    w = rng.multivariate_normal(np.r_[np.zeros(m), loc], joint, size=2_000_000)
    ok = np.all(w[:, :m] + gamma > 0, axis=1) & np.all((w[:, m:] >= lower) & (w[:, m:] <= upper), axis=1)
    ref = w[ok, m:][:20_000]

    sun = UnifiedSkewNormal.create(loc, cov, Delta, gamma, Gamma, lower=lower, upper=upper)
    assert sun.latent.A.shape == (m + 2, m + d)  # the selection rows and the two bounded coordinates
    x = np.asarray(sun.sample(jax.random.key(1), 20_000))
    assert np.all((x >= lower) & (x <= upper))
    for proj in [*np.eye(d), np.ones(d)]:
        assert st.ks_2samp(x @ proj, ref @ proj).pvalue > 1e-3
    log_p, rel_err = sun.log_normalizer(jax.random.key(2), 100_000)
    assert abs(np.exp(float(log_p)) / ok.mean() - 1) < 4 * float(rel_err) + 0.01
    est, se = sun.expectation(jax.random.key(3), lambda x: x, 20_000)
    np.testing.assert_allclose(np.asarray(est), w[ok, m:].mean(0), atol=float(5 * np.max(se)) + 0.005)


@pytest.mark.slow
def test_density_integrates_to_one():
    rng, loc, cov, Delta, gamma, Gamma, _ = joint_problem(1, d=2, m=2)
    lower, upper = np.array([-1.0, -1.5]), np.array([1.5, 1.0])
    sun = UnifiedSkewNormal.create(loc, cov, Delta, gamma, Gamma, lower=lower, upper=upper)
    log_p, _ = sun.log_normalizer(jax.random.key(0), 50_000)
    k = 120
    g = [np.linspace(lower[i], upper[i], k + 1) for i in range(2)]
    mid = np.stack(np.meshgrid(*[(v[1:] + v[:-1]) / 2 for v in g], indexing="ij"), -1).reshape(-1, 2)
    dens = np.exp(np.asarray(sun.log_prob(mid, log_p, key=jax.random.key(1), n=2000)))
    cell = np.prod((upper - lower) / k)
    assert abs(dens.sum() * cell - 1) < 5e-3
    with pytest.raises(ValueError, match="key"):
        sun.log_prob(mid[:2], log_p)


def test_probit_posterior_matches_naive_rejection():
    # Durante (2019): beta ~ N(xi, Omega), y_i ~ Bernoulli(Phi(x_i^T beta)) gives a SUN posterior with U = Xbar (beta -
    # xi) + eps, gamma = Xbar xi, Gamma = Xbar Omega Xbar^T + I and Cov(beta, U) = Omega Xbar^T.
    rng = np.random.default_rng(4)
    p, n = 2, 4
    X = rng.standard_normal((n, p))
    y = np.array([1, 0, 1, 1])
    xi, Omega = np.array([0.2, -0.3]), np.array([[1.0, 0.3], [0.3, 0.8]])
    Xbar = (2 * y - 1)[:, None] * X
    Delta = (Omega @ Xbar.T) / np.sqrt(np.diag(Omega))[:, None]
    sun = UnifiedSkewNormal.create(xi, Omega, Delta, Xbar @ xi, Xbar @ Omega @ Xbar.T + np.eye(n))

    beta = rng.multivariate_normal(xi, Omega, size=1_000_000)
    like = np.prod(st.norm.cdf(beta @ Xbar.T), axis=1)
    keep = rng.random(len(beta)) < like
    x = np.asarray(sun.sample(jax.random.key(5), 20_000))
    assert all(st.ks_2samp(x[:, i], beta[keep][:, i]).pvalue > 1e-3 for i in range(p))
    log_p, rel_err = sun.log_normalizer(jax.random.key(6), 100_000)  # the marginal likelihood p(y)
    assert abs(np.exp(float(log_p)) / like.mean() - 1) < 4 * float(rel_err) + 0.01


@pytest.mark.slow
def test_traces_and_differentiates():
    _, loc, cov, Delta, gamma, Gamma, _ = joint_problem(2)
    # Under tracing, all coordinates of X0 are tilted on (with infinite bounds): a different estimator of the same P.
    f = jax.jit(lambda g: UnifiedSkewNormal.create(loc, cov, Delta, g, Gamma, pilot=0).log_normalizer(
        jax.random.key(0), 4096)[0])
    log_p, rel_err = UnifiedSkewNormal.create(loc, cov, Delta, gamma, Gamma).log_normalizer(jax.random.key(1), 4096)
    assert abs(float(f(jnp.asarray(gamma))) - float(log_p)) < 8 * float(rel_err) + 1e-6
    assert np.all(np.isfinite(np.asarray(jax.grad(f)(jnp.asarray(gamma)))))


def test_rejects_invalid_skewness():
    with pytest.raises(ValueError, match="semi-definite"):
        UnifiedSkewNormal.create(np.zeros(2), np.eye(2), np.array([[0.9], [0.9]]), 0.0, 1.0)


def test_traced_parameters_keep_the_structure():
    # Traced parameters other than the bounds do not change which rows are tilted on (here: the m selection rows only).
    _, loc, cov, Delta, gamma, Gamma, _ = joint_problem(3)
    shapes = []
    jax.jit(lambda g: shapes.append(UnifiedSkewNormal.create(loc, cov, Delta, g, Gamma, pilot=0).latent.A.shape)
            or g)(jnp.asarray(gamma))
    assert shapes[0][0] == len(gamma)



def test_univariate_skew_t_matches_azzalini_capitanio():
    # ST(xi, omega, alpha, nu): 2 t(z; nu) T(alpha z sqrt((nu + 1) / (nu + z^2)); nu + 1) / omega, z = (x - xi) / omega
    xi, omega, alpha, nu = 0.3, 1.4, 2.5, 4.0
    delta = alpha / np.sqrt(1 + alpha**2)
    sut = UnifiedSkewT.create(np.array([xi]), np.array([[omega**2]]), delta, 0.0, 1.0, df=nu)
    x = np.linspace(-2.0, 5.0, 8)
    z = (x - xi) / omega
    ref = np.log(2 / omega) + st.t.logpdf(z, nu) + st.t.logcdf(alpha * z * np.sqrt((nu + 1) / (nu + z**2)), nu + 1)
    np.testing.assert_allclose(np.asarray(sut.log_prob(x[:, None], np.log(0.5))), ref, rtol=1e-8, atol=1e-10)
    log_p, _ = sut.log_normalizer(jax.random.key(0))
    np.testing.assert_allclose(float(log_p), np.log(0.5), atol=1e-4)
    # draws: by inverting the density numerically on a grid
    samples = np.sort(np.asarray(sut.sample(jax.random.key(1), 20_000))[:, 0])
    grid = np.linspace(-10, 30, 200_001)
    zg = (grid - xi) / omega
    pdf = 2 / omega * st.t.pdf(zg, nu) * st.t.cdf(alpha * zg * np.sqrt((nu + 1) / (nu + zg**2)), nu + 1)
    cdf = np.cumsum(pdf) * (grid[1] - grid[0])
    assert st.kstest(samples, lambda q: np.interp(q, grid, cdf)).pvalue > 1e-3


@pytest.mark.slow
def test_truncated_skew_t_matches_naive_selection():
    rng, loc, cov, Delta, gamma, Gamma, joint = joint_problem(5)
    m, d, nu = 2, 3, 5.0
    lower, upper = np.array([-0.5, -np.inf, -1.0]), np.array([np.inf, np.inf, 1.5])
    w = st.multivariate_t(np.r_[np.zeros(m), loc], joint, df=nu, seed=rng).rvs(2_000_000)
    ok = np.all(w[:, :m] + gamma > 0, axis=1) & np.all((w[:, m:] >= lower) & (w[:, m:] <= upper), axis=1)
    sut = UnifiedSkewT.create(loc, cov, Delta, gamma, Gamma, df=nu, lower=lower, upper=upper)
    x = np.asarray(sut.sample(jax.random.key(1), 20_000))
    for proj in [*np.eye(d), np.ones(d)]:
        assert st.ks_2samp(x @ proj, w[ok, m:][:20_000] @ proj).pvalue > 1e-3
    log_p, rel_err = sut.log_normalizer(jax.random.key(2), 100_000)
    assert abs(np.exp(float(log_p)) / ok.mean() - 1) < 4 * float(rel_err) + 0.01
    g = jax.grad(lambda nu: UnifiedSkewT.create(loc, cov, Delta, gamma, Gamma, df=nu, pilot=0).log_normalizer(
        jax.random.key(3), 4096)[0])(nu)
    assert np.isfinite(float(g))


@pytest.mark.slow
def test_skew_t_density_integrates_to_one():
    rng, loc, cov, Delta, gamma, Gamma, _ = joint_problem(6, d=2, m=2)
    lower, upper = np.array([-1.5, -1.0]), np.array([1.5, 2.0])
    sut = UnifiedSkewT.create(loc, cov, Delta, gamma, Gamma, df=3.0, lower=lower, upper=upper)
    log_p, _ = sut.log_normalizer(jax.random.key(0), 50_000)
    k = 120
    g = [np.linspace(lower[i], upper[i], k + 1) for i in range(2)]
    mid = np.stack(np.meshgrid(*[(v[1:] + v[:-1]) / 2 for v in g], indexing="ij"), -1).reshape(-1, 2)
    dens = np.exp(np.asarray(sut.log_prob(mid, log_p, key=jax.random.key(1), n=2000)))
    assert abs(dens.sum() * np.prod((upper - lower) / k) - 1) < 5e-3


def test_t_log_survival_and_its_gradient():
    from tiltax._sun import _t_log_sf

    cs = np.r_[-50.0, -3.0, -0.5, -1e-3, -1e-8, 0.0, 1e-8, 1e-3, 0.1, 0.3, 0.5, 1.0, 3.0, 50.0, 1e4]
    for df in [1.0, 3.0, 7.5, 30.0]:
        np.testing.assert_allclose(np.asarray(_t_log_sf(jnp.asarray(cs), df)), st.t.logsf(cs, df), rtol=1e-8,
                                   atol=1e-12)
        g = np.asarray(jax.vmap(jax.grad(lambda c, df=df: _t_log_sf(c, df)))(jnp.asarray(cs)))
        np.testing.assert_allclose(g, -st.t.pdf(cs, df) / st.t.sf(cs, df), rtol=1e-6, atol=1e-10)
    # the skew-t density at its location (c = 0) has a finite gradient
    sut = UnifiedSkewT.create(np.zeros(1), np.eye(1), 0.9, 0.0, 1.0, df=4.0)
    g = jax.grad(lambda x: sut.log_prob(x, np.log(0.5))[0])(jnp.zeros((1, 1)))
    assert np.all(np.isfinite(np.asarray(g)))

