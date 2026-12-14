# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Paul Brunzema
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.stats as st
from scipy import integrate
from scipy.special import gammaln, logsumexp

from tiltax import NotPositiveDefiniteError
from tiltax._ellipsoid import EllipsoidTruncatedMVN

# A correlated normal and a general ellipsoid that holds about 14% of its mass, off-center.
RNG = np.random.default_rng(5)
_B, _C = RNG.standard_normal((4, 4)), RNG.standard_normal((4, 4))
COV, MAT = _B @ _B.T / 4 + 0.3 * np.eye(4), _C @ _C.T / 4 + 0.2 * np.eye(4)
LOC, CENTER = np.array([0.3, -0.2, 0.1, 0.4]), np.array([0.5, 0.0, -0.3, 0.2])


def log_ncx2_cdf(x, k, nc, terms=3000):
    """log P(chi'^2_k(nc) <= x) for small x, as the Poisson mixture of central chi-squares in log space (the lower
    incomplete gamma function by its series), which holds relative accuracy where scipy's ncx2.logcdf is -inf."""
    j = np.arange(terms)
    a = 0.5 * k + j
    n = np.arange(1, 400)
    series = np.log(np.sum(np.exp(np.cumsum(np.log(0.5 * x) - np.log(a[:, None] + n), axis=1)), axis=1) + 1.0)
    log_gamma_cdf = a * np.log(0.5 * x) - 0.5 * x - gammaln(a + 1) + series
    log_poisson = -0.5 * nc + j * np.log(0.5 * nc) - gammaln(j + 1) if nc > 0 else np.where(j == 0, 0.0, -np.inf)
    return logsumexp(log_poisson + log_gamma_cdf)


def imhof_cdf(lam, delta, x):
    """P(sum_j lam_j (Z_j + delta_j)^2 <= x) by Imhof's (1961) integral, to an absolute error below 1e-9."""
    def f(u):
        theta = 0.5 * np.sum(np.arctan(lam * u) + delta**2 * lam * u / (1 + (lam * u) ** 2)) - 0.5 * x * u
        q = 1 + (lam * u) ** 2
        rho = np.prod(q**0.25) * np.exp(0.5 * np.sum((delta * lam * u) ** 2 / q))
        return np.sin(theta) / (u * rho)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", integrate.IntegrationWarning)
        return 0.5 - integrate.quad(f, 0, np.inf, limit=2000, epsabs=1e-14, epsrel=1e-12)[0] / np.pi


def reference(loc, cov, center, A, radius):
    R = np.linalg.cholesky(cov)
    lam, V = np.linalg.eigh(R.T @ A @ R)
    return imhof_cdf(lam, V.T @ np.linalg.solve(R, loc - center), radius**2)


def naive(loc, cov, center, A, radius, size, seed=0):
    x = np.random.default_rng(seed).multivariate_normal(loc, cov, size)
    return x[np.einsum("ni,ij,nj->n", x - center, A, x - center) <= radius**2]


@pytest.mark.parametrize("d,r", [(1, 0.7), (2, 1.0), (3, 1e-3), (5, 1.0), (10, 0.1), (30, 1.0)])
@pytest.mark.slow
def test_central_chi_square(d, r):
    # Down to P = 2.6e-14 (d = 10, r = 0.1) and 1.4e-17 (d = 30), with relative accuracy.
    t = EllipsoidTruncatedMVN.create(np.zeros(d), np.eye(d), np.zeros(d), r)
    assert bool(t.converged)
    log_p, rel_err = t.log_normalizer(jax.random.key(0), 50_000)
    exact = st.chi2.logcdf(r**2, d)
    assert abs(np.expm1(float(log_p) - exact)) < 4 * float(rel_err) + 1e-10
    assert float(rel_err) < 0.01
    assert float(t.log_bound) >= exact  # exp(psi*) bounds P from above


@pytest.mark.parametrize("d,offset,r", [(3, 2.0, 1.0), (5, 0.5, 0.2), (4, 8.0, 0.5), (5, 20.0, 0.5)])
@pytest.mark.slow
def test_noncentral_chi_square(d, offset, r):
    # The last two are far from the mean: P = 2.9e-16 and 2.5e-88, where scipy's ncx2.logcdf returns -inf.
    loc = np.full(d, offset / np.sqrt(d))  # not along an axis
    t = EllipsoidTruncatedMVN.create(loc, np.eye(d), np.zeros(d), r)
    log_p, rel_err = t.log_normalizer(jax.random.key(1), 50_000)
    exact = log_ncx2_cdf(r**2, d, offset**2)
    if offset < 5:
        np.testing.assert_allclose(exact, st.ncx2.logcdf(r**2, d, offset**2), rtol=1e-9)
    assert abs(np.expm1(float(log_p) - exact)) < 4 * float(rel_err) + 1e-10
    assert float(rel_err) < 0.01


@pytest.mark.slow
def test_scaled_covariance_and_center():
    # cov = s^2 I and A = a I: Q / (a s^2) is noncentral chi-square in the scaled offset.
    d, s2, a, r = 6, 0.3, 2.0, 1.2
    loc, center = np.linspace(-0.5, 0.5, d), np.full(d, 0.1)
    t = EllipsoidTruncatedMVN.create(loc, s2 * np.eye(d), center, r, A=a * np.eye(d))
    log_p, rel_err = t.log_normalizer(jax.random.key(2), 50_000)
    nc = np.sum((loc - center) ** 2) / s2
    assert abs(np.expm1(float(log_p) - st.ncx2.logcdf(r**2 / (a * s2), d, nc))) < 4 * float(rel_err) + 1e-10


@pytest.mark.parametrize("radius", [0.4, 1.0, 2.5])
def test_general_ellipsoid_matches_imhof(radius):
    t = EllipsoidTruncatedMVN.create(LOC, COV, CENTER, radius, A=MAT)
    log_p, rel_err = t.log_normalizer(jax.random.key(3), 50_000)
    exact = reference(LOC, COV, CENTER, MAT, radius)
    assert abs(np.exp(float(log_p)) / exact - 1) < 4 * float(rel_err) + 1e-8


def test_matches_naive_rejection(dtype):
    ref = naive(LOC, COV, CENTER, MAT, 1.0, 1_000_000)[:20_000]
    loc, cov, center, A, r = (jnp.asarray(a, jnp.float64) for a in (LOC, COV, CENTER, MAT, 1.0))
    t = EllipsoidTruncatedMVN.create(loc, cov, center, r, A=A)
    t = t.astype(dtype)
    x, info = t.sample(jax.random.key(1), 20_000, return_info=True)
    x = np.asarray(x, np.float64)
    assert int(info["num_accepted"]) == 20_000 and int(info["bound_violations"]) == 0
    assert np.all(np.einsum("ni,ij,nj->n", x - CENTER, MAT, x - CENTER) <= 1.0 + 1e-5)
    for proj in [*np.eye(4), np.ones(4), np.array([1.0, -1.0, 0.5, 2.0])]:
        assert st.ks_2samp(x @ proj, ref @ proj).pvalue > 1e-3
    log_p, _ = t.log_normalizer(jax.random.key(2))
    assert np.all(np.isfinite(np.asarray(t.log_prob(x, log_p))))  # also for draws on the boundary, up to rounding
    est, se = t.expectation(jax.random.key(3), lambda x: x, 50_000)
    np.testing.assert_allclose(np.asarray(est), ref.mean(0), atol=float(5 * np.max(se)) + 0.03)


def test_rank_deficient_matrix_is_a_cylinder():
    C = np.random.default_rng(1).standard_normal((2, 3))
    A = C.T @ C / 2
    loc, cov = np.array([0.2, 0.1, -0.4]), np.array([[1.0, 0.5, 0.2], [0.5, 1.2, -0.3], [0.2, -0.3, 0.8]])
    t = EllipsoidTruncatedMVN.create(loc, cov, np.zeros(3), 0.7, A=A)
    assert t.num_constrained == 2 and float(t.eigenvalues[2]) == 0.0
    ref = naive(loc, cov, np.zeros(3), A, 0.7, 1_000_000, seed=2)
    x = np.asarray(t.sample(jax.random.key(4), 20_000))
    for proj in [*np.eye(3), np.ones(3)]:
        assert st.ks_2samp(x @ proj, ref[:20_000] @ proj).pvalue > 1e-3
    log_p, rel_err = t.log_normalizer(jax.random.key(5), 50_000)
    p_naive = len(ref) / 1_000_000
    assert abs(np.exp(float(log_p)) / p_naive - 1) < 4 * np.sqrt((1 - p_naive) / len(ref)) + 4 * float(rel_err)


def test_univariate_is_a_truncated_normal():
    loc, var, center, r = 0.3, 1.7, -0.2, 0.9
    t = EllipsoidTruncatedMVN.create(np.array([loc]), np.array([[var]]), np.array([center]), r)
    dist = st.truncnorm((center - r - loc) / np.sqrt(var), (center + r - loc) / np.sqrt(var), loc, np.sqrt(var))
    x = np.asarray(t.sample(jax.random.key(0), 20_000))[:, 0]
    assert st.kstest(x, dist.cdf).pvalue > 1e-3
    log_p, rel_err = t.log_normalizer(jax.random.key(1))
    sd = np.sqrt(var)
    exact = np.log(st.norm.cdf((center + r - loc) / sd) - st.norm.cdf((center - r - loc) / sd))
    assert abs(float(log_p) - exact) < 1e-12 and float(rel_err) < 1e-12  # the walk is the exact conditional
    np.testing.assert_allclose(np.asarray(t.log_prob(x[:5, None], log_p)), dist.logpdf(x[:5]), rtol=1e-10)


def test_density_integrates_to_one_and_vanishes_outside():
    loc, cov = np.array([0.2, -0.1]), np.array([[1.0, 0.6], [0.6, 1.5]])
    A, center, r = np.array([[2.0, 0.5], [0.5, 1.0]]), np.array([0.3, 0.2]), 1.1
    t = EllipsoidTruncatedMVN.create(loc, cov, center, r, A=A)
    log_p, _ = t.log_normalizer(jax.random.key(1), 50_000)
    half = r * np.sqrt(np.diag(np.linalg.inv(A)))  # the bounding box of the ellipse
    k = 600
    g = [np.linspace(center[i] - half[i], center[i] + half[i], k + 1) for i in range(2)]
    mid = np.stack(np.meshgrid(*[(v[1:] + v[:-1]) / 2 for v in g], indexing="ij"), -1)
    cell = np.prod(2 * half / k)
    assert abs(float(np.exp(np.asarray(t.log_prob(mid, log_p))).sum()) * cell - 1) < 2e-3
    assert np.isneginf(float(t.log_prob(center + np.array([1.2 * half[0], 0.0]), log_p)))
    assert np.all(np.isfinite(np.asarray(jax.grad(lambda x: t.log_prob(x, log_p))(jnp.asarray(center)))))


def test_bound_holds():
    # No proposal may exceed exp(psi*), with and without the radial tilt.
    for d, r, offset in [(3, 1.0, 0.0), (10, 0.3, 1.0), (4, 3.0, 2.0)]:
        t = EllipsoidTruncatedMVN.create(np.r_[offset, np.zeros(d - 1)], np.eye(d), np.zeros(d), r)
        _, logw = t.weighted_sample(jax.random.key(0), 200_000)
        assert float(jnp.max(logw)) <= 1e-9


def test_radial_tilt_keeps_small_balls_efficient():
    # Without it (theta = 0) the walk is rejection from the bounding box in the whitened coordinates: acceptance
    # V_d / 2^d, 2e-14 for d = 30. With it the acceptance is about 1 / sqrt(pi d).
    d = 30
    t = EllipsoidTruncatedMVN.create(np.zeros(d), np.eye(d), np.zeros(d), 1.0)
    alpha = np.exp(st.chi2.logcdf(1.0, d) - float(t.log_bound))
    assert float(t.radial_tilt) > 0 and 0.08 < alpha < 0.15
    big = EllipsoidTruncatedMVN.create(np.zeros(d), np.eye(d), np.zeros(d), 8.0)
    assert float(big.radial_tilt) == 0.0  # most of the mass is inside: the plain walk


@pytest.mark.parametrize("d, log10_p", [(2, -10), (10, -20), (100, -100)])
@pytest.mark.slow
def test_tiny_balls_stay_inside(d, log10_p):
    # Once the expected squared radius exhausts the budget, every unplaced direction scored inf in the greedy order,
    # like the placed ones, and a direction could be placed twice: proposals then left the ball (found by the
    # benchmark against Ben Issaid et al.). The walk's proposals, unlike the twist's, all lie inside.
    r = float(np.sqrt(st.chi2.ppf(10.0**log10_p, d)))
    t = EllipsoidTruncatedMVN.create(np.zeros(d), np.eye(d), np.zeros(d), r, proposal="walk")
    assert bool(t.converged) and sorted(np.argmax(np.abs(np.asarray(t.chol)), axis=0).tolist()) == list(range(d))
    x, _ = t.weighted_sample(jax.random.key(0), 20_000)
    assert np.all(np.asarray(t.quadratic_form(x)) <= r**2 * (1 + 1e-9))
    log_p, rel_err = t.log_normalizer(jax.random.key(1), 50_000)
    assert abs(np.expm1(float(log_p) - st.chi2.logcdf(r**2, d))) < 4 * float(rel_err) + 1e-6


@pytest.mark.slow
def test_orderings_agree():
    greedy = EllipsoidTruncatedMVN.create(LOC, COV, CENTER, 0.8, A=MAT)
    searched = EllipsoidTruncatedMVN.create(LOC, COV, CENTER, 0.8, A=MAT, ordering="search")
    fixed = EllipsoidTruncatedMVN.create(LOC, COV, CENTER, 0.8, A=MAT, ordering=np.array([3, 1, 0, 2]))
    assert float(searched.log_bound) <= float(greedy.log_bound) + 1e-9
    estimates = [t.log_normalizer(jax.random.key(i), 50_000) for i, t in enumerate([greedy, searched, fixed])]
    for lp, err in estimates[1:]:
        assert abs(float(lp - estimates[0][0])) < 4 * np.hypot(float(err), float(estimates[0][1]))
    np.testing.assert_allclose(np.sort(np.asarray(fixed.eigenvalues)), np.sort(np.asarray(greedy.eigenvalues)))


@pytest.mark.slow
def test_vmap_and_jit_match_single_problems():
    rng = np.random.default_rng(0)
    K, d = 3, 4
    locs = 0.5 * rng.standard_normal((K, d))
    covs = np.stack([np.eye(d) + 0.3 * np.outer(v, v) for v in rng.standard_normal((K, d))])
    radii = np.array([0.5, 1.0, 2.0])
    make = lambda m, c, r: EllipsoidTruncatedMVN.create(m, c, jnp.zeros(d), r, pilot=0)
    batch = jax.jit(jax.vmap(make))(locs, covs, radii)
    keys = jax.random.split(jax.random.key(0), K)
    lp = jax.vmap(lambda t, k: t.log_normalizer(k, 4096)[0])(batch, keys)
    xs = jax.vmap(lambda t, k: t.sample(k, 200))(batch, keys)
    for i in range(K):
        single = make(locs[i], covs[i], radii[i])
        np.testing.assert_allclose(float(single.log_bound), float(batch.log_bound[i]), rtol=1e-10)
        log_p, rel_err = single.log_normalizer(keys[i], 4096)
        if jax.default_backend() == "cpu":
            np.testing.assert_allclose(float(log_p), float(lp[i]), rtol=1e-10)
            np.testing.assert_allclose(np.asarray(single.sample(keys[i], 200)), np.asarray(xs[i]), atol=1e-10)
        else:
            # Here cov = I + rank one has a repeated eigenvalue, within which any orthonormal basis is valid; batched
            # and single eigendecompositions on a GPU may pick different ones: the same distribution, other points.
            assert abs(float(log_p) - float(lp[i])) < 6 * float(rel_err)
            assert np.all(np.sum(np.asarray(xs[i]) ** 2, axis=1) <= radii[i] ** 2 * (1 + 1e-9))


@pytest.mark.slow
def test_float32_setup():
    t = EllipsoidTruncatedMVN.create(np.zeros(5, np.float32), np.eye(5, dtype=np.float32), np.float32(0.3),
                                     np.float32(0.5))
    assert t.chol.dtype == jnp.float32 and bool(t.converged)
    log_p, rel_err = t.log_normalizer(jax.random.key(0), 50_000)
    assert abs(np.expm1(float(log_p) - st.ncx2.logcdf(0.25, 5, 5 * 0.09))) < 4 * float(rel_err) + 1e-5


def _log_p(loc, cov, center, A, radius):
    t = EllipsoidTruncatedMVN.create(loc, cov, center, radius, A=A, pilot=0)
    return t.log_normalizer(jax.random.key(0), 2**17)[0]


def _directional(f, args, i, direction, h=1e-4):
    plus, minus = list(args), list(args)
    plus[i], minus[i] = args[i] + h * direction, args[i] - h * direction
    return (np.log(f(*plus)) - np.log(f(*minus))) / (2 * h)


@pytest.mark.slow
def test_gradients_match_finite_differences():
    rng = np.random.default_rng(7)
    sym = lambda d: (lambda m: m + m.T)(rng.standard_normal((d, d)))
    # A ball and an isotropic covariance: all eigenvalues of R^T A R are equal, where the eigenvectors are not
    # differentiable but P is. Exact: P = ncx2.cdf(r^2 / s2, d, |loc - center|^2 / s2).
    loc, s2, r = np.array([0.5, -0.3, 0.2]), 0.7, 1.2
    args = [loc, s2 * np.eye(3), np.zeros(3), np.eye(3), r]
    g = jax.grad(_log_p, argnums=(0, 1, 2, 3, 4))(*args)
    exact = lambda m, c, rad: st.ncx2.logcdf(rad**2 / s2, 3, np.sum((m - c) ** 2) / s2)
    h = 1e-6
    for i in range(3):
        e = h * np.eye(3)[i]
        fd = (exact(loc + e, args[2], r) - exact(loc - e, args[2], r)) / (2 * h)
        np.testing.assert_allclose([float(g[0][i]), -float(g[2][i])], [fd, fd], atol=2e-3)
    np.testing.assert_allclose(float(g[4]), (exact(loc, args[2], r + h) - exact(loc, args[2], r - h)) / (2 * h),
                               rtol=2e-3)
    # The covariance and A in random symmetric directions (off-diagonal ones split the equal eigenvalues).
    for i in (1, 3):
        v = sym(3)
        fd = _directional(reference, args, i, v)
        assert abs(float(jnp.sum(g[i] * v)) - fd) < 2e-3 * max(1.0, abs(fd))
    # A correlated normal and a general ellipsoid, every parameter in a random direction.
    args = [LOC, COV, CENTER, MAT, 1.0]
    g = jax.grad(_log_p, argnums=(0, 1, 2, 3, 4))(*args)
    for i, v in enumerate([rng.standard_normal(4), sym(4), rng.standard_normal(4), sym(4), 1.0]):
        fd = _directional(reference, args, i, v)
        assert abs(float(jnp.sum(g[i] * v)) - fd) < 2e-3 * max(1.0, abs(fd))


def test_failed_setup_gives_nan():
    bad = jax.jit(lambda c: EllipsoidTruncatedMVN.create(np.zeros(2), c, np.zeros(2), 1.0, pilot=0))(
        jnp.array([[1.0, 2.0], [2.0, 1.0]]))
    assert not bool(bad.converged)
    x, info = bad.sample(jax.random.key(0), 5, return_info=True)
    assert np.all(np.isnan(np.asarray(x))) and int(info["num_accepted"]) == 0


def test_rejects_invalid_input():
    z, eye = np.zeros(2), np.eye(2)
    with pytest.raises(ValueError, match="positive semi-definite"):
        EllipsoidTruncatedMVN.create(z, eye, z, 1.0, A=np.diag([1.0, -1.0]))
    with pytest.raises(ValueError, match="positive semi-definite and nonzero"):
        EllipsoidTruncatedMVN.create(z, eye, z, 1.0, A=np.zeros((2, 2)))
    with pytest.raises(ValueError, match="radius must be positive"):
        EllipsoidTruncatedMVN.create(z, eye, z, 0.0)
    with pytest.raises(ValueError, match="radius must be a scalar"):
        EllipsoidTruncatedMVN.create(z, eye, z, np.ones(2))
    with pytest.raises(ValueError, match="A must have shape"):
        EllipsoidTruncatedMVN.create(z, eye, z, 1.0, A=np.eye(3))
    with pytest.raises(ValueError, match="center"):
        EllipsoidTruncatedMVN.create(z, eye, np.zeros(3), 1.0)
    with pytest.raises(ValueError, match="shape"):
        EllipsoidTruncatedMVN.create(z, np.eye(3), z, 1.0)
    with pytest.raises(ValueError, match="finite"):
        EllipsoidTruncatedMVN.create(np.array([np.nan, 0.0]), eye, z, 1.0)
    with pytest.raises(NotPositiveDefiniteError):
        EllipsoidTruncatedMVN.create(z, np.array([[1.0, 2.0], [2.0, 1.0]]), z, 1.0)
    with pytest.raises(ValueError, match="permutation"):
        EllipsoidTruncatedMVN.create(z, eye, z, 1.0, ordering=np.array([0, 0]))
    with pytest.raises(ValueError, match="Unknown ordering"):
        EllipsoidTruncatedMVN.create(z, eye, z, 1.0, ordering="best")
    t = EllipsoidTruncatedMVN.create(z, eye, z, 1.0)
    with pytest.raises(ValueError, match="shape"):
        t.log_prob(np.zeros(3), 0.0)


def test_setups_without_a_saddle_point_fall_back_to_the_twist():
    # A tiny ball off the mean: the solve used to keep its failed iterate as the tilt (P 21-28% off, with error bars
    # 500 times too small, and proposals outside); off the mean in d = 20 it fell back to the plain walk and reported
    # converged with an acceptance rate of 2.5e-8. Both now use the exponential twist where it is tighter (found by
    # the stress checks of the ellipsoid).
    r = 1e-8
    t = EllipsoidTruncatedMVN.create(np.array([0.5, 0.0, 0.0]), np.eye(3), np.zeros(3), r)
    exact = np.log(4 / 3 * np.pi * r**3) - 1.5 * np.log(2 * np.pi) - 0.125
    log_p, rel_err = t.log_normalizer(jax.random.key(0), 100_000)
    assert bool(t.converged) and abs(float(log_p) - exact) < 4 * float(rel_err) + 1e-6
    x, _ = t.weighted_sample(jax.random.key(1), 20_000)
    assert np.all(np.asarray(t.quadratic_form(x)) <= r**2 * (1 + 1e-9))
    d = 20
    delta = np.full(d, 8.0 / np.sqrt(d))
    t = EllipsoidTruncatedMVN.create(delta, np.eye(d), np.zeros(d), np.sqrt(d / 1e6), pilot=0)
    log_p, rel_err = t.log_normalizer(jax.random.key(2), 100_000)
    exact = st.ncx2.logcdf(d / 1e6, d, 64.0)
    assert abs(np.expm1(float(log_p) - exact)) < 4 * float(rel_err) + 1e-3
    assert np.exp(exact - float(t.log_bound)) > 0.1  # the twist's acceptance rate is 0.125
