# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.stats as st
from conftest import random_problem
from scipy import integrate
from scipy.special import kve

from tiltax import TruncatedMVT
from tiltax._scale import TruncatedNormalScaleMixture, log_bessel_k

# The laws tested against naive sampling: GH with lam = 1 > -1/2 is certified since chi psi = 1.5 exceeds
# (2 lam + 1)^2 / 12 = 0.75; lam = -2 is always certified.
LAWS = {
    "nig": ("nig", dict(alpha=1.5, delta=1.0)),
    "gh": ("gh", dict(lam=1.0, chi=1.0, psi=1.5)),
    "gh-heavy": ("gh", dict(lam=-2.0, chi=2.0, psi=0.5)),
    "slash-1": ("slash", dict(q=1.0)),
    "slash-3": ("slash", dict(q=3.0)),
}


def naive_scale(mixing, params, n, rng):
    """S of X = loc + Z / S from the untruncated law."""
    if mixing == "slash":
        return rng.uniform(size=n) ** (1.0 / params["q"])
    if mixing == "t":
        return np.sqrt(rng.chisquare(params["df"], n) / params["df"])
    lam, chi, psi = ((-0.5, params["delta"] ** 2, params["alpha"] ** 2) if mixing == "nig"
                     else (params["lam"], params["chi"], params["psi"]))
    # GIG(lam, chi, psi) = sqrt(chi / psi) times scipy's geninvgauss(lam, sqrt(chi psi))
    w = np.sqrt(chi / psi) * st.geninvgauss.rvs(lam, np.sqrt(chi * psi), size=n, random_state=rng)
    return 1.0 / np.sqrt(w)


def log_scale_density(mixing, params, u):
    """log f_S(s) of the untruncated law at s = e^u."""
    if mixing == "slash":
        q = params["q"]
        return np.log(q) + (q - 1) * u if u <= 0 else -np.inf
    lam, chi, psi = ((-0.5, params["delta"] ** 2, params["alpha"] ** 2) if mixing == "nig"
                     else (params["lam"], params["chi"], params["psi"]))
    # The GIG density of W = S^-2 = e^(-2u), times |dw / ds| = 2 s^-3.
    log_norm = 0.5 * lam * np.log(psi / chi) - np.log(2) - (np.log(kve(lam, np.sqrt(chi * psi))) - np.sqrt(chi * psi))
    return log_norm - 2 * (lam - 1) * u - 0.5 * (chi * np.exp(2 * u) + psi * np.exp(-2 * u)) + np.log(2) - 3 * u


def log_normal_mass(a, b):
    """log(Phi(b) - Phi(a)), from the tail that keeps its precision."""
    if a >= b:
        return -np.inf
    if a > 0:
        la, lb = st.norm.logsf(a), st.norm.logsf(b)
    elif b < 0:
        la, lb = st.norm.logcdf(b), st.norm.logcdf(a)
    else:
        return np.log(st.norm.cdf(b) - st.norm.cdf(a))
    return la + np.log1p(-np.exp(lb - la))


def univariate_log_prob(mixing, params, loc, scale, lo, up):
    """log P(lo <= X <= up) for the univariate law loc + scale Z / S, by quadrature over u = log S around the maximum
    of the integrand f_S(s) s (Phi(s (up - loc) / scale) - Phi(s (lo - loc) / scale)), also far in the tails."""
    def g(u):
        s = np.exp(u)
        a, b = (s * (lo - loc) / scale if np.isfinite(lo) else -np.inf), (s * (up - loc) / scale if np.isfinite(up)
                                                                          else np.inf)
        return log_scale_density(mixing, params, u) + u + log_normal_mass(a, b)

    with np.errstate(all="ignore"):  # the integrand underflows to 0 far out
        grid = np.linspace(-25.0, 0.0 if mixing == "slash" else 6.0, 2001)
        vals = np.array([g(u) for u in grid])
        peak, top = grid[np.argmax(vals)], vals.max()
        end = 0.0 if mixing == "slash" else np.inf
        f = lambda u: np.exp(g(u) - top)
        pieces = [(-np.inf, peak - 2), (peak - 2, peak), (peak, min(peak + 2, end)), (min(peak + 2, end), end)]
        total = sum(integrate.quad(f, a, b, epsabs=0, epsrel=1e-13, limit=500)[0] for a, b in pieces if a < b)
    return top + np.log(total)


# ------------------------------------------------------------------------------------------------------ log K
def test_log_bessel_k_matches_scipy(dtype):
    nus = np.array([0.0, 1e-3, 0.1, 1 / 3, 0.5, 1.0, 2.5, 7.3, 20.0, 50.5, 100.0, 300.0, 1000.0])
    zs = np.array([1e-12, 1e-8, 1e-5, 1e-3, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 100.0, 1e3, 1e4, 1e5])
    nu, z = (np.asarray(a, dtype).astype(np.float64) for a in np.meshgrid(nus, zs, indexing="ij"))
    with np.errstate(over="ignore"):
        ref = np.log(kve(nu, z)) - z  # at the inputs rounded to dtype
    ok = np.isfinite(ref)
    assert ok.mean() > 0.8
    got = np.asarray(log_bessel_k(jnp.asarray(nu, dtype), jnp.asarray(z, dtype)), np.float64)
    eps = np.finfo(dtype).eps
    err = np.abs(got - ref)[ok] / np.maximum(1.0, np.abs(ref[ok]))
    assert err.max() < 128 * eps  # at most 19 eps on a CPU; GPU math libraries round exp and cosh less tightly
    # Negative orders: K is even in nu.
    np.testing.assert_allclose(np.asarray(log_bessel_k(jnp.asarray(-nu, dtype), jnp.asarray(z, dtype))), got)


def test_log_bessel_k_recurrence_where_scipy_overflows():
    # K_(nu+1) = K_(nu-1) + (2 nu / z) K_nu, in log space, for orders and arguments where K overflows a float64
    nu = jnp.array([300.0, 1000.0, 50.5, 2000.0, 60.5])
    z = jnp.array([1.0, 100.0, 1e-8, 1e-3, 1e-12])
    left = log_bessel_k(nu + 1, z)
    right = jnp.logaddexp(log_bessel_k(nu - 1, z), jnp.log(2 * nu / z) + log_bessel_k(nu, z))
    assert np.all(np.asarray(left) > 700)
    np.testing.assert_allclose(np.asarray(left), np.asarray(right), rtol=1e-14)
    # small z: K_nu(z) ~ Gamma(nu) / 2 (2 / z)^nu
    from scipy.special import gammaln
    np.testing.assert_allclose(float(log_bessel_k(7.5, 1e-10)), gammaln(7.5) - np.log(2) + 7.5 * np.log(2e10),
                               rtol=1e-14)


def test_log_bessel_k_gradients():
    nu = np.array([0.6, 1.0, 2.5, 7.3, 20.0, 50.5, 3.0, 0.8])
    z = np.array([0.01, 0.5, 3.0, 30.0, 10.0, 100.0, 1e-4, 1e3])
    g_nu, g_z = jax.vmap(jax.grad(log_bessel_k, argnums=(0, 1)))(jnp.asarray(nu), jnp.asarray(z))
    # d/dz log K_nu(z) = nu / z - K_(nu+1)(z) / K_nu(z)
    np.testing.assert_allclose(np.asarray(g_z), nu / z - kve(nu + 1, z) / kve(nu, z), rtol=1e-12)
    h = 1e-5
    fd = (np.log(kve(nu + h, z)) - np.log(kve(nu - h, z))) / (2 * h)
    np.testing.assert_allclose(np.asarray(g_nu), fd, rtol=1e-7, atol=1e-9)


# ------------------------------------------------------------------------------------------ the Student-t case
@pytest.mark.slow
def test_t_mixing_reproduces_truncated_mvt():
    loc, shape, lower, upper = random_problem(6, seed=3)
    t = TruncatedMVT.create(loc, shape, lower, upper, df=3.0)
    m = TruncatedNormalScaleMixture.create(loc, shape, lower, upper, mixing="t", df=3.0)
    assert bool(m.converged)
    np.testing.assert_allclose(float(m.log_bound), float(t.log_bound), rtol=1e-9)
    np.testing.assert_allclose(np.asarray(m.tilt), np.asarray(t.tilt), atol=1e-7)
    # The same uniforms give the same proposals and weights.
    xt, wt = t.weighted_sample(jax.random.key(0), 2000)
    xm, wm = m.weighted_sample(jax.random.key(0), 2000)
    np.testing.assert_allclose(np.asarray(xm), np.asarray(xt), atol=1e-6)
    np.testing.assert_allclose(np.asarray(wm), np.asarray(wt), atol=1e-6)
    lp_t, err_t = t.log_normalizer(jax.random.key(1), 50_000)
    lp_m, err_m = m.log_normalizer(jax.random.key(2), 50_000)
    assert abs(float(lp_m - lp_t)) < 4 * np.hypot(float(err_t), float(err_m))
    a, b = np.asarray(t.sample(jax.random.key(3), 10_000)), np.asarray(m.sample(jax.random.key(4), 10_000))
    for k in range(6):
        assert st.ks_2samp(a[:, k], b[:, k]).pvalue > 1e-3
    # and the density
    x = a[:5]
    np.testing.assert_allclose(np.asarray(m.log_prob(x, lp_t)), np.asarray(t.log_prob(x, lp_t)), rtol=1e-12)


# --------------------------------------------------------------------------------------- against naive sampling
@pytest.mark.parametrize("law", list(LAWS))
@pytest.mark.slow
def test_matches_naive_rejection(law):
    mixing, params = LAWS[law]
    rng = np.random.default_rng(7)
    d = 3
    A = rng.standard_normal((d, d))
    shape = A @ A.T / d + 0.4 * np.eye(d)
    loc = np.array([0.2, -0.1, 0.0])
    lower, upper = np.array([-0.5, -1.0, 0.3]), np.array([1.0, 0.5, np.inf])
    n = 1_000_000
    x_all = loc + rng.multivariate_normal(np.zeros(d), shape, n) / naive_scale(mixing, params, n, rng)[:, None]
    inside = np.all((x_all >= lower) & (x_all <= upper), axis=1)
    ref, p_naive = x_all[inside][:20_000], inside.mean()

    t = TruncatedNormalScaleMixture.create(loc, shape, lower, upper, mixing=mixing, **params)
    assert bool(t.converged)
    x, info = t.sample(jax.random.key(0), 20_000, return_info=True)
    x = np.asarray(x)
    assert int(info["bound_violations"]) == 0 and int(info["num_accepted"]) == 20_000
    assert np.all((x >= lower) & (x <= upper))
    for proj in [*np.eye(d), np.ones(d), np.array([1.0, -2.0, 0.5])]:
        assert st.ks_2samp(x @ proj, ref @ proj).pvalue > 1e-3
    log_p, rel_err = t.log_normalizer(jax.random.key(1), 50_000)
    p = np.exp(float(log_p))
    assert abs(p - p_naive) < 4 * np.hypot(p * float(rel_err), np.sqrt(p_naive * (1 - p_naive) / n))
    # The acceptance rate is P over the bound.
    assert abs(float(info["acceptance_rate"]) - p / np.exp(float(t.log_bound))) < 0.02


@pytest.mark.parametrize("law", list(LAWS))
@pytest.mark.slow
def test_univariate_probabilities_and_gradients(law):
    # d log P / d(loc, lower, upper, shape, mixing parameters) against central differences of the exact univariate P.
    mixing, params = LAWS[law]
    names = list(params)
    theta = np.array([0.2, -0.4, 1.5, 1.7, *params.values()])

    def exact(th):
        return univariate_log_prob(mixing, dict(zip(names, th[4:])), th[0], np.sqrt(th[3]), th[1], th[2])

    def estimate(th):
        t = TruncatedNormalScaleMixture.create(th[:1], th[3].reshape(1, 1), th[1:2], th[2:3], mixing=mixing, pilot=0,
                                         **dict(zip(names, th[4:])))
        return t.log_normalizer(jax.random.key(0), 50_000)

    (log_p, rel_err), grad = jax.value_and_grad(estimate, has_aux=True)(jnp.asarray(theta))
    assert abs(float(log_p) - exact(theta)) < 4 * float(rel_err) + 1e-6
    h = 1e-5
    ref = [(exact(theta + h * e) - exact(theta - h * e)) / (2 * h) for e in np.eye(len(theta))]
    np.testing.assert_allclose(np.asarray(grad), ref, rtol=2e-3, atol=2e-4)


@pytest.mark.slow
def test_lam_gradient_of_a_multivariate_probability():
    # The gradient in lam (through log K's order) against central differences of the estimator with fixed points.
    loc, shape, lower, upper = random_problem(4, seed=5)

    def log_p(lam):
        t = TruncatedNormalScaleMixture.create(loc, shape, lower, upper, mixing="gh", lam=lam, chi=1.0, psi=2.0,
                                               pilot=0)
        return t.log_normalizer(jax.random.key(0), 20_000)[0]

    g = float(jax.grad(log_p)(0.7))
    fd = (float(log_p(0.7 + 1e-4)) - float(log_p(0.7 - 1e-4))) / 2e-4
    assert np.isfinite(g) and abs(g - fd) < 2e-3 * max(1.0, abs(fd))


@pytest.mark.slow
def test_far_tail_boxes():
    # The saddle point then has a small radius, which needs the fallback start; P against the exact univariate value.
    for mixing, params in [LAWS["nig"], LAWS["gh"], LAWS["slash-3"]]:
        lo = 60.0
        t = TruncatedNormalScaleMixture.create(np.zeros(1), np.eye(1), np.array([lo]), np.array([np.inf]),
                                               mixing=mixing, **params)
        assert bool(t.converged)
        log_p, rel_err = t.log_normalizer(jax.random.key(0), 20_000)
        assert abs(float(log_p) - univariate_log_prob(mixing, params, 0.0, 1.0, lo, np.inf)) < 4 * float(rel_err) + 1e-6
    # At 1e4 scale units the gradient of GIG mixing has terms of 1e5 and more, so the solve stalls at its rounding
    # error above `tol`; the Newton decrements decide.
    loc, shape, _, _ = random_problem(5, seed=6)
    for lo in [200.0, 1e4]:
        for mixing, params in LAWS.values():
            t = TruncatedNormalScaleMixture.create(loc, shape, lo, np.inf, mixing=mixing, **params)
            assert bool(t.converged)
            _, logw = t.weighted_sample(jax.random.key(1), 50_000)
            assert float(jnp.max(logw)) <= 1e-9


@pytest.mark.parametrize("law", list(LAWS))
@pytest.mark.slow
def test_bound_holds(law):
    # No proposal may exceed the accept-reject bound, which would bias the sampler.
    mixing, params = LAWS[law]
    loc, shape, lower, upper = random_problem(10, seed=1)
    t = TruncatedNormalScaleMixture.create(loc, shape, lower, upper, mixing=mixing, **params)
    assert bool(t.converged)
    _, logw = t.weighted_sample(jax.random.key(0), 100_000)
    assert float(jnp.max(logw)) <= 1e-9


# ------------------------------------------------------------------------------------------------------ densities
def test_log_density_matches_scipy():
    x = np.linspace(-12.0, 12.0, 49)[:, None]
    loc, scale = 0.3, 1.7
    lp = 0.0  # log_prob subtracts the log normalizer; with an infinite box, it is the untruncated density
    for mixing, params, ref in [
        ("nig", dict(alpha=1.5, delta=0.8), st.norminvgauss(1.5 * 0.8, 0.0, loc=loc, scale=0.8 * scale)),
        ("gh", dict(lam=1.0, chi=1.0, psi=1.5), st.genhyperbolic(1.0, np.sqrt(1.5), 0.0, loc=loc, scale=scale)),
        ("gh", dict(lam=0.3, chi=0.7, psi=4.0), st.genhyperbolic(0.3, np.sqrt(2.8), 0.0, loc=loc,
                                                                 scale=np.sqrt(0.7) * scale)),
        ("gh", dict(lam=-2.0, chi=2.0, psi=0.5), st.genhyperbolic(-2.0, 1.0, 0.0, loc=loc, scale=np.sqrt(2) * scale)),
        ("t", dict(df=3.0), st.t(3.0, loc, scale)),
    ]:
        t = TruncatedNormalScaleMixture.create([loc], [[scale**2]], -np.inf, np.inf, mixing=mixing, pilot=0, **params)
        np.testing.assert_allclose(np.asarray(t.log_prob(x, lp)), ref.logpdf(x[:, 0]), rtol=1e-12, atol=1e-12)


def mixture_density(mixing, params, x, loc, shape):
    """The untruncated density at x, by quadrature over the mixing variable."""
    normal = lambda var: st.multivariate_normal(loc, var * shape).pdf(x)
    if mixing == "slash":
        q = params["q"]
        return integrate.quad(lambda s: q * s ** (q - 1) * normal(s**-2.0), 0, 1, epsrel=1e-12)[0]
    lam, chi, psi = ((-0.5, params["delta"] ** 2, params["alpha"] ** 2) if mixing == "nig"
                     else (params["lam"], params["chi"], params["psi"]))
    gig = st.geninvgauss(lam, np.sqrt(chi * psi), scale=np.sqrt(chi / psi))
    return integrate.quad(lambda w: normal(w) * gig.pdf(w), 0, np.inf, epsrel=1e-12, limit=200)[0]


def test_multivariate_density_against_quadrature():
    shape = np.array([[1.0, 0.2, 0.1], [0.2, 0.8, -0.3], [0.1, -0.3, 1.5]])
    loc = np.array([0.1, -0.2, 0.3])
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, -1.0], [2.0, -1.5, 1.0], [0.1, -0.2, 0.3]])
    for mixing, params in LAWS.values():
        t = TruncatedNormalScaleMixture.create(loc, shape, -np.inf, np.inf, mixing=mixing, pilot=0, **params)
        ref = [mixture_density(mixing, params, p, loc, shape) for p in pts]
        np.testing.assert_allclose(np.asarray(t.log_prob(pts, 0.0)), np.log(ref), atol=1e-9)
        grad = jax.grad(lambda x, t=t: t.log_prob(x, 0.0))(jnp.asarray(pts[3]))  # at loc, a limit for the slash
        assert np.all(np.isfinite(np.asarray(grad)))


@pytest.mark.parametrize("law", list(LAWS))
@pytest.mark.slow
def test_density_integrates_to_one_in_2d(law):
    mixing, params = LAWS[law]
    shape = np.array([[1.0, 0.6], [0.6, 1.5]])
    lower, upper = np.array([-1.0, -0.5]), np.array([1.5, 2.0])
    t = TruncatedNormalScaleMixture.create(np.zeros(2), shape, lower, upper, mixing=mixing, **params)
    log_p, rel_err = t.log_normalizer(jax.random.key(0), 100_000)
    nodes, weights = np.polynomial.legendre.leggauss(60)
    g = [0.5 * (upper[k] - lower[k]) * nodes + 0.5 * (upper[k] + lower[k]) for k in range(2)]
    w = np.outer(weights, weights) * np.prod(0.5 * (upper - lower))
    pts = np.stack(np.meshgrid(*g, indexing="ij"), -1)
    total = np.sum(w * np.exp(np.asarray(t.log_prob(pts, log_p))))
    assert abs(total - 1) < 4 * float(rel_err) + 1e-8
    assert np.isneginf(float(t.log_prob(np.array([3.0, 0.0]), log_p)))


# ------------------------------------------------------------------------------------- precision and transforms
@pytest.mark.slow
def test_float32(dtype):
    mixing, params = LAWS["nig"]
    loc, shape, lower, upper = random_problem(5, seed=2)
    t64 = TruncatedNormalScaleMixture.create(loc, shape, lower, upper, mixing=mixing, **params)
    for t in [TruncatedNormalScaleMixture.create(*(jnp.asarray(a, dtype) for a in (loc, shape, lower, upper)),
                                           mixing=mixing, **params), t64.astype(dtype)]:
        assert t.chol.dtype == dtype and t.params["alpha"].dtype == dtype and bool(t.converged)
        x, info = t.sample(jax.random.key(0), 20_000, return_info=True)
        assert x.dtype == dtype and int(info["bound_violations"]) == 0 and not np.isnan(np.asarray(x)).any()
        ref = np.asarray(t64.sample(jax.random.key(1), 20_000))
        for k in range(5):
            assert st.ks_2samp(np.asarray(x, np.float64)[:, k], ref[:, k]).pvalue > 1e-3
        lp, err = t.log_normalizer(jax.random.key(2), 50_000)
        lp64, err64 = t64.log_normalizer(jax.random.key(3), 50_000)
        assert abs(float(lp) - float(lp64)) < 4 * np.hypot(float(err), float(err64)) + 1e-5


@pytest.mark.slow
def test_float32_slash_and_gh():
    loc, shape, lower, upper = random_problem(5, seed=4)
    for mixing, params in [LAWS["gh"], LAWS["slash-3"], LAWS["slash-1"]]:
        args = (jnp.asarray(a, jnp.float32) for a in (loc, shape, lower, upper))
        t = TruncatedNormalScaleMixture.create(*args, mixing=mixing, **params)
        assert bool(t.converged)
        _, info = t.sample(jax.random.key(0), 10_000, return_info=True)
        assert int(info["bound_violations"]) == 0 and int(info["num_accepted"]) == 10_000


@pytest.mark.slow
def test_vmap_and_jit_match_single_problems():
    problems = [random_problem(5, seed=s) for s in range(3)]
    stacked = [jnp.asarray(np.stack(p)) for p in zip(*problems)]
    alphas, qs = jnp.array([0.5, 1.5, 4.0]), jnp.array([1.0, 2.0, 5.0])
    nig = jax.jit(jax.vmap(lambda m, c, lo, up, a: TruncatedNormalScaleMixture.create(
        m, c, lo, up, mixing="nig", alpha=a, delta=1.0, pilot=0)))(*stacked, alphas)
    slash = jax.jit(jax.vmap(lambda m, c, lo, up, q: TruncatedNormalScaleMixture.create(
        m, c, lo, up, mixing="slash", q=q, pilot=0)))(*stacked, qs)
    keys = jax.random.split(jax.random.key(0), 3)
    single_params = [[dict(alpha=float(a), delta=1.0) for a in alphas], [dict(q=float(q)) for q in qs]]
    for batch, kw in zip([nig, slash], single_params):
        assert repr(batch).startswith(f"TruncatedNormalScaleMixture(dim=5, mixing={batch.mixing!r}, batch_shape=(3,)")
        lp = jax.vmap(lambda t, k: t.log_normalizer(k, 4096)[0])(batch, keys)
        xs = jax.vmap(lambda t, k: t.sample(k, 200))(batch, keys)
        for i, p in enumerate(problems):
            single = TruncatedNormalScaleMixture.create(*p, mixing=batch.mixing, pilot=0, **kw[i])
            np.testing.assert_allclose(float(single.log_bound), float(batch.log_bound[i]), rtol=1e-10)
            np.testing.assert_allclose(float(single.log_normalizer(keys[i], 4096)[0]), float(lp[i]), rtol=1e-10)
            np.testing.assert_allclose(np.asarray(single.sample(keys[i], 200)), np.asarray(xs[i]), atol=1e-10)


@pytest.mark.slow
def test_ordering_search():
    loc, shape, lower, upper = random_problem(8, seed=4)
    greedy = TruncatedNormalScaleMixture.create(loc, shape, lower, upper, mixing="nig", alpha=1.0, delta=1.0)
    searched = TruncatedNormalScaleMixture.create(loc, shape, lower, upper, mixing="nig", alpha=1.0, delta=1.0,
                                            ordering="search")
    assert bool(searched.converged) and float(searched.log_bound) <= float(greedy.log_bound) + 1e-9


# ----------------------------------------------------------------------------------------------------- validation
@pytest.mark.parametrize("mixing,params,match", [
    ("vg", dict(a=1.0), "Unknown mixing"),
    ("nig", dict(alpha=1.0), "takes the parameters alpha, delta"),
    ("slash", dict(q=2.0, df=3.0), "takes the parameters q"),
    ("nig", dict(alpha=np.ones(2), delta=1.0), "scalar"),
    ("gh", dict(lam=1.0, chi=0.0, psi=2.0), "variance-gamma"),
    ("gh", dict(lam=1.0, chi=1.0, psi=-1.0), "chi > 0 and psi >= 0"),
    ("gh", dict(lam=0.5, chi=1.0, psi=0.0), "psi = 0 needs lam < 0"),
    ("gh", dict(lam=1.0, chi=1.0, psi=0.3), "certified"),
    ("gh", dict(lam=-0.25, chi=2.0, psi=0.0), "certified"),  # the t with df = 1/2
    ("gh", dict(lam=1.0, chi=np.inf, psi=1.0), "finite"),
    ("nig", dict(alpha=1.0, delta=0.0), "delta > 0"),
    ("t", dict(df=0.5), "df must be at least 1"),
    ("slash", dict(q=0.5), "q must be at least 1"),
])
def test_rejects_invalid_parameters(mixing, params, match):
    with pytest.raises(ValueError, match=match):
        TruncatedNormalScaleMixture.create(np.zeros(2), np.eye(2), np.zeros(2), np.ones(2), mixing=mixing, **params)


@pytest.mark.slow
def test_uncertified_or_improper_under_tracing():
    def create(psi, chi=1.0):
        return TruncatedNormalScaleMixture.create(np.zeros(1), np.eye(1), np.zeros(1), np.ones(1), mixing="gh", lam=1.0,
                                            chi=chi, psi=psi, pilot=0)

    certified, uncertified, improper = jax.jit(create)(1.5), jax.jit(create)(0.3), jax.jit(create)(1.0, -1.0)
    assert bool(certified.converged) and not bool(uncertified.converged) and not bool(improper.converged)
    # Without a certified bound, sampling gives NaN, while the probability estimate remains valid.
    with pytest.warns(RuntimeWarning, match="converged is False"):
        assert np.isnan(np.asarray(uncertified.sample(jax.random.key(0), 10))).all()
    exact = univariate_log_prob("gh", dict(lam=1.0, chi=1.0, psi=0.3), 0.0, 1.0, 0.0, 1.0)
    log_p, rel_err = uncertified.log_normalizer(jax.random.key(1), 50_000)
    assert abs(float(log_p) - exact) < 4 * float(rel_err) + 1e-6
    assert np.isnan(float(improper.log_bound))
