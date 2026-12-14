# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Paul Brunzema
"""The plain exponential twist as the proposal of EllipsoidTruncatedMVN (proposal="twist"), and proposal="auto"."""
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.stats as st
from scipy import integrate
from test_ellipsoid import CENTER, COV, LOC, MAT, log_ncx2_cdf, naive, reference

from tiltax._ellipsoid import EllipsoidTruncatedMVN


def ball(d, offset, r, **kw):
    """N(loc, I_d) truncated to |x| <= r, with |loc| = offset along a direction that is not an axis."""
    return EllipsoidTruncatedMVN.create(np.full(d, offset / np.sqrt(d)), np.eye(d), np.zeros(d), r, **kw)


def test_draws_match_the_walk(dtype):
    walk = EllipsoidTruncatedMVN.create(LOC, COV, CENTER, 1.0, A=MAT, proposal="walk")
    twist = EllipsoidTruncatedMVN.create(LOC, COV, CENTER, 1.0, A=MAT, proposal="twist").astype(dtype)
    assert twist.proposal == "twist" and bool(twist.use_twist) and float(twist.radial_tilt) > 0
    x, info = twist.sample(jax.random.key(1), 20_000, return_info=True)
    x = np.asarray(x, np.float64)
    assert int(info["num_accepted"]) == 20_000 and int(info["bound_violations"]) == 0
    assert np.all(np.einsum("ni,ij,nj->n", x - CENTER, MAT, x - CENTER) <= 1.0 + 1e-5)
    ref = np.asarray(walk.sample(jax.random.key(2), 20_000))
    for proj in [*np.eye(4), np.ones(4), np.array([1.0, -1.0, 0.5, 2.0])]:
        assert st.ks_2samp(x @ proj, ref @ proj).pvalue > 1e-3
    # the observed acceptance is P / exp(log_bound)
    p = reference(LOC, COV, CENTER, MAT, 1.0)
    assert abs(float(info["acceptance_rate"]) / (p / np.exp(float(twist.log_bound))) - 1) < 0.05
    est, se = twist.expectation(jax.random.key(3), lambda x: x, 50_000)
    np.testing.assert_allclose(np.asarray(est), ref.mean(0), atol=float(5 * np.max(se)) + 0.03)


@pytest.mark.parametrize("d,offset,r", [(3, 0.0, 1.0), (10, 0.0, 0.5), (5, 1.5, 1.0), (2, 0.0, 3.0)])
def test_squared_radius_is_a_truncated_chi_square(d, offset, r):
    # With cov = I and the ball centered at 0, |X|^2 is (noncentral) chi-square given |X|^2 <= r^2.
    t = ball(d, offset, r, proposal="twist")
    q = np.sum(np.asarray(t.sample(jax.random.key(0), 20_000)) ** 2, axis=1)
    dist = st.chi2(d) if offset == 0 else st.ncx2(d, offset**2)
    assert st.kstest(q, lambda v: dist.cdf(v) / dist.cdf(r * r)).pvalue > 1e-3


@pytest.mark.parametrize("d,offset,r", [(3, 0.0, 1.0), (10, 0.0, 0.1), (30, 0.0, 1.0), (5, 0.5, 0.2), (4, 8.0, 0.5),
                                        (5, 20.0, 0.5), (5, 1.0, 3.0)])
def test_log_normalizer_matches_chi_square(d, offset, r):
    # Down to P = 2.6e-14 (d = 10), 1.4e-17 (d = 30) and 2.5e-88 (offset 20, beyond scipy's ncx2.logcdf), with relative
    # accuracy, and up to P = 0.9 (where theta = 0 and the twist is naive Monte Carlo).
    t = ball(d, offset, r, proposal="twist")
    assert bool(t.converged)
    log_p, rel_err = t.log_normalizer(jax.random.key(1), 50_000)
    exact = st.chi2.logcdf(r * r, d) if offset == 0 else log_ncx2_cdf(r * r, d, offset**2)
    assert abs(np.expm1(float(log_p) - exact)) < 4 * float(rel_err) + 1e-10
    assert float(rel_err) < 0.02
    assert float(t.log_bound) >= exact  # the Chernoff bound bounds P from above


@pytest.mark.parametrize("radius", [0.4, 1.0, 2.5])
def test_general_ellipsoid_matches_imhof(radius):
    t = EllipsoidTruncatedMVN.create(LOC, COV, CENTER, radius, A=MAT, proposal="twist")
    log_p, rel_err = t.log_normalizer(jax.random.key(3), 50_000)
    exact = reference(LOC, COV, CENTER, MAT, radius)
    assert abs(np.exp(float(log_p)) / exact - 1) < 4 * float(rel_err) + 1e-8


@pytest.mark.parametrize("qmc", [True, False])
def test_error_bars_cover(qmc):
    # Over 40 seeds, the error is within two reported errors about 95% of the time (t with 11 degrees of freedom for
    # the lattice shifts).
    d, r = 6, 0.8
    t = ball(d, 1.0, r, proposal="twist", pilot=0)
    exact = st.ncx2.logcdf(r * r, d, 1.0)
    keys = jax.random.split(jax.random.key(4), 40)
    log_p, rel_err = jax.vmap(lambda k: t.log_normalizer(k, 4800, qmc=qmc))(keys)
    z = np.expm1(np.asarray(log_p) - exact) / np.asarray(rel_err)
    assert np.mean(np.abs(z) < 2) >= 0.8 and np.max(np.abs(z)) < 5


def test_rank_deficient_matrix_is_a_cylinder():
    C = np.random.default_rng(1).standard_normal((2, 3))
    A = C.T @ C / 2
    loc, cov = np.array([0.2, 0.1, -0.4]), np.array([[1.0, 0.5, 0.2], [0.5, 1.2, -0.3], [0.2, -0.3, 0.8]])
    t = EllipsoidTruncatedMVN.create(loc, cov, np.zeros(3), 0.7, A=A, proposal="twist")
    assert t.num_constrained == 2
    ref = naive(loc, cov, np.zeros(3), A, 0.7, 1_000_000, seed=2)
    x = np.asarray(t.sample(jax.random.key(4), 20_000))
    for proj in [*np.eye(3), np.ones(3)]:
        assert st.ks_2samp(x @ proj, ref[:20_000] @ proj).pvalue > 1e-3
    log_p, rel_err = t.log_normalizer(jax.random.key(5), 50_000)
    p_naive = len(ref) / 1_000_000
    assert abs(np.exp(float(log_p)) / p_naive - 1) < 4 * np.sqrt((1 - p_naive) / len(ref)) + 4 * float(rel_err)
    # traced, the rank is unknown and the zero eigenvalue is a free coordinate inside the twist
    traced = jax.jit(lambda a: EllipsoidTruncatedMVN.create(loc, cov, np.zeros(3), 0.7, A=a, proposal="twist"))(A)
    assert traced.num_constrained == 3
    lp, err = traced.log_normalizer(jax.random.key(5), 50_000)
    assert abs(float(lp - log_p)) < 4 * np.hypot(float(err), float(rel_err))


def test_float32_and_float64(dtype):
    d, r = 5, 0.5
    t = EllipsoidTruncatedMVN.create(np.full(d, 0.3, dtype), np.eye(d, dtype=dtype), dtype.type(0.0), dtype.type(r),
                                     proposal="twist")
    assert t.chol.dtype == dtype and bool(t.converged)
    log_p, rel_err = t.log_normalizer(jax.random.key(0), 50_000)
    assert log_p.dtype == dtype
    assert abs(np.expm1(float(log_p) - st.ncx2.logcdf(r * r, d, d * 0.09))) < 4 * float(rel_err) + 1e-5
    x = np.asarray(t.sample(jax.random.key(1), 5000), np.float64)
    assert np.all(np.isfinite(x)) and np.all(np.sum(x**2, axis=1) <= r * r * (1 + 1e-5))


# ---------------------------------------------------------------------------------------------------- proposal="auto"


def test_auto_takes_the_twist_within_the_slack():
    # The twist's acceptance rate over the walk's is exp(walk.log_bound - twist.log_bound) (P is the same).
    cases = [(30, 0.0, 1.0), (10, 0.0, 0.3), (3, 0.0, 1.0), (2, 1.0, 0.5), (5, 0.0, 3.0)]
    chosen = []
    for d, offset, r in cases:
        walk, twist = ball(d, offset, r, proposal="walk", pilot=0), ball(d, offset, r, proposal="twist", pilot=0)
        ratio = math.exp(float(walk.log_bound) - float(twist.log_bound))
        assert ratio <= 1 + 1e-9  # the walk's bound is never larger: it falls back to the twist's
        for slack in (0.0, 0.1, 10.0):
            auto = ball(d, offset, r, pilot=0, twist_slack=slack)
            expected = "twist" if ratio >= 1 / (1 + slack) and float(twist.radial_tilt) > 0 else "walk"
            assert auto.proposal == expected and bool(auto.use_twist) == (expected == "twist")
            assert float(auto.log_bound) == float((twist if expected == "twist" else walk).log_bound)
        chosen.append(ball(d, offset, r, pilot=0).proposal)
    # small balls in higher dimensions: the twist (within 2%); low dimensions: the walk (up to 1.6 times the twist's)
    assert chosen[:2] == ["twist", "twist"] and chosen[2:4] == ["walk", "walk"]


def test_auto_keeps_the_walk_in_one_dimension():
    # p = 1: the walk is the exact conditional (zero error), even where the twist's acceptance rate is close to 1.
    t = EllipsoidTruncatedMVN.create(np.array([0.1]), np.eye(1), np.zeros(1), 4.0, twist_slack=100.0)
    assert t.proposal == "walk"
    log_p, rel_err = t.log_normalizer(jax.random.key(0))
    assert abs(float(log_p) - np.log(st.norm.cdf(3.9) - st.norm.cdf(-4.1))) < 1e-12 and float(rel_err) < 1e-12


def test_auto_under_jit_and_vmap_chooses_per_problem():
    # In d = 10 the twist's acceptance rate is within 2% of the walk's for small balls (the twist), and a ball that
    # holds most of the mass has a twist tilt of 0 (the walk).
    d = 10
    locs = np.stack([np.zeros(d), np.full(d, 0.3), np.full(d, 0.2)])
    radii = np.array([0.3, 1.0, 4.5])
    make = lambda m, r, proposal="auto": EllipsoidTruncatedMVN.create(m, np.eye(d), np.zeros(d), r, pilot=0,
                                                                      proposal=proposal)
    singles = [make(m, r) for m, r in zip(locs, radii)]
    batch = jax.jit(jax.vmap(make))(locs, radii)
    assert batch.proposal == "auto"
    assert np.asarray(batch.use_twist).tolist() == [s.proposal == "twist" for s in singles]
    assert len({s.proposal for s in singles}) == 2  # both choices in the batch
    keys = jax.random.split(jax.random.key(0), 3)
    lp, err = jax.vmap(lambda t, k: t.log_normalizer(k, 4096))(batch, keys)
    xs = jax.vmap(lambda t, k: t.sample(k, 300, batch_size=3000))(batch, keys)
    for i, single in enumerate(singles):
        np.testing.assert_allclose(float(single.log_bound), float(batch.log_bound[i]), rtol=1e-10)
        log_p, rel_err = single.log_normalizer(keys[i], 4096)
        if jax.default_backend() == "cpu":  # the same uniforms through the same proposal
            np.testing.assert_allclose(float(log_p), float(lp[i]), rtol=1e-10)
            np.testing.assert_allclose(np.asarray(single.sample(keys[i], 300, batch_size=3000)), np.asarray(xs[i]),
                                       atol=1e-10)
        exact = st.ncx2.logcdf(radii[i] ** 2, d, float(np.sum(locs[i] ** 2)))
        assert abs(np.expm1(float(lp[i]) - exact)) < 4 * float(err[i]) + 1e-10
        assert np.all(np.sum(np.asarray(xs[i]) ** 2, axis=1) <= radii[i] ** 2 * (1 + 1e-9))
    # jit without vmap: one choice at run time
    assert np.asarray(batch.use_twist).tolist() == [True, True, False]
    t = jax.jit(make)(locs[0], radii[0])
    assert t.proposal == "auto" and bool(t.use_twist)
    np.testing.assert_allclose(float(t.log_normalizer(keys[0], 4096)[0]), float(lp[0]), rtol=1e-10)
    # a static proposal under vmap
    tw = jax.vmap(lambda m, r: make(m, r, "twist"))(locs, radii)
    assert tw.proposal == "twist" and bool(jnp.all(tw.use_twist))


# ---------------------------------------------------------------------------------------------------- gradients


def _log_p(loc, cov, center, A, radius, proposal, n=2**16):
    t = EllipsoidTruncatedMVN.create(loc, cov, center, radius, A=A, pilot=0, proposal=proposal)
    return t.log_normalizer(jax.random.key(0), n)[0]


@pytest.mark.parametrize("proposal", ["walk", "twist", "auto"])
@pytest.mark.parametrize("d,r", [(3, 1.2), (10, 0.5)])
def test_gradients_match_the_noncentral_chi_square(proposal, d, r):
    # The twist's indicator 1{Q <= r^2} would make its derivative in the radius 0 if the draws were held fixed in y;
    # held fixed in u = sqrt(lam) y / r instead, its gradients are unbiased. Exact: P = ncx2.cdf(r^2 / s2, d,
    # |loc - center|^2 / s2) for cov = s2 I and A = I.
    rng = np.random.default_rng(d)
    loc, center, s2 = 0.4 * rng.standard_normal(d), 0.2 * rng.standard_normal(d), 0.7
    args = [loc, s2 * np.eye(d), center, np.eye(d), r]
    g = jax.grad(_log_p, argnums=(0, 2, 4))(*args, proposal)
    exact = lambda m, c, rad: st.ncx2.logcdf(rad**2 / s2, d, np.sum((m - c) ** 2) / s2)
    h = 1e-6
    fd = np.array([(exact(loc + e, center, r) - exact(loc - e, center, r)) / (2 * h) for e in h * np.eye(d)])
    scale = max(1.0, np.max(np.abs(fd)))
    np.testing.assert_allclose(np.asarray(g[0]), fd, atol=1e-2 * scale)
    np.testing.assert_allclose(np.asarray(g[1]), -fd, atol=1e-2 * scale)
    fd_r = (exact(loc, center, r + h) - exact(loc, center, r - h)) / (2 * h)
    np.testing.assert_allclose(float(g[2]), fd_r, rtol=1e-2)


def _directional(f, args, i, direction, h=1e-4):
    plus, minus = list(args), list(args)
    plus[i], minus[i] = args[i] + h * direction, args[i] - h * direction
    return (np.log(f(*plus)) - np.log(f(*minus))) / (2 * h)


@pytest.mark.slow
@pytest.mark.parametrize("proposal", ["walk", "twist", "auto"])
def test_gradients_match_finite_differences(proposal):
    # A correlated normal and a general ellipsoid, every parameter in a random direction, against Imhof's integral.
    rng = np.random.default_rng(7)
    sym = lambda d: (lambda m: m + m.T)(rng.standard_normal((d, d)))
    args = [LOC, COV, CENTER, MAT, 1.0]
    g = jax.grad(_log_p, argnums=(0, 1, 2, 3, 4))(*args, proposal, 2**17)
    for i, v in enumerate([rng.standard_normal(4), sym(4), rng.standard_normal(4), sym(4), 1.0]):
        fd = _directional(reference, args, i, v)
        assert abs(float(jnp.sum(g[i] * v)) - fd) < 1e-2 * max(1.0, abs(fd))


def _mean_square(nc, d, r):
    # E[|X|^2 | |X|^2 <= r^2] for |X|^2 ~ ncx2(d, nc), by quadrature
    pdf = lambda q: st.ncx2.pdf(q, d, nc)
    top = integrate.quad(lambda q: q * pdf(q), 0, r * r, epsabs=1e-13, epsrel=1e-12)[0]
    return top / integrate.quad(pdf, 0, r * r, epsabs=1e-13, epsrel=1e-12)[0]


@pytest.mark.parametrize("proposal", ["walk", "twist"])
def test_expectation_gradients(proposal):
    # d E[|X|^2] / d(loc, radius) for N(loc, I) given |X| <= r, against finite differences of the quadrature.
    d, r, loc = 4, 1.5, np.array([0.6, -0.2, 0.3, 0.1])

    def mean_square(loc, r):
        t = EllipsoidTruncatedMVN.create(loc, np.eye(d), np.zeros(d), r, pilot=0, proposal=proposal)
        return t.expectation(jax.random.key(1), lambda x: jnp.sum(x * x), 2**16)[0]

    g_loc, g_r = jax.grad(mean_square, argnums=(0, 1))(loc, r)
    h = 1e-5
    nc = float(np.sum(loc**2))
    fd_r = (_mean_square(nc, d, r + h) - _mean_square(nc, d, r - h)) / (2 * h)
    dm = (_mean_square(nc + 2 * h * np.linalg.norm(loc), d, r)
          - _mean_square(nc - 2 * h * np.linalg.norm(loc), d, r)) / (2 * h)  # along loc: d nc = 2 |loc| h
    np.testing.assert_allclose(float(g_r), fd_r, rtol=2e-2)
    np.testing.assert_allclose(float(g_loc @ loc / np.linalg.norm(loc)), dm, rtol=2e-2)


# ---------------------------------------------------------------------------------------------------- failures


@pytest.mark.parametrize("proposal", ["twist", "auto"])
def test_failed_setup_gives_nan(proposal):
    bad = jax.jit(lambda c: EllipsoidTruncatedMVN.create(np.zeros(2), c, np.zeros(2), 1.0, pilot=0,
                                                         proposal=proposal))(jnp.array([[1.0, 2.0], [2.0, 1.0]]))
    assert not bool(bad.converged)
    x, info = bad.sample(jax.random.key(0), 5, return_info=True)
    assert np.all(np.isnan(np.asarray(x))) and int(info["num_accepted"]) == 0
    assert np.isnan(float(bad.log_normalizer(jax.random.key(1), 1000)[0]))
    # a radius that is not positive, under tracing
    neg = jax.jit(lambda r: EllipsoidTruncatedMVN.create(np.zeros(2), np.eye(2), 0.0, r, pilot=0,
                                                         proposal=proposal))(-1.0)
    assert not bool(neg.converged) and np.isnan(float(neg.log_normalizer(jax.random.key(1), 1000)[0]))
    assert np.all(np.isnan(np.asarray(neg.sample(jax.random.key(0), 5, return_info=True)[0])))


def test_proposals_outside_have_weight_zero():
    # weighted_sample: the twist's proposals are not confined to the ellipsoid; outside, the log weight is -inf, and
    # inside at most 0 (the bound holds). Expectations of functions that are NaN outside stay finite.
    for d, r, offset in [(3, 1.0, 0.0), (10, 0.3, 1.0), (4, 3.0, 2.0), (3, 1e-8, 0.5)]:
        t = ball(d, offset, r, proposal="twist")
        x, logw = t.weighted_sample(jax.random.key(0), 200_000)
        x, logw = np.asarray(x), np.asarray(logw)
        inside = np.sum(x**2, axis=1) <= r * r * (1 + 1e-9)
        assert np.all(np.isneginf(logw[~inside])) and np.all(np.isfinite(logw[inside])) and inside.any()
        assert np.max(logw) <= 1e-9
    t = ball(3, 0.5, 1.0, proposal="twist")
    est, se = t.expectation(jax.random.key(1), lambda x: jnp.sqrt(1.0 - jnp.sum(x * x)))
    assert np.isfinite(float(est)) and np.isfinite(float(se))


def test_rejects_invalid_arguments():
    z, eye = np.zeros(2), np.eye(2)
    with pytest.raises(ValueError, match="Unknown proposal"):
        EllipsoidTruncatedMVN.create(z, eye, z, 1.0, proposal="exact")
    for slack in (-0.1, float("nan"), "0.1"):
        with pytest.raises(ValueError, match="twist_slack"):
            EllipsoidTruncatedMVN.create(z, eye, z, 1.0, twist_slack=slack)
    with pytest.raises(ValueError, match="Unknown ordering"):  # checked for the twist too, which does not use it
        EllipsoidTruncatedMVN.create(z, eye, z, 1.0, proposal="twist", ordering="best")
    t = EllipsoidTruncatedMVN.create(z, eye, z, 1.0, proposal="twist")
    assert repr(t).startswith("EllipsoidTruncatedMVN(dim=2, proposal=twist, dtype=float64")


def test_auto_takes_the_walk_where_the_twist_has_no_tilt():
    # A ball holding nearly all the mass: the twist's tilt is 0, it would be plain Monte Carlo, and "auto" keeps the
    # walk even with a large slack.
    d = 10
    t = EllipsoidTruncatedMVN.create(np.full(d, 0.2), np.eye(d), np.zeros(d), 4.5, pilot=0, twist_slack=10.0)
    twist = EllipsoidTruncatedMVN.create(np.full(d, 0.2), np.eye(d), np.zeros(d), 4.5, pilot=0, proposal="twist")
    assert float(twist.radial_tilt) == 0.0 and t.proposal == "walk"
