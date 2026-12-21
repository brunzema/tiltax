# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Paul Brunzema
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.stats as st
from scipy import integrate

from tiltax import LinearTruncatedMVN, _polytope, reduce_constraints
from tiltax._polytope import PolytopeTruncatedMVN, pad_pieces


def inside(x, A, lower, upper, tol=1e-9):
    ax = np.asarray(x) @ np.asarray(A).T
    return np.all((ax >= lower - tol) & (ax <= upper + tol), axis=-1)


@functools.cache
def polytope3(seed=3, m=8):
    """A 3-d polytope with m > d rows (two-sided and one-sided) and a correlated normal off its center."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(m, 3))
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    lower = np.where(rng.random(m) < 0.5, -1.0, -np.inf)
    upper = np.full(m, 1.0)
    W = rng.normal(size=(3, 3))
    cov = 0.5 * np.eye(3) + 0.3 * W @ W.T
    loc = np.array([0.4, -0.3, 0.2])
    return loc, cov, A, lower, upper


@functools.cache
def naive3(n=2_000_000):
    loc, cov, A, lower, upper = polytope3()
    z = np.random.default_rng(0).multivariate_normal(loc, cov, size=n)
    return z, inside(z, A, lower, upper, tol=0.0)


@functools.cache
def polytope4(seed=2, d=4, m=10):
    """A 4-d polytope on which the second candidate of basis="auto" (the rows along which the normal is most
    concentrated) has a smaller bound than the default basis."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(m, d))
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    lower = np.where(rng.random(m) < 0.5, -1.0, -np.inf)
    upper = np.full(m, 1.0)
    W = rng.normal(size=(d, d))
    cov = 0.5 * np.eye(d) + 0.3 * W @ W.T
    loc = 0.3 * rng.normal(size=d)
    return loc, cov, A, lower, upper


@functools.cache
def auto4():
    return PolytopeTruncatedMVN.create(*polytope4(), basis="auto")


# A hexagon in 2-d (counterclockwise vertices) and a correlated normal near one corner.
HEXAGON = np.array([[-1.3, -0.5], [0.1, -1.3], [1.5, -0.7], [1.7, 0.6], [0.5, 1.45], [-0.9, 1.0]])
LOC2, COV2 = np.array([1.5, 1.4]), np.array([[0.8, 0.5], [0.5, 0.6]])


def hexagon_rows():
    E = np.roll(HEXAGON, -1, axis=0) - HEXAGON
    A = np.c_[E[:, 1], -E[:, 0]]  # outward normals: A x <= A v on each edge
    return A, np.full(6, -np.inf), np.einsum("ij,ij->i", A, HEXAGON)


def hexagon_probability(loc, cov=COV2):
    """P(X in the hexagon) by a 1-d integral over x_1 of the conditional normal probability of the chord."""
    A, _, h = hexagon_rows()
    s11 = cov[0, 0]
    beta = cov[1, 0] / s11
    s = np.sqrt(cov[1, 1] - beta * cov[0, 1])
    lo_rows, up_rows = A[:, 1] < 0, A[:, 1] > 0

    def integrand(x1):
        lo = np.max((h[lo_rows] - A[lo_rows, 0] * x1) / A[lo_rows, 1])
        up = np.min((h[up_rows] - A[up_rows, 0] * x1) / A[up_rows, 1])
        c = loc[1] + beta * (x1 - loc[0])
        return st.norm.pdf(x1, loc[0], np.sqrt(s11)) * (st.norm.cdf((up - c) / s) - st.norm.cdf((lo - c) / s))

    xs = np.sort(HEXAGON[:, 0])
    return integrate.quad(integrand, xs[0], xs[-1], points=xs[1:-1], epsabs=0, epsrel=1e-12, limit=200)[0]


def second_difference_basis(d):
    T = np.zeros((d, d))
    T[0, 0] = 1.0
    T[1, :2] = [-1.0, 1.0]
    for k in range(2, d):
        T[k, k - 2 : k + 1] = [1.0, -2.0, 1.0]
    return T


def convex_hat_posterior(d, bound=0.5):
    """Knot values of a hat basis on [0, 1] (Matern-5/2, lengthscale 0.2) given noisy non-convex data (the MCQMC 2018
    instance of benchmarks/papers), constrained to be convex (second differences >= 0) and in [-bound, bound]."""
    t = np.linspace(0, 1, d)
    xo, yo = np.array([0.0, 0.2, 0.5, 0.75, 1.0]), np.array([0.0, -0.5, -0.3, 0.5, 0.4])
    r = np.sqrt(5.0) * np.abs(t[:, None] - t[None]) / 0.2
    K = (1 + r + r**2 / 3) * np.exp(-r)
    Phi = np.maximum(0.0, 1.0 - np.abs(xo[:, None] - t[None]) / (t[1] - t[0]))
    S = Phi @ K @ Phi.T + 0.01 * np.eye(5)
    gain = np.linalg.solve(S, Phi @ K).T
    cov = K - gain @ Phi @ K
    A = np.vstack([second_difference_basis(d)[2:], np.eye(d)])
    lower = np.r_[np.zeros(d - 2), np.full(d, -bound)]
    upper = np.r_[np.full(d - 2, np.inf), np.full(d, bound)]
    return gain @ yo, 0.5 * (cov + cov.T) + 1e-8 * np.eye(d), A, lower, upper


@functools.cache
def problem3():
    return PolytopeTruncatedMVN.create(*polytope3())


@pytest.mark.slow
def test_matches_naive_rejection():
    loc, cov, A, lower, upper = polytope3()
    t = problem3()
    assert bool(t.projected) and bool(t.converged)
    x, info = t.sample(jax.random.key(0), 20_000, return_info=True)
    assert int(info["bound_violations"]) == 0 and np.all(inside(x, A, lower, upper))
    z, ok = naive3()
    ref = z[ok][:20_000]
    for proj in [*np.eye(3), np.ones(3), A[0]]:
        assert st.ks_2samp(np.asarray(x) @ proj, ref @ proj).pvalue > 1e-3
    log_p, rel_err = t.log_normalizer(jax.random.key(1), 2**16)
    assert abs(np.exp(float(log_p)) / ok.mean() - 1) < 4 * float(rel_err) + 4 / np.sqrt(ok.sum())


def test_probability_matches_linear_constraints():
    loc, cov, A, lower, upper = polytope3()
    lin = LinearTruncatedMVN.create(loc, cov, *reduce_constraints(A, lower, upper), pilot=0)
    log_q, rel_q = lin.log_normalizer(jax.random.key(2), 2**16)
    log_p, rel_p = problem3().log_normalizer(jax.random.key(3), 2**16)
    assert abs(float(log_p) - float(log_q)) < 4 * float(np.hypot(rel_p, rel_q))
    # the same rows, so the projection walk in its basis can only raise the acceptance rate
    assert float(problem3().log_bound) <= float(lin.log_bound) + 0.05


def test_fallback_without_complete_projection_is_exact():
    loc, cov, A, lower, upper = polytope3()
    with pytest.warns(RuntimeWarning, match="max_rows"):
        t = PolytopeTruncatedMVN.create(loc, cov, A, lower, upper, max_rows=1)
    assert not bool(t.projected) and int(t.num_folded) == 2
    x, info = t.sample(jax.random.key(4), 20_000, return_info=True)
    assert int(info["bound_violations"]) == 0 and np.all(inside(x, A, lower, upper))
    z, ok = naive3()
    ref = z[ok][:20_000]
    for proj in [*np.eye(3), np.ones(3)]:
        assert st.ks_2samp(np.asarray(x) @ proj, ref @ proj).pvalue > 1e-3
    log_p, rel_err = t.log_normalizer(jax.random.key(5), 2**16)
    assert abs(np.exp(float(log_p)) / ok.mean() - 1) < 4 * float(rel_err) + 4 / np.sqrt(ok.sum())


def test_auto_basis_keeps_the_smallest_bound():
    loc, cov, A, lower, upper = polytope4()
    t = auto4()
    candidates = _polytope._candidate_bases(loc, cov, *_polytope._irredundant_rows(A, lower, upper)[:3])
    single = [PolytopeTruncatedMVN.create(loc, cov, A, lower, upper, basis=B, pilot=0) for B in candidates]
    bounds = [float(s.log_bound) for s in single]
    assert len(candidates) == 2 and bounds[1] < bounds[0] - 0.1  # here the second candidate wins
    best = single[int(np.argmin(bounds))]
    assert bool(t.projected) and bool(t.converged) and _polytope._same_flag(np.asarray(best.basis), np.asarray(t.basis))
    assert np.isclose(float(t.log_bound), min(bounds), rtol=0, atol=1e-9)
    # the pieces padded for the comparison are cut back to those of the winner
    assert t.lower_offset.shape == best.lower_offset.shape and t.upper_offset.shape == best.upper_offset.shape
    assert np.allclose(t.upper_offset, best.upper_offset, rtol=1e-9, atol=1e-12)
    # the static helper gives the same basis, for use under jit
    basis = PolytopeTruncatedMVN.auto_basis(loc, cov, A, lower, upper)
    assert np.allclose(basis, np.asarray(t.basis), rtol=1e-12, atol=0)
    make = lambda l: PolytopeTruncatedMVN.create(l, cov, A, lower, upper, basis=basis, pilot=0).log_bound
    assert np.isclose(float(jax.jit(make)(jnp.asarray(loc))), float(t.log_bound), rtol=0, atol=1e-9)


def test_auto_basis_is_exact():
    loc, cov, A, lower, upper = polytope4()
    t = auto4()
    x, info = t.sample(jax.random.key(15), 20_000, return_info=True)
    assert int(info["bound_violations"]) == 0 and np.all(inside(x, A, lower, upper))
    z = np.random.default_rng(1).multivariate_normal(loc, cov, size=400_000)
    ok = inside(z, A, lower, upper, tol=0.0)
    ref = z[ok][:20_000]
    for proj in [*np.eye(4), np.ones(4), A[0]]:
        assert st.ks_2samp(np.asarray(x) @ proj, ref @ proj).pvalue > 1e-3
    log_p, rel_err = t.log_normalizer(jax.random.key(16), 2**16)
    assert abs(np.exp(float(log_p)) / ok.mean() - 1) < 4 * float(rel_err) + 4 / np.sqrt(ok.sum())


def test_auto_basis_skips_failing_candidates(monkeypatch):
    loc, cov, A, lower, upper = polytope3()
    default = PolytopeTruncatedMVN.default_basis(loc, cov, A, lower, upper)
    dependent = np.array([[1.0, 0.0, 0.0], [1.0, 1e-10, 0.0], [0.0, 0.0, 1.0]])  # rows parallel to rounding
    # With max_rows=25 the elimination is complete in the default basis, but not in x (35 rows); the folded walk is
    # exact too, and competes by its bound.
    with pytest.warns(RuntimeWarning, match="max_rows"):
        folded = PolytopeTruncatedMVN.create(loc, cov, A, lower, upper, basis=np.eye(3), max_rows=25, pilot=0)
    ref = PolytopeTruncatedMVN.create(loc, cov, A, lower, upper, basis=default, max_rows=25, pilot=0)
    assert not bool(folded.projected) and bool(ref.projected)
    monkeypatch.setattr(_polytope, "_candidate_bases", lambda *args: [dependent, np.eye(3), default])
    t = PolytopeTruncatedMVN.create(loc, cov, A, lower, upper, basis="auto", max_rows=25, pilot=0)
    best = min([folded, ref], key=lambda s: float(s.log_bound))
    assert bool(t.projected) == bool(best.projected)
    assert np.isclose(float(t.log_bound), float(best.log_bound), rtol=0, atol=1e-9)
    monkeypatch.setattr(_polytope, "_candidate_bases", lambda *args: [dependent])
    with pytest.raises(ValueError, match="every candidate"):
        PolytopeTruncatedMVN.create(loc, cov, A, lower, upper, basis="auto", pilot=0)


@pytest.mark.slow
def test_gradients_with_respect_to_loc_and_cov():
    A, lower, upper = hexagon_rows()
    basis = PolytopeTruncatedMVN.default_basis(LOC2, COV2, A, lower, upper)
    E = np.array([[0.2, 0.3], [0.3, -0.1]])  # a direction in the covariance

    def p_hat(loc, theta):
        t = PolytopeTruncatedMVN.create(loc, COV2 + theta * E, A, lower, upper, basis=basis, pilot=0)
        return jnp.exp(t.log_normalizer(jax.random.key(6), 2**14)[0])

    g_loc, g_cov = jax.grad(p_hat, argnums=(0, 1))(jnp.asarray(LOC2), 0.0)
    h = 1e-5
    fd_loc = np.array([(hexagon_probability(LOC2 + h * e) - hexagon_probability(LOC2 - h * e)) / (2 * h)
                       for e in np.eye(2)])
    fd_cov = (hexagon_probability(LOC2, COV2 + h * E) - hexagon_probability(LOC2, COV2 - h * E)) / (2 * h)
    assert np.allclose(np.asarray(g_loc), fd_loc, rtol=2e-3, atol=2e-4 * np.max(np.abs(fd_loc)))
    assert abs(float(g_cov) - fd_cov) < 2e-3 * abs(fd_cov) + 2e-4 * np.max(np.abs(fd_loc))
    assert abs(float(p_hat(jnp.asarray(LOC2), 0.0)) / hexagon_probability(LOC2) - 1) < 1e-3


def test_log_prob_integrates_to_one():
    A, lower, upper = hexagon_rows()
    t = PolytopeTruncatedMVN.create(LOC2, COV2, A, lower, upper)
    log_p = np.log(hexagon_probability(LOC2))
    n = 801
    g1, g2 = np.linspace(-1.4, 1.8, n), np.linspace(-1.4, 1.55, n)
    grid = np.stack(np.meshgrid(g1, g2, indexing="ij"), -1).reshape(-1, 2)
    dens = np.exp(np.asarray(t.log_prob(grid, log_p)))
    total = dens.sum() * (g1[1] - g1[0]) * (g2[1] - g2[0])
    assert abs(total - 1) < 5e-3
    assert np.all(np.asarray(t.log_prob(np.array([[2.0, 0.0], [0.0, -1.35]]), log_p)) == -np.inf)


@pytest.mark.slow
def test_jit_and_vmap_over_loc():
    loc, cov, A, lower, upper = polytope3()
    basis = PolytopeTruncatedMVN.default_basis(loc, cov, A, lower, upper)
    locs = loc + 0.2 * np.random.default_rng(7).normal(size=(3, 3))
    make = lambda l: PolytopeTruncatedMVN.create(l, cov, A, lower, upper, basis=basis, pilot=0)
    batch = jax.jit(jax.vmap(make))(jnp.asarray(locs))
    keys = jax.random.split(jax.random.key(8), 3)
    log_p = jax.vmap(lambda t, k: t.log_normalizer(k, 2**12)[0])(batch, keys)
    for i in range(3):
        single = make(locs[i])
        assert np.isclose(float(batch.log_bound[i]), float(single.log_bound), rtol=1e-8, atol=1e-10)
        assert np.isclose(float(log_p[i]), float(single.log_normalizer(keys[i], 2**12)[0]), rtol=1e-8, atol=1e-10)


@pytest.mark.slow
def test_float32_sampling():
    loc, cov, A, lower, upper = polytope3()
    t32 = problem3().astype(jnp.float32)
    x, info = t32.sample(jax.random.key(9), 20_000, return_info=True)
    assert x.dtype == jnp.float32 and int(info["num_accepted"]) == 20_000 and int(info["bound_violations"]) == 0
    assert np.all(inside(np.asarray(x, float), A, lower, upper, tol=1e-5))
    y = np.asarray(problem3().sample(jax.random.key(10), 20_000))
    for j in range(3):
        assert st.ks_2samp(np.asarray(x[:, j], float), y[:, j]).pvalue > 1e-3
    f32 = lambda a: np.asarray(a, np.float32)
    t = PolytopeTruncatedMVN.create(f32(loc), f32(cov), f32(A), f32(lower), f32(upper), pilot=0)
    assert t.log_bound.dtype == jnp.float32 and t.lower_coef.dtype == jnp.float32 and bool(t.converged)


@pytest.mark.slow
def test_convexity_far_above_linear_constraints():
    d = 20
    loc, cov, A, lower, upper = convex_hat_posterior(d)
    t = PolytopeTruncatedMVN.create(loc, cov, A, lower, upper, basis=second_difference_basis(d)[::-1])
    assert bool(t.projected) and bool(t.converged)
    log_p, rel_err = t.log_normalizer(jax.random.key(11), 2**15)
    alpha = float(jnp.exp(log_p - t.log_bound))
    lin = LinearTruncatedMVN.create(loc, cov, *reduce_constraints(A, lower, upper), pilot=0)
    alpha_lin = float(jnp.exp(log_p - lin.log_bound))  # P / e^psi*, with P including the rows checked by rejection
    assert float(rel_err) < 0.02 and alpha > 0.15 and alpha_lin < 1e-6
    x = t.sample(jax.random.key(12), 2000)
    assert np.all(inside(x, A, lower, upper))


@pytest.mark.slow
def test_stacked_problems_match_single_ones():
    loc, cov, A, lower, upper = polytope3()
    loc_b, cov_b, A_b, lower_b, upper_b = polytope3(seed=5, m=6)
    p1 = PolytopeTruncatedMVN.create(loc, cov, A, lower, upper, pilot=0)
    p2 = PolytopeTruncatedMVN.create(loc_b, cov_b, A_b, lower_b, upper_b, pilot=0)
    padded = pad_pieces([p1, p2])
    batch = jax.tree.map(lambda *a: jnp.stack(a), *padded)
    keys = jax.random.split(jax.random.key(13), 2)
    log_p = jax.vmap(lambda t, k: t.log_normalizer(k, 2**12)[0])(batch, keys)
    for i, p in enumerate([p1, p2]):
        assert np.isclose(float(log_p[i]), float(p.log_normalizer(keys[i], 2**12)[0]), rtol=1e-10, atol=1e-12)
    x = np.asarray(padded[1].sample(jax.random.key(14), 500))
    assert np.all(inside(x, A_b, lower_b, upper_b))


def test_piece_buckets():
    assert [_polytope._bucket(n) for n in (0, 1, 8, 9, 12, 13, 16, 17, 24, 25, 33, 48, 49)] == \
        [8, 8, 8, 12, 12, 16, 16, 24, 24, 32, 48, 48, 64]


@pytest.mark.parametrize("case", ["polytope3", "convex10", "auto4"])
def test_padded_pieces_change_nothing(monkeypatch, case):
    """The pieces rounded up to a bucket give the same bound, tilt, pilot, draws and estimates as the unpadded ones."""
    if case == "convex10":
        problem, kw = convex_hat_posterior(10), {}
    else:
        problem, kw = (polytope3(), {}) if case == "polytope3" else (polytope4(), {"basis": "auto"})
    padded = PolytopeTruncatedMVN.create(*problem, **kw)
    with monkeypatch.context() as mp:
        mp.setattr(_polytope, "_bucket", lambda n: max(1, n))
        exact = PolytopeTruncatedMVN.create(*problem, **kw)
    n_lo, n_up = exact.lower_offset.shape[-1], exact.upper_offset.shape[-1]
    n = _polytope._bucket(max(n_lo, n_up))
    assert padded.lower_offset.shape[-1] == padded.upper_offset.shape[-1] == n > max(n_lo, n_up)
    assert np.all(np.isfinite(exact.lower_offset).sum(-1) == np.isfinite(padded.lower_offset).sum(-1))
    # the same pieces up to a few ulp: NumPy may round sums over the padded arrays differently (seen on Linux x86)
    np.testing.assert_allclose(padded.lower_offset[:, :n_lo], exact.lower_offset, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(padded.upper_coef[:, :n_up], exact.upper_coef, rtol=1e-13, atol=1e-15)
    assert np.all(np.isneginf(padded.lower_offset[:, n_lo:])) and np.all(np.isposinf(padded.upper_offset[:, n_up:]))
    assert repr(padded) == repr(exact)
    # equal up to rounding: sums over more pieces can round differently, which the saddle-point solve amplifies a little
    same = lambda a, b: np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-10, atol=1e-10)
    for name in ("log_bound", "tilt", "acceptance_rate", "basis"):
        same(getattr(padded, name), getattr(exact, name))
    same(padded.sample(jax.random.key(7), 500), exact.sample(jax.random.key(7), 500))
    for a, b in zip(padded.log_normalizer(jax.random.key(8), 2**12), exact.log_normalizer(jax.random.key(8), 2**12)):
        same(a, b)


def test_errors():
    loc, cov, A, lower, upper = polytope3()
    with pytest.raises(ValueError, match="concrete"):
        jax.jit(lambda a: PolytopeTruncatedMVN.create(loc, cov, a, lower, upper).log_bound)(A)
    with pytest.raises(ValueError, match="default basis"):
        jax.jit(lambda l: PolytopeTruncatedMVN.create(l, cov, A, lower, upper).log_bound)(loc)
    with pytest.raises(ValueError, match="auto_basis"):
        jax.jit(lambda l: PolytopeTruncatedMVN.create(l, cov, A, lower, upper, basis="auto").log_bound)(loc)
    with pytest.raises(ValueError, match="'auto'"):
        PolytopeTruncatedMVN.create(loc, cov, A, lower, upper, basis="greedy")
    with pytest.raises(ValueError, match="infeasible"):
        PolytopeTruncatedMVN.create(loc, cov, np.array([[1.0, 0, 0], [-1.0, 0, 0]]), -np.inf, np.array([-1.0, -1.0]))
    with pytest.raises(ValueError, match="empty interior"):
        PolytopeTruncatedMVN.create(loc, cov, np.array([[1.0, 0, 0], [-1.0, 0, 0]]), -np.inf, np.array([1.0, -1.0]))
    with pytest.raises(ValueError, match="invertible"):
        PolytopeTruncatedMVN.create(loc, cov, A, lower, upper, basis=np.ones((3, 3)))
