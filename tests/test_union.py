# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.stats as st
from scipy import integrate

from tiltax import TruncatedMVN, TruncatedUnion

COV = np.array([[1.0, 0.6, 0.2], [0.6, 1.5, -0.3], [0.2, -0.3, 0.8]])
LOC = np.array([0.2, -0.1, 0.3])


def outside_mask(x, lower, upper):
    return ~np.all((x >= lower) & (x <= upper), axis=1)


def test_outside_matches_naive_rejection():
    rng = np.random.default_rng(0)
    lower, upper = np.array([-1.0, -1.5, -np.inf]), np.array([1.5, 1.0, 1.2])
    z = rng.multivariate_normal(LOC, COV, size=1_000_000)
    out = outside_mask(z, lower, upper)
    u = TruncatedUnion.outside(LOC, COV, lower, upper)
    assert not u.overlapping and u.num_components == 5  # x_3 < -inf is empty and left out
    traced = jax.jit(lambda lo: TruncatedUnion.outside(LOC, COV, lo, upper, pilot=0))(lower)
    assert traced.num_components == 6 and np.sum(np.isfinite(np.asarray(traced.log_weights))) == 5  # weight 0
    x, info = u.sample(jax.random.key(1), 20_000, return_info=True)
    x = np.asarray(x)
    assert int(info["num_accepted"]) == 20_000 and int(info["bound_violations"]) == 0
    assert np.all(outside_mask(x, lower, upper))
    for proj in [*np.eye(3), np.ones(3)]:
        assert st.ks_2samp(x @ proj, z[out][:20_000] @ proj).pvalue > 1e-3
    log_p, rel_err = u.log_normalizer(jax.random.key(2), 50_000)
    assert abs(np.exp(float(log_p)) / out.mean() - 1) < 4 * float(rel_err) + 0.01
    # complementary to the box
    box, _ = TruncatedMVN.create(LOC, COV, lower, upper).log_normalizer(jax.random.key(3), 50_000)
    np.testing.assert_allclose(np.exp(float(log_p)) + np.exp(float(box)), 1.0, atol=2e-4)


def equicorrelated_outside(d, rho, a):
    """P(max_i |X_i| > a) for the equicorrelated standard normal, as a 1-d integral over the common factor W of
    1 - (1 - q(W))^d, q the conditional probability that one coordinate leaves [-a, a], without cancellation."""
    s = np.sqrt(1 - rho)

    def integrand(w):
        q = st.norm.cdf((-a - np.sqrt(rho) * w) / s) + st.norm.sf((a - np.sqrt(rho) * w) / s)
        return st.norm.pdf(w) * -np.expm1(d * np.log1p(-np.minimum(q, 1.0 - 1e-16)))

    return integrate.quad(integrand, -40, 40, epsabs=0, epsrel=1e-12, limit=500, points=[0.0])[0]


def test_tiny_outside_probability_has_relative_accuracy():
    d, rho, a = 5, 0.5, 7.0
    exact = equicorrelated_outside(d, rho, a)
    cov = rho * np.ones((d, d)) + (1 - rho) * np.eye(d)
    u = TruncatedUnion.outside(np.zeros(d), cov, -a, a)
    log_p, rel_err = u.log_normalizer(jax.random.key(0), 20_000)
    assert exact < 1e-10
    assert abs(np.exp(float(log_p)) / exact - 1) < 4 * float(rel_err) + 1e-6
    assert float(rel_err) < 1e-5
    # 1 - P-hat(box) has the absolute error of P-hat(box), a large fraction of the complement (here 7% off, with an
    # error bar of 30%).
    box, box_err = TruncatedMVN.create(np.zeros(d), cov, -a, a).log_normalizer(jax.random.key(1), 20_000)
    assert float(box_err) / exact > 0.1


@pytest.mark.slow
def test_outside_gradient_matches_finite_differences():
    lower, upper = np.array([-1.0, -1.5, -2.0]), np.array([1.5, 1.0, 1.2])

    def log_p(loc):
        u = TruncatedUnion.outside(loc, COV, lower, upper, pilot=0)
        return u.log_normalizer(jax.random.key(0), 50_000)[0]

    g = jax.grad(log_p)(jnp.asarray(LOC))
    h = 1e-4
    fd = [(log_p(LOC + h * e) - log_p(LOC - h * e)) / (2 * h) for e in np.eye(3)]
    np.testing.assert_allclose(np.asarray(g), np.asarray(fd), rtol=0.02, atol=1e-3)
    # traceable: the same under jit
    np.testing.assert_allclose(float(jax.jit(log_p)(jnp.asarray(LOC))), float(log_p(LOC)), rtol=1e-8)


def overlapping_boxes():
    lowers = np.array([[-1.0, -1.0, -np.inf], [0.0, -0.5, -1.0], [1.0, -2.0, 0.0]])
    uppers = np.array([[0.5, 1.0, np.inf], [2.0, 2.0, 1.0], [3.0, 0.0, 2.0]])
    return lowers, uppers


def in_union(x, lowers, uppers):
    return np.any(np.all((x[:, None] >= lowers) & (x[:, None] <= uppers), axis=-1), axis=1)


@pytest.mark.parametrize("df", [None, 4.0])
@pytest.mark.slow
def test_overlapping_union_matches_naive_rejection(df):
    rng = np.random.default_rng(4)
    lowers, uppers = overlapping_boxes()
    if df is None:
        z = rng.multivariate_normal(LOC, COV, size=1_000_000)
    else:
        z = LOC + st.multivariate_t(np.zeros(3), COV, df=df, seed=rng).rvs(1_000_000)
    ok = in_union(z, lowers, uppers)
    u = TruncatedUnion.create(LOC, COV, lowers, uppers, df=df)
    assert u.overlapping
    x = np.asarray(u.sample(jax.random.key(5), 20_000))
    assert np.all(in_union(x, lowers, uppers))
    for proj in [*np.eye(3), np.ones(3)]:
        assert st.ks_2samp(x @ proj, z[ok][:20_000] @ proj).pvalue > 1e-3
    log_p, rel_err = u.log_normalizer(jax.random.key(6), 50_000)
    assert abs(np.exp(float(log_p)) / ok.mean() - 1) < 4 * float(rel_err) + 0.01
    est, se = u.expectation(jax.random.key(7), lambda x: x, 20_000)
    np.testing.assert_allclose(np.asarray(est), z[ok].mean(0), atol=float(5 * np.max(se)) + 0.005)
    with pytest.raises(TypeError, match="not differentiable"):
        jax.grad(lambda m: TruncatedUnion.create(m, COV, lowers, uppers, df=df, pilot=0).log_normalizer(
            jax.random.key(0), 1024)[0])(jnp.asarray(LOC))


@pytest.mark.slow
def test_union_density_integrates_to_one():
    lowers = np.array([[-1.0, -1.0], [0.0, -0.5]])
    uppers = np.array([[0.5, 1.0], [1.5, 1.5]])
    cov = COV[:2, :2]
    u = TruncatedUnion.create(LOC[:2], cov, lowers, uppers)
    log_p, _ = u.log_normalizer(jax.random.key(0), 50_000)
    k = 500
    g = [np.linspace(-1.0, 1.5, k + 1), np.linspace(-1.0, 1.5, k + 1)]
    mid = np.stack(np.meshgrid(*[(v[1:] + v[:-1]) / 2 for v in g], indexing="ij"), -1)
    total = float(np.exp(np.asarray(u.log_prob(mid, log_p))).sum()) * (2.5 / k) ** 2
    assert abs(total - 1) < 2e-3


def test_disjoint_boxes_are_detected():
    lowers = np.array([[-1.0, -1.0], [0.5, -1.0]])
    uppers = np.array([[0.5, 1.0], [1.5, 1.0]])  # touching, not overlapping
    assert not TruncatedUnion.create(LOC[:2], COV[:2, :2], lowers, uppers).overlapping
    assert TruncatedUnion.create(LOC[:2], COV[:2, :2], lowers, uppers + 0.1).overlapping


def test_outside_of_the_t():
    rng = np.random.default_rng(8)
    lower, upper = np.full(3, -2.0), np.full(3, 2.5)
    z = LOC + st.multivariate_t(np.zeros(3), COV, df=3.0, seed=rng).rvs(1_000_000)
    out = outside_mask(z, lower, upper)
    u = TruncatedUnion.outside(LOC, COV, lower, upper, df=3.0)
    log_p, rel_err = u.log_normalizer(jax.random.key(9), 50_000)
    assert abs(np.exp(float(log_p)) / out.mean() - 1) < 4 * float(rel_err) + 0.01
    x = np.asarray(u.sample(jax.random.key(10), 10_000))
    assert all(st.ks_2samp(x[:, i], z[out][:10_000, i]).pvalue > 1e-3 for i in range(3))


def test_outside_of_everything_is_empty():
    with pytest.raises(ValueError, match="empty"):
        TruncatedUnion.outside(np.zeros(2), np.eye(2), -np.inf, np.inf)



def test_union_of_polytopes_matches_naive_rejection():
    rng = np.random.default_rng(11)
    A = np.array([[[1.0, 1.0, 0.0], [1.0, -1.0, 0.5]], [[0.0, 1.0, 1.0], [1.0, 0.0, -1.0]]])  # two rows per piece
    lo, up = np.array([[-0.5, -1.0], [0.0, -0.5]]), np.array([[1.5, 0.5], [2.0, 1.0]])

    def inside(x):
        ax = np.einsum("kmd,nd->nkm", A, x)
        return np.any(np.all((ax >= lo) & (ax <= up), axis=2), axis=1)

    z = rng.multivariate_normal(LOC, COV, size=1_000_000)
    ok = inside(z)
    u = TruncatedUnion.create(LOC, COV, lo, up, A=A)
    assert u.overlapping
    x, info = u.sample(jax.random.key(1), 20_000, return_info=True)
    x = np.asarray(x)
    assert np.all(inside(x)) and int(info["bound_violations"]) == 0
    for proj in [*np.eye(3), np.ones(3)]:
        assert st.ks_2samp(x @ proj, z[ok][:20_000] @ proj).pvalue > 1e-3
    log_p, rel_err = u.log_normalizer(jax.random.key(2), 50_000)
    assert abs(np.exp(float(log_p)) / ok.mean() - 1) < 4 * float(rel_err) + 4 / np.sqrt(ok.sum())
    est, se = u.expectation(jax.random.key(3), lambda x: x, 20_000)
    np.testing.assert_allclose(np.asarray(est), z[ok].mean(0), atol=float(5 * np.max(se)) + 0.005)


@pytest.mark.slow
def test_outside_a_polytope():
    rng = np.random.default_rng(12)
    A = np.array([[1.0, 1.0, 0.0], [1.0, -1.0, 0.5]])
    lower, upper = np.array([-1.0, -1.5]), np.array([2.0, 1.0])
    z = rng.multivariate_normal(LOC, COV, size=1_000_000)
    ax = z @ A.T
    out = ~np.all((ax >= lower) & (ax <= upper), axis=1)
    o = TruncatedUnion.outside(LOC, COV, lower, upper, A=A)
    assert not o.overlapping and o.num_components == 4
    x = np.asarray(o.sample(jax.random.key(3), 20_000))
    assert not np.any(np.all((x @ A.T >= lower) & (x @ A.T <= upper), axis=1))
    for proj in [*np.eye(3), np.ones(3)]:
        assert st.ks_2samp(x @ proj, z[out][:20_000] @ proj).pvalue > 1e-3
    log_p, rel_err = o.log_normalizer(jax.random.key(4), 50_000)
    assert abs(np.exp(float(log_p)) / out.mean() - 1) < 4 * float(rel_err) + 0.005
    # the same probability as the complement of the box of Y = A X
    y = TruncatedUnion.outside(A @ LOC, A @ COV @ A.T, lower, upper)
    log_q, rel_q = y.log_normalizer(jax.random.key(5), 50_000)
    assert abs(float(log_p) - float(log_q)) < 4 * np.hypot(float(rel_err), float(rel_q))
    # differentiable (disjoint pieces), also with respect to the rows
    g = jax.grad(lambda a: TruncatedUnion.outside(LOC, COV, lower, upper, A=a, pilot=0).log_normalizer(
        jax.random.key(0), 4096)[0])(jnp.asarray(A))
    assert np.all(np.isfinite(np.asarray(g)))


def test_polytope_union_density_integrates_to_one():
    loc, cov = LOC[:2], COV[:2, :2]
    A = np.array([[[1.0, 1.0], [1.0, -1.0]], [[1.0, 0.0], [0.5, 1.0]]])  # two parallelograms
    lo, up = np.array([[-1.0, -1.0], [-0.5, -0.5]]), np.array([[1.0, 1.0], [1.5, 1.0]])
    u = TruncatedUnion.create(loc, cov, lo, up, A=A)
    log_p, _ = u.log_normalizer(jax.random.key(0), 50_000)
    k = 600
    g = np.linspace(-2.0, 2.0, k + 1)
    mid = np.stack(np.meshgrid((g[1:] + g[:-1]) / 2, (g[1:] + g[:-1]) / 2, indexing="ij"), -1)
    total = float(np.exp(np.asarray(u.log_prob(mid, log_p))).sum()) * (4.0 / k) ** 2
    assert abs(total - 1) < 3e-3


HEXAGON = np.stack([np.cos(np.arange(6) * np.pi / 3), np.sin(np.arange(6) * np.pi / 3)], 1)  # rows |h_i x| <= 1


@pytest.mark.slow
def test_polytopes_with_more_rows_than_dimensions():
    # pieces with six rows in two dimensions are PolytopeTruncatedMVN, walked on the exact projections
    rng = np.random.default_rng(3)
    loc, cov = np.array([0.3, -0.2]), np.array([[1.0, 0.4], [0.4, 0.8]])
    z = rng.multivariate_normal(loc, cov, size=2_000_000)
    hz = z @ HEXAGON.T
    hexagon = np.all(np.abs(hz) <= 1, axis=1)
    shifted = np.all((hz >= -0.5) & (hz <= 1.5), axis=1)
    out = TruncatedUnion.outside(loc, cov, -1.0, 1.0, A=HEXAGON)
    both = TruncatedUnion.create(loc, cov, np.array([[-1.0] * 6, [-0.5] * 6]), np.array([[1.0] * 6, [1.5] * 6]),
                                 A=HEXAGON)
    assert type(out.components).__name__ == "PolytopeTruncatedMVN" and not out.overlapping and both.overlapping
    for u, mask, key in [(out, ~hexagon, 0), (both, hexagon | shifted, 1)]:
        x = np.asarray(u.sample(jax.random.key(key), 20_000))
        hx = x @ HEXAGON.T
        member = ~np.all(np.abs(hx) <= 1, axis=1) if u is out else (
            np.all(np.abs(hx) <= 1 + 1e-9, axis=1) | np.all((hx >= -0.5 - 1e-9) & (hx <= 1.5 + 1e-9), axis=1))
        assert np.all(member)
        for proj in [np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([1.0, 1.0])]:
            assert st.ks_2samp(x @ proj, z[mask][:20_000] @ proj).pvalue > 1e-3
        log_p, rel_err = u.log_normalizer(jax.random.key(key + 2), 20_000)
        se = np.sqrt(mask.mean() * (1 - mask.mean()) / len(mask))
        assert abs(np.exp(float(log_p)) - mask.mean()) < 4 * np.hypot(float(rel_err) * mask.mean(), se)
    with pytest.raises(NotImplementedError, match="Student-t"):
        TruncatedUnion.outside(loc, cov, -1.0, 1.0, A=HEXAGON, df=4.0)


def test_dependent_rows_become_polytope_pieces():
    # |x_0| <= 1 and |2 x_0| <= 1: the complement of |x_0| <= 1/2 (pieces that the first row leaves empty are dropped)
    u = TruncatedUnion.outside(np.zeros(2), np.eye(2), -1.0, 1.0, A=np.array([[1.0, 0.0], [2.0, 0.0]]))
    log_p, rel_err = u.log_normalizer(jax.random.key(0), 20_000)
    assert abs(np.exp(float(log_p)) / (2 * st.norm.sf(0.5)) - 1) < 4 * float(rel_err) + 1e-6


def test_inputs_that_used_to_be_silently_wrong():
    # an integer loc truncated A to integers: 23% of the draws violated the rows (found by the stress checks)
    A = np.array([[1, 0.5], [0.3, 1]])
    u = TruncatedUnion.create(np.array([0, 0]), np.eye(2), [[-1.0, -1.0]], [[0.0, 0.0]], A=A)
    x = np.asarray(u.sample(jax.random.key(0), 5000))
    assert np.all((x @ A.T >= -1 - 1e-9) & (x @ A.T <= 1e-9))
    ref = TruncatedUnion.create(np.zeros(2), np.eye(2), [[-1.0, -1.0]], [[0.0, 0.0]], A=A)
    assert abs(float(u.log_normalizer(jax.random.key(1))[0]) - float(ref.log_normalizer(jax.random.key(1))[0])) < 1e-12
    # a zero row of a shared A separates nothing: these pieces are nested, not disjoint
    A0 = np.array([[1.0, 0.0], [0.0, 0.0]])
    nested = TruncatedUnion.create(np.zeros(2), np.eye(2), np.array([[-1.0, -1.0], [-1.0, 0.0]]),
                                   np.array([[1.0, 0.0], [1.0, 1.0]]), A=A0)
    assert nested.overlapping
    p = float(np.exp(nested.log_normalizer(jax.random.key(2), 50_000)[0]))
    assert abs(p - (st.norm.cdf(1) - st.norm.cdf(-1))) < 0.01
    with pytest.raises(ValueError, match="disjoint=True, but two pieces overlap"):
        TruncatedUnion.create(np.zeros(2), np.eye(2), np.array([[-1.0, -1.0], [0.0, 0.0]]),
                              np.array([[1.0, 1.0], [2.0, 2.0]]), disjoint=True)
    with pytest.raises(ValueError, match="NaN"):
        TruncatedUnion.outside(np.zeros(1), np.eye(1), np.nan, 1.0)
