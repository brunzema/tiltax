# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""Regressions found by the stress checks in benchmarks/checks/stress_*.py (random problems against naive rejection,
closed forms and quadrature)."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.stats as st

from tiltax import (
    EllipsoidTruncatedMVN,
    LinearTruncatedMVN,
    OrderTruncatedMVN,
    PolytopeTruncatedMVN,
    TruncatedMVN,
    TruncatedNormalScaleMixture,
    UnifiedSkewNormal,
    UnifiedSkewT,
    _linear,
)
from tiltax._sun import _t_log_sf
from tiltax.models import condition_on_observed


@pytest.mark.parametrize("df", [3.0, 300.0, 1e6, 1e8])
def test_t_log_sf_at_large_df(df):
    # The central branch cancelled to -inf in the tails once df + d > 300, and the Taylor branch, whose range grew with
    # sqrt(df), covered |c| < 7 at df = 1e8.
    c = np.array([-9.0, -3.0, -1.0, -1e-4, 0.0, 0.5, 1.0, 3.0, 9.0, 40.0])
    got = np.asarray(_t_log_sf(jnp.asarray(c), jnp.asarray(df)))
    ref = st.t.logsf(c, df)
    known = np.isfinite(ref)  # SciPy itself returns -inf at c = 40 for df >= 1e6
    assert np.all(np.isfinite(got))
    # JAX's betainc keeps about 7 digits for a = df / 2 above 1e7
    # atol: older SciPy (1.11) rounds log sf at c = -9 to 0 where it is about -1e-17
    np.testing.assert_allclose(got[known], ref[known], rtol=1e-6 if df > 1e7 else 3e-7 if df > 1e5 else 1e-9,
                               atol=1e-15)


def test_skew_densities_at_the_limit_of_delta():
    # Delta at its feasibility limit: the conditional variance of U rounds to -1e-16, and log_prob was NaN everywhere.
    rng = np.random.default_rng(0)
    B = rng.standard_normal((3, 3))
    cov = B @ B.T / 3 + 0.3 * np.eye(3)
    sd = np.sqrt(np.diag(cov))
    v = rng.standard_normal(3)
    delta = v / np.sqrt(v @ np.linalg.solve(cov / np.outer(sd, sd), v))
    for dist in (UnifiedSkewNormal.create(np.zeros(3), cov, delta, 0.3, 1.0),
                 UnifiedSkewT.create(np.zeros(3), cov, delta, 0.3, 1.0, df=4.0)):
        x = dist.sample(jax.random.key(0), 10)
        assert np.all(np.isfinite(np.asarray(dist.log_prob(x, 0.0))))


def test_rows_checked_by_rejection_are_not_differentiable_in_weighted_sample():
    # The weights include an indicator: the gradient through mean(w) exp(log_bound) was silently wrong.
    A = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])

    def p_hat(loc):
        t = LinearTruncatedMVN.create(loc, np.eye(2), A, np.array([-1.0, -1.0, -0.5]), np.array([1.0, 1.0, 0.5]),
                                      rows=np.array([0, 1]), pilot=0)
        _, logw = t.weighted_sample(jax.random.key(0), 1000)
        return jnp.mean(jnp.exp(logw)) * jnp.exp(t.log_bound)

    assert np.isfinite(float(p_hat(jnp.zeros(2))))
    with pytest.raises(TypeError, match="not differentiable"):
        jax.grad(p_hat)(jnp.zeros(2))


def test_rows_are_validated():
    A = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    for rows in ([0, 5], [0, 0], [-1, 1], [0, 1, 2]):
        with pytest.raises(ValueError, match="rows must be distinct integer indices"):
            LinearTruncatedMVN.create(np.zeros(2), np.eye(2), A, -1.0, 1.0, rows=np.array(rows))


def test_impossible_rejection_rows_give_up_quickly(monkeypatch):
    # A row that can never hold made the rounds grow to the memory cap before giving up (about a minute). The round
    # sizes are checked, not the time, which on shared CI runners varies tenfold.
    sizes, inner = [], _linear._sample
    monkeypatch.setattr(_linear, "_sample", lambda key, t, n, *args: sizes.append(n) or inner(key, t, n, *args))
    A = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    t = LinearTruncatedMVN.create(np.zeros(2), np.eye(2), A, np.array([-1.0, -1.0, 2.5]), np.array([1.0, 1.0, 3.0]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        x = np.asarray(t.sample(jax.random.key(0), 100))
    assert np.all(np.isnan(x)) and len(sizes) <= 5 and max(sizes) <= 2**20  # the cap is 2^27 / d = 2^26 proposals


def test_conditional_t_density_at_large_df():
    # A difference of gammaln values lost 4e-2 at df = 1e14.
    cov = np.array([[1.0, 0.3, 0.2], [0.3, 1.0, 0.1], [0.2, 0.1, 1.0]])
    observed, values = np.array([True, True, False]), np.array([0.4, -0.3, 0.0])
    c = condition_on_observed(np.zeros(3), cov, observed, values, df=1e14)
    normal = st.multivariate_normal(np.zeros(2), cov[:2, :2]).logpdf(values[:2])
    assert abs(float(c.log_density) - normal) < 1e-12


def test_t_mixing_in_float32_has_no_nan_weights():
    # omega = 0 (t mixing): 0 / r^2 was 0 / 0 where the radial draw underflowed in float32.
    d = 20
    t = TruncatedNormalScaleMixture.create(np.zeros(d), 0.5 * np.eye(d) + 0.5, np.full(d, 10.0), np.inf, mixing="t",
                                           df=1.0).astype(jnp.float32)
    _, logw = t.weighted_sample(jax.random.key(0), 100_000)
    assert not np.any(np.isnan(np.asarray(logw)))
    assert np.isfinite(float(t.log_normalizer(jax.random.key(1), 10_000)[0]))


@pytest.mark.parametrize("offset, scale", [(1e10, 1.0), (0.0, 1e-9), (-1e6, 1e-6)])
def test_polytope_far_from_the_origin_or_tiny(offset, scale):
    # The host part compared slacks with absolute tolerances: sides were dropped (draws outside, P wrong, converged
    # True) or the polytope was reported empty.
    sd, loc, upper = np.sqrt(0.1) * scale, offset + 0.5 * scale, offset + scale
    t = PolytopeTruncatedMVN.create(np.full(2, loc), sd**2 * np.eye(2), np.eye(2), offset, upper)
    x = np.asarray(t.sample(jax.random.key(0), 2000))
    assert np.all((x >= offset) & (x <= upper))
    exact = 2 * np.log(st.norm.cdf((upper - loc) / sd) - st.norm.cdf((offset - loc) / sd))  # of the rounded bounds
    assert abs(float(t.log_normalizer(jax.random.key(1))[0]) - exact) < 1e-6


def test_polytope_with_a_badly_scaled_basis():
    # Coefficients of G B^-1 below 1e-11 of their row's largest were zeroed: 23% of draws outside.
    A = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    lo, up = np.array([-1.0, -1.0, -np.inf]), np.array([1.0, 1.0, 0.5])
    cov = np.array([[0.5, 0.1], [0.1, 0.5]])
    p = [PolytopeTruncatedMVN.create(np.array([0.3, 0.2]), cov, A, lo, up, basis=B)
         for B in (np.eye(2), np.diag([1e-6, 1e6]))]
    x = np.asarray(p[1].sample(jax.random.key(0), 2000))
    assert np.all(x @ A[2] <= 0.5 + 1e-12)
    np.testing.assert_allclose(*(float(t.log_normalizer(jax.random.key(1))[0]) for t in p), atol=1e-9)


def test_nearly_parallel_rows_are_checked_by_rejection():
    # Two rows parallel to 1e-7 were both tilted on: the factorization of their covariance lost all digits, and P was
    # off by thousands of error bars without a warning.
    A = np.array([[1.0, 0.0], [1.0, 1e-7], [0.0, 1.0]])
    lo, up = np.array([-0.1, -0.1, -1.0]), np.array([0.1, 0.1, 1.0])
    box = np.log(st.norm.cdf(0.1) - st.norm.cdf(-0.1)) + np.log(st.norm.cdf(1) - st.norm.cdf(-1))
    assert len({0, 1} & set(LinearTruncatedMVN.select_rows(np.zeros(2), np.eye(2), A, lo, up))) == 1
    for cls in (LinearTruncatedMVN, PolytopeTruncatedMVN):
        t = cls.create(np.zeros(2), np.eye(2), A, lo, up)
        assert abs(float(t.log_normalizer(jax.random.key(2), 2**14)[0]) - box) < 1e-5
    # m <= d: the selection also runs when the rows look independent to matrix_rank
    t = LinearTruncatedMVN.create(np.zeros(2), np.eye(2), A[:2], lo[:2], up[:2])
    assert t.A.shape[0] == 1


def test_ill_conditioned_basis_is_reported():
    with pytest.warns(RuntimeWarning, match="nearly linearly dependent under cov"):
        PolytopeTruncatedMVN.create(np.zeros(2), np.eye(2), np.eye(2), -1.0, 1.0, basis=[[1.0, 1.0], [1.0, 1.0 + 1e-7]])
    with pytest.raises(ValueError, match="linearly dependent under cov to rounding"):
        PolytopeTruncatedMVN.create(np.zeros(2), np.eye(2), np.eye(2), -1.0, 1.0, basis=[[1.0, 1.0], [1.0, 1.0 + 1e-9]])


def test_order_cov_gradient_with_an_infinite_endpoint():
    # (lower - c) / diag at lower = -inf gave 0 * inf in the backward pass: the cov gradient was NaN.
    def log_p(cls, th, *args, **kwargs):
        cov = np.array([[1.0, 0.3], [0.3, 1.0]]) + th * np.array([[0.2, 0.1], [0.1, -0.3]])
        t = cls.create(jnp.zeros(2), cov, *args, pilot=0, **kwargs)
        return t.log_normalizer(jax.random.key(0), 4096)[0]

    # x0 <= x1 <= 1
    g_order = jax.grad(lambda th: log_p(OrderTruncatedMVN, th, np.array([[0, 1]]), -jnp.inf, 1.0))(0.0)
    g_poly = jax.grad(lambda th: log_p(PolytopeTruncatedMVN, th, np.array([[1.0, -1.0], [0.0, 1.0]]), -jnp.inf,
                                       np.array([0.0, 1.0]), basis=np.eye(2)))(0.0)
    assert np.isfinite(float(g_order)) and abs(float(g_order) - float(g_poly)) < 5e-3


def test_folded_expectation_ignores_proposals_outside():
    # Proposals of weight 0 of the folded walk lie outside the polytope, where f may be NaN: 0 * NaN made the estimate
    # NaN.
    A = np.array([[1.0, 1.0], [1.0, -1.0], [1.0, 0.0]])
    lo, up = np.array([-1.0, -1.0, -0.5]), np.array([1.0, 1.0, 2.0])
    with pytest.warns(RuntimeWarning, match="max_rows=1"):
        t = PolytopeTruncatedMVN.create(np.zeros(2), np.eye(2), A, lo, up, max_rows=1)
    est, _ = t.expectation(jax.random.key(0), lambda x: jnp.sqrt(jnp.min(jnp.concatenate([up - A @ x, A @ x - lo]))))
    assert np.isfinite(float(est))


@pytest.mark.parametrize("delta, r", [(0.5, 1e-16), (3.0, 1e-14), (3.0, 1e-15)])
def test_ellipsoid_far_narrower_than_its_offset(delta, r):
    # A step's interval was passed as its endpoints (+-h - c) / s, which round where h << |c|: P of a 1-d ellipsoid of
    # radius 1e-16 at 0.5 standard deviations was off by 10% with a reported error of 0.
    t = EllipsoidTruncatedMVN.create(np.zeros(1), np.eye(1), np.array([delta]), r)
    exact = np.log(2 * r) + st.norm.logpdf(delta)  # up to O(r^2)
    assert abs(float(t.log_normalizer(jax.random.key(0))[0]) - exact) < 1e-12


def test_polytope_rounding_residue_stays_zero():
    # Rescaling the basis so that each coordinate's largest coefficient was 1 turned a residue of 4e-17 (what solving
    # for G B^-1 left on x86 where the coefficient is 0) into a coefficient of 1: the walk then coupled an
    # unconstrained direction, and draws were off by 1e16 (TruncatedUnion.outside of polygons).
    t = PolytopeTruncatedMVN.create(np.zeros(2), np.eye(2), np.array([[1.0, 1e-17]]), -np.inf, 0.5, basis=np.eye(2))
    x = np.asarray(t.sample(jax.random.key(0), 20_000))
    assert np.all(x[:, 0] <= 0.5) and abs(x[:, 1].mean()) < 0.05 and abs(x[:, 1].std() - 1) < 0.05
    assert abs(float(t.log_normalizer(jax.random.key(1))[0]) - st.norm.logcdf(0.5)) < 1e-9


@pytest.mark.parametrize("order", ["time", "reverse"])
def test_ar1_orthant_in_time_order_converges(order):
    # AR(1) covariance (rho = 0.9) with X >= 0 in (reverse) time order at d = 500: Newton's steps by the LU of the
    # indefinite 2(d - 1) Jacobian stalled after one (converged False, psi* far off); by the Cholesky factorization of
    # the Schur complement of its diagonal block (minus it is positive definite) the solve converges.
    d = 500
    i = np.arange(d)
    args = (np.zeros(d), 0.9 ** np.abs(i[:, None] - i[None]), np.zeros(d), np.full(d, np.inf))
    t = TruncatedMVN.create(*args, ordering=i if order == "time" else i[::-1].copy(), pilot=0)
    assert bool(t.converged)
    log_p, err = TruncatedMVN.create(*args, pilot=0).log_normalizer(jax.random.key(0), 4096)
    assert float(t.log_bound) > float(log_p) + 10 * float(err)  # a valid bound, loose in this order
