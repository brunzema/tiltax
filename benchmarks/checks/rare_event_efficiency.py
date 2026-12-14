# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Paul Brunzema
"""Rare-event efficiency of minimax tilting beyond boxes: the acceptance rate alpha = P exp(-psi*) and the relative
error of log_normalizer at a fixed number of points, as a shift gamma sends P to 0.

Botev (2017) proves vanishing relative error for a box shifted outward (lower = gamma l0, gamma -> inf): psi* - log P
-> 0, so alpha -> 1. Since the weights exp(psi) are at most exp(psi*), the relative variance of one weight is at most
1 / alpha - 1 (docs/report, eq. relvar), so alpha -> 1 implies a vanishing relative error. This script measures alpha
and the relative error for the classes that extend the box, each in a family whose dominating point (the point of the
set closest to the mean in the Mahalanobis norm) is unique with linearly independent active constraints:

- box: N(0, Sigma) with Sigma equicorrelated (d = 10, rho = 0.5) on x >= gamma 1 (TruncatedMVN), Botev's setting;
- polytope, random rows: A x >= gamma 1 with m = 20 random unit rows near the direction 1 (PolytopeTruncatedMVN with
  its default basis and with basis="auto"); 3 of the 20 rows are active at the dominating point;
- polytope, vertex: A x >= gamma b with m = 20 rows, 10 of them active at the dominating point with positive
  multipliers (a vertex, as for the box) and 10 inactive random rows; also with smoothing=0.001 instead of the
  default 0.01 (the soft maximum of an endpoint's pieces lies smoothing * log(pieces) conditional standard deviations
  below their maximum however far apart the pieces are, which costs about that times |endpoint| in log P, a loss
  that grows with gamma);
- order: x_1 <= ... <= x_d and x_1 >= gamma (OrderTruncatedMVN), same Sigma; P = P(x >= gamma 1) / d! by
  exchangeability;
- union: X outside the box [-gamma, gamma]^d (TruncatedUnion.outside, 2d disjoint pieces), same Sigma;
- Student-t: t_5 with shape Sigma on x >= gamma 1 (TruncatedMVT).

gamma is chosen so that P is about 10^-2, ..., 10^-300 (10^-50 for the t, whose tail is polynomial): by root finding on
the reference log P where there is a closed form and on psi* for the polytopes. References: one-dimensional integrals
(box, order, union) and a two-dimensional one (t) for the equicorrelated problems; a tiltax estimate with N_REF QMC
points for the polytopes (every family also gets this estimate, as a check). At each gamma, REPS independent estimates
with N points, iid and QMC (12 shifted lattices), give the actual relative error of P-hat against the reference (root
mean square) and the mean of tiltax's own error bar.

    JAX_PLATFORMS=cpu uv run --group bench python -m benchmarks.checks.rare_event_efficiency
    # writes benchmarks/results/rare_event_efficiency.json
"""

import math
import time
import warnings

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np
import scipy.special as sp
import scipy.stats as st
from scipy.optimize import brentq, minimize

from benchmarks.common import exact_log_prob, exact_t_log_prob, save
from tiltax import OrderTruncatedMVN, PolytopeTruncatedMVN, TruncatedMVN, TruncatedMVT, TruncatedUnion

D, RHO, DF, M = 10, 0.5, 5.0, 20
N = 10_000  # points per estimate
REPS = 32  # independent estimates per gamma
N_REF = 2**21  # QMC points of the high-count tiltax estimate
TARGETS = [2, 3, 5, 10, 20, 30, 50, 100, 200, 300]  # -log10 P
T_TARGETS = [2, 3, 5, 10, 20, 30, 40, 50]
SIGMA = (1 - RHO) * np.eye(D) + RHO * np.ones((D, D))
MEAN = np.zeros(D)
LN10 = math.log(10.0)


# ---- references -------------------------------------------------------------------------------------------------

def log_integral(log_f, half_width=40.0, points=400_001, symmetric=False):
    """log of the integral over R of exp(log_f(z)), a smooth integrand: trapezoid on a grid centred at the peak
    (common.exact_log_prob centres at 0, which misses the peak beyond log P of about -1000), or, for an even integrand
    with peaks at +-z0 (`symmetric`), on [-z0 - half_width, z0 + half_width] with as fine a grid."""
    coarse = np.linspace(-400.0, 400.0, 80_001)
    z0 = coarse[np.argmax(log_f(coarse))]
    if symmetric:
        z0, half_width, points = 0.0, abs(z0) + half_width, int(points * (abs(z0) + half_width) / half_width) | 1
    z = np.linspace(z0 - half_width, z0 + half_width, points)
    v = log_f(z)
    m = v.max()
    return m + np.log(np.trapezoid(np.exp(v - m), z))


def box_log_prob(a, d=D, rho=RHO):
    """log P(X >= a 1), X_i = sqrt(rho) Z_0 + sqrt(1 - rho) Z_i."""
    s = math.sqrt(1 - rho)
    return log_integral(lambda z: st.norm.logpdf(z) + d * sp.log_ndtr(-(a - math.sqrt(rho) * z) / s))


def outside_log_prob(g, d=D, rho=RHO):
    """log P(X outside [-g, g]^d) = log E[1 - (1 - eps(Z_0))^d], eps the probability that one coordinate leaves,
    computed without cancellation (log(d eps) when eps is tiny)."""
    s = math.sqrt(1 - rho)

    def log_f(z):
        log_eps = np.logaddexp(sp.log_ndtr(-(g - math.sqrt(rho) * z) / s), sp.log_ndtr((-g - math.sqrt(rho) * z) / s))
        eps = np.exp(log_eps)
        small = log_eps < -30
        with np.errstate(divide="ignore", invalid="ignore"):
            direct = np.log(-np.expm1(d * np.log1p(-np.minimum(eps, 1.0))))
            series = math.log(d) + log_eps + np.log1p(-(d - 1) / 2 * eps)
        return st.norm.logpdf(z) + np.where(small, series, direct)

    return log_integral(log_f, symmetric=True)  # peaks at z = +-g sqrt(rho): one per tail


def t_box_log_prob(a, d=D, rho=RHO, df=DF):
    """log P(T >= a 1) for t_df with shape Sigma: T = sqrt(df) Z / R, so P = int chi_df(r) Q(a r / sqrt(df)) dr with
    Q(c) = P(Z >= c 1); the outer integral on a log-r grid centred at its peak (common.exact_t_log_prob integrates
    on a linear grid that misses the peak at r of order 1 / a for large a), the inner by Gauss-Hermite."""
    w, gw = np.polynomial.hermite_e.hermegauss(240)
    lgw = np.log(gw / gw.sum())
    s = math.sqrt(1 - rho)

    def log_outer(u):  # u = log r, including the Jacobian r
        r = np.exp(u)[:, None]
        z = (a * r / math.sqrt(df) - math.sqrt(rho) * w) / s
        return st.chi.logpdf(r[:, 0], df) + u + sp.logsumexp(lgw + d * sp.log_ndtr(-z), axis=1)

    coarse = np.linspace(-60.0, 5.0, 6501)
    u0 = coarse[np.argmax(log_outer(coarse))]
    u = np.linspace(u0 - 20.0, min(u0 + 8.0, 6.0), 20_001)
    v = log_outer(u)
    m = v.max()
    return m + np.log(np.trapezoid(np.exp(v - m), u))


# ---- polytopes ----------------------------------------------------------------------------------------------------

def dominating_point(A, b, cov):
    """argmin x^T cov^-1 x subject to A x >= b, by its dual (lambda >= 0): x = cov A^T lambda. Returns x, lambda and the
    slacks A x - b."""
    G = A @ cov @ A.T
    res = minimize(lambda lam: 0.5 * lam @ G @ lam - b @ lam, np.zeros(len(b)), jac=lambda lam: G @ lam - b,
                   bounds=[(0, None)] * len(b), method="L-BFGS-B",
                   options=dict(ftol=1e-15, gtol=1e-13, maxiter=10_000))
    lam = res.x
    x = cov @ A.T @ lam
    return x, lam, A @ x - b


def random_rows(seed=0, spread=0.7):
    """m unit rows u + spread g / sqrt(d) (u = 1 / sqrt(d), g standard normal), b = 1."""
    rng = np.random.default_rng(seed)
    A = np.ones(D) / math.sqrt(D) + spread * rng.standard_normal((M, D)) / math.sqrt(D)
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    assert np.all(A @ np.ones(D) > 0)  # 1 is a direction of recession: the set is nonempty with interior
    return A, np.ones(M)


def vertex_rows(seed=1):
    """d active rows e_i + 0.3 g (unit) with multipliers lambda in [0.5, 1.5], so that x* = Sigma A_act^T lambda is
    the dominating point (KKT), and m - d inactive random unit rows with slack 0.2-1 (times |x*|) at x*."""
    rng = np.random.default_rng(seed)
    act = np.eye(D) + 0.3 * rng.standard_normal((D, D)) / math.sqrt(D)
    act /= np.linalg.norm(act, axis=1, keepdims=True)
    x = SIGMA @ act.T @ rng.uniform(0.5, 1.5, D)
    x /= np.sqrt(x @ np.linalg.solve(SIGMA, x))  # unit Mahalanobis norm: log P about -gamma^2 / 2
    other = np.ones(D) / math.sqrt(D) + 1.0 * rng.standard_normal((M - D, D)) / math.sqrt(D)
    other /= np.linalg.norm(other, axis=1, keepdims=True)
    A = np.vstack([act, other])
    b = np.r_[act @ x, other @ x - rng.uniform(0.2, 1.0, M - D) * np.linalg.norm(x)]
    return A, b


def describe_polytope(A, b):
    x, lam, slack = dominating_point(A, b, SIGMA)
    active = lam > 1e-8
    return dict(rows=len(b), active_rows=int(active.sum()), rank_active=int(np.linalg.matrix_rank(A[active])),
                min_multiplier=float(lam[active].min()), min_inactive_slack=float(slack[~active].min()),
                max_abs_active_slack=float(np.abs(slack[active]).max()),
                mahalanobis_sq=float(x @ np.linalg.solve(SIGMA, x)))


# ---- families -----------------------------------------------------------------------------------------------------

RELATIONS = np.stack([np.arange(D - 1), np.arange(1, D)], 1)


def make_box(g):
    return TruncatedMVN.create(MEAN, SIGMA, np.full(D, g), np.full(D, np.inf), pilot=0)


def make_order(g):
    lower = np.full(D, -np.inf)
    lower[0] = g
    return OrderTruncatedMVN.create(MEAN, SIGMA, RELATIONS, lower, np.inf, pilot=0)


def make_union(g):
    return TruncatedUnion.outside(MEAN, SIGMA, -g, g, pilot=0)


def make_t(g):
    return TruncatedMVT.create(MEAN, SIGMA, np.full(D, g), np.full(D, np.inf), df=DF, pilot=0)


def make_polytope(A, b, basis, **kw):
    def make(g):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return PolytopeTruncatedMVN.create(MEAN, SIGMA, A, g * b, np.full(len(b), np.inf), basis=basis, pilot=0,
                                               **kw)
    return make


def families():
    A_r, b_r = random_rows()
    A_v, b_v = vertex_rows()
    order_ref = lambda g: box_log_prob(g) - math.lgamma(D + 1)
    return [
        dict(family="box", variant="TruncatedMVN", make=make_box, ref=box_log_prob, bracket=(-3.0, 120.0),
             targets=TARGETS),
        dict(family="polytope (random rows)", variant="default basis", make=make_polytope(A_r, b_r, None), ref=None,
             bracket=(0.01, 300.0), targets=TARGETS, polytope=describe_polytope(A_r, b_r)),
        dict(family="polytope (random rows)", variant="basis='auto'", make=make_polytope(A_r, b_r, "auto"), ref=None,
             bracket=(0.01, 300.0), targets=TARGETS, polytope=describe_polytope(A_r, b_r)),
        dict(family="polytope (vertex)", variant="default basis", make=make_polytope(A_v, b_v, None), ref=None,
             bracket=(0.01, 300.0), targets=TARGETS, polytope=describe_polytope(A_v, b_v)),
        dict(family="polytope (vertex)", variant="basis='auto'", make=make_polytope(A_v, b_v, "auto"), ref=None,
             bracket=(0.01, 300.0), targets=TARGETS, polytope=describe_polytope(A_v, b_v)),
        dict(family="polytope (vertex)", variant="smoothing=0.001", make=make_polytope(A_v, b_v, None, smoothing=1e-3),
             ref=None, bracket=(0.01, 300.0), targets=TARGETS, polytope=describe_polytope(A_v, b_v)),
        dict(family="order", variant="OrderTruncatedMVN", make=make_order, ref=order_ref, bracket=(-6.0, 120.0),
             targets=[7] + TARGETS[3:]),
        dict(family="union", variant="TruncatedUnion.outside", make=make_union, ref=outside_log_prob,
             bracket=(0.5, 120.0), targets=TARGETS),
        dict(family="Student-t", variant="TruncatedMVT", make=make_t, ref=t_box_log_prob, bracket=(1e-3, 1e14),
             targets=T_TARGETS, log_gamma=True),
    ]


def find_gamma(fam, target):
    """gamma with log10 P (the reference, or psi* for the polytopes) = -target."""
    def proxy(g):
        return fam["ref"](g) if fam["ref"] is not None else float(fam["make"](g).log_bound)

    lo, hi = fam["bracket"]
    if fam.get("log_gamma"):
        lg = brentq(lambda v: proxy(math.exp(v)) / LN10 + target, math.log(lo), math.log(hi), xtol=1e-4)
        return math.exp(lg)
    return brentq(lambda g: proxy(g) / LN10 + target, lo, hi, rtol=1e-4, xtol=1e-4)


def replicate(t, qmc, key):
    keys = jax.random.split(key, REPS)
    out = [t.log_normalizer(k, N, qmc=qmc) for k in keys]
    return np.array([float(a) for a, _ in out]), np.array([float(b) for _, b in out])


def summary(log_p, rel, ref, alpha):
    err = np.expm1(log_p - ref)  # P-hat / P - 1
    return dict(n=N, reps=REPS, rms_rel_err=float(np.sqrt(np.mean(err**2))), mean_rel_err=float(np.mean(err)),
                tiltax_errbar_mean=float(np.mean(rel)), tiltax_errbar_median=float(np.median(rel)),
                bound=float(math.sqrt(max(1.0 / alpha - 1.0, 0.0) / N)))


def run():
    records, meta = [], {}
    for fi, fam in enumerate(families()):
        if "polytope" in fam:
            meta[fam["family"]] = fam["polytope"]
        for target in fam["targets"]:
            g = find_gamma(fam, target)
            t0 = time.perf_counter()
            t = fam["make"](g)
            jax.block_until_ready(t.log_bound)
            setup = time.perf_counter() - t0
            log_bound = float(t.log_bound)
            hi_lp, hi_rel = (float(v) for v in t.log_normalizer(jax.random.key(10_000 + fi), N_REF))
            ref = fam["ref"](g) if fam["ref"] is not None else hi_lp
            gap = log_bound - ref  # psi* - log P
            alpha = math.exp(-gap)
            rec = dict(family=fam["family"], variant=fam["variant"], target=target, gamma=g, log_p=ref,
                       neg_log10_p=-ref / LN10,
                       reference="closed form" if fam["ref"] is not None else f"tiltax QMC, n={N_REF}",
                       log_p_tiltax_ref=hi_lp, rel_err_tiltax_ref=hi_rel,
                       z_tiltax_ref=float(np.expm1(hi_lp - ref) / hi_rel) if fam["ref"] is not None and hi_rel > 0
                       else None,
                       log_bound=log_bound, gap=gap, alpha=alpha, one_minus_alpha=float(-np.expm1(-gap)),
                       setup_s=setup, converged=bool(t.converged))
            if hasattr(t, "projected"):
                rec["projected"] = bool(t.projected)
            if hasattr(t, "radial_tilt"):
                rec["radial_tilt"] = float(t.radial_tilt)
            for qmc in (False, True):
                lp, rel = replicate(t, qmc, jax.random.key(1000 * fi + target))
                rec["qmc" if qmc else "iid"] = summary(lp, rel, ref, alpha)
            records.append(rec)
            print(f"{fam['family']:24s} {fam['variant']:22s} gamma={g:10.4g} -log10P={-ref / LN10:7.2f} "
                  f"alpha={alpha:.4f} 1-alpha={rec['one_minus_alpha']:.2e} iid {rec['iid']['rms_rel_err']:.2e} "
                  f"(bar {rec['iid']['tiltax_errbar_mean']:.2e}, bound {rec['iid']['bound']:.2e}) "
                  f"qmc {rec['qmc']['rms_rel_err']:.2e} (bar {rec['qmc']['tiltax_errbar_mean']:.2e}) "
                  f"setup {setup:.2f}s", flush=True)
    return records, meta


def checks():
    """The references against the integrals of benchmarks.common where both apply, and the order family with the
    redundant bounds x_i >= gamma on every coordinate (the same set, more active constraints at the dominating
    point): its bound and estimate."""
    out = dict(box=[], t=[], order_redundant=[])
    for a in [0.0, 2.0, 5.0, 10.0, 20.0]:
        out["box"].append(dict(gamma=a, centred=box_log_prob(a), common=float(exact_log_prob(D, a, RHO))))
    for a in [0.5, 1.0, 10.0, 100.0]:
        out["t"].append(dict(gamma=a, log_grid=t_box_log_prob(a), common=float(exact_t_log_prob(D, a, DF, RHO))))
    for g in [0.0, 5.0, 15.0]:
        one, every = make_order(g), OrderTruncatedMVN.create(MEAN, SIGMA, RELATIONS, g, np.inf, pilot=0)
        out["order_redundant"].append(dict(gamma=g, log_bound_x1=float(one.log_bound),
                                           log_bound_all=float(every.log_bound)))
    print(out, flush=True)
    return out


if __name__ == "__main__":
    reference_checks = checks()
    records, polytopes = run()
    save("rare_event_efficiency", records, checks=reference_checks, polytopes=polytopes, d=D, rho=RHO, df=DF, m=M,
         n=N, reps=REPS, n_ref=N_REF, device=str(jax.devices()[0].device_kind))
