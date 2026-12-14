# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Paul Brunzema
"""Adversarial stress checks of EllipsoidTruncatedMVN, TruncatedNormalScaleMixture and the core TruncatedMVN /
TruncatedMVT in hard regimes, against independent references.

    uv run python -m benchmarks.checks.stress_ellipsoid_scale_core            # all parts (about 30 min on a CPU)
    uv run python -m benchmarks.checks.stress_ellipsoid_scale_core ell_offmean scale_f32   # some parts, merged
    JAX_PLATFORMS=cuda ... stress_ellipsoid_scale_core gpu_f32                # float32 on a GPU (part "gpu_f32")

Writes benchmarks/results/stress_ellipsoid_scale_core.json (records of the parts run replace earlier ones). Every
record has `part`, `check`, `status` ("pass", "fail" for an exactness or accuracy failure, "detected" for a failure
that the library flags with converged=False / NaN / a warning, "note" for a precision limit that is not flagged) and
the numbers behind it.

References: ellipsoids, Ruben's series of chi-square distribution functions (benchmarks/baselines/ellipsoid.py, exact
to ~1e-13 here) and the small-ball limit; scale mixtures, quadrature over log S of f_S(s) times the normal probability
of the box scaled by s (scipy's geninvgauss / invgamma / chi densities, the slash's power law); equicorrelated
orthants, the 1-d integral over the common factor on a grid around its peak (benchmarks.common.exact_log_prob's grid
of +-40 does not reach the peak for bounds beyond ~30 sd); naive rejection with the mixing variable drawn by scipy.
"""

import json
import math
import subprocess
import sys
import time
import warnings
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import scipy.special as sp
import scipy.stats as st
from scipy import integrate

import tiltax
from benchmarks.baselines.ellipsoid import IMHOF_TIGHT, imhof_cdf, ruben_log_cdf, solve_threshold
from benchmarks.baselines.twist import log_chernoff_bound
from benchmarks.common import RESULTS, load, save
from tiltax import EllipsoidTruncatedMVN, TruncatedMVN, TruncatedMVT, TruncatedNormalScaleMixture

NAME = "stress_ellipsoid_scale_core"
warnings.simplefilter("ignore", RuntimeWarning)


# ------------------------------------------------------------------------------------------------------ helpers
def _safe(obj):
    if isinstance(obj, dict):
        return {str(k): _safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else str(v)
    if isinstance(obj, (np.ndarray, jax.Array)):
        return _safe(np.asarray(obj).tolist())
    return obj


def rec(part, check, status, **numbers):
    r = dict(part=part, check=check, status=status, **numbers)
    flag = "" if status == "pass" else f"  <-- {status.upper()}"
    brief = ", ".join(f"{k}={_fmt(v)}" for k, v in numbers.items() if not isinstance(v, (list, dict)))
    print(f"[{part}] {check}: {brief}{flag}", flush=True)
    return _safe(r)


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def zscore(log_p, rel, ref, floor=1e-12):
    """(actual relative error of P, actual / reported); 0 where the error is below `floor` (rounding of log P)."""
    act = math.expm1(float(log_p) - ref)
    if abs(act) < floor + 1e-15 * abs(ref):
        return act, 0.0
    return act, act / max(float(rel), 1e-300)


def reduce_np(loc, cov, center, A):
    R = np.linalg.cholesky(cov)
    lam, V = np.linalg.eigh(R.T @ A @ R)
    return lam, V.T @ np.linalg.solve(R, loc - center)


def ell_ref(loc, cov, center, A, r):
    """log P((X - c)^T A (X - c) <= r^2) by Ruben's series (zero eigenvalues dropped), or Imhof where P > 1e-6."""
    lam, delta = reduce_np(loc, cov, center, A)
    keep = lam > 1e-12 * lam.max()
    lam, delta = lam[keep], delta[keep]
    lp, _, _, ok = ruben_log_cdf(lam, delta, r * r, eps=1e-12, max_terms=200_000)
    if ok:
        return lp
    p = imhof_cdf(lam, delta, r * r, **IMHOF_TIGHT)[0]
    return math.log(p) if p > 1e-6 else math.nan


def orthant_log_prob(d, a, rho):
    """log P(X_i >= a for all i), X equicorrelated rho: a 1-d integral on a grid around the integrand's peak."""
    s, c = math.sqrt(1 - rho), math.sqrt(rho)
    f = lambda z: st.norm.logpdf(z) + d * sp.log_ndtr(-(a - c * z) / s)
    span = 40 + 3 * abs(a) / max(c, 1e-3)
    z = np.linspace(-span, span, 16001)
    v = f(z)
    if not np.isfinite(v.max()):  # underflows everywhere (a mixture's scale far out)
        return -math.inf
    # The fine grid covers where the integrand is within e^-60 of its maximum (for rho near 1 that is a step at
    # z ~ a / c followed by the normal's tail, not a peak of the width of the Gaussian approximation).
    keep = np.flatnonzero(v >= v.max() - 60)
    z = np.linspace(z[max(keep[0] - 1, 0)], z[min(keep[-1] + 1, len(z) - 1)], 40001)
    v = f(z)
    m = v.max()
    return m + math.log(np.trapezoid(np.exp(v - m), z))


# Scale mixtures: X = loc + Z / S.
def gig(mixing, params):
    if mixing == "nig":
        return -0.5, params["delta"] ** 2, params["alpha"] ** 2
    if mixing == "t":
        return -0.5 * params["df"], params["df"], 0.0
    return params["lam"], params["chi"], params["psi"]


def log_f_logs(mixing, params, u):
    """log density of log S at u."""
    s = math.exp(u)
    if mixing == "slash":
        q = params["q"]
        return math.log(q) + q * u if u <= 0 else -math.inf
    if mixing == "t":
        df = params["df"]
        r = math.sqrt(df) * s
        return st.chi.logpdf(r, df) + math.log(r)
    lam, chi, psi = gig(mixing, params)
    w = s**-2.0
    if psi == 0:
        lw = st.invgamma.logpdf(w, -lam, scale=chi / 2)
    else:
        lw = st.geninvgauss.logpdf(w * math.sqrt(psi / chi), lam, math.sqrt(chi * psi)) + 0.5 * math.log(psi / chi)
    return lw + math.log(w) + math.log(2.0)


def naive_S(mixing, params, n, rng):
    if mixing == "slash":
        return rng.uniform(size=n) ** (1.0 / params["q"])
    if mixing == "t":
        return np.sqrt(rng.chisquare(params["df"], n) / params["df"])
    lam, chi, psi = gig(mixing, params)
    if psi == 0:
        W = st.invgamma.rvs(-lam, scale=chi / 2, size=n, random_state=rng)
    else:
        W = math.sqrt(chi / psi) * st.geninvgauss.rvs(lam, math.sqrt(chi * psi), size=n, random_state=rng)
    return 1.0 / np.sqrt(W)


def log_mass_1d(a, b):
    if a >= b:
        return -math.inf
    if b - a < 1e-6 * max(1.0, abs(a)):
        return math.log(b - a) + st.norm.logpdf(0.5 * (a + b))
    if a > 0:
        la, lb = st.norm.logsf(a), st.norm.logsf(b)
    elif b < 0:
        la, lb = st.norm.logcdf(b), st.norm.logcdf(a)
    else:
        return math.log(st.norm.cdf(b) - st.norm.cdf(a))
    if not np.isfinite(la):
        return -math.inf
    return la + math.log1p(-math.exp(min(lb - la, -1e-300)))


def mixture_log_prob(mixing, params, inner, lo_u=-40.0, hi_u=12.0):
    g = lambda u: log_f_logs(mixing, params, u) + inner(math.exp(u))
    hi_u = 0.0 if mixing == "slash" else hi_u
    grid = np.linspace(lo_u, hi_u, 1041)
    with np.errstate(all="ignore"):
        vals = np.array([g(u) for u in grid])
    vals = np.where(np.isnan(vals), -np.inf, vals)
    k = int(np.argmax(vals))
    peak, top = grid[k], vals[k]
    f = lambda u: math.exp(g(u) - top) if np.isfinite(g(u)) else 0.0
    edges = sorted({min(max(e, lo_u), hi_u) for e in [lo_u, peak - 3, peak - 0.5, peak, peak + 0.5, peak + 3, hi_u]})
    with np.errstate(all="ignore"):
        tot = sum(integrate.quad(f, a, b, epsabs=0, epsrel=1e-11, limit=400)[0] for a, b in zip(edges[:-1], edges[1:]))
    return top + math.log(tot)


def mixture_univariate(mixing, params, lo, up):
    return mixture_log_prob(mixing, params, lambda s: log_mass_1d(s * lo if np.isfinite(lo) else -math.inf,
                                                                    s * up if np.isfinite(up) else math.inf))


def mixture_orthant(mixing, params, d, a, rho=0.5):
    return mixture_log_prob(mixing, params, lambda s: orthant_log_prob(d, a * s, rho))


def t_orthant(d, a, df, rho=0.5):
    return mixture_orthant("t", dict(df=df), d, a, rho)


# ----------------------------------------------------------------------------------------------------- ellipsoid
def ell_random():
    """Random problems: cov iso/correlated; A ball, full, singular, near-equal and grouped eigenvalues, scaled;
    off-centre; radius from 1e-6 to 6 times the typical scale; d = 1..50. Draws inside, bound, P vs Ruben."""
    part, out = "ell_random", []
    zs = []
    for s in range(60):
        rng = np.random.default_rng(10_000 + s)
        d = int(rng.choice([1, 2, 3, 4, 5, 8, 10, 20, 30, 50]))
        B, C = rng.standard_normal((d, d)), rng.standard_normal((d, d))
        cov = np.eye(d) * rng.uniform(0.2, 3) if rng.random() < 0.4 else B @ B.T / d + rng.uniform(0.05, 1) * np.eye(d)
        kind = str(rng.choice(["ball", "full", "singular", "neareq", "groups", "scaled"]))
        Q = np.linalg.qr(C)[0]
        A = {"ball": np.eye(d), "full": C @ C.T / d + 0.1 * np.eye(d), "scaled": np.eye(d) * rng.uniform(0.1, 10),
             "groups": Q @ np.diag(rng.choice([0.5, 2.0], d)) @ Q.T,
             "neareq": Q @ np.diag(1 + rng.choice([0, 1e-14, 1e-10, 1e-6]) * np.abs(rng.standard_normal(d))) @ Q.T}.get(kind)
        if kind == "singular":
            k = max(1, int(rng.integers(1, d + 1)) - 1)
            Ck = rng.standard_normal((k, d))
            A = Ck.T @ Ck / d
        loc = rng.standard_normal(d) * rng.choice([0, 0.3, 1])
        center = rng.standard_normal(d) * rng.choice([0, 0.3, 1])
        lam, delta = reduce_np(loc, cov, center, A)
        r = math.sqrt(np.sum(lam * (1 + delta**2))) * 10.0 ** rng.uniform(-2.5, 0.8)
        t = EllipsoidTruncatedMVN.create(loc, cov, center, r, A=None if kind == "ball" else A)
        ref = ell_ref(loc, cov, center, A, r)
        lp, rel = t.log_normalizer(jax.random.key(s), 20_000)
        act, z = zscore(lp, rel, ref) if math.isfinite(ref) else (math.nan, 0.0)
        x, logw = t.weighted_sample(jax.random.key(s + 1), 4000)
        qmax = float(np.max(np.asarray(t.quadratic_form(x)))) / r**2
        conv = bool(t.converged)
        viol = smax = 0
        if conv and float(t.acceptance_rate) > 1e-4:
            xs, info = t.sample(jax.random.key(s + 2), 1000, return_info=True)
            viol, smax = int(info["bound_violations"]), float(np.nanmax(np.asarray(t.quadratic_form(xs)))) / r**2
        inside = qmax <= 1 + 1e-9 and smax <= 1 + 1e-9
        status = "pass" if (inside and viol == 0 and (abs(z) <= 5 or not conv) and float(jnp.max(logw)) <= 1e-8) else "fail"
        if not conv:
            status = "detected" if inside else "fail"
        if conv and math.isfinite(ref) and abs(z) <= 5:
            zs.append(z)
        out.append(rec(part, f"seed {s} d={d} {kind}", status, r=r, log_p=float(lp), ref=ref, rel_err=float(rel),
                       actual=act, z=z, max_q=max(qmax, smax), converged=conv, radial_tilt=float(t.radial_tilt),
                       acceptance=float(t.acceptance_rate), violations=viol))
    zs = np.array(zs)
    out.append(rec(part, "calibration over converged random problems", "pass" if np.mean(np.abs(zs) < 2) > 0.85 else
                   "fail", n=len(zs), frac_within_2=float(np.mean(np.abs(zs) < 2)), max_abs_z=float(np.abs(zs).max())))
    return out


def ell_offmean():
    """Balls (cov = I) off the mean with theta* ~ d / r^2: when does the radial solve fail, and what then?"""
    part, out = "ell_offmean", []
    for d in [5, 20, 50]:
        for off in [0.0, 1.0, 3.0, 8.0]:
            for lt in [2, 4, 6, 8, 10]:
                r = math.sqrt(d / 10.0**lt)
                loc = np.full(d, off / math.sqrt(d))
                t = EllipsoidTruncatedMVN.create(loc, np.eye(d), np.zeros(d), r, pilot=0)
                ref = ruben_log_cdf(np.ones(d), loc, r * r, eps=1e-12)[0]
                th, lb = log_chernoff_bound(np.ones(d), loc, r * r)
                alpha, alpha_tw = math.exp(ref - float(t.log_bound)), math.exp(ref - lb)
                errs = []
                for k in range(3):
                    lp, rel = t.log_normalizer(jax.random.key(k), 20_000)
                    errs.append(zscore(lp, rel, ref))
                conv = bool(t.converged)
                biased = any(abs(z) > 5 for _, z in errs)
                if not conv:
                    status = "fail" if biased else "detected"
                elif alpha < 1e-3 * alpha_tw or biased:
                    status = "fail"  # converged=True, but the theta = 0 fallback: no usable sampler, P unreliable
                else:
                    status = "pass"
                out.append(rec(part, f"d={d} |delta|={off} theta*~1e{lt}", status, converged=conv,
                               radial_tilt=float(t.radial_tilt), chernoff_theta=th, acceptance=alpha,
                               acceptance_twist=alpha_tw, log_p_ref=ref, actual=[e[0] for e in errs],
                               z=[e[1] for e in errs]))
    # The failed setup's tilt: biased P with a small error bar (d = 3, r = 1e-8, half a standard deviation off).
    d, off, r = 3, 0.5, 1e-8
    loc = np.array([off, 0.0, 0.0])
    t = EllipsoidTruncatedMVN.create(loc, np.eye(d), np.zeros(d), r)
    exact = math.log(4 / 3 * math.pi * r**3) - 1.5 * math.log(2 * math.pi) - off**2 / 2
    res = [t.log_normalizer(jax.random.key(k), 100_000) for k in range(3)]
    errs = [float(lp) - exact for lp, _ in res]
    out.append(rec(part, "failed setup keeps its Newton iterate as tilt (d=3, |delta|=0.5, r=1e-8)",
                   "fail" if max(abs(e) for e in errs) > 0.05 else "pass", converged=bool(t.converged),
                   max_abs_tilt=float(jnp.max(jnp.abs(t.tilt))), log_p_errors=errs,
                   rel_err=[float(rel) for _, rel in res]))
    rng = np.random.default_rng(1)
    Q = np.linalg.qr(rng.standard_normal((2, 2)))[0]
    A, loc2, r2 = Q @ Q.T, 0.3 * rng.standard_normal(2), 1.4e-15
    t2 = EllipsoidTruncatedMVN.create(loc2, np.eye(2), np.zeros(2), r2, A=A)
    x, _ = t2.weighted_sample(jax.random.key(0), 5000)
    qmax = float(np.max(np.asarray(t2.quadratic_form(x)))) / r2**2
    out.append(rec(part, "weighted_sample proposals of a failed setup (d=2, r=1.4e-15, off-centre)",
                   "fail" if qmax > 1 + 1e-6 else "pass", converged=bool(t2.converged), max_q=qmax))
    # The fallback that would fix the theta* <= ~1e10 cases: mu = 0, the Chernoff theta*, log_bound = log B(theta*).
    import dataclasses
    for d, off, lt in [(20, 8.0, 6), (50, 3.0, 8), (10, 1.0, 10), (3, 0.5, 16)]:
        r = math.sqrt(d / 10.0**lt)
        loc = np.full(d, off / math.sqrt(d))
        t = EllipsoidTruncatedMVN.create(loc, np.eye(d), np.zeros(d), r, pilot=0)
        ref = ruben_log_cdf(np.ones(d), loc, r * r, eps=1e-12)[0]
        th, lb = log_chernoff_bound(np.asarray(t.eigenvalues), np.asarray(t.offset), r * r)
        f = dataclasses.replace(t, tilt=-th * t.eigenvalues * t.offset, radial_tilt=jnp.asarray(th),
                                log_bound=jnp.asarray(lb), converged=jnp.asarray(True))
        _, lw = f.weighted_sample(jax.random.key(0), 50_000)
        errs = [zscore(*f.log_normalizer(jax.random.key(k), 20_000), ref) for k in range(3)]
        ok = float(jnp.max(lw)) <= 1e-8 and all(abs(z) < 5 for _, z in errs)
        out.append(rec(part, f"proposed Chernoff fallback d={d} |delta|={off} theta*=1e{lt}", "note",
                       works=ok, acceptance=math.exp(ref - lb), max_log_w=float(jnp.max(lw)),
                       actual=[e[0] for e in errs], z=[e[1] for e in errs]))
    return out


def ell_tiny1d():
    """Ellipsoids smaller than the rounding of their whitened offset: Z = Y - delta rounds the ellipsoid away."""
    part, out = "ell_tiny1d", []
    for d in [1, 3]:
        for off in [0.5, 3.0]:
            for lr in [-11, -13, -14, -15, -16, -17]:
                r = 10.0**lr
                loc = np.zeros(d)
                loc[0] = off
                t = EllipsoidTruncatedMVN.create(loc, np.eye(d), np.zeros(d), r)
                exact = (math.log(2 * r) if d == 1 else math.log(4 / 3 * math.pi * r**3)) - 0.5 * d * math.log(
                    2 * math.pi) - off**2 / 2
                lp, rel = t.log_normalizer(jax.random.key(0), 20_000)
                err = float(lp) - exact
                conv = bool(t.converged)
                bad = not math.isfinite(err) or abs(err) > max(1e-3, 5 * float(rel) if math.isfinite(float(rel)) else 0)
                status = ("fail" if conv else "detected") if bad else "pass"
                if bad and not conv and math.isfinite(err) and d > 1:
                    status = "fail"  # converged=False promises valid probabilities
                out.append(rec(part, f"d={d} |delta|={off} r=1e{lr}", status, converged=conv, log_p_error=err,
                               rel_err=float(rel)))
    # Draws of tiny balls far from the origin: X = loc + chol Z rounds outside, and log_prob is -inf for them.
    for d, c, r in [(10, 1.0, 1e-13), (50, 1.0, 1e-13), (50, 1e4, 1e-8)]:
        center = np.full(d, c)
        t = EllipsoidTruncatedMVN.create(center, np.eye(d), center, r)
        x = t.sample(jax.random.key(0), 5000)
        q = np.asarray(t.quadratic_form(x)) / r**2
        lp, _ = t.log_normalizer(jax.random.key(1))
        n_inf = int(np.isneginf(np.asarray(t.log_prob(x, lp))).sum())
        out.append(rec(part, f"draws of a ball r={r} at |center|={c} (d={d})", "note" if n_inf else "pass",
                       converged=bool(t.converged), max_q=float(q.max()), outside=int((q > 1).sum()),
                       log_prob_neginf=n_inf, of=5000))
    return out


def ell_structure():
    """Equal / near-equal eigenvalues, singular A under jit, explicit and searched orderings, vmap."""
    part, out = "ell_structure", []
    rng = np.random.default_rng(1)
    for d in [2, 10, 40]:
        for gap in [0.0, 1e-15, 1e-10, 1e-6]:
            for log10p in [-3, -30]:
                U = np.linalg.qr(rng.standard_normal((d, d)))[0]
                ev = np.ones(d)
                ev[: d // 2] += gap
                A = U @ np.diag(ev) @ U.T
                loc = 0.3 * rng.standard_normal(d)
                r = math.sqrt(st.chi2.ppf(10.0**log10p, d))
                ref = ell_ref(loc, np.eye(d), np.zeros(d), A, r)
                for jit in [False, True]:
                    if jit:
                        t = jax.jit(lambda m, a, rr: EllipsoidTruncatedMVN.create(m, np.eye(d), np.zeros(d), rr, A=a,
                                                                                  pilot=0))(loc, A, r)
                    else:
                        t = EllipsoidTruncatedMVN.create(loc, np.eye(d), np.zeros(d), r, A=A)
                    lp, rel = t.log_normalizer(jax.random.key(0), 20_000)
                    act, z = zscore(lp, rel, ref)
                    x, _ = t.weighted_sample(jax.random.key(1), 4000)
                    qmax = float(np.max(np.asarray(t.quadratic_form(x)))) / r**2
                    conv = bool(t.converged)
                    ok = qmax <= 1 + 1e-9 and abs(z) <= 5
                    status = "pass" if ok and conv else ("detected" if not conv and abs(z) <= 5 and qmax <= 1 + 1e-9
                                                         else "fail")
                    out.append(rec(part, f"equal eigenvalues d={d} gap={gap} P=1e{log10p} jit={jit}", status,
                                   converged=conv, z=z, actual=act, max_q=qmax))
    for d in [3, 5, 10]:
        for rank in sorted({1, d // 2, d - 1}):
            C = rng.standard_normal((rank, d))
            A = C.T @ C
            B = rng.standard_normal((d, d))
            cov = B @ B.T / d + 0.2 * np.eye(d)
            loc, center = 0.5 * rng.standard_normal(d), 0.5 * rng.standard_normal(d)
            for r in [0.01, 0.3, 3.0]:
                ref = ell_ref(loc, cov, center, A, r)
                res = []
                for name, ordering, jit in [("greedy", "greedy", False), ("search", "search", False),
                                            ("perm", rng.permutation(d), False), ("jit", "greedy", True)]:
                    if jit:
                        t = jax.jit(lambda m, c, ce, a, rr: EllipsoidTruncatedMVN.create(m, c, ce, rr, A=a, pilot=0))(
                            loc, cov, center, A, r)
                    else:
                        t = EllipsoidTruncatedMVN.create(loc, cov, center, r, A=A, ordering=ordering)
                    lp, rel = t.log_normalizer(jax.random.key(len(res)), 20_000)
                    x, _ = t.weighted_sample(jax.random.key(9), 4000)
                    res.append((name, zscore(lp, rel, ref)[1], bool(t.converged),
                                float(np.max(np.asarray(t.quadratic_form(x)))) / r**2, float(t.log_bound)))
                ok = all(abs(z) <= 5 and c and q <= 1 + 1e-9 for _, z, c, q, _ in res) and res[1][4] <= res[0][4] + 1e-9
                out.append(rec(part, f"rank {rank} of d={d}, r={r}: orderings and jit", "pass" if ok else "fail",
                               z={n: z for n, z, *_ in res}, converged={n: c for n, _, c, *_ in res},
                               max_q=max(q for *_, q, _ in res)))
    # vmap over problems of different rank and size
    K, d = 6, 5
    probs = []
    for i in range(K):
        B, C = rng.standard_normal((d, d)), rng.standard_normal((d, d))
        A = C @ C.T / d + 0.2 * np.eye(d) if i % 2 == 0 else (lambda M: M.T @ M)(rng.standard_normal((d - 1, d)))
        probs.append((0.4 * rng.standard_normal(d), B @ B.T / d + 0.3 * np.eye(d), 0.4 * rng.standard_normal(d), A))
    radii = np.array([0.05, 0.3, 1.0, 2.0, 0.1, 0.7])
    stack = [jnp.asarray(np.stack(a)) for a in zip(*probs)]
    batch = jax.jit(jax.vmap(lambda m, c, ce, a, r: EllipsoidTruncatedMVN.create(m, c, ce, r, A=a, pilot=0)))(
        *stack, jnp.asarray(radii))
    keys = jax.random.split(jax.random.key(0), K)
    lpb, relb = jax.vmap(lambda t, k: t.log_normalizer(k, 20_000))(batch, keys)
    xb = jax.vmap(lambda t, k: t.sample(k, 500))(batch, keys)
    for i, (loc, cov, center, A) in enumerate(probs):
        ref = ell_ref(loc, cov, center, A, radii[i])
        q = np.einsum("ni,ij,nj->n", np.asarray(xb[i]) - center, A, np.asarray(xb[i]) - center) / radii[i] ** 2
        z = zscore(lpb[i], relb[i], ref)[1]
        out.append(rec(part, f"vmap problem {i}", "pass" if abs(z) <= 5 and np.nanmax(q) <= 1 + 1e-9 and not
                       np.isnan(q).any() else "fail", z=z, max_q=float(np.nanmax(q)), converged=bool(batch.converged[i])))
    return out


def ell_ks_density():
    part, out = "ell_ks_density", []
    rng = np.random.default_rng(21)
    for d in [1, 2, 3, 5]:
        for kind in ["general", "singular", "ball"]:
            for target in [0.3, 0.02]:
                B, C = rng.standard_normal((d, d)), rng.standard_normal((d, d))
                cov = B @ B.T / d + 0.3 * np.eye(d)
                A = np.eye(d) if kind == "ball" else (C @ C.T / d + 0.2 * np.eye(d) if kind == "general" or d == 1 else
                                                      (lambda M: M.T @ M / d)(rng.standard_normal((d - 1, d))))
                loc, center = 0.4 * rng.standard_normal(d), 0.4 * rng.standard_normal(d)
                xs = rng.multivariate_normal(loc, cov, 2_000_000)
                q = np.einsum("ni,ij,nj->n", xs - center, A, xs - center)
                r = math.sqrt(np.quantile(q, target))
                ref_x = xs[q <= r * r][:200_000]
                t = EllipsoidTruncatedMVN.create(loc, cov, center, r, A=A)
                x, info = t.sample(jax.random.key(d), 20_000, return_info=True)
                x = np.asarray(x)
                projections = [*np.eye(d), np.ones(d), rng.standard_normal(d)]
                pv = [st.ks_2samp(x @ p, ref_x @ p).pvalue for p in projections]
                qx = np.einsum("ni,ij,nj->n", x - center, A, x - center) / r**2
                pv.append(st.ks_2samp(qx, np.einsum("ni,ij,nj->n", ref_x - center, A, ref_x - center) / r**2).pvalue)
                lp, rel = t.log_normalizer(jax.random.key(7), 50_000)
                z = zscore(lp, rel, ell_ref(loc, cov, center, A, r))[1]
                ok = min(pv) > 1e-3 / len(pv) and int(info["bound_violations"]) == 0 and qx.max() <= 1 + 1e-9 and abs(z) < 5
                out.append(rec(part, f"KS vs rejection d={d} {kind} P~{target}", "pass" if ok else "fail",
                               ks_min_p=float(min(pv)), n_tests=len(pv), violations=int(info["bound_violations"]),
                               max_q=float(qx.max()), z=z))
    for kind in ["general", "off", "singular", "tiny", "big"]:
        C, B = rng.standard_normal((2, 2)), rng.standard_normal((2, 2))
        cov = B @ B.T / 2 + 0.3 * np.eye(2)
        A = (lambda v: np.outer(v, v))(rng.standard_normal(2)) if kind == "singular" else C @ C.T / 2 + 0.2 * np.eye(2)
        loc, center = 0.4 * rng.standard_normal(2), 0.4 * rng.standard_normal(2) + (2.5 if kind == "off" else 0)
        r = {"tiny": 0.01, "big": 3.0}.get(kind, 1.0)
        t = EllipsoidTruncatedMVN.create(loc, cov, center, r, A=A)
        lp, rel = t.log_normalizer(jax.random.key(1), 100_000)
        if kind == "singular":
            sd = np.sqrt(np.diag(cov))
            lo, hi = loc - 9 * sd, loc + 9 * sd
        else:
            half = r * np.sqrt(np.diag(np.linalg.inv(A)))
            lo, hi = center - half, center + half
        k = 3000
        g = [np.linspace(lo[i], hi[i], k + 1) for i in range(2)]
        mid = np.stack(np.meshgrid(*[(v[1:] + v[:-1]) / 2 for v in g], indexing="ij"), -1)
        total = float(np.exp(np.asarray(t.log_prob(mid.reshape(-1, 2), lp))).sum()) * np.prod((hi - lo) / k)
        out.append(rec(part, f"2-d log_prob integrates to 1 ({kind})", "pass" if abs(total - 1) < 4 * float(rel) +
                       5e-5 else "fail", integral=total, rel_err=float(rel)))
    return out


def ell_grad():
    """Gradients w.r.t. loc, cov, center, A (in its range) and radius against central differences of Ruben's series."""
    part, out = "ell_grad", []

    def est(loc, cov, center, A, radius, key):
        t = EllipsoidTruncatedMVN.create(loc, cov, center, radius, A=A, pilot=0)
        return t.log_normalizer(key, 2**15)[0]

    grad = jax.jit(jax.grad(est, argnums=(0, 1, 2, 3, 4)))
    rng = np.random.default_rng(11)
    sym = lambda m: (m + m.T) / 2
    for d in [2, 3, 5, 10]:
        for kind in ["general", "off", "singular", "tiny", "ball-iso", "near-equal"]:
            if kind == "singular" and d == 2:
                continue
            B, C = rng.standard_normal((d, d)), rng.standard_normal((d, d))
            cov, A = B @ B.T / d + 0.3 * np.eye(d), C @ C.T / d + 0.2 * np.eye(d)
            loc, center, r = 0.3 * rng.standard_normal(d), np.zeros(d), 1.0
            if kind == "off":
                center = 1.5 * rng.standard_normal(d)
            elif kind == "singular":
                A = (lambda M: M.T @ M / d)(rng.standard_normal((d - 1, d)))
            elif kind == "tiny":
                r = 0.05
            elif kind == "ball-iso":
                cov, A = 0.7 * np.eye(d), np.eye(d)
            elif kind == "near-equal":
                ev = np.linspace(1, 2, d)
                ev[1] = ev[0] * (1 + 1e-3)
                Q = np.linalg.qr(C)[0]
                A = Q @ np.diag(ev) @ Q.T
            args = [loc, cov, center, A, r]
            gs = [grad(*args, jax.random.key(k)) for k in range(4)]
            w, U = np.linalg.eigh(A)
            Ur = U[:, w > 1e-10 * w.max()]
            dirs = [rng.standard_normal(d), sym(rng.standard_normal((d, d))), rng.standard_normal(d),
                    Ur @ sym(rng.standard_normal((Ur.shape[1],) * 2)) @ Ur.T, 1.0]
            devs = {}
            for i, (name, v) in enumerate(zip(["loc", "cov", "center", "A", "radius"], dirs)):
                vals = np.array([float(jnp.sum(g[i] * v)) for g in gs])
                h = 1e-5 if i < 4 else 1e-6 * r
                plus, minus = list(args), list(args)
                plus[i], minus[i] = args[i] + h * v, args[i] - h * v
                fd = (ell_ref(*plus) - ell_ref(*minus)) / (2 * h)
                se = vals.std(ddof=1) / 2
                devs[name] = dict(est=vals.mean(), se=se, fd=fd,
                                  dev=abs(vals.mean() - fd) / max(se, 1e-3 * max(1.0, abs(fd))))
            worst = max(v["dev"] for v in devs.values())
            out.append(rec(part, f"d={d} {kind}", "pass" if worst < 5 else "fail", worst_dev=worst, **devs))
    return out


def ell_f32():
    part, out = "ell_f32", []
    rng = np.random.default_rng(3)
    for d in [2, 5, 10, 30]:
        for log10p in [-1, -5, -20]:
            for kind in ["ball", "general", "offset"]:
                B, C = rng.standard_normal((d, d)), rng.standard_normal((d, d))
                cov = np.eye(d) if kind == "ball" else B @ B.T / d + 0.3 * np.eye(d)
                A = C @ C.T / d + 0.3 * np.eye(d) if kind == "general" else np.eye(d)
                loc = np.zeros(d) if kind == "ball" else 0.5 * rng.standard_normal(d)
                center = rng.standard_normal(d) if kind == "offset" else np.zeros(d)
                lam, delta = reduce_np(loc, cov, center, A)
                r = math.sqrt(solve_threshold(lam, delta, 10.0**log10p, central=(kind == "ball")))
                ref = ell_ref(loc, cov, center, A, r)
                t = EllipsoidTruncatedMVN.create(loc, cov, center, r, A=A)
                if not bool(t.converged):
                    out.append(rec(part, f"d={d} {kind} P=1e{log10p}", "detected", converged=False))
                    continue
                t32 = t.astype(jnp.float32)
                x, info = t32.sample(jax.random.key(1), 5000, return_info=True)
                x = np.asarray(x, np.float64)
                q = np.einsum("ni,ij,nj->n", x - center, A, x - center) / r**2
                lp, rel = t32.log_normalizer(jax.random.key(2), 20_000)
                err = math.expm1(float(lp) - ref)
                ok = int(info["bound_violations"]) == 0 and not np.isnan(x).any() and q.max() <= 1 + 1e-4 and \
                    abs(err) < 5 * float(rel) + 2e-6 * abs(ref) + 1e-4
                out.append(rec(part, f"d={d} {kind} P=1e{log10p}", "pass" if ok else "fail",
                               violations=int(info["bound_violations"]), max_q=float(q.max()), err=err, rel=float(rel)))
    return out


# ----------------------------------------------------------------------------------------------- scale mixtures
LAWS = [("nig", dict(alpha=1.0, delta=1.0)), ("nig", dict(alpha=0.0, delta=1.0)), ("nig", dict(alpha=1e-3, delta=0.5)),
        ("nig", dict(alpha=20.0, delta=20.0)), ("nig", dict(alpha=5.0, delta=0.2)),
        ("gh", dict(lam=1.0, chi=1.0, psi=0.7501)), ("gh", dict(lam=-0.4999, chi=1.0, psi=1e-6)),
        ("gh", dict(lam=5.0, chi=2.0, psi=10.09)), ("gh", dict(lam=-0.5, chi=1e-4, psi=1.0)),
        ("gh", dict(lam=-3.0, chi=1e-3, psi=2.0)), ("gh", dict(lam=-1.5, chi=3.0, psi=0.0)),
        ("gh", dict(lam=-2.0, chi=2.0, psi=0.5)), ("t", dict(df=1.0)), ("t", dict(df=1.0001)), ("t", dict(df=300.0)),
        ("slash", dict(q=1.0)), ("slash", dict(q=1.0001)), ("slash", dict(q=3.0)), ("slash", dict(q=50.0))]


def scale_naive():
    part, out = "scale_naive", []
    for i, (mixing, params) in enumerate(LAWS):
        for j, d in enumerate([1, 2, 3]):
            rng = np.random.default_rng(100 * i + j)
            B = rng.standard_normal((d, d))
            shape = B @ B.T / d + 0.3 * np.eye(d)
            loc = 0.3 * rng.standard_normal(d)
            kind = ["central", "tail", "twosided"][(i + j) % 3]
            if kind == "central":
                lower, upper = loc - rng.uniform(0.2, 1.5, d), loc + rng.uniform(0.2, 1.5, d)
            elif kind == "tail":
                lower, upper = loc + rng.uniform(0.5, 1.5, d) * np.sqrt(np.diag(shape)), np.full(d, np.inf)
            else:
                lower = loc + rng.uniform(-1, 1, d)
                upper = lower + rng.uniform(0.3, 2, d)
                lower[rng.random(d) < 0.3] = -np.inf
            n = 2_000_000
            X = loc + rng.multivariate_normal(np.zeros(d), shape, n) / naive_S(mixing, params, n, rng)[:, None]
            inside = np.all((X >= lower) & (X <= upper), axis=1)
            p_naive, ref = inside.mean(), X[inside][:200_000]
            t = TruncatedNormalScaleMixture.create(loc, shape, lower, upper, mixing=mixing, **params)
            lp, rel = t.log_normalizer(jax.random.key(i), 50_000)
            p = math.exp(float(lp))
            zP = (p - p_naive) / math.hypot(p * float(rel), math.sqrt(p_naive * (1 - p_naive) / n))
            x, info = t.sample(jax.random.key(i + 1), 10_000, return_info=True)
            x = np.asarray(x)
            ks = min(st.ks_2samp(x @ pr, ref @ pr).pvalue for pr in [*np.eye(d), np.ones(d)]) if len(ref) > 500 else 1
            if inside.sum() < 100:  # naive rejection sees (almost) nothing: only the bound and the box are checked here
                zP = 0.0
            ok = abs(zP) < 5 and ks > 1e-3 / (d + 1) and int(info["bound_violations"]) == 0 and \
                bool(np.all((x >= lower) & (x <= upper)))
            out.append(rec(part, f"{mixing} {params} d={d} {kind}", "pass" if ok else "fail", p=p, p_naive=p_naive,
                           n_naive_inside=int(inside.sum()),
                           zP=zP, ks_min_p=ks, violations=int(info["bound_violations"]),
                           acceptance=float(info["acceptance_rate"]), converged=bool(t.converged)))
    return out


def scale_invalid():
    """Invalid parameters under jit: NaN results and converged=False (improper laws); converged=False with valid
    probabilities (uncertified); outside of jit, ValueError."""
    part, out = "scale_invalid", []
    cases = [("nig", dict(alpha=1.0, delta=-1.0), "improper"), ("nig", dict(alpha=-1.0, delta=1.0), "improper"),
             ("nig", dict(alpha=1.0, delta=0.0), "improper"), ("nig", dict(alpha=np.nan, delta=1.0), "improper"),
             ("nig", dict(alpha=np.inf, delta=1.0), "improper"), ("gh", dict(lam=1.0, chi=-1.0, psi=1.0), "improper"),
             ("gh", dict(lam=1.0, chi=1.0, psi=-1.0), "improper"), ("gh", dict(lam=0.5, chi=1.0, psi=0.0), "improper"),
             ("gh", dict(lam=1.0, chi=0.0, psi=1.0), "improper"), ("gh", dict(lam=1.0, chi=1.0, psi=0.3), "uncertified"),
             ("gh", dict(lam=-0.25, chi=2.0, psi=0.0), "uncertified"), ("t", dict(df=0.5), "uncertified"),
             ("t", dict(df=0.0), "improper"), ("t", dict(df=-1.0), "improper"), ("t", dict(df=np.inf), "improper"),
             ("slash", dict(q=0.5), "uncertified"), ("slash", dict(q=0.0), "improper"),
             ("slash", dict(q=-1.0), "improper"), ("slash", dict(q=np.nan), "improper")]
    by_mixing = {}
    for mixing, params, expect in cases:
        by_mixing.setdefault(mixing, []).append((params, expect))
    for mixing, items in by_mixing.items():
        names = list(items[0][0])

        def make(*vals, names=names, mixing=mixing):
            return TruncatedNormalScaleMixture.create(np.zeros(1), np.eye(1), np.zeros(1), np.ones(1), mixing=mixing,
                                                      pilot=0, **dict(zip(names, vals)))

        jmake = jax.jit(make)
        for params, expect in items:
            t = jmake(*params.values())
            x, info = t.sample(jax.random.key(0), 5, return_info=True)
            lp, rel = t.log_normalizer(jax.random.key(1), 50_000)
            try:
                make(*params.values())
                raises = False
            except ValueError:
                raises = True
            ok = (not bool(t.converged)) and bool(np.isnan(np.asarray(x)).all()) and raises
            if expect == "improper":
                ok &= math.isnan(float(t.log_bound)) and math.isnan(float(lp))
                z = math.nan
            else:
                ref = mixture_univariate(mixing, params, 0.0, 1.0)
                z = zscore(lp, rel, ref)[1]
                ok &= math.isfinite(float(lp)) and abs(z) < 5
            out.append(rec(part, f"{mixing} {params} ({expect}) under jit", "pass" if ok else "fail",
                           converged=bool(t.converged), log_bound=float(t.log_bound), log_p=float(lp), z=z,
                           sample_nan=bool(np.isnan(np.asarray(x)).all()), raises_outside_jit=raises))
    return out


def scale_density():
    part, out = "scale_density", []
    import mpmath
    mpmath.mp.dps = 30
    loc, scale = 0.3, 1.7
    xs = np.concatenate([np.linspace(-30, 30, 61), [1e3, -1e4, 1e-8]])
    for alpha, delta in [(1.5, 0.8), (1e-3, 1.0), (0.0, 2.0), (50.0, 0.1), (0.1, 50.0), (10.0, 10.0)]:
        t = TruncatedNormalScaleMixture.create([loc], [[scale**2]], -np.inf, np.inf, mixing="nig", pilot=0,
                                               alpha=alpha, delta=delta)
        got = np.asarray(t.log_prob(xs[:, None], 0.0))

        def exact(x):
            y = mpmath.mpf((x - loc) / scale)
            q = mpmath.sqrt(mpmath.mpf(delta) ** 2 + y**2)
            if alpha == 0:
                return float(mpmath.log(delta / (mpmath.pi * q**2)) - mpmath.log(scale))
            a = mpmath.mpf(alpha)
            return float(mpmath.log(a * delta * mpmath.besselk(1, a * q) / (mpmath.pi * q)) + a * delta -
                         mpmath.log(scale))

        want = np.array([exact(x) for x in xs])
        err = float(np.max(np.abs(got - want) / np.maximum(1, np.abs(want))))
        out.append(rec(part, f"NIG alpha={alpha} delta={delta} vs mpmath", "pass" if err < 1e-12 else "fail",
                       max_rel_err=err))
    for lam, chi, psi in [(1.0, 1.0, 1.5), (-2.0, 2.0, 0.5), (5.0, 2.0, 10.09), (-0.5, 1e-4, 1.0), (20.0, 3.0, 200.0),
                          (-10.0, 5.0, 1e-3)]:
        t = TruncatedNormalScaleMixture.create([loc], [[scale**2]], -np.inf, np.inf, mixing="gh", pilot=0, lam=lam,
                                               chi=chi, psi=psi)
        pts = np.linspace(-12, 12, 25)
        got = np.asarray(t.log_prob(pts[:, None], 0.0))
        want = st.genhyperbolic(lam, math.sqrt(chi * psi), 0.0, loc=loc, scale=math.sqrt(chi) * scale).logpdf(pts)
        err = float(np.max(np.abs(got - want) / np.maximum(1, np.abs(want))))
        out.append(rec(part, f"GH lam={lam} chi={chi} psi={psi} vs scipy", "pass" if err < 1e-10 else "fail",
                       max_rel_err=err))
    for q in [1.0, 1.0001, 3.0, 50.0]:
        t = TruncatedNormalScaleMixture.create([0.0], [[1.0]], -np.inf, np.inf, mixing="slash", pilot=0, q=q)
        pts = np.array([0.0, 1e-8, 0.5, 2.0, 10.0, 100.0, 1e4])
        got = np.asarray(t.log_prob(pts[:, None], 0.0))
        want = []
        for x in pts:  # q int_0^1 s^q phi(s x) ds, in u = log s around the integrand's peak
            g = lambda u, x=x: math.log(q) + (q + 1) * u + st.norm.logpdf(math.exp(u) * x)
            us = np.linspace(-40, 0, 4001)
            v = np.array([g(u) for u in us])
            top = v.max()
            want.append(top + math.log(integrate.quad(lambda u: math.exp(g(u) - top), -60, 0, epsabs=0, epsrel=1e-13,
                                                      limit=500, points=[us[np.argmax(v)]])[0]))
        err = float(np.max(np.abs(got - np.array(want)) / np.maximum(1, np.abs(want))))
        out.append(rec(part, f"slash q={q} vs quadrature", "pass" if err < 1e-12 else "fail", max_rel_err=err))
    return out


def scale_calib():
    """P over 6 keys against quadrature: 1-d boxes from 0.5 to 1e5 scale units out, and d = 3, 10 orthants."""
    part, out = "scale_calib", []
    laws = [LAWS[i] for i in (0, 1, 4, 7, 9, 11, 12, 15, 17, 18)] + [("gh", dict(lam=1.0, chi=1.0, psi=1.5))]
    for mixing, params in laws:
        for a in [0.5, 3.0, 40.0, 1e3, 1e5]:
            for kind in ["half", "interval"]:
                lo, up = (a, np.inf) if kind == "half" else (a, 1.3 * a)
                t = TruncatedNormalScaleMixture.create(np.zeros(1), np.eye(1), np.array([lo]), np.array([up]),
                                                       mixing=mixing, pilot=0, **params)
                ref = mixture_univariate(mixing, params, lo, up)
                zs = [zscore(*t.log_normalizer(jax.random.key(10 + k), 20_000), ref, floor=1e-9)[1] for k in range(6)]
                ok = bool(t.converged) and max(map(abs, zs)) < 5
                out.append(rec(part, f"{mixing} {params} 1-d {kind} at a={a}", "pass" if ok else "fail", ref=ref, z=zs,
                               converged=bool(t.converged)))
        for d in [3, 10]:
            for a in [0.0, 1.0, 5.0, 100.0]:
                t = TruncatedNormalScaleMixture.create(np.zeros(d), 0.5 * np.eye(d) + 0.5, np.full(d, a), np.inf,
                                                       mixing=mixing, pilot=0, **params)
                ref = -math.log(d + 1) if a == 0 else mixture_orthant(mixing, params, d, a)
                zs = [zscore(*t.log_normalizer(jax.random.key(10 + k), 20_000), ref, floor=1e-9)[1] for k in range(4)]
                ok = bool(t.converged) and max(map(abs, zs)) < 5
                out.append(rec(part, f"{mixing} {params} orthant d={d} a={a}", "pass" if ok else "fail", ref=ref, z=zs))
    return out


def scale_grad():
    part, out = "scale_grad", []
    d = 3
    shape = 0.5 * np.ones((d, d)) + 0.5 * np.eye(d)
    for mixing, params, a in [("nig", dict(alpha=1.0, delta=1.0), 1.0), ("nig", dict(alpha=0.3, delta=2.0), 3.0),
                              ("gh", dict(lam=1.0, chi=1.0, psi=1.5), 1.0), ("gh", dict(lam=-2.0, chi=2.0, psi=0.5), 2.0),
                              ("t", dict(df=2.5), 1.0), ("slash", dict(q=1.5), 1.0), ("slash", dict(q=3.0), 5.0)]:
        names = list(params)

        def est(theta, a_, key, names=names, mixing=mixing):
            t = TruncatedNormalScaleMixture.create(np.zeros(d), shape, jnp.full(d, a_), np.inf, mixing=mixing,
                                                   pilot=0, **dict(zip(names, theta)))
            return t.log_normalizer(key, 2**15)[0]

        g = jax.jit(jax.grad(est, argnums=(0, 1)))
        th = jnp.asarray(list(params.values()))
        gs = [g(th, a, jax.random.key(k)) for k in range(4)]
        for i, nm in enumerate(names + ["lower"]):
            vals = np.array([float(gg[0][i]) if i < len(names) else float(gg[1]) for gg in gs])
            h = 1e-4 * max(1.0, abs(params[nm]) if i < len(names) else a)

            def ref(eps, i=i, nm=nm):
                p, aa = dict(params), a
                if i < len(names):
                    p[nm] += eps
                else:
                    aa += eps
                return mixture_orthant(mixing, p, d, aa)

            fd = (ref(h) - ref(-h)) / (2 * h)
            se = vals.std(ddof=1) / 2
            dev = abs(vals.mean() - fd) / max(se, 1e-3 * max(1, abs(fd)))
            out.append(rec(part, f"{mixing} {params} d log P / d {nm}", "pass" if dev < 5 else "fail",
                           est=vals.mean(), se=se, fd=fd, dev=dev))
    return out


def scale_f32():
    """float32 via astype: the t (and GH with psi = 0) far in the tails gives NaN log weights."""
    part, out = "scale_f32", []
    d = 20
    for mixing, params in [("t", dict(df=1.0)), ("gh", dict(lam=-0.5, chi=1.0, psi=0.0)), ("nig", dict(alpha=1.0, delta=1.0)),
                           ("gh", dict(lam=-2.0, chi=2.0, psi=0.5)), ("slash", dict(q=1.0))]:
        for a in [1.0, 10.0]:
            t = TruncatedNormalScaleMixture.create(np.zeros(d), 0.5 * np.eye(d) + 0.5, np.full(d, a), np.inf,
                                                   mixing=mixing, **params)
            t32 = t.astype(jnp.float32)
            _, logw = t32.weighted_sample(jax.random.key(0), 100_000)
            n_nan = int(jnp.isnan(logw).sum())
            lps = [t32.log_normalizer(jax.random.key(k), 10_000) for k in range(4)]
            lp64, rel64 = t.log_normalizer(jax.random.key(0), 10_000)
            est, _ = t32.expectation(jax.random.key(1), lambda x: x[0], 50_000)
            x, info = t32.sample(jax.random.key(2), 5000, return_info=True)
            x = np.asarray(x, np.float64)
            nan_lp = sum(not math.isfinite(float(lp)) for lp, _ in lps)
            ok = n_nan == 0 and nan_lp == 0 and math.isfinite(float(est)) and int(info["bound_violations"]) == 0 and \
                bool(np.all(x >= np.float32(a)))
            out.append(rec(part, f"{mixing} {params} d={d} a={a}", "pass" if ok else "fail", nan_log_weights=n_nan,
                           of=100_000, nan_log_normalizers=nan_lp, of_keys=4, expectation_finite=math.isfinite(float(est)),
                           log_p32=[float(lp) for lp, _ in lps], log_p64=float(lp64), radial_tilt=float(t32.radial_tilt),
                           violations=int(info["bound_violations"])))
    return out


# -------------------------------------------------------------------------------------------------- core MVN/MVT
def core_far():
    part, out = "core_far", []
    for d in [1, 2, 5, 10, 50]:
        for a in [20.0, 30.0, 39.5, 40.5, 60.0, 100.0, 1e3]:
            t = TruncatedMVN.create(np.zeros(d), 0.5 * np.eye(d) + 0.5, np.full(d, a), np.inf)
            ref = orthant_log_prob(d, a, 0.5)
            zs = [zscore(*t.log_normalizer(jax.random.key(k), 20_000), ref)[1] for k in range(4)]
            _, logw = t.weighted_sample(jax.random.key(9), 20_000)
            conv = bool(t.converged)
            f32 = {}
            if conv:
                x, info = t.sample(jax.random.key(5), 2000, return_info=True)
                t32 = t.astype(jnp.float32)
                x32, info32 = t32.sample(jax.random.key(6), 2000, return_info=True)
                x32 = np.asarray(x32, np.float64)
                lp32, _ = t32.log_normalizer(jax.random.key(7), 20_000)
                f32 = dict(violations=int(info["bound_violations"]), f32_violations=int(info32["bound_violations"]),
                           f32_in_bounds=bool(np.all(x32 >= np.float32(a))), f32_nan=bool(np.isnan(x32).any()),
                           f32_log_p_err=float(lp32) - ref, f32_log_p_tol=4 * 6e-8 * abs(ref) + 1e-4)
            ok = max(map(abs, zs)) < 5 and float(jnp.max(logw)) <= 1e-8 * (1 + abs(float(t.log_bound)))
            if conv:
                ok &= f32["violations"] == 0 and f32["f32_violations"] == 0 and f32["f32_in_bounds"] and not f32["f32_nan"]
                ok &= abs(f32["f32_log_p_err"]) < f32["f32_log_p_tol"] + 5 * float(np.max(np.abs(zs))) * 1e-3
            status = "pass" if ok and conv else ("detected" if not conv else "fail")
            out.append(rec(part, f"orthant d={d} a={a}", status, converged=conv, ref=ref, z=zs,
                           max_log_w=float(jnp.max(logw)), **f32))
    return out


def core_corr_large():
    part, out = "core_corr_large", []
    cases = [(d, a, rho) for rho in [0.99, 0.999, 0.9999] for d in [2, 10, 50, 200] for a in [0.0, 1.0, 3.0]]
    cases += [(d, a, rho) for d in [100, 200] for a, rho in [(0.0, 0.5), (1.0, 0.5), (2.0, 0.5), (0.5, 0.9), (-1.0, 0.3)]]
    allz = []
    for d, a, rho in cases:
        t = TruncatedMVN.create(np.zeros(d), (1 - rho) * np.eye(d) + rho, np.full(d, a), np.inf)
        ref = orthant_log_prob(d, a, rho)
        zs = [zscore(*t.log_normalizer(jax.random.key(k), 10_000), ref)[1] for k in range(4)]
        allz += zs
        x, info = t.sample(jax.random.key(5), 2000, return_info=True)
        t32 = t.astype(jnp.float32)
        x32, info32 = t32.sample(jax.random.key(6), 2000, return_info=True)
        x32 = np.asarray(x32, np.float64)
        ok = bool(t.converged) and max(map(abs, zs)) < 5 and int(info["bound_violations"]) == 0 and \
            int(info32["bound_violations"]) == 0 and not np.isnan(x32).any() and bool(np.all(x32 >= np.float32(a)))
        out.append(rec(part, f"orthant d={d} a={a} rho={rho}", "pass" if ok else "fail", ref=ref, z=zs,
                       acceptance=float(info["acceptance_rate"]), f32_violations=int(info32["bound_violations"])))
    allz = np.array(allz)
    out.append(rec(part, "calibration", "pass" if np.mean(np.abs(allz) < 2) > 0.85 else "fail", n=len(allz),
                   frac_within_2=float(np.mean(np.abs(allz) < 2)), max_abs_z=float(np.abs(allz).max())))
    return out


def core_narrow():
    """Correlated boxes with narrow intervals (width 1e-6..1e-14, sd units), against prod(w) phi_N(c) times the
    conditional probability of the other coordinates (TruncatedMVN with 2e5 points, or exact for all-narrow boxes)."""
    part, out = "core_narrow", []
    rng = np.random.default_rng(5)
    for d in [2, 3, 5, 10]:
        for k in sorted({1, max(1, d // 2), d}):
            for lw in [-6, -8, -10, -12, -14]:
                B = rng.standard_normal((d, d))
                cov = B @ B.T / d + 0.3 * np.eye(d)
                loc = 0.3 * rng.standard_normal(d)
                lower = loc + rng.uniform(-1.5, 0.5, d) * np.sqrt(np.diag(cov))
                upper = lower + rng.uniform(1, 2.5, d)
                N = sorted(rng.choice(d, k, replace=False).tolist())
                R = [i for i in range(d) if i not in N]
                for i in N:
                    lower[i] = loc[i] + rng.uniform(-2, 2) * math.sqrt(cov[i, i])
                    upper[i] = lower[i] + 10.0**lw * math.sqrt(cov[i, i])
                c, w = 0.5 * (lower[N] + upper[N]), upper[N] - lower[N]
                ref = float(np.sum(np.log(w)) + st.multivariate_normal(loc[N], cov[np.ix_(N, N)]).logpdf(c))
                relc = 0.0
                if R:
                    S = cov[np.ix_(R, N)] @ np.linalg.inv(cov[np.ix_(N, N)])
                    cond = TruncatedMVN.create(loc[R] + S @ (c - loc[N]), cov[np.ix_(R, R)] - S @ cov[np.ix_(N, R)],
                                               lower[R], upper[R], pilot=0)
                    lpc, relc = cond.log_normalizer(jax.random.key(99), 200_000)
                    ref += float(lpc)
                t = TruncatedMVN.create(loc, cov, lower, upper)
                lp, rel = t.log_normalizer(jax.random.key(0), 20_000)
                act = math.expm1(float(lp) - ref)
                z = act / max(math.hypot(float(rel), float(relc)), 1e-300) if abs(act) > 1e-12 else 0.0
                # the rounding floor of the whitened bounds: eps |bound - loc| / width per narrow coordinate
                floor = float(np.sum(2.2e-16 * (np.abs(lower[N] - loc[N]) + 1) / w))
                _, logw = t.weighted_sample(jax.random.key(7), 20_000)
                excess = float(jnp.max(logw))
                info = {}
                if bool(t.converged):
                    x, info = t.sample(jax.random.key(8), 2000, return_info=True)
                    x = np.asarray(x)
                    info = dict(violations=int(info["bound_violations"]),
                                in_bounds=bool(np.all((x >= lower) & (x <= upper))))
                t32 = t.astype(jnp.float32)
                collapsed = int(np.sum(np.asarray(t32.lower) >= np.asarray(t32.upper)))
                within = abs(act) < 5 * math.hypot(float(rel), float(relc)) + 5 * floor
                if not bool(t.converged):
                    status = "detected" if within else "fail"
                elif within and info.get("in_bounds", True):
                    status = "pass" if info.get("violations", 0) == 0 else "note"  # violations at the rounding floor
                else:
                    status = "fail"
                out.append(rec(part, f"d={d} narrow={k} width=1e{lw}", status, actual=act, rel_err=float(rel), z=z,
                               rounding_floor=floor, max_log_w=excess, converged=bool(t.converged),
                               f32_collapsed_intervals=collapsed, **info))
    # float32 after astype when an interval collapses: what does sample() say?
    d = 3
    t = TruncatedMVN.create(np.zeros(d), 0.5 * np.eye(d) + 0.5, np.array([0.3, -1.0, -1.0]), np.array([0.3 + 1e-9, 1.0, 1.0]))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        x = t.astype(jnp.float32).sample(jax.random.key(0), 100)
    out.append(rec(part, "astype(float32) with an interval narrower than float32 resolution", "note",
                   nan_rows=int(np.isnan(np.asarray(x)).any(1).sum()), warning=str(caught[-1].message)[:120] if caught else ""))
    return out


def core_order_mvt():
    part, out = "core_order_mvt", []
    rng = np.random.default_rng(1)
    for d in [5, 12, 30]:
        B = rng.standard_normal((d, d))
        shape = B @ B.T / d + 0.2 * np.eye(d)
        loc = 0.3 * rng.standard_normal(d)
        lower = loc + rng.uniform(-0.5, 1.5, d)
        upper = lower + rng.uniform(0.5, 3, d)
        upper[rng.random(d) < 0.3] = np.inf
        for cls, kw in [(TruncatedMVN, {}), (TruncatedMVT, dict(df=2.0))]:
            ests = []
            for ordering in ["greedy", "search", rng.permutation(d), rng.permutation(d), np.arange(d)[::-1].copy()]:
                t = cls.create(loc, shape, lower, upper, ordering=ordering, **kw)
                lp, rel = t.log_normalizer(jax.random.key(len(ests)), 50_000)
                ests.append((float(lp), float(rel), bool(t.converged), float(t.log_bound)))
            zs = [(e[0] - ests[0][0]) / math.hypot(e[1], ests[0][1]) for e in ests[1:]]
            ok = max(map(abs, zs)) < 5 and all(e[2] for e in ests) and ests[1][3] <= ests[0][3] + 1e-9
            out.append(rec(part, f"{cls.__name__} d={d}: orderings agree", "pass" if ok else "fail", z_vs_greedy=zs))
    for df in [1.0, 1.5, 3.0, 30.0]:
        for d in [1, 2, 5, 20]:
            for a in [0.0, 1.0, 5.0, 30.0, 1e4]:
                t = TruncatedMVT.create(np.zeros(d), 0.5 * np.eye(d) + 0.5, np.full(d, a), np.inf, df=df)
                ref = -math.log(d + 1) if a == 0 else t_orthant(d, a, df)
                zs = [zscore(*t.log_normalizer(jax.random.key(k), 20_000), ref)[1] for k in range(3)]
                x, info = t.sample(jax.random.key(4), 2000, return_info=True)
                ok = bool(t.converged) and max(map(abs, zs)) < 5 and int(info["bound_violations"]) == 0
                out.append(rec(part, f"MVT orthant df={df} d={d} a={a}", "pass" if ok else "fail", ref=ref, z=zs))
    for d, a, df in [(1, 1.0, 1.0), (3, 1.0, 1.0), (5, 1.0, 3.0), (5, 2.0, 30.0), (3, 20.0, 4.0)]:
        def log_p(nu, d=d, a=a):
            t = TruncatedMVT.create(np.zeros(d), 0.5 * np.eye(d) + 0.5, np.full(d, a), np.inf, df=nu, pilot=0)
            return t.log_normalizer(jax.random.key(0), 2**16)[0]

        g = float(jax.grad(log_p)(df))
        h = 1e-4 * df
        fd = (t_orthant(d, a, df + h) - t_orthant(d, a, df - h)) / (2 * h)
        out.append(rec(part, f"MVT d log P / d df (d={d}, a={a}, df={df})", "pass" if abs(g - fd) < 3e-3 * max(1, abs(fd))
                       else "fail", grad=g, fd=fd))
    # large df against the normal, and float32 with very large df
    rng = np.random.default_rng(0)
    d = 5
    B = rng.standard_normal((d, d))
    shape = B @ B.T / d + 0.3 * np.eye(d)
    loc = 0.3 * rng.standard_normal(d)
    lower = loc + rng.uniform(-1, 1, d)
    upper = lower + rng.uniform(0.5, 2, d)
    lpn, reln = TruncatedMVN.create(loc, shape, lower, upper).log_normalizer(jax.random.key(0), 50_000)
    for df in [1e6, 1e9, 1e12, 1e15]:
        t = TruncatedMVT.create(loc, shape, lower, upper, df=df)
        lp, rel = t.log_normalizer(jax.random.key(1), 50_000)
        z64 = (float(lp) - float(lpn)) / math.hypot(float(rel), float(reln))
        t32 = t.astype(jnp.float32)
        _, info32 = t32.sample(jax.random.key(2), 20_000, return_info=True)
        _, lw32 = t32.weighted_sample(jax.random.key(3), 100_000)
        lp32, rel32 = t32.log_normalizer(jax.random.key(1), 50_000)
        err32 = float(lp32) - float(lpn)
        ok = abs(z64) < 5 and int(info32["bound_violations"]) == 0 and abs(err32) < 5 * float(rel32) + 1e-5
        status = "pass" if ok else ("detected" if abs(z64) < 5 and int(info32["bound_violations"]) > 0 and abs(err32) <
                                    5 * float(rel32) + 1e-5 else "fail")
        out.append(rec(part, f"MVT df={df:g} vs MVN; float32", status, z64_vs_mvn=z64,
                       f32_violations=int(info32["bound_violations"]), f32_max_log_w=float(jnp.max(lw32)),
                       f32_log_p_minus_mvn=err32, f32_rel_err=float(rel32)))
    return out


def gpu_f32():
    """float32 (astype) on the default device: core far tails / correlated / d = 200, ellipsoids, scale mixtures."""
    part, out = "gpu_f32", []
    dev = str(jax.devices()[0])
    for d, a, rho in [(2, 39.5, 0.5), (10, 40.5, 0.5), (50, 100.0, 0.5), (200, 0.0, 0.999), (200, 1.0, 0.99),
                      (200, 2.0, 0.5)]:
        t = TruncatedMVN.create(np.zeros(d), (1 - rho) * np.eye(d) + rho, np.full(d, a), np.inf)
        ref = orthant_log_prob(d, a, rho)
        t32 = t.astype(jnp.float32)
        x, info = t32.sample(jax.random.key(1), 10_000, return_info=True)
        x = np.asarray(x, np.float64)
        lp, rel = t32.log_normalizer(jax.random.key(2), 10_000)
        ok = int(info["bound_violations"]) == 0 and not np.isnan(x).any() and bool(np.all(x >= np.float32(a)))
        out.append(rec(part, f"{dev} MVN orthant d={d} a={a} rho={rho}", "pass" if ok else "fail",
                       violations=int(info["bound_violations"]), err=math.expm1(float(lp) - ref), rel=float(rel)))
    for d in [2, 10, 100]:
        r = math.sqrt(st.chi2.ppf(1e-20, d))
        t = EllipsoidTruncatedMVN.create(np.zeros(d), np.eye(d), np.zeros(d), r).astype(jnp.float32)
        x, info = t.sample(jax.random.key(1), 5000, return_info=True)
        q = np.sum(np.asarray(x, np.float64) ** 2, axis=1) / r**2
        out.append(rec(part, f"{dev} ellipsoid ball d={d} P=1e-20", "pass" if int(info["bound_violations"]) == 0 and
                       q.max() <= 1 + 1e-4 else "fail", violations=int(info["bound_violations"]), max_q=float(q.max())))
    d = 20
    t = TruncatedNormalScaleMixture.create(np.zeros(d), 0.5 * np.eye(d) + 0.5, np.full(d, 10.0), np.inf, mixing="t",
                                           df=1.0).astype(jnp.float32)
    _, logw = t.weighted_sample(jax.random.key(0), 100_000)
    out.append(rec(part, f"{dev} scale mixture t df=1 d=20 a=10 float32", "pass" if not bool(jnp.isnan(logw).any())
                   else "fail", nan_log_weights=int(jnp.isnan(logw).sum())))
    return out


PARTS = dict(ell_random=ell_random, ell_offmean=ell_offmean, ell_tiny1d=ell_tiny1d, ell_structure=ell_structure,
             ell_ks_density=ell_ks_density, ell_grad=ell_grad, ell_f32=ell_f32, scale_naive=scale_naive,
             scale_invalid=scale_invalid, scale_density=scale_density, scale_calib=scale_calib, scale_grad=scale_grad,
             scale_f32=scale_f32, core_far=core_far, core_corr_large=core_corr_large, core_narrow=core_narrow,
             core_order_mvt=core_order_mvt, gpu_f32=gpu_f32)
DEFAULT = [p for p in PARTS if p != "gpu_f32"]


def main(parts):
    parts = parts or DEFAULT
    records, meta = [], {}
    root = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True,
                                text=True).stdout.strip()
    except OSError:
        commit = None
    for p in parts:
        t0 = time.time()
        new = PARTS[p]()
        records += new
        meta[p] = dict(seconds=time.time() - t0, commit=commit, tiltax_file=tiltax.__file__,
                       device=str(jax.devices()[0]),
                       counts={s: sum(r["status"] == s for r in new) for s in ("pass", "fail", "detected", "note")})
        print(f"== {p}: {meta[p]['counts']} in {meta[p]['seconds']:.0f} s", flush=True)
    if (RESULTS / f"{NAME}.json").exists():  # merged at the end, so that parts can run in parallel processes
        old = load(NAME)
        records = [r for r in old["records"] if r["part"] not in parts] + records
        meta = {**{k: v for k, v in old["meta"].items() if k not in parts}, **meta}
    save(NAME, records, **meta)


if __name__ == "__main__":
    main(sys.argv[1:])
