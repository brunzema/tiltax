"""Adversarial checks of the selection, linear-constraint and model classes against independent references.

`UnifiedSkewNormal` and `UnifiedSkewT` (optionally truncated) against naive selection of a jointly normal or t vector
and against closed forms (Azzalini's densities, Phi_m(gamma; Gamma) from SciPy); `LinearTruncatedMVN` and
`LinearTruncatedMVT` (also with more rows than dimensions, rows checked by rejection, `rows=`, dependent rows) against
naive rejection and SciPy box probabilities of A X; the `tiltax.models` helpers against SciPy, quadrature and naive
Monte Carlo. Also gradients against finite differences, `jit`/`vmap` against eager calls, float32 via `astype`, the
calibration of the error bars, and edge cases (Delta at its feasibility limit, nearly singular Gamma, large and unit
df, tiny probabilities across orderings, zero rows, scalar bounds). Each record has `section`, `check`, `passed` and
the numbers behind it; z-scores are (estimate - reference) / combined standard error.

    python -m benchmarks.checks.stress_skew_linear_models               # all sections (~30 min on 4 x86 cores)
    python -m benchmarks.checks.stress_skew_linear_models sun           # one section, to its own file
    python -m benchmarks.checks.stress_skew_linear_models merge         # combine the sections' files

The section `float32` runs on the default device and is meant for a GPU (where float32 matmuls may use TF32); the
section `findings` isolates the problems this benchmark found, so it fails until they are fixed.
"""

import itertools
import sys
import time
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import scipy.integrate as si
import scipy.stats as st
from scipy.special import log_ndtr

jax.config.update("jax_enable_x64", True)
from benchmarks.common import save
from tiltax import (
    LinearTruncatedMVN,
    LinearTruncatedMVT,
    NotPositiveDefiniteError,
    UnifiedSkewNormal,
    UnifiedSkewT,
    mvn_box_log_prob,
    mvt_box_log_prob,
    reduce_constraints,
)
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

RECORDS = []
P_KS = 2e-5  # per-test threshold of the KS p-values; their uniformity is checked over all tests at the end
Z_MAX = 6.0  # per-test threshold of z-scores: error bars from 12 lattice shifts are t-distributed with 11 dof


def record(section, check, passed, **numbers):
    r = dict(section=section, check=check, passed=bool(passed), **{k: _plain(v) for k, v in numbers.items()})
    RECORDS.append(r)
    if not r["passed"]:
        print("FAIL", r, flush=True)
    return r


def _plain(v):
    if isinstance(v, (np.ndarray, jax.Array)):
        v = np.asarray(v)
        return v.item() if v.ndim == 0 else v.tolist()
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return v.item()
    return v


# ------------------------------------------------------------------------------------------------------- references


def mvn_box(loc, cov, lower, upper, seed=0):
    """P(lower <= Y <= upper) for Y ~ N(loc, cov) by SciPy (Genz), with tight tolerances."""
    lower, upper = np.broadcast_to(lower, loc.shape), np.broadcast_to(upper, loc.shape)
    if loc.size == 1:
        s = np.sqrt(cov[0, 0])
        return st.norm.cdf((upper[0] - loc[0]) / s) - st.norm.cdf((lower[0] - loc[0]) / s)
    return st.multivariate_normal.cdf(upper, loc, cov, lower_limit=lower, abseps=1e-9, releps=1e-6,
                                      maxpts=400_000 * loc.size, rng=np.random.default_rng(seed))


def mvt_box(loc, shape, df, lower, upper, seed=0):
    """P(lower <= Y <= upper) for Y ~ t_df(loc, shape) by SciPy (relative accuracy about 1e-5)."""
    lower, upper = np.broadcast_to(lower, loc.shape), np.broadcast_to(upper, loc.shape)
    if loc.size == 1:
        s = np.sqrt(shape[0, 0])
        return st.t.cdf((upper[0] - loc[0]) / s, df) - st.t.cdf((lower[0] - loc[0]) / s, df)
    return st.multivariate_t.cdf(upper, loc, shape, df=df, lower_limit=lower, maxpts=400_000 * loc.size,
                                 random_state=np.random.default_rng(seed))


def draw_joint(rng, loc, cov, size, df=None):
    z = rng.multivariate_normal(np.zeros(len(loc)), cov, size=size, method="eigh")
    if df is not None:
        z *= np.sqrt(df / rng.chisquare(df, size=size))[:, None]
    return loc + z


def naive_accept(rng, loc, cov, keep, want, df=None, max_draws=4_000_000, chunk=500_000):
    """Draws of N(loc, cov) (or t_df) until `want` satisfy keep(w): (accepted, number drawn)."""
    out, drawn, count = [], 0, 0
    while count < want and drawn < max_draws:
        w = draw_joint(rng, loc, cov, chunk, df)
        ok = keep(w)
        out.append(w[ok])
        drawn, count = drawn + chunk, count + int(ok.sum())
    return np.concatenate(out), drawn


def ks_min(x, ref, rng, extra=2):
    """The smallest two-sample KS p-value over the coordinates and `extra` random directions, and all of them."""
    d = x.shape[1]
    dirs = [*np.eye(d), *rng.standard_normal((extra, d))] if d > 1 else [np.ones(1)]
    ps = [st.ks_2samp(x @ v, ref @ v).pvalue for v in dirs]
    return min(ps), ps


def random_spd(rng, d, spread=1.0, ridge=0.3):
    B = rng.standard_normal((d, d))
    S = B @ B.T / d + ridge * np.eye(d)
    s = np.exp(spread * rng.uniform(-0.5, 0.5, d))
    return S * np.outer(s, s)


ALL_KS = []  # every KS p-value, for the uniformity check
Z_LOGNORM = []  # z-scores of every probability estimate against a reference, for the calibration check


# --------------------------------------------------------------------------------------- 1. SUN / SUT vs selection


def sun_problem(rng, d, m, truncate):
    joint = random_spd(rng, m + d)
    Gamma, cross, cov = joint[:m, :m], joint[m:, :m], joint[m:, m:]
    Delta = cross / np.sqrt(np.diag(cov))[:, None]
    loc = 0.5 * rng.standard_normal(d)
    gamma = 0.7 * rng.standard_normal(m)
    lower, upper = np.full(d, -np.inf), np.full(d, np.inf)
    if truncate:
        sd = np.sqrt(np.diag(cov))
        for i in np.flatnonzero(rng.random(d) < 0.6):
            kind = rng.integers(3)
            lo = loc[i] + sd[i] * rng.uniform(-1.5, 0.3)
            if kind != 1:
                lower[i] = lo
            if kind != 0:
                upper[i] = lo + sd[i] * rng.uniform(0.8, 3.0)
    return joint, Gamma, cov, Delta, loc, gamma, lower, upper


def selection_mask(m, gamma, lower, upper):
    return lambda w: np.all(w[:, :m] + gamma > 0, 1) & np.all((w[:, m:] >= lower) & (w[:, m:] <= upper), 1)


def sun_selection_log_density(x, loc, cov, Gamma, cross, gamma, df, key_seed=0):
    """log f_X0(x) + log P(U + gamma > 0 | X0 = x) by NumPy and SciPy (one point)."""
    d, m = len(loc), len(gamma)
    Bm = np.linalg.solve(cov, cross).T
    cc = Gamma - Bm @ cross
    mean_u = Bm @ (x - loc)
    if df is None:
        log_f = st.multivariate_normal(loc, cov).logpdf(x)
        p = mvn_box(-mean_u, cc, -np.inf, gamma, key_seed)  # P(U > -gamma) = P(-U < gamma), -U ~ N(-mean_u, cc)
    else:
        q = (x - loc) @ np.linalg.solve(cov, x - loc)
        log_f = st.multivariate_t(loc, cov, df=df).logpdf(x)
        p = mvt_box(-mean_u, (df + q) / (df + d) * cc, df + d, -np.inf, gamma, key_seed)
    return log_f + np.log(p)


def check_sun_selection(num=48, start=0):
    """SUN and SUT, m = 1..4, d = 1..8, with and without truncation: samples, P, E[X] and log_prob."""
    for case in range(start, start + num):
        rng = np.random.default_rng(1000 + case)
        m, d = 1 + case % 4, int(rng.integers(1, 9))
        truncate = bool(case // 4 % 2)
        df = [None, None, 1.0, 3.0, 8.0, None][case % 6]
        family = "SUN" if df is None else "SUT"
        for _ in range(20):  # a problem whose selection is not too rare for naive rejection
            joint, Gamma, cov, Delta, loc, gamma, lower, upper = sun_problem(rng, d, m, truncate)
            mu = np.r_[np.zeros(m), loc]
            w = draw_joint(rng, mu, joint, 20_000, df)
            if selection_mask(m, gamma, lower, upper)(w).mean() > 0.01:
                break
        keep = selection_mask(m, gamma, lower, upper)
        acc, drawn = naive_accept(rng, mu, joint, keep, 20_000, df)
        p_naive = len(acc) / drawn
        ref = acc[:, m:]
        kw = dict(lower=lower, upper=upper)
        t0 = time.perf_counter()
        dist = (UnifiedSkewNormal.create(loc, cov, Delta, gamma, Gamma, **kw) if df is None else
                UnifiedSkewT.create(loc, cov, Delta, gamma, Gamma, df=df, **kw))
        n = min(len(ref), 20_000)
        x, info = dist.sample(jax.random.key(case), n, return_info=True)
        x = np.asarray(x)
        p_ks, ps = ks_min(x, ref[:n], rng)
        ALL_KS.extend(ps)
        strict = int((~np.all((x >= lower) & (x <= upper), 1)).sum())
        record("sun", f"{family} samples vs naive selection", p_ks > P_KS and strict == 0 and bool(dist.converged)
               and int(info["bound_violations"]) == 0 and np.isfinite(x).all(), case=case, m=m, d=d, df=df,
               truncated=truncate, p_naive=p_naive, ks_min=p_ks, outside_bounds=strict,
               bound_violations=info["bound_violations"], converged=dist.converged,
               time=time.perf_counter() - t0)

        # P against SciPy (normal) or the naive fraction (t, also checked against SciPy without truncation)
        log_p, rel = (float(a) for a in dist.log_normalizer(jax.random.key(10_000 + case), 20_000))
        if df is None:
            p_ref = mvn_box(mu, joint, np.r_[-gamma, lower], np.r_[np.full(m, np.inf), upper])
            se_ref = 1e-6 * p_ref
        elif not truncate:
            p_ref = mvt_box(np.zeros(m), Gamma, df, -np.inf, gamma)  # P(U > -gamma) = P(-U < gamma)
            se_ref = 3e-5 * p_ref
        else:
            p_ref, se_ref = p_naive, np.sqrt(p_naive * (1 - p_naive) / drawn)
        z = (np.exp(log_p) - p_ref) / np.hypot(se_ref, np.exp(log_p) * rel)
        Z_LOGNORM.append(z)
        record("sun", f"{family} log_normalizer vs reference", abs(z) < Z_MAX, case=case, m=m, d=d, df=df,
               truncated=truncate, log_p=log_p, rel_err=rel, log_p_ref=np.log(p_ref), z=z)

        est, se = dist.expectation(jax.random.key(20_000 + case), lambda v: v, 20_000)
        diff = (np.asarray(est) - ref.mean(0)) / np.hypot(np.asarray(se), ref.std(0) / np.sqrt(len(ref)))
        record("sun", f"{family} expectation vs naive mean", np.abs(diff).max() < Z_MAX, case=case, m=m, d=d, df=df,
               truncated=truncate, max_abs_z=np.abs(diff).max())

        # log_prob at accepted naive draws against NumPy/SciPy (m > 1: the per-point orthant estimate)
        pts = ref[:4]
        lp_tilt = np.asarray(dist.log_prob(pts, log_p, key=jax.random.key(7), n=20_000) if m > 1 else
                             dist.log_prob(pts, log_p))
        cross = joint[m:, :m]
        lp_ref = np.array([sun_selection_log_density(p, loc, cov, Gamma, cross, gamma, df) for p in pts]) - log_p
        err = np.abs(lp_tilt - lp_ref).max()
        record("sun", f"{family} log_prob vs closed form", err < (1e-7 if m == 1 else 0.01), case=case, m=m, d=d,
               df=df, truncated=truncate, max_abs_err=err)



# ------------------------------------------------------------------------------------------ 2. linear constraints


def linear_problem(rng, d, m, width=(0.8, 3.0)):
    cov = random_spd(rng, d)
    loc = 0.4 * rng.standard_normal(d)
    A = rng.standard_normal((m, d))
    mu, sd = A @ loc, np.sqrt(np.einsum("ij,jk,ik->i", A, cov, A))
    lower = mu + sd * rng.uniform(-1.5, 0.5, m)
    upper = lower + sd * rng.uniform(*width, m)
    side = rng.random(m)
    lower[side < 0.25], upper[side > 0.75] = -np.inf, np.inf
    return loc, cov, A, lower, upper


def rows_hold(x, A, lower, upper, slack=0.0):
    ax = x @ A.T
    tol = slack * (1.0 + np.abs(x) @ np.abs(A).T)
    return np.all((ax >= lower - tol) & (ax <= upper + tol), axis=1)


def check_linear(num=40, start=0):
    """LinearTruncatedMVN/MVT with m <= d (all rows tilted) and m > d (rows checked by rejection), one-sided rows."""
    for case in range(start, start + num):
        rng = np.random.default_rng(2000 + case)
        df = [None, 3.0, None, 1.0, None, 10.0][case % 6]
        family = "MVN" if df is None else "MVT"
        d = int(rng.integers(2, 9))
        over = case % 4 == 3  # more rows than dimensions
        m = d + int(rng.integers(1, 5)) if over else int(rng.integers(1, d + 1))
        for _ in range(30):
            loc, cov, A, lower, upper = linear_problem(rng, d, m, (1.5, 4.0) if over else (0.8, 3.0))
            if rows_hold(draw_joint(rng, loc, cov, 20_000, df), A, lower, upper).mean() > 0.01:
                break
        acc, drawn = naive_accept(rng, loc, cov, lambda w: rows_hold(w, A, lower, upper), 20_000, df)
        p_naive = len(acc) / drawn
        t0 = time.perf_counter()
        lin = (LinearTruncatedMVN.create(loc, cov, A, lower, upper) if df is None else
               LinearTruncatedMVT.create(loc, cov, A, lower, upper, df=df))
        n = min(len(acc), 20_000)
        x, info = lin.sample(jax.random.key(case), n, return_info=True)
        x = np.asarray(x)
        p_ks, ps = ks_min(x, acc[:n], rng)
        ALL_KS.extend(ps)
        loose = int((~rows_hold(x, A, lower, upper, 1e-12)).sum())
        strict = int((~rows_hold(x, A, lower, upper)).sum())
        extra = lin.extra_A.shape[0]
        record("linear", f"{family} samples vs naive rejection", p_ks > P_KS and loose == 0 and bool(lin.converged)
               and np.isfinite(x).all() and int(info["bound_violations"]) == 0, case=case, d=d, m=m, df=df,
               rejected_rows=extra, p_naive=p_naive, ks_min=p_ks, rows_violated=loose, rows_violated_strict=strict,
               bound_violations=info["bound_violations"], time=time.perf_counter() - t0)

        log_p, rel = (float(a) for a in lin.log_normalizer(jax.random.key(10_000 + case), 20_000))
        if extra:
            p_ref, se_ref = p_naive, np.sqrt(p_naive * (1 - p_naive) / drawn)
            p_tilted = float(np.exp(lin.projected.log_normalizer(jax.random.key(1), 20_000)[0]))
            ea = float(info["extra_acceptance"])
            se_ea = np.sqrt(ea * (1 - ea) / max(n / max(ea, 1e-3), 1)) + se_ref / p_tilted
            z_ea = (ea - p_naive / p_tilted) / se_ea
            record("linear", f"{family} extra_acceptance vs naive", abs(z_ea) < Z_MAX, case=case, d=d, m=m, df=df,
                   extra_acceptance=ea, naive_ratio=p_naive / p_tilted, z=z_ea)
        elif df is None:
            p_ref = mvn_box(A @ loc, A @ cov @ A.T, lower, upper)
            se_ref = 1e-6 * p_ref
        else:
            p_ref = mvt_box(A @ loc, A @ cov @ A.T, df, lower, upper)
            se_ref = 3e-5 * p_ref
        z = (np.exp(log_p) - p_ref) / np.hypot(se_ref, np.exp(log_p) * rel)
        Z_LOGNORM.append(z)
        record("linear", f"{family} log_normalizer vs reference", abs(z) < Z_MAX, case=case, d=d, m=m, df=df,
               rejected_rows=extra, log_p=log_p, rel_err=rel, log_p_ref=np.log(p_ref), z=z)

        est, se = lin.expectation(jax.random.key(20_000 + case), lambda v: v, 20_000)
        zz = (np.asarray(est) - acc.mean(0)) / np.hypot(np.asarray(se), acc.std(0) / np.sqrt(len(acc)))
        record("linear", f"{family} expectation vs naive mean", np.abs(zz).max() < Z_MAX, case=case, d=d, m=m, df=df,
               rejected_rows=extra, max_abs_z=np.abs(zz).max())

        pts = acc[:5]
        ref_lp = (st.multivariate_normal(loc, cov).logpdf(pts) if df is None else
                  st.multivariate_t(loc, cov, df=df).logpdf(pts)) - log_p
        err = np.abs(np.asarray(lin.log_prob(pts, log_p)) - ref_lp).max()
        record("linear", f"{family} log_prob vs SciPy", err < 1e-9, case=case, d=d, m=m, df=df, max_abs_err=err)



# ------------------------------------------------------------------------------------------------------ 3. gradients


def bivariate_box(mu, S, lower, upper, df=None):
    """P(lower <= Y <= upper) for a bivariate normal or t by 1-d quadrature over Y_1 of the conditional of Y_2."""
    s11, s21, s22 = S[0, 0], S[1, 0], S[1, 1]
    c = s22 - s21**2 / s11

    def f(y1):
        m2 = mu[1] + s21 / s11 * (y1 - mu[0])
        if df is None:
            dens, sc, cdf = st.norm.pdf(y1, mu[0], np.sqrt(s11)), np.sqrt(c), st.norm.cdf
        else:
            dens = st.t.pdf((y1 - mu[0]) / np.sqrt(s11), df) / np.sqrt(s11)
            sc = np.sqrt((df + (y1 - mu[0]) ** 2 / s11) / (df + 1) * c)
            cdf = lambda z: st.t.cdf(z, df + 1)
        return dens * (cdf((upper[1] - m2) / sc) - cdf((lower[1] - m2) / sc))

    return si.quad(f, lower[0], upper[0], epsabs=1e-14, epsrel=1e-12, limit=500)[0]


def grad_stats(f, x0, keys=8):
    """Mean and standard error of jax.grad(f)(x0, key) over independent keys."""
    gs = np.array([np.asarray(jax.grad(f)(jnp.asarray(x0), jax.random.key(k))) for k in range(keys)])
    return gs.mean(0), gs.std(0, ddof=1) / np.sqrt(keys)


def central_difference(fun, x0, h=1e-4, where=None):
    x0 = np.asarray(x0, float)
    out = np.zeros(x0.size)
    for i in range(x0.size):
        if where is not None and not where.ravel()[i]:
            continue
        e = np.zeros(x0.size)
        e[i] = h
        out[i] = (fun((x0.ravel() + e).reshape(x0.shape)) - fun((x0.ravel() - e).reshape(x0.shape))) / (2 * h)
    return out.reshape(x0.shape)


def compare_gradient(section, check, g, se, ref, **numbers):
    g, se, ref = (np.asarray(a, float) for a in (g, se, ref))
    err = np.abs(g - ref)
    ok = np.all(err <= 6 * se + 2e-4 * np.abs(ref) + 1e-5)
    record(section, check, ok, max_abs_err=err.max(), max_z=np.max(err / se) if np.all(se > 0) else None,
           grad=g.ravel(), reference=ref.ravel(), **numbers)


def check_gradients():
    """Gradients of log P (SUN/SUT, linear MVN/MVT) and of log densities against central differences of references."""
    n = 20_000
    # SUN truncated (m = 2, d = 3): gamma, loc, Delta, lower vs SciPy's box probability of (U, X0) in 5 dimensions
    for seed in (5, 6):
        rng = np.random.default_rng(seed)
        m, d = 2, 3
        joint, Gamma, cov, Delta, loc, gamma, lower, upper = sun_problem(rng, d, m, True)
        lower[0], upper[0] = loc[0] - 0.5, loc[0] + 1.0

        def exact(gamma=gamma, loc=loc, Delta=Delta, lower=lower):
            cross = np.sqrt(np.diag(cov))[:, None] * Delta
            J = np.block([[Gamma, cross.T], [cross, cov]])
            return np.log(mvn_box(np.r_[np.zeros(m), loc], J, np.r_[-gamma, lower], np.r_[np.full(m, np.inf), upper],
                                  seed=3))

        args = dict(gamma=gamma, loc=loc, Delta=Delta, lower=lower)
        for name, x0 in args.items():
            def f(v, k, name=name):
                a = dict(args, **{name: v})
                return UnifiedSkewNormal.create(a["loc"], cov, a["Delta"], a["gamma"], Gamma, lower=a["lower"],
                                                upper=upper, pilot=0).log_normalizer(k, n)[0]
            g, se = grad_stats(f, x0)
            ref = central_difference(lambda v, name=name: exact(**{name: v}), x0,
                                     where=np.isfinite(lower) if name == "lower" else None)
            compare_gradient("gradients", f"SUN log P wrt {name} (truncated)", g, se, ref, seed=seed)

    # SUN without truncation: log P = log Phi_m(gamma; Gamma) does not depend on Delta or loc
    rng = np.random.default_rng(7)
    joint, Gamma, cov, Delta, loc, gamma, lower, upper = sun_problem(rng, 4, 3, False)
    gD = jax.grad(lambda D: UnifiedSkewNormal.create(loc, cov, D, gamma, Gamma, pilot=0).log_normalizer(
        jax.random.key(0), n)[0])(jnp.asarray(Delta))
    g, se = grad_stats(lambda v, k: UnifiedSkewNormal.create(loc, cov, Delta, v, Gamma, pilot=0).log_normalizer(k, n)[0],
                       gamma)
    ref = central_difference(lambda v: np.log(mvn_box(np.zeros(3), Gamma, -np.inf, v, seed=3)), gamma)
    compare_gradient("gradients", "SUN log Phi_m(gamma; Gamma) wrt gamma (m = 3)", g, se, ref)
    record("gradients", "SUN log P wrt Delta is 0 without truncation", np.abs(np.asarray(gD)).max() < 1e-12,
           max_abs=np.abs(np.asarray(gD)).max())

    # SUT, m = 1, d = 1, truncated: gamma, loc, Delta, df vs quadrature of the bivariate t box of (U, X0)
    loc1, cov1, Delta1, gamma1, Gamma1, lo1, up1, df1 = np.array([0.3]), np.array([[1.7]]), np.array([[0.6]]), \
        np.array([-0.4]), np.array([[1.3]]), np.array([-0.8]), np.array([1.9]), 4.5

    def sut_exact(gamma=gamma1, loc=loc1, Delta=Delta1, df=df1):
        cross = np.sqrt(cov1[0, 0]) * Delta[0, 0]
        J = np.array([[Gamma1[0, 0], cross], [cross, cov1[0, 0]]])
        return np.log(bivariate_box(np.r_[0.0, loc], J, np.r_[-gamma[0], lo1], np.r_[np.inf, up1], df=df))

    args = dict(gamma=gamma1, loc=loc1, Delta=Delta1, df=np.asarray(df1))
    for name, x0 in args.items():
        def f(v, k, name=name):
            a = dict(args, **{name: v})
            return UnifiedSkewT.create(a["loc"], cov1, a["Delta"], a["gamma"], Gamma1, df=a["df"], lower=lo1, upper=up1,
                                       pilot=0).log_normalizer(k, n)[0]
        g, se = grad_stats(f, x0)
        ref = central_difference(lambda v, name=name: sut_exact(**{name: v}), x0, h=1e-5)
        compare_gradient("gradients", f"SUT log P wrt {name} (truncated, m = d = 1)", g, se, ref)

    # Linear MVN (all rows tilted, m = 3, d = 5): loc and cov vs SciPy's box probability of A X
    rng = np.random.default_rng(8)
    loc, cov, A, lower, upper = linear_problem(rng, 5, 3)
    exact = lambda loc=loc, cov=cov: np.log(mvn_box(A @ loc, A @ cov @ A.T, lower, upper, seed=3))
    g, se = grad_stats(lambda v, k: LinearTruncatedMVN.create(v, cov, A, lower, upper, pilot=0).log_normalizer(k, n)[0],
                       loc)
    compare_gradient("gradients", "LinearMVN log P wrt loc", g, se, central_difference(lambda v: exact(loc=v), loc))
    g, se = grad_stats(lambda v, k: LinearTruncatedMVN.create(loc, v, A, lower, upper, pilot=0).log_normalizer(k, n)[0],
                       cov)
    ref = central_difference(lambda v: exact(cov=0.5 * (v + v.T)), cov)
    compare_gradient("gradients", "LinearMVN log P wrt cov", g, se, ref)

    # Linear MVT (m = 2, d = 4): loc, shape and df vs quadrature of the bivariate t of A X
    rng = np.random.default_rng(9)
    loc, cov, A, lower, upper = linear_problem(rng, 4, 2)
    exact = lambda loc=loc, cov=cov, df=3.5: np.log(bivariate_box(A @ loc, A @ cov @ A.T, lower, upper, df=df))
    for name, x0 in dict(loc=loc, cov=cov, df=np.asarray(3.5)).items():
        def f(v, k, name=name):
            a = dict(dict(loc=loc, cov=cov, df=3.5), **{name: v})
            return LinearTruncatedMVT.create(a["loc"], a["cov"], A, lower, upper, df=a["df"], pilot=0).log_normalizer(
                k, n)[0]
        g, se = grad_stats(f, x0)
        ref = central_difference(lambda v, name=name: exact(**{name: 0.5 * (v + v.T) if name == "cov" else v}), x0,
                                 h=1e-5)
        compare_gradient("gradients", f"LinearMVT log P wrt {name}", g, se, ref)

    # log densities (m = 1, deterministic) wrt x and the parameters
    rng = np.random.default_rng(10)
    joint, Gamma, cov, Delta, loc, gamma, lower, upper = sun_problem(rng, 3, 1, False)
    x = loc + 0.5 * rng.standard_normal((2, 3))
    for family, make in (("SUN", lambda D, l: UnifiedSkewNormal.create(l, cov, D, gamma, Gamma)),
                         ("SUT", lambda D, l: UnifiedSkewT.create(l, cov, D, gamma, Gamma, df=3.0))):
        for name, x0 in (("x", x), ("Delta", Delta), ("loc", loc)):
            def lp(v, name=name):
                D, l, pts = (v if name == "Delta" else Delta), (v if name == "loc" else loc), (v if name == "x" else x)
                return make(D, l).log_prob(pts, 0.0).sum()
            g = np.asarray(jax.grad(lp)(jnp.asarray(x0)))
            ref = central_difference(lambda v: float(lp(jnp.asarray(v))), x0, h=1e-6)
            compare_gradient("gradients", f"{family} log_prob (m = 1) wrt {name}", g, np.zeros_like(g), ref)



# ---------------------------------------------------------------------------------------------------------- 4. models


def random_corr(rng, d):
    S = random_spd(rng, d)
    s = np.sqrt(np.diag(S))
    return S / np.outer(s, s)


def chi2_pvalue(counts, probs):
    """Pearson's test of observed counts against the estimated cell probabilities (cells with expected count >= 5)."""
    expected = probs / probs.sum() * counts.sum()
    big = expected >= 5
    stat = np.sum((counts[big] - expected[big]) ** 2 / expected[big]) + (
        (counts[~big].sum() - expected[~big].sum()) ** 2 / max(expected[~big].sum(), 1e-12) if (~big).any() else 0.0)
    return st.chi2.sf(stat, big.sum() - (0 if (~big).any() else 1))


def check_models():
    n = 20_000
    # multivariate probit vs SciPy, d = 2..8
    for case in range(12):
        rng = np.random.default_rng(3000 + case)
        d = 2 + case % 7
        R, mu, y = random_corr(rng, d), 0.6 * rng.standard_normal(d), rng.integers(0, 2, d)
        log_p, rel = (float(a) for a in mvn_box_log_prob(jax.random.key(case), mu, R, *probit_bounds(y), n))
        s = 2.0 * y - 1.0
        ref = mvn_box(-s * mu, R * np.outer(s, s), -np.inf, np.zeros(d))
        z = (np.exp(log_p) - ref) / np.hypot(1e-6 * ref, np.exp(log_p) * rel)
        Z_LOGNORM.append(z)
        record("models", "probit likelihood vs SciPy", abs(z) < Z_MAX, d=d, log_p=log_p, log_p_ref=np.log(ref), z=z)

    # ordinal probit: every cell of two outcomes with 4 categories sums to 1 and matches quadrature
    rng = np.random.default_rng(3100)
    cut = np.sort(rng.normal(0, 1, (2, 3)), axis=1)
    mu, R = 0.4 * rng.standard_normal(2), random_corr(rng, 2)
    ys = np.array(list(itertools.product(range(4), repeat=2)))
    lo, up = (np.asarray(a) for a in ordinal_bounds(ys, cut))
    out = [mvn_box_log_prob(jax.random.key(i), mu, R, lo[i], up[i], n) for i in range(len(ys))]
    p, rel = np.exp([float(a) for a, _ in out]), np.array([float(b) for _, b in out])
    ref = np.array([bivariate_box(mu, R, lo[i], up[i]) for i in range(len(ys))])
    z = (p - ref) / np.maximum(p * rel, 1e-15)
    Z_LOGNORM.extend(z)
    record("models", "ordinal probit cells vs quadrature", np.abs(z).max() < Z_MAX and abs(p.sum() - 1) < 1e-3,
           max_abs_z=np.abs(z).max(), total=p.sum())
    # ordinal, d = 4, against SciPy
    rng = np.random.default_rng(3101)
    cut4 = np.sort(rng.normal(0, 1, (4, 3)), axis=1)
    R4, mu4, y4 = random_corr(rng, 4), 0.3 * rng.standard_normal(4), rng.integers(0, 4, 4)
    lo, up = ordinal_bounds(y4, cut4)
    log_p, rel = (float(a) for a in mvn_box_log_prob(jax.random.key(1), mu4, R4, lo, up, n))
    ref = mvn_box(mu4, R4, np.asarray(lo), np.asarray(up))
    z = (np.exp(log_p) - ref) / np.hypot(1e-6 * ref, np.exp(log_p) * rel)
    record("models", "ordinal probit (d = 4) vs SciPy", abs(z) < Z_MAX, z=z, log_p=log_p, log_p_ref=np.log(ref))

    # multinomial probit, J = 3..6: choice probabilities vs naive frequencies, and the latent utilities given a choice
    for J in (3, 4, 5, 6):
        rng = np.random.default_rng(3200 + J)
        cov, mu = random_spd(rng, J), 0.5 * rng.standard_normal(J)
        u = draw_joint(rng, mu, cov, 2_000_000)
        counts = np.bincount(u.argmax(1), minlength=J)
        res = [mvn_box_log_prob(jax.random.key(j), *(lambda A, lo, up: (A @ mu, A @ cov @ A.T, lo, up))(
            *(np.asarray(a) for a in multinomial_probit_constraints(j, J))), n) for j in range(J)]
        p = np.exp([float(a) for a, _ in res])
        pval = chi2_pvalue(counts, p)
        record("models", "multinomial probit choice probabilities vs naive", pval > 1e-4 and abs(p.sum() - 1) < 1e-3,
               J=J, chi2_pvalue=pval, total=p.sum())
        choice = int(rng.integers(J))
        A, lo, up = (np.asarray(a) for a in multinomial_probit_constraints(choice, J))
        lin = LinearTruncatedMVN.create(mu, cov, A, lo, up)
        draws = np.asarray(lin.sample(jax.random.key(J), 10_000))
        ref = u[u.argmax(1) == choice][:10_000]
        p_ks, ps = ks_min(draws, ref, rng)
        ALL_KS.extend(ps)
        record("models", "multinomial probit utilities given the choice vs naive", p_ks > P_KS and
               np.all(draws.argmax(1) == choice), J=J, ks_min=p_ks)

    # rank-ordered probit, J = 3, 4: all rankings vs naive frequencies; J = 5: the 120 probabilities sum to 1
    for J in (3, 4, 5):
        rng = np.random.default_rng(3300 + J)
        cov, mu = random_spd(rng, J), 0.5 * rng.standard_normal(J)
        rankings = np.array(list(itertools.permutations(range(J))))
        A, lo, up = (np.asarray(a) for a in rank_ordered_constraints(rankings))
        f = jax.jit(jax.vmap(lambda A, k: mvn_box_log_prob(k, A @ mu, A @ cov @ A.T, 0.0, jnp.inf, 4096)))
        log_p, rel = f(jnp.asarray(A), jax.random.split(jax.random.key(J), len(A)))
        p, rel = np.exp(np.asarray(log_p)), np.asarray(rel)
        se_total = np.sqrt(np.sum((p * rel) ** 2))
        if J < 5:
            u = draw_joint(rng, mu, cov, 2_000_000)
            code = np.argsort(-u, 1) @ J ** np.arange(J)[::-1]
            counts = np.array([np.sum(code == r @ J ** np.arange(J)[::-1]) for r in rankings])
            pval = chi2_pvalue(counts, p)
        else:
            pval = 1.0
        record("models", "rank-ordered probit rankings vs naive", pval > 1e-4 and abs(p.sum() - 1) < 6 * se_total + 1e-9,
               J=J, chi2_pvalue=pval, total=p.sum(), se_total=se_total)

    # condition_on_observed: normal against the closed form, t against joint = marginal x conditional
    for case in range(10):
        rng = np.random.default_rng(3400 + case)
        d = int(rng.integers(2, 9))
        cov, loc = random_spd(rng, d), rng.standard_normal(d)
        obs = rng.random(d) < 0.5
        obs[rng.integers(d)] = True
        if obs.all():
            obs[rng.integers(d)] = False
        y = loc + rng.standard_normal(d)
        O, C = np.flatnonzero(obs), np.flatnonzero(~obs)
        df = None if case % 2 == 0 else float(rng.choice([1.0, 2.5, 7.0]))
        c = condition_on_observed(loc, cov, obs, np.where(obs, y, np.nan), df=df)
        K = cov[np.ix_(C, O)] @ np.linalg.inv(cov[np.ix_(O, O)])
        loc_ref, cov_ref = loc[C] + K @ (y[O] - loc[O]), cov[np.ix_(C, C)] - K @ cov[np.ix_(O, C)]
        if df is None:
            err = max(np.abs(np.asarray(c.loc) - loc_ref).max(), np.abs(np.asarray(c.cov) - cov_ref).max(),
                      abs(float(c.log_density) - st.multivariate_normal(loc[O], cov[np.ix_(O, O)]).logpdf(y[O])))
        else:
            delta = (y[O] - loc[O]) @ np.linalg.solve(cov[np.ix_(O, O)], y[O] - loc[O])
            err = max(np.abs(np.asarray(c.loc) - loc_ref).max(),
                      np.abs(np.asarray(c.cov) - (df + delta) / (df + len(O)) * cov_ref).max(),
                      abs(float(c.df) - df - len(O)),
                      abs(float(c.log_density) - st.multivariate_t(loc[O], cov[np.ix_(O, O)], df=df).logpdf(y[O])))
            for yc in loc[C] + 2 * rng.standard_normal((3, len(C))):  # the joint density factorizes
                x = y.copy()
                x[C] = yc
                joint = st.multivariate_t(loc, cov, df=df).logpdf(x)
                cond = st.multivariate_t(np.asarray(c.loc), np.asarray(c.cov), df=float(c.df)).logpdf(yc)
                err = max(err, abs(float(c.log_density) + cond - joint))
        record("models", f"condition_on_observed ({'normal' if df is None else 't'}) vs closed form", err < 1e-9,
               d=d, observed=int(obs.sum()), df=df, max_abs_err=err)

    # censored_log_likelihood vs log f(y_O) + log P(box | y_O) from SciPy (normal) or quadrature (t, 2 censored)
    for case in range(10):
        rng = np.random.default_rng(3500 + case)
        df = None if case % 2 == 0 else float(rng.choice([1.0, 3.0, 9.0]))
        d = int(rng.integers(3, 9)) if df is None else int(rng.integers(3, 7))
        cov, loc = random_spd(rng, d), rng.standard_normal(d)
        obs = np.ones(d, bool)
        obs[rng.choice(d, size=2 if df is not None else int(rng.integers(1, d)), replace=False)] = False
        y = loc + rng.standard_normal(d)
        lower = np.where(rng.random(d) < 0.3, -np.inf, y - rng.uniform(0, 1.5, d))
        upper = np.where(rng.random(d) < 0.3, np.inf, y + rng.uniform(0.2, 1.5, d))
        lower[np.isinf(lower) & np.isinf(upper)] = y[np.isinf(lower) & np.isinf(upper)]
        O, C = np.flatnonzero(obs), np.flatnonzero(~obs)
        K = cov[np.ix_(C, O)] @ np.linalg.inv(cov[np.ix_(O, O)])
        m_c, S_c = loc[C] + K @ (y[O] - loc[O]), cov[np.ix_(C, C)] - K @ cov[np.ix_(O, C)]
        if df is None:
            ref = st.multivariate_normal(loc[O], cov[np.ix_(O, O)]).logpdf(y[O]) + np.log(
                mvn_box(m_c, S_c, lower[C], upper[C]))
        else:
            delta = (y[O] - loc[O]) @ np.linalg.solve(cov[np.ix_(O, O)], y[O] - loc[O])
            ref = st.multivariate_t(loc[O], cov[np.ix_(O, O)], df=df).logpdf(y[O]) + np.log(bivariate_box(
                m_c, (df + delta) / (df + len(O)) * S_c, lower[C], upper[C], df=df + len(O)))
        est, rel = (float(a) for a in censored_log_likelihood(jax.random.key(case), loc, cov, np.where(obs, y, np.nan),
                                                                lower, upper, obs, df=df, n=n))
        z = (np.exp(est - ref) - 1) / rel if rel > 0 else 0.0  # one censored coordinate: exact, rel_err = 0
        Z_LOGNORM.append(z)
        jitted = jax.jit(lambda l: censored_log_likelihood(jax.random.key(case), l, cov, np.where(obs, y, np.nan),
                                                           lower, upper, obs, df=df, n=n)[0])(jnp.asarray(loc))
        record("models", f"censored_log_likelihood ({'normal' if df is None else 't'}) vs reference",
               abs(z) < Z_MAX and abs(est - ref) < max(Z_MAX * rel, 1e-9) and abs(float(jitted) - est) < 1e-10, d=d, censored=len(C), df=df, log_lik=est,
               log_lik_ref=ref, rel_err=rel, z=z, jit_diff=float(jitted) - est)

    # gradient of the censored likelihood wrt loc and df (2 censored coordinates: exact by quadrature)
    rng = np.random.default_rng(3600)
    d = 4
    cov, loc = random_spd(rng, d), rng.standard_normal(d)
    obs = np.array([True, False, True, False])
    y = loc + rng.standard_normal(d)
    lower, upper = np.array([np.nan, -np.inf, np.nan, y[3] - 0.5]), np.array([np.nan, y[1], np.nan, y[3] + 0.7])
    O, C = np.flatnonzero(obs), np.flatnonzero(~obs)

    def ref_ll(loc, df):
        K = cov[np.ix_(C, O)] @ np.linalg.inv(cov[np.ix_(O, O)])
        m_c, S_c = loc[C] + K @ (y[O] - loc[O]), cov[np.ix_(C, C)] - K @ cov[np.ix_(O, C)]
        if df is None:
            return st.multivariate_normal(loc[O], cov[np.ix_(O, O)]).logpdf(y[O]) + np.log(
                bivariate_box(m_c, S_c, lower[C], upper[C]))
        delta = (y[O] - loc[O]) @ np.linalg.solve(cov[np.ix_(O, O)], y[O] - loc[O])
        return st.multivariate_t(loc[O], cov[np.ix_(O, O)], df=df).logpdf(y[O]) + np.log(
            bivariate_box(m_c, (df + delta) / (df + 2) * S_c, lower[C], upper[C], df=df + 2))

    for df in (None, 4.0):
        g, se = grad_stats(lambda l, k: censored_log_likelihood(k, l, cov, y, lower, upper, obs, df=df, n=n)[0], loc)
        compare_gradient("models", f"censored_log_likelihood gradient wrt loc ({'normal' if df is None else 't'})",
                         g, se, central_difference(lambda l: ref_ll(l, df), loc, h=1e-5))
    g, se = grad_stats(lambda v, k: censored_log_likelihood(k, loc, cov, y, lower, upper, obs, df=v, n=n)[0],
                       np.asarray(4.0))
    compare_gradient("models", "censored_log_likelihood gradient wrt df", g, se,
                     central_difference(lambda v: ref_ll(loc, float(v)), np.asarray(4.0), h=1e-5))

    # Gaussian copula with binomial(3) margins in 3 dimensions: all 64 cells, margins and naive frequencies
    rng = np.random.default_rng(3700)
    R, probs = random_corr(rng, 3), np.array([0.3, 0.5, 0.8])
    cells = np.array(list(itertools.product(range(4), repeat=3)))
    lo, up = (np.asarray(a) for a in gaussian_copula_bounds(st.binom.cdf(cells - 1, 3, probs),
                                                            st.binom.cdf(cells, 3, probs)))
    f = jax.jit(jax.vmap(lambda lo, up, k: mvn_box_log_prob(k, jnp.zeros(3), R, lo, up, 8192)))
    log_p, rel = f(jnp.asarray(lo), jnp.asarray(up), jax.random.split(jax.random.key(0), len(cells)))
    p = np.exp(np.asarray(log_p))
    u = draw_joint(rng, np.zeros(3), R, 2_000_000)
    x = st.binom.ppf(st.norm.cdf(u), 3, probs).astype(int)
    counts = np.bincount(x @ np.array([16, 4, 1]), minlength=64)
    pval = chi2_pvalue(counts, p)
    marg = max(np.abs(np.bincount(cells[:, i], weights=p, minlength=4) - st.binom.pmf(np.arange(4), 3, probs[i])).max()
               for i in range(3))
    record("models", "Gaussian copula (binomial margins) cells vs naive", pval > 1e-4 and abs(p.sum() - 1) < 1e-3
           and marg < 1e-3, chi2_pvalue=pval, total=p.sum(), max_margin_err=marg)

    # truncated log-normal: P and draws vs naive
    for case in range(4):
        rng = np.random.default_rng(3800 + case)
        d = 2 + case
        cov, mu = 0.5 * random_spd(rng, d), 0.3 * rng.standard_normal(d)
        lx = np.where(rng.random(d) < 0.3, 0.0, np.exp(mu - rng.uniform(0, 1, d)))
        ux = np.where(rng.random(d) < 0.3, np.inf, np.exp(mu + rng.uniform(0.2, 1, d)))
        lo, up = (np.asarray(a) for a in lognormal_bounds(lx, ux))
        from tiltax import TruncatedMVN
        t = TruncatedMVN.create(mu, cov, lo, up)
        xs = np.exp(np.asarray(t.sample(jax.random.key(case), 10_000)))
        naive = np.exp(draw_joint(rng, mu, cov, 2_000_000))
        ok = np.all((naive >= lx) & (naive <= ux), 1)
        p_ks, ps = ks_min(xs, naive[ok][:10_000], rng)
        ALL_KS.extend(ps)
        log_p, rel = (float(a) for a in t.log_normalizer(jax.random.key(9), n))
        z = (np.exp(log_p) - ok.mean()) / np.hypot(np.sqrt(ok.mean() * (1 - ok.mean()) / ok.size), np.exp(log_p) * rel)
        record("models", "truncated log-normal vs naive", p_ks > P_KS and abs(z) < Z_MAX and
               np.all((xs >= lx) & (xs <= ux)), d=d, ks_min=p_ks, z=z)



# ------------------------------------------------------------------------------- 5. jit, vmap, float32, error bars


def check_transforms():
    """jit and vmap against eager calls, float32 via astype, rows= under jit."""
    key = jax.random.key(0)
    rng = np.random.default_rng(4000)
    joint, Gamma, cov, Delta, loc, gamma, lower, upper = sun_problem(rng, 4, 2, True)
    lower[0], upper[0] = loc[0] - 1.0, loc[0] + 1.0
    eager = UnifiedSkewNormal.create(loc, cov, Delta, gamma, Gamma, lower=lower, upper=upper)
    lp_e, re_e = (float(a) for a in eager.log_normalizer(key, 20_000))
    # traced gamma: same structure, so the same estimate
    lp_j = float(jax.jit(lambda g: UnifiedSkewNormal.create(loc, cov, Delta, g, Gamma, lower=lower, upper=upper,
                                                            pilot=0).log_normalizer(key, 20_000)[0])(gamma))
    record("transforms", "SUN log_normalizer: jit over gamma == eager", abs(lp_j - lp_e) < 1e-10, diff=lp_j - lp_e)
    # traced bounds: every coordinate tilted, a different estimator of the same P
    lp_b, re_b = (float(a) for a in jax.jit(lambda lo: UnifiedSkewNormal.create(
        loc, cov, Delta, gamma, Gamma, lower=lo, upper=upper, pilot=0).log_normalizer(key, 20_000))(lower))
    z = (np.exp(lp_b - lp_e) - 1) / np.hypot(re_e, re_b)
    record("transforms", "SUN log_normalizer: jit over the bounds ~ eager", abs(z) < Z_MAX, z=z)
    # vmap over a batch of gamma, against eager per problem
    gammas = gamma + np.array([[0.0, 0.0], [0.3, -0.2], [-0.5, 0.4]])
    batch = jax.vmap(lambda g: UnifiedSkewNormal.create(loc, cov, Delta, g, Gamma, lower=lower, upper=upper))(gammas)
    keys = jax.random.split(key, 3)
    lps = jax.vmap(lambda t, k: t.log_normalizer(k, 20_000)[0])(batch, keys)
    xs = jax.vmap(lambda t, k: t.sample(k, 5000, batch_size=40_000))(batch, keys)
    diffs, pks = [], []
    for i in range(3):
        one = UnifiedSkewNormal.create(loc, cov, Delta, gammas[i], Gamma, lower=lower, upper=upper)
        diffs.append(float(lps[i]) - float(one.log_normalizer(keys[i], 20_000)[0]))
        ref = np.asarray(one.sample(jax.random.key(100 + i), 5000))
        pks.append(ks_min(np.asarray(xs[i]), ref, rng)[0])
    ALL_KS.extend(pks)
    record("transforms", "SUN vmap over gamma == eager", max(map(abs, diffs)) < 1e-10 and min(pks) > P_KS
           and np.isfinite(np.asarray(xs)).all(), max_diff=max(map(abs, diffs)), ks_min=min(pks))

    # SUT, jit over df
    sut = UnifiedSkewT.create(loc, cov, Delta, gamma, Gamma, df=4.0, lower=lower, upper=upper)
    lp_e = float(sut.log_normalizer(key, 20_000)[0])
    lp_j = float(jax.jit(lambda v: UnifiedSkewT.create(loc, cov, Delta, gamma, Gamma, df=v, lower=lower, upper=upper,
                                                       pilot=0).log_normalizer(key, 20_000)[0])(4.0))
    record("transforms", "SUT log_normalizer: jit over df == eager", abs(lp_j - lp_e) < 1e-10, diff=lp_j - lp_e)

    # linear: jit and vmap over loc; rows= under jit for m > d
    for family, make in (("MVN", lambda l, c, A, lo, up, **k: LinearTruncatedMVN.create(l, c, A, lo, up, **k)),
                         ("MVT", lambda l, c, A, lo, up, **k: LinearTruncatedMVT.create(l, c, A, lo, up, df=3.0, **k))):
        rng = np.random.default_rng(4100)
        loc, cov, A, lower, upper = linear_problem(rng, 5, 3)
        lp_e = float(make(loc, cov, A, lower, upper).log_normalizer(key, 20_000)[0])
        lp_j = float(jax.jit(lambda l: make(l, cov, A, lower, upper, pilot=0).log_normalizer(key, 20_000)[0])(loc))
        locs = loc + 0.2 * rng.standard_normal((3, 5))
        batch = jax.vmap(lambda l: make(l, cov, A, lower, upper))(locs)
        lps = jax.vmap(lambda t, k: t.log_normalizer(k, 20_000)[0])(batch, jax.random.split(key, 3))
        dv = max(abs(float(lps[i]) - float(make(locs[i], cov, A, lower, upper).log_normalizer(
            jax.random.split(key, 3)[i], 20_000)[0])) for i in range(3))
        record("transforms", f"Linear{family}: jit and vmap over loc == eager", abs(lp_j - lp_e) < 1e-10 and dv < 1e-10,
               jit_diff=lp_j - lp_e, vmap_max_diff=dv)

        loc, cov, A, lower, upper = linear_problem(rng, 3, 6, (2.0, 4.0))
        rows = LinearTruncatedMVN.select_rows(loc, cov, A, lower, upper)
        eager = make(loc, cov, A, lower, upper)
        same_rows = np.array_equal(np.asarray(eager.A), A[rows])
        lp_e, re_e = (float(a) for a in eager.log_normalizer(key, 20_000))
        jitted = jax.jit(lambda l: make(l, cov, A, lower, upper, rows=rows, pilot=0))(loc)
        lp_j = float(jax.jit(lambda t: t.log_normalizer(key, 20_000)[0])(jitted))
        ex_e = np.asarray(eager.expectation(key, lambda v: v, 8192)[0])
        ex_j = np.asarray(jax.jit(lambda t: t.expectation(key, lambda v: v, 8192)[0])(jitted))
        try:
            jax.jit(lambda t: t.sample(key, 10))(jitted)
            raised = False
        except ValueError:
            raised = True
        x = np.asarray(jitted.sample(key, 5000))  # outside of jit, the prepared problem samples on the host
        record("transforms", f"Linear{family}: rows= under jit == eager (m > d)", same_rows and abs(lp_j - lp_e) < 1e-10
               and np.abs(ex_j - ex_e).max() < 1e-10 and raised and np.all(rows_hold(x, A, lower, upper, 1e-12)),
               log_p_diff=lp_j - lp_e, expectation_diff=np.abs(ex_j - ex_e).max(), sample_under_jit_raises=raised)

    # float32 via astype: SUN draws vs naive selection, strict bounds; linear draws satisfy the rows
    rng = np.random.default_rng(4200)
    for case in range(3):
        m, d = 1 + case, 3 + case
        joint, Gamma, cov, Delta, loc, gamma, lower, upper = sun_problem(rng, d, m, True)
        lower[0], upper[0] = loc[0] - 0.05, loc[0] + 0.05  # a narrow interval
        mu = np.r_[np.zeros(m), loc]
        acc, _ = naive_accept(rng, mu, joint, selection_mask(m, gamma, lower, upper), 20_000, max_draws=40_000_000,
                              chunk=2_000_000)
        sun = UnifiedSkewNormal.create(loc, cov, Delta, gamma, Gamma, lower=lower, upper=upper)
        out = {}
        for dtype in (jnp.float64, jnp.float32):
            x = np.asarray(sun.astype(dtype).sample(jax.random.key(case), min(20_000, len(acc))))
            p_ks, ps = ks_min(x.astype(float), acc[:, m:][: len(x)], rng)
            ALL_KS.extend(ps)
            out[jnp.dtype(dtype).name] = (p_ks, int((~np.all((x >= lower.astype(x.dtype)) & (x <= upper.astype(x.dtype)),
                                                               1)).sum()), x.dtype.name)
        record("transforms", "SUN astype(float32) samples vs naive, strict bounds",
               all(v[0] > P_KS and v[1] == 0 for v in out.values()) and out["float32"][2] == "float32", m=m, d=d,
               ks_float64=out["float64"][0], ks_float32=out["float32"][0], outside_float64=out["float64"][1],
               outside_float32=out["float32"][1])
    for family, make in (("MVN", lambda *a: LinearTruncatedMVN.create(*a)),
                         ("MVT", lambda *a: LinearTruncatedMVT.create(*a, df=3.0))):
        for d, m in ((6, 4), (6, 6), (40, 39)):
            rng = np.random.default_rng(4300 + d + m)
            if d == 40:  # monotone vectors
                cov, loc = random_spd(rng, d), np.zeros(d)
                A, lower, upper = np.diff(np.eye(d), axis=0), np.zeros(d - 1), np.full(d - 1, np.inf)
            else:
                loc, cov, A, lower, upper = linear_problem(rng, d, m)
            lin = make(loc, cov, A, lower, upper)
            x64 = np.asarray(lin.sample(jax.random.key(1), 20_000))
            x32 = np.asarray(lin.astype(jnp.float32).sample(jax.random.key(1), 20_000))
            ax = x32 @ A.T.astype(np.float32)
            strict = int((~np.all((ax >= lower.astype(np.float32)) & (ax <= upper.astype(np.float32)), 1)).sum())
            loose = int((~rows_hold(x32.astype(float), A, lower, upper, 64 * np.finfo(np.float32).eps)).sum())
            lp32, re32 = (float(a) for a in lin.astype(jnp.float32).log_normalizer(key, 20_000))
            lp64, re64 = (float(a) for a in lin.log_normalizer(key, 20_000))
            p_ks = ks_min(x32.astype(float), x64, rng)[0]
            ALL_KS.append(p_ks)
            record("transforms", f"Linear{family} astype(float32): rows hold, matches float64",
                   loose == 0 and p_ks > P_KS and abs(lp32 - lp64) < 6 * max(re32, re64) + 1e-4 and
                   np.isfinite(x32).all(), d=d, m=m, rows_violated_strict=strict, rows_violated_64eps=loose,
                   ks_vs_float64=p_ks, log_p32=lp32, log_p64=lp64)


def calibration_problems():
    """(name, log P(key, n) -> (log_p, rel_err), reference log P) for the calibration of the error bars."""
    out = []
    rng = np.random.default_rng(4400)
    joint, Gamma, cov, Delta, loc, gamma, lower, upper = sun_problem(rng, 4, 3, False)
    sun = UnifiedSkewNormal.create(loc, cov, Delta, gamma - 1.0, Gamma)
    out.append(("SUN m=3", sun.log_normalizer, np.log(mvn_box(np.zeros(3), Gamma, -np.inf, gamma - 1.0))))
    joint, Gamma, cov, Delta, loc, gamma, lower, upper = sun_problem(rng, 3, 2, True)
    lower[:], upper[:] = loc - 1.0, loc + 1.5
    sun = UnifiedSkewNormal.create(loc, cov, Delta, gamma, Gamma, lower=lower, upper=upper)
    out.append(("SUN m=2 truncated", sun.log_normalizer, np.log(mvn_box(
        np.r_[np.zeros(2), loc], joint, np.r_[-gamma, lower], np.r_[np.inf, np.inf, upper]))))
    sut = UnifiedSkewT.create(loc, cov, Delta, gamma, Gamma, df=4.0)
    out.append(("SUT m=2", sut.log_normalizer, np.log(bivariate_box(np.zeros(2), Gamma, -np.inf * np.ones(2), gamma,
                                                                     df=4.0))))
    sut = UnifiedSkewT.create(np.zeros(1), np.eye(1), 0.5, -10.0, 1.0, df=3.0)
    out.append(("SUT m=1 far tail (df 3)", sut.log_normalizer, st.t.logcdf(-10.0, 3.0)))
    sun = UnifiedSkewNormal.create(np.zeros(1), np.eye(1), 0.5, -10.0, 1.0, upper=1.0)
    out.append(("SUN m=1 truncated far tail", sun.log_normalizer, np.log(bivariate_box(
        np.zeros(2), np.array([[1.0, 0.5], [0.5, 1.0]]), np.array([10.0, -np.inf]), np.array([np.inf, 1.0])))))
    loc, cov, A, lower, upper = linear_problem(rng, 6, 5)
    lin = LinearTruncatedMVN.create(loc, cov, A, lower, upper)
    out.append(("LinearMVN m=5 d=6", lin.log_normalizer, np.log(mvn_box(A @ loc, A @ cov @ A.T, lower, upper))))
    loc, cov, A, lower, upper = linear_problem(rng, 4, 2)
    lin = LinearTruncatedMVT.create(loc, cov, A, lower, upper, df=2.5)
    out.append(("LinearMVT m=2 d=4", lin.log_normalizer, np.log(bivariate_box(A @ loc, A @ cov @ A.T, lower, upper,
                                                                               df=2.5))))
    loc, cov, A, lower, upper = linear_problem(rng, 2, 4, (2.0, 4.0))
    lin = LinearTruncatedMVN.create(loc, cov, A, lower, upper)
    w = draw_joint(np.random.default_rng(1), loc, cov, 40_000_000)
    out.append(("LinearMVN m=4 d=2 (2 rejected rows)", lin.log_normalizer, np.log(rows_hold(w, A, lower, upper).mean())))
    return out


def check_calibration(reps=200, n=4096):
    """z-scores of `reps` independent estimates of log P against a reference: their spread, and the tails beyond 2 and
    3 against those of the t distribution with 11 degrees of freedom (12 lattice shifts)."""
    t2, t3 = 2 * st.t.sf(2, 11), 2 * st.t.sf(3, 11)
    for name, fn, ref in calibration_problems():
        f = jax.jit(lambda k: fn(k, n))
        est = [f(jax.random.key(k)) for k in range(reps)]
        lp, rel = np.array([float(a) for a, _ in est]), np.array([float(b) for _, b in est])
        err = np.exp(lp - ref) - 1
        z = err / rel
        f2, f3 = np.mean(np.abs(z) > 2), np.mean(np.abs(z) > 3)
        # pass: the claimed error matches the actual spread, and the tails are at most twice those of t_11 plus noise
        ratio = np.std(err) / np.sqrt(np.mean(rel**2))
        bias_z = err.mean() / (err.std() / np.sqrt(reps))
        ok = 0.7 < ratio < 1.4 and f3 < 2 * t3 + 3 * np.sqrt(t3 / reps) and abs(bias_z) < 4
        record("calibration", f"error bars of log P: {name}", ok, reps=reps, n=n, actual_over_claimed=ratio,
               z_sd=z.std(), frac_beyond_2=f2, frac_beyond_3=f3, t11_beyond_2=t2, t11_beyond_3=t3, bias_z=bias_z,
               median_rel_err=np.median(rel))

    # expectations: E[X] of a truncated SUN and of a linear problem with rows checked by rejection, against long runs
    rng = np.random.default_rng(4500)
    joint, Gamma, cov, Delta, loc, gamma, lower, upper = sun_problem(rng, 3, 2, True)
    lower[:], upper[:] = loc - 1.0, loc + 1.5
    sun = UnifiedSkewNormal.create(loc, cov, Delta, gamma, Gamma, lower=lower, upper=upper)
    loc2, cov2, A2, lower2, upper2 = linear_problem(rng, 2, 4, (2.0, 4.0))
    lin = LinearTruncatedMVN.create(loc2, cov2, A2, lower2, upper2)
    for name, t in (("SUN m=2 truncated", sun), ("LinearMVN m=4 d=2 (rejected rows)", lin)):
        ref = np.asarray(t.expectation(jax.random.key(10**6), lambda v: v, 2**21)[0])
        f = jax.jit(lambda k, t=t: t.expectation(k, lambda v: v, n))
        out = [f(jax.random.key(k)) for k in range(reps)]
        est, se = np.array([np.asarray(a) for a, _ in out]), np.array([np.asarray(b) for _, b in out])
        err = est - ref
        z = (err / se).ravel()
        ratio = np.std(err, 0) / np.sqrt(np.mean(se**2, 0))
        f3 = np.mean(np.abs(z) > 3)
        record("calibration", f"error bars of E[X]: {name}", np.all((ratio > 0.7) & (ratio < 1.4)) and
               f3 < 2 * t3 + 3 * np.sqrt(t3 / z.size), reps=reps, n=n, actual_over_claimed=ratio, z_sd=z.std(),
               frac_beyond_2=np.mean(np.abs(z) > 2), frac_beyond_3=f3, t11_beyond_3=t3)



# ------------------------------------------------------------------------------------------------------ 6. edge cases


def upper_orthant_2d(a, rho):
    """P(U_1 > a_1, U_2 > a_2) for unit variances and correlation rho, by quadrature with a relative tolerance only
    (accurate for tiny probabilities)."""
    s = np.sqrt(1 - rho**2)
    return si.quad(lambda u: st.norm.pdf(u) * st.norm.sf((a[1] - rho * u) / s), a[0], np.inf, epsabs=0,
                   epsrel=1e-13, limit=1000)[0]


def caught(fn):
    """(result or exception, warning messages)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            out = fn()
        except Exception as e:  # noqa: BLE001
            out = e
    return out, [str(x.message) for x in w]


def check_edge_cases():
    key = jax.random.key(0)
    # Delta towards and at its feasibility limit (m = 1): the joint matrix of (U, X0) becomes singular
    rng = np.random.default_rng(5000)
    d = 3
    cov = random_spd(rng, d)
    sd = np.sqrt(np.diag(cov))
    v = rng.standard_normal(d)
    delta_max = v / np.sqrt(v @ np.linalg.solve(cov / np.outer(sd, sd), v))
    # the second construction rounds Gamma - B omega Delta to -2e-16 at r = 1; r = 1 + 1e-10 is inside the rounding
    # tolerance of the check in `create`, so it is accepted too
    rng0 = np.random.default_rng(0)
    B0 = rng0.standard_normal((3, 3))
    cov0 = B0 @ B0.T / 3 + 0.3 * np.eye(3)
    sd0 = np.sqrt(np.diag(cov0))
    v0 = rng0.standard_normal(3)
    delta0 = v0 / np.sqrt(v0 @ np.linalg.solve(cov0 / np.outer(sd0, sd0), v0))
    for r, (cov, sd, delta_max) in ((1 - 1e-4, (cov, sd, delta_max)), (1 - 1e-10, (cov, sd, delta_max)),
                                    (1.0, (cov, sd, delta_max)), (1.0, (cov0, sd0, delta0)),
                                    (1 + 1e-10, (cov0, sd0, delta0))):
        Delta = r * delta_max
        joint = np.block([[np.ones((1, 1)), (sd * Delta)[None]], [(sd * Delta)[:, None], cov]])
        acc, _ = naive_accept(rng, np.zeros(d + 1), joint, lambda w: w[:, 0] + 0.3 > 0, 20_000)
        for family, dist, log_z in (
                ("SUN", UnifiedSkewNormal.create(np.zeros(d), cov, Delta, 0.3, 1.0), st.norm.logcdf(0.3)),
                ("SUT", UnifiedSkewT.create(np.zeros(d), cov, Delta, 0.3, 1.0, df=4.0), st.t.logcdf(0.3, 4.0))):
            x = np.asarray(dist.sample(key, 20_000))
            if family == "SUN":
                p_ks = ks_min(x, acc[:, 1:], rng)[0]
                ALL_KS.append(p_ks)
            else:
                p_ks = 1.0
            lp = np.asarray(dist.log_prob(x[:500], log_z))
            log_p = float(dist.log_normalizer(key)[0])
            record("edge", f"{family}: Delta at {r!r} of its feasibility limit", p_ks > P_KS and ~np.isnan(lp).any()
                   and abs(log_p - log_z) < 1e-3, ratio=r, ks_min=p_ks, log_prob_nan=int(np.isnan(lp).sum()),
                   log_prob_points=len(lp), cond_cov=float(dist.cond_cov[0, 0]), log_p=log_p, log_p_ref=log_z)

    # nearly singular Gamma (m = 2 and m = 3)
    for m, eps in ((2, 1e-9), (3, 1e-8)):
        rng = np.random.default_rng(5100 + m)
        d = 3
        # (U, X0) = M z: the U rows share one factor up to sqrt(eps) noise, so Gamma = 1 1^T + eps I (nearly singular)
        M = np.zeros((m + d, 1 + m + d))
        M[:m, 0], M[:m, 1 : m + 1] = 1.0, np.sqrt(eps) * np.eye(m)
        M[m:] = 0.7 * rng.standard_normal((d, 1 + m + d)) / np.sqrt(d)
        M[m:, 1 + m :] += np.eye(d)
        joint = M @ M.T
        Gamma, cov = joint[:m, :m], joint[m:, m:]
        sd = np.sqrt(np.diag(cov))
        Delta = joint[m:, :m] / sd[:, None]
        gamma = 0.3 * rng.standard_normal(m)
        out, warns = caught(lambda: UnifiedSkewNormal.create(np.zeros(d), cov, Delta, gamma, Gamma))
        if isinstance(out, Exception):
            record("edge", f"SUN: nearly singular Gamma (m = {m})", False, error=repr(out)[:200])
            continue
        acc, _ = naive_accept(rng, np.zeros(m + d), joint, lambda w: np.all(w[:, :m] + gamma > 0, 1), 20_000)
        x = np.asarray(out.sample(key, 20_000))
        p_ks = ks_min(x, acc[:, m:], rng)[0]
        ALL_KS.append(p_ks)
        log_p, rel = (float(a) for a in out.log_normalizer(key, 20_000))
        ref = mvn_box(np.zeros(m), Gamma, -np.inf, gamma)
        z = (np.exp(log_p) - ref) / np.hypot(1e-5 * ref, np.exp(log_p) * rel)
        record("edge", f"SUN: nearly singular Gamma (m = {m})", p_ks > P_KS and abs(z) < Z_MAX and bool(out.converged),
               eps=eps, ks_min=p_ks, z=z, converged=out.converged, warnings=warns[:2])

    # large df: the t classes tend to the normal ones
    rng = np.random.default_rng(5200)
    joint, Gamma, cov, Delta, loc, gamma, lower, upper = sun_problem(rng, 3, 2, True)
    lower[0], upper[0] = loc[0] - 1.0, loc[0] + 1.0
    sun = UnifiedSkewNormal.create(loc, cov, Delta, gamma, Gamma, lower=lower, upper=upper)
    lp_n, re_n = (float(a) for a in sun.log_normalizer(key, 20_000))
    xn = np.asarray(sun.sample(key, 20_000))
    for df in (1e3, 1e6, 1e9):
        sut = UnifiedSkewT.create(loc, cov, Delta, gamma, Gamma, df=df, lower=lower, upper=upper)
        lp_t, re_t = (float(a) for a in sut.log_normalizer(key, 20_000))
        xt = np.asarray(sut.sample(jax.random.key(1), 20_000))
        p_ks = ks_min(xt, xn, rng)[0]
        ALL_KS.append(p_ks)
        tol = Z_MAX * np.hypot(re_n, re_t) + 2.0 / df  # the t probability differs from the normal by O(1/df)
        record("edge", f"SUT -> SUN as df -> inf (df = {df:g})", p_ks > P_KS and abs(lp_t - lp_n) < tol and
               np.isfinite(xt).all(), df=df, ks_min=p_ks, log_p_t=lp_t, log_p_normal=lp_n)
    # the skew-t density for m = 1 at large df against the closed form (Azzalini and Capitanio)
    alpha = 5.0
    xs = np.array([-3.0, -2.0, -1.0, -0.3, 0.0, 0.5, 1.0, 2.0])
    for df in (1.0, 30.0, 300.0, 1e4, 1e6, 1e8):
        sut = UnifiedSkewT.create(np.zeros(1), np.eye(1), alpha / np.sqrt(1 + alpha**2), 0.0, 1.0, df=df)
        got = np.asarray(sut.log_prob(xs[:, None], np.log(0.5)))
        ref = np.log(2) + st.t.logpdf(xs, df) + st.t.logcdf(alpha * xs * np.sqrt((df + 1) / (df + xs**2)), df + 1)
        err = np.abs(got - ref)
        record("edge", f"SUT log_prob (m = 1) vs closed form at df = {df:g}", np.all(err < 1e-6 * (1 + np.abs(ref))),
               df=df, max_abs_err=np.nanmax(np.where(np.isfinite(err), err, np.inf)), nan=int(np.isnan(got).sum()),
               wrong_inf=int(np.sum(np.isinf(got) & np.isfinite(ref))), x=xs, got=got, ref=ref)
    # linear t at large df vs the normal
    rng = np.random.default_rng(5300)
    loc, cov, A, lower, upper = linear_problem(rng, 5, 3)
    lin_n = LinearTruncatedMVN.create(loc, cov, A, lower, upper)
    lp_n, re_n = (float(a) for a in lin_n.log_normalizer(key, 20_000))
    xn = np.asarray(lin_n.sample(key, 20_000))
    for df in (1e4, 1e8):
        lin_t = LinearTruncatedMVT.create(loc, cov, A, lower, upper, df=df)
        lp_t, re_t = (float(a) for a in lin_t.log_normalizer(key, 20_000))
        xt = np.asarray(lin_t.sample(jax.random.key(1), 20_000))
        p_ks = ks_min(xt, xn, rng)[0]
        ALL_KS.append(p_ks)
        pts = xn[:5]
        lp_err = np.abs(np.asarray(lin_t.log_prob(pts, lp_t)) - np.asarray(lin_n.log_prob(pts, lp_t))).max()
        record("edge", f"LinearMVT -> LinearMVN as df -> inf (df = {df:g})", p_ks > P_KS and
               abs(lp_t - lp_n) < Z_MAX * np.hypot(re_n, re_t) + 5.0 / df and lp_err < 1e-3, df=df, ks_min=p_ks,
               log_p_t=lp_t, log_p_normal=lp_n, log_prob_diff=lp_err)

    # tiny probabilities: m = 1 exact, m = 2 by quadrature, for every ordering
    for g in (-10.0, -25.0, -37.0):
        sun = UnifiedSkewNormal.create(np.zeros(2), np.eye(2), np.array([0.3, 0.2]), g, 1.0)
        log_p = float(sun.log_normalizer(key)[0])
        x = np.asarray(sun.sample(key, 1000))
        record("edge", f"SUN tiny P (m = 1, gamma = {g})", abs(log_p - log_ndtr(g)) < 1e-8 and np.isfinite(x).all(),
               log_p=log_p, log_p_ref=log_ndtr(g))
    for gam, rho in (((-6.0, -7.0), 0.5), ((-10.0, -12.0), 0.3), ((-8.0, -8.0), -0.6), ((-20.0, -3.0), 0.9)):
        G = np.array([[1.0, rho], [rho, 1.0]])
        ref = np.log(upper_orthant_2d(-np.array(gam), rho))
        zs = []
        for ordering in ("greedy", "search", np.array([1, 0])):
            sun = UnifiedSkewNormal.create(np.zeros(2), np.eye(2), 0.2 * np.ones((2, 2)), np.array(gam), G,
                                           ordering=ordering)
            lp, re = (float(a) for a in sun.log_normalizer(jax.random.key(3), 20_000))
            zs.append((np.exp(lp - ref) - 1) / re if re > 0 else (0.0 if abs(lp - ref) < 1e-9 else np.inf))
        record("edge", f"SUN tiny P (m = 2, gamma = {gam}), all orderings", max(map(abs, zs)) < Z_MAX, log_p_ref=ref,
               z=zs)
    rng = np.random.default_rng(5400)
    cov = random_spd(rng, 5)
    A = rng.standard_normal((3, 5))
    sd = np.sqrt(np.einsum("ij,jk,ik->i", A, cov, A))
    lps = []
    for ordering in ("greedy", "search", np.array([2, 0, 1]), np.array([1, 2, 0])):
        lin = LinearTruncatedMVN.create(np.zeros(5), cov, A, 6.0 * sd, np.inf, ordering=ordering)
        lps.append(tuple(float(a) for a in lin.log_normalizer(key, 20_000)))
    spread = max(lp for lp, _ in lps) - min(lp for lp, _ in lps)
    record("edge", "LinearMVN tiny P (3 rows at 6 sd), consistent across orderings",
           spread < Z_MAX * max(re for _, re in lps) * np.sqrt(2), log_p=[lp for lp, _ in lps],
           rel_err=[re for _, re in lps])
    A2 = A[:2]
    S2 = A2 @ cov @ A2.T
    rho = S2[0, 1] / np.sqrt(S2[0, 0] * S2[1, 1])
    ref = np.log(upper_orthant_2d(np.array([7.0, 6.5]), rho))
    lin = LinearTruncatedMVN.create(np.zeros(5), cov, A2, np.array([7.0, 6.5]) * np.sqrt(np.diag(S2)), np.inf)
    lp, re = (float(a) for a in lin.log_normalizer(key, 20_000))
    x = np.asarray(lin.sample(key, 2000))
    z = (np.exp(lp - ref) - 1) / re
    record("edge", "LinearMVN tiny P (2 rows at 7 sd) vs quadrature", abs(z) < Z_MAX and np.isfinite(x).all() and
           np.all(rows_hold(x, A2, np.array([7.0, 6.5]) * np.sqrt(np.diag(S2)), np.inf, 1e-12)), log_p=lp,
           log_p_ref=ref, z=z)

    # zero rows, empty A, scalar bounds
    rng = np.random.default_rng(5500)
    d = 3
    cov = random_spd(rng, d)
    A = np.array([[1.0, 0.5, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, -1.0]])
    base = LinearTruncatedMVN.create(np.zeros(d), cov, A[[0, 2]], np.array([0.0, -0.5]), np.array([np.inf, 1.0]))
    with_zero = LinearTruncatedMVN.create(np.zeros(d), cov, A, np.array([0.0, -1.0, -0.5]), np.array([np.inf, 1.0, 1.0]))
    lp0, re0 = (float(a) for a in base.log_normalizer(key, 20_000))
    lp1, re1 = (float(a) for a in with_zero.log_normalizer(key, 20_000))
    x = np.asarray(with_zero.sample(key, 5000))
    p_ks = ks_min(x, np.asarray(base.sample(jax.random.key(1), 5000)), rng)[0]
    record("edge", "LinearMVN: a zero row whose bounds contain 0 changes nothing",
           abs(lp1 - lp0) < Z_MAX * np.hypot(re0, re1) + 1e-9 and p_ks > P_KS, log_p=lp1, log_p_ref=lp0, ks_min=p_ks)
    never = LinearTruncatedMVN.create(np.zeros(d), cov, A, np.array([0.0, 0.5, -0.5]), np.array([np.inf, 1.0, 1.0]))
    (lp, _), w1 = caught(lambda: never.log_normalizer(key, 4096))
    t0 = time.perf_counter()
    (x, info), w2 = caught(lambda: never.sample(key, 100, return_info=True))
    record("edge", "LinearMVN: a zero row whose bounds exclude 0 gives P = 0 and NaN draws", np.isneginf(float(lp))
           and np.isnan(np.asarray(x)).all() and len(w1) > 0, log_p=float(lp), warnings=w1[:1] + w2[:1],
           rounds=info["rounds"], sample_seconds=time.perf_counter() - t0)
    for label, fn in (("A of shape (0, d)", lambda: LinearTruncatedMVN.create(np.zeros(d), cov, np.zeros((0, d)),
                                                                               np.zeros(0), np.zeros(0))),
                      ("A of zeros", lambda: LinearTruncatedMVN.create(np.zeros(d), cov, np.zeros((2, d)), -1.0, 1.0)),
                      ("A one-dimensional", lambda: LinearTruncatedMVN.create(np.zeros(d), cov, np.ones(d), 0.0, 1.0))):
        out, _ = caught(fn)
        record("edge", f"LinearMVN: {label} raises a ValueError", isinstance(out, ValueError), error=repr(out)[:160])
    sc = LinearTruncatedMVN.create(np.zeros(d), cov, A[[0, 2]], 0.0, np.inf)
    vec = LinearTruncatedMVN.create(np.zeros(d), cov, A[[0, 2]], np.zeros(2), np.full(2, np.inf))
    sun_sc = UnifiedSkewNormal.create(np.zeros(d), cov, 0.3 * np.ones(d), 0.0, 1.0, lower=-1.0, upper=2.0)
    sun_vec = UnifiedSkewNormal.create(np.zeros(d), cov, 0.3 * np.ones(d), 0.0, 1.0, lower=np.full(d, -1.0),
                                       upper=np.full(d, 2.0))
    record("edge", "scalar bounds == broadcast bounds (linear, SUN)",
           float(sc.log_normalizer(key)[0]) == float(vec.log_normalizer(key)[0]) and
           float(sun_sc.log_normalizer(key)[0]) == float(sun_vec.log_normalizer(key)[0]))

    # positive definiteness: a negative eigenvalue raises, and gives NaN (converged False) under jit
    rng = np.random.default_rng(5600)
    d = 4
    cov = random_spd(rng, d)
    ev, V = np.linalg.eigh(cov)
    bad = V @ np.diag([-0.05 * ev[-1], *ev[1:]]) @ V.T
    A = rng.standard_normal((2, d))
    makers = dict(
        LinearMVN=lambda c: LinearTruncatedMVN.create(np.zeros(d), c, A, 0.0, np.inf),
        LinearMVT=lambda c: LinearTruncatedMVT.create(np.zeros(d), c, A, 0.0, np.inf, df=3.0),
        SUN=lambda c: UnifiedSkewNormal.create(np.zeros(d), c, 0.1 * np.ones(d), 0.0, 1.0),
        SUN_truncated=lambda c: UnifiedSkewNormal.create(np.zeros(d), c, 0.1 * np.ones(d), 0.0, 1.0, lower=-1.0),
        SUT=lambda c: UnifiedSkewT.create(np.zeros(d), c, 0.1 * np.ones(d), 0.0, 1.0, df=3.0))
    for name, make in makers.items():
        eager, _ = caught(lambda: make(bad))
        traced = jax.jit(make)(jnp.asarray(bad))
        lp = float(traced.log_normalizer(key)[0])
        x = np.asarray(traced.sample(key, 3, return_info=True)[0])
        dens = np.asarray(traced.log_prob(np.zeros((1, d)), 0.0, **({"key": key} if name.startswith("S") else {})))
        record("edge", f"{name}: negative eigenvalue raises; NaN under jit", isinstance(eager, NotPositiveDefiniteError)
               and not bool(traced.converged) and np.isnan(lp) and np.isnan(x).all() and np.isnan(dens).all(),
               raised=type(eager).__name__, converged_under_jit=traced.converged, log_p_under_jit=lp,
               samples_nan=bool(np.isnan(x).all()), log_prob_under_jit=dens)
    for name, G in (("Gamma", -np.eye(1)), ("joint", None)):
        if G is None:
            out, _ = caught(lambda: UnifiedSkewNormal.create(np.zeros(2), np.eye(2), np.array([0.9, 0.9]), 0.0, 1.0))
        else:
            out, _ = caught(lambda: UnifiedSkewNormal.create(np.zeros(2), np.eye(2), np.zeros(2), 0.0, G))
        record("edge", f"SUN: indefinite {name} raises", isinstance(out, NotPositiveDefiniteError), error=repr(out)[:120])
    # float32: how negative an eigenvalue may be before it raises (the tolerance is sqrt(eps) * max |eigenvalue|)
    for rel in (1e-3, 1e-4):
        b32 = (V @ np.diag([-rel * ev[-1], *ev[1:]]) @ V.T).astype(np.float32)
        out, _ = caught(lambda: LinearTruncatedMVN.create(np.zeros(d, np.float32), b32, A.astype(np.float32),
                                                          np.float32(0.0), np.float32(np.inf)))
        record("edge", f"LinearMVN float32: eigenvalue -{rel:g} x max", True, raised=isinstance(out, Exception),
               note="informational: accepted values are treated as rounding and clipped to 0 in the noise")

    # rows checked by rejection: max_rounds, reduce_constraints, dependent rows (eager, jit, rows=)
    rng = np.random.default_rng(5700)
    loc, cov, A, lower, upper = linear_problem(rng, 3, 7, (1.0, 2.5))
    lin = LinearTruncatedMVN.create(loc, cov, A, lower, upper)
    acc, drawn = naive_accept(rng, loc, cov, lambda w: rows_hold(w, A, lower, upper), 20_000)
    (x, info), warns = caught(lambda: lin.sample(key, 30_000, max_rounds=1, return_info=True))
    x = np.asarray(x)
    good = np.isfinite(x).all(1)
    p_ks = ks_min(x[good], acc[:20_000], rng)[0] if good.sum() > 100 else np.nan
    ALL_KS.append(p_ks)
    _, warns2 = caught(lambda: lin.sample(key, 30_000, max_rounds=1))
    record("edge", "rows by rejection: max_rounds=1 leaves NaN rows, the others exact", p_ks > P_KS and
           int(info["num_accepted"]) == good.sum() and np.all(rows_hold(x[good], A, lower, upper, 1e-12)) and
           (good.all() or len(warns2) > 0),
           filled=int(good.sum()), num_accepted=info["num_accepted"], ks_min=p_ks, rejected_rows=lin.extra_A.shape[0],
           extra_acceptance=info["extra_acceptance"], warns_without_info=[w[:80] for w in warns2][:1])
    # redundant rows: reduce_constraints keeps the set, and the results agree
    d = 4
    cov, loc = random_spd(rng, d), np.zeros(d)
    A = np.vstack([np.eye(d), np.diff(np.eye(d), axis=0), np.ones((1, d))])
    lower = np.r_[np.full(d, -1.0), np.zeros(d - 1), -np.inf]
    upper = np.r_[np.full(d, 1.5), np.full(d - 1, np.inf), 10.0]
    A_r, lo_r, up_r = reduce_constraints(A, lower, upper)
    full, red = LinearTruncatedMVN.create(loc, cov, A, lower, upper), LinearTruncatedMVN.create(loc, cov, A_r, lo_r, up_r)
    (lp_f, re_f), (lp_r, re_r) = ((float(a) for a in t.log_normalizer(key, 20_000)) for t in (full, red))
    x_f, x_r = np.asarray(full.sample(key, 10_000)), np.asarray(red.sample(jax.random.key(1), 10_000))
    acc, drawn = naive_accept(rng, loc, cov, lambda w: rows_hold(w, A, lower, upper), 20_000)
    p_ks = min(ks_min(x_f, acc[:10_000], rng)[0], ks_min(x_r, acc[:10_000], rng)[0])
    ALL_KS.append(p_ks)
    p_n = len(acc) / drawn
    se_n = np.sqrt(p_n * (1 - p_n) / drawn)
    zf, zr = ((np.exp(lp) - p_n) / np.hypot(se_n, np.exp(lp) * re) for lp, re in ((lp_f, re_f), (lp_r, re_r)))
    record("edge", "reduce_constraints: same set, same draws and P", p_ks > P_KS and abs(zf) < Z_MAX and
           abs(zr) < Z_MAX and np.all(rows_hold(x_r, A, lower, upper, 1e-12)), rows=len(A), rows_reduced=len(A_r),
           rejected_full=full.extra_A.shape[0], rejected_reduced=red.extra_A.shape[0], z_full=zf, z_reduced=zr,
           ks_min=p_ks)
    # dependent rows (m <= d), eager and under jit (where they cannot be selected out)
    for seed in range(6):
        rng = np.random.default_rng(5800 + seed)
        d = int(rng.integers(3, 7))
        k = int(rng.integers(1, d))
        A0 = rng.standard_normal((k, d))
        extra = [2.0 * A0[0], A0[0] - 0.5 * A0[-1], A0[0]][seed % 3]
        A = np.vstack([A0, extra])
        cov, loc = random_spd(rng, d), 0.3 * rng.standard_normal(d)
        lower = rng.uniform(-1.5, 0.0, len(A))
        upper = lower + rng.uniform(1.0, 3.0, len(A))
        acc, drawn = naive_accept(rng, loc, cov, lambda w: rows_hold(w, A, lower, upper), 10_000)
        p_n = len(acc) / drawn
        res = {}
        for mode in ("eager", "jit"):
            t = (LinearTruncatedMVN.create(loc, cov, A, lower, upper) if mode == "eager" else
                 jax.jit(lambda l: LinearTruncatedMVN.create(l, cov, A, lower, upper))(jnp.asarray(loc)))
            x = np.asarray(t.sample(key, 10_000, return_info=True)[0])
            good = np.isfinite(x).all(1)
            lp, re = (float(a) for a in t.log_normalizer(key, 20_000))
            z = (np.exp(lp) - p_n) / np.hypot(np.sqrt(p_n * (1 - p_n) / drawn), np.exp(lp) * re)
            p_ks = ks_min(x[good], acc, rng)[0] if good.all() else None
            # a silent failure would be: converged, finite draws, but the wrong law or rows violated
            silent = bool(t.converged) and good.all() and (p_ks < P_KS or not rows_hold(x, A, lower, upper, 1e-9).all())
            res[mode] = dict(converged=bool(t.converged), all_nan=bool(~good.any()), ks_min=p_ks, z=z, silent=silent)
        record("edge", "dependent rows: exact draws or NaN with converged False; P right",
               not res["eager"]["silent"] and not res["jit"]["silent"] and res["eager"]["converged"] and
               abs(res["eager"]["z"]) < Z_MAX and abs(res["jit"]["z"]) < Z_MAX and
               (res["jit"]["converged"] or res["jit"]["all_nan"]), seed=seed, d=d, m=len(A), **res)



# ------------------------------------------------------------------------------- 7. findings, isolated as checks


def check_findings():
    """The problems found by the sections above, each as a small check (see the report of this benchmark)."""
    key = jax.random.key(0)
    # weighted_sample with a row checked by rejection: differentiable without an error, but the derivative of the
    # indicator is taken as 0, while log_normalizer and expectation raise in the same situation
    cov = np.array([[1.0, 0.3], [0.3, 1.0]])
    A = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    lower, upper = np.array([0.0, 0.0, -np.inf]), np.array([np.inf, np.inf, 1.0])
    loc = np.array([0.2, -0.1])

    def log_p_weighted(l):
        u = LinearTruncatedMVN.create(l, cov, A, lower, upper, rows=[0, 1])
        _, logw = u.weighted_sample(key, 400_000)
        return jnp.log(jnp.mean(jnp.exp(logw))) + u.log_bound

    def log_p_exact(l):
        f = lambda x2, x1: st.multivariate_normal(l, cov).pdf([x1, x2])
        return np.log(si.dblquad(f, 0, 1, 0, lambda x1: 1 - x1, epsabs=1e-13)[0])

    out, _ = caught(lambda: np.asarray(jax.grad(log_p_weighted)(jnp.asarray(loc))))
    ref = central_difference(log_p_exact, loc, h=1e-5)
    raised = isinstance(out, Exception)
    raises_elsewhere = isinstance(caught(lambda: jax.grad(lambda l: LinearTruncatedMVN.create(
        l, cov, A, lower, upper, rows=[0, 1]).log_normalizer(key)[0])(jnp.asarray(loc)))[0], TypeError)
    record("findings", "weighted_sample with rows checked by rejection: gradient right or raises",
           raised or np.abs(out - ref).max() < 0.02, grad=None if raised else out, reference=ref,
           log_normalizer_grad_raises=raises_elsewhere)

    # condition_on_observed (t) at large df: the log density should tend to the normal one, with error O(1/df)
    cov3 = np.array([[1.0, 0.3, 0.1], [0.3, 1.0, 0.2], [0.1, 0.2, 1.0]])
    obs, y = np.array([True, True, False]), np.array([0.4, -0.7, np.nan])
    normal = st.multivariate_normal(np.zeros(2), cov3[:2, :2]).logpdf(y[:2])
    for df in (1e8, 1e10, 1e12, 1e14):
        diff = float(condition_on_observed(np.zeros(3), cov3, obs, y, df=df).log_density) - normal
        record("findings", f"condition_on_observed (t) log_density at df = {df:g} -> normal", abs(diff) < 1e-6,
               df=df, diff_from_normal=diff)

    # QMC error bars in two dimensions with a strong correlation (the truncated skew-normal of the guide): the rms
    # error is right, but |z| > 3 is much more frequent than under t_11, while iid points are calibrated
    alpha = 4.0
    d1 = alpha / np.sqrt(1 + alpha**2)
    ref = 0.5 * st.skewnorm(alpha).cdf(0.5)
    S = np.array([[1.0, d1], [d1, 1.0]])
    for qmc in (True, False):
        f = jax.jit(lambda k: mvn_box_log_prob(k, jnp.zeros(2), S, jnp.array([0.0, -jnp.inf]),
                                               jnp.array([jnp.inf, 0.5]), 10_000, qmc=qmc))
        out = [f(jax.random.key(k)) for k in range(300)]
        lp, rel = np.array([float(a) for a, _ in out]), np.array([float(b) for _, b in out])
        err = np.exp(lp) / ref - 1
        z = err / rel
        t3 = 2 * st.t.sf(3, 11) if qmc else 2 * st.norm.sf(3)
        record("findings", f"error bars, 2-d box with correlation 0.97 ({'lattice' if qmc else 'iid'})",
               np.mean(np.abs(z) > 3) < 2 * t3 + 3 * np.sqrt(t3 / len(z)), actual_over_claimed=np.std(err) /
               np.sqrt(np.mean(rel**2)), z_sd=np.std(z), frac_beyond_3=np.mean(np.abs(z) > 3), expected_beyond_3=t3,
               max_abs_z=np.abs(z).max())

    # the t survival function behind the skew-t density (m = 1), against mpmath-free references: SciPy's t.logsf
    from tiltax._sun import _t_log_sf
    cs = np.array([-5.0, -3.0, -1.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 15.0])
    for df in (30.0, 300.0, 1e4, 1e6, 1e8):
        got = np.asarray(_t_log_sf(jnp.asarray(cs), df))
        refs = st.t.logsf(cs, df)
        ok = np.isfinite(refs)
        err = np.abs(got[ok] - refs[ok]) / np.maximum(1, np.abs(refs[ok]))
        err = np.where(np.isfinite(err), err, np.inf)
        record("findings", f"_t_log_sf at df = {df:g} vs SciPy", err.max() < 1e-6, df=df, max_rel_err=err.max(),
               worst_c=cs[ok][err.argmax()], got=got, scipy=refs)

    # a row checked by rejection that can never hold: how long `sample` takes to give up
    cov3 = random_spd(np.random.default_rng(5500), 3)
    A3 = np.array([[1.0, 0.5, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, -1.0]])
    never = LinearTruncatedMVN.create(np.zeros(3), cov3, A3, np.array([0.0, 0.5, -0.5]), np.array([np.inf, 1.0, 1.0]))
    never.sample(key, 10, return_info=True)  # compile the first round size
    t0 = time.perf_counter()
    (x, info), _ = caught(lambda: never.sample(jax.random.key(1), 100, return_info=True))
    seconds = time.perf_counter() - t0
    record("findings", "sample gives up quickly when the rejected rows never hold", seconds < 30,
           seconds=seconds, rounds=info["rounds"], all_nan=bool(np.isnan(np.asarray(x)).all()))



# ------------------------------------------------------------------------- 8. float32 on the default device (GPU)


def check_float32_device():
    """Prepared in float64, cast with astype(float32) and run on the default device (meant for a GPU, where float32
    matmuls may use TF32): draws against naive selection/rejection in float64, strict bounds and rows, P against
    float64, no bound violations."""
    device = str(jax.devices()[0])
    key = jax.random.key(0)
    rng = np.random.default_rng(6000)
    for case in range(4):
        m, d = 1 + case % 3, 3 + case
        joint, Gamma, cov, Delta, loc, gamma, lower, upper = sun_problem(rng, d, m, True)
        lower[0], upper[0] = loc[0] - 0.1, loc[0] + 0.1
        df = None if case % 2 == 0 else 4.0
        mu = np.r_[np.zeros(m), loc]
        acc, _ = naive_accept(rng, mu, joint, selection_mask(m, gamma, lower, upper), 20_000, df,
                              max_draws=40_000_000, chunk=2_000_000)
        dist = (UnifiedSkewNormal.create(loc, cov, Delta, gamma, Gamma, lower=lower, upper=upper) if df is None else
                UnifiedSkewT.create(loc, cov, Delta, gamma, Gamma, df=df, lower=lower, upper=upper))
        d32 = dist.astype(jnp.float32)
        x, info = d32.sample(jax.random.key(case), min(20_000, len(acc)), return_info=True)
        x = np.asarray(x)
        p_ks, ps = ks_min(x.astype(float), acc[:, m:][: len(x)], rng)
        ALL_KS.extend(ps)
        outside = int((~np.all((x >= lower.astype(np.float32)) & (x <= upper.astype(np.float32)), 1)).sum())
        lp32, re32 = (float(a) for a in d32.log_normalizer(key, 20_000))
        lp64, re64 = (float(a) for a in dist.log_normalizer(key, 20_000))
        record("float32", f"{'SUN' if df is None else 'SUT'} float32 on {device}", p_ks > P_KS and outside == 0 and
               int(info["bound_violations"]) == 0 and np.isfinite(x).all() and x.dtype == np.float32 and
               abs(lp32 - lp64) < Z_MAX * max(re32, re64) + 2e-4, m=m, d=d, df=df, ks_min=p_ks, outside_bounds=outside,
               bound_violations=info["bound_violations"], log_p32=lp32, log_p64=lp64, rel_err32=re32)
    for family, make in (("MVN", lambda *a: LinearTruncatedMVN.create(*a)),
                         ("MVT", lambda *a: LinearTruncatedMVT.create(*a, df=3.0))):
        for d, m in ((6, 4), (8, 8), (3, 6), (40, 39)):
            rng = np.random.default_rng(6100 + d + m)
            if d == 40:
                cov, loc = random_spd(rng, d), np.zeros(d)
                A, lower, upper = np.diff(np.eye(d), axis=0), np.zeros(d - 1), np.full(d - 1, np.inf)
            else:
                loc, cov, A, lower, upper = linear_problem(rng, d, m, (1.5, 4.0) if m > d else (0.8, 3.0))
            lin = make(loc, cov, A, lower, upper)
            l32 = lin.astype(jnp.float32)
            x, info = l32.sample(jax.random.key(1), 20_000, return_info=True)
            x = np.asarray(x)
            if d < 40:
                acc, _ = naive_accept(rng, loc, cov, lambda w: rows_hold(w, A, lower, upper), 20_000,
                                      None if family == "MVN" else 3.0)
            else:
                acc = np.asarray(lin.sample(jax.random.key(2), 20_000))  # the float64 draws as the reference
            p_ks, ps = ks_min(x.astype(float), acc[:20_000], rng)
            ALL_KS.extend(ps)
            ax = x @ A.T.astype(np.float32)
            strict = int((~np.all((ax >= lower.astype(np.float32)) & (ax <= upper.astype(np.float32)), 1)).sum())
            loose = int((~rows_hold(x.astype(float), A, lower, upper, 64 * np.finfo(np.float32).eps)).sum())
            lp32, re32 = (float(a) for a in l32.log_normalizer(key, 20_000))
            lp64, re64 = (float(a) for a in lin.log_normalizer(key, 20_000))
            record("float32", f"Linear{family} float32 on {device}", loose == 0 and p_ks > P_KS and np.isfinite(x).all()
                   and int(info["bound_violations"]) == 0 and abs(lp32 - lp64) < Z_MAX * max(re32, re64) + 2e-4, d=d,
                   m=m, rejected_rows=lin.extra_A.shape[0], ks_min=p_ks, rows_violated_strict=strict,
                   rows_violated_64eps=loose, bound_violations=info["bound_violations"], log_p32=lp32, log_p64=lp64)



# --------------------------------------------------------------------- 9. many selection variables: probit posteriors


def check_probit_posterior():
    """The SUN posterior of probit regression (Durante, 2019) with m = 20..60 observations, against self-normalized
    importance sampling from the prior: the marginal likelihood p(y) = E_prior[prod_i Phi(s_i x_i^T beta)], the
    posterior mean and the draws (KS against weighted resampling)."""
    for case, (n_obs, p) in enumerate(((20, 2), (40, 2), (60, 3), (30, 4))):
        rng = np.random.default_rng(7000 + case)
        X = rng.standard_normal((n_obs, p))
        beta0 = rng.normal(0, 0.7, p)
        y = X @ beta0 + rng.standard_normal(n_obs) > 0
        Xs = (2.0 * y - 1.0)[:, None] * X
        xi, Omega = 0.1 * rng.standard_normal(p), random_spd(rng, p)
        sd = np.sqrt(np.diag(Omega))
        post = UnifiedSkewNormal.create(xi, Omega, (Omega @ Xs.T) / sd[:, None], Xs @ xi, Xs @ Omega @ Xs.T + np.eye(n_obs))
        log_p, rel = (float(a) for a in post.log_normalizer(jax.random.key(case), 50_000))
        x, info = post.sample(jax.random.key(100 + case), 10_000, return_info=True)
        x = np.asarray(x)
        b = draw_joint(rng, xi, Omega, 2_000_000)
        logw = log_ndtr(b @ Xs.T).sum(1)
        mx = logw.max()
        w = np.exp(logw - mx)
        p_ref = np.log(w.mean()) + mx
        ess = w.sum() ** 2 / np.sum(w**2)
        se_ref = np.std(w) / np.sqrt(len(w)) / w.mean()  # relative
        z = (np.exp(log_p - p_ref) - 1) / np.hypot(rel, se_ref)
        mean_ref = (w[:, None] * b).sum(0) / w.sum()
        se_mean = np.sqrt(((w[:, None] * (b - mean_ref)) ** 2).sum(0)) / w.sum()
        zm = (x.mean(0) - mean_ref) / np.hypot(x.std(0) / np.sqrt(len(x)), se_mean)
        idx = rng.choice(len(b), size=int(min(10_000, ess / 5)), p=w / w.sum())  # near iid while ess >> size
        p_ks, ps = ks_min(x, b[idx], rng, extra=1)
        ALL_KS.extend(ps)
        Z_LOGNORM.append(z)
        record("probit", f"SUN probit posterior (m = {n_obs}, p = {p}) vs importance sampling", abs(z) < Z_MAX and
               np.abs(zm).max() < Z_MAX and p_ks > P_KS and int(info["bound_violations"]) == 0 and
               bool(post.converged), m=n_obs, p=p, log_p=log_p, log_p_ref=p_ref, rel_err=rel, z=z,
               max_abs_z_mean=np.abs(zm).max(), ks_min=p_ks, ess=ess, acceptance_rate=info["acceptance_rate"])


# ------------------------------------------------------------------------------------------------------------- main

SECTIONS = dict(sun=check_sun_selection, linear=check_linear, gradients=check_gradients, models=check_models,
                transforms=check_transforms, calibration=check_calibration, edge=check_edge_cases,
                sun_more=lambda: check_sun_selection(48, start=48), linear_more=lambda: check_linear(40, start=40),
                findings=check_findings, float32=check_float32_device,
                probit=check_probit_posterior)


def summarize():
    """The uniformity of all KS p-values, the spread of all z-scores of probabilities, and the failures."""
    ps = np.asarray([p for p in ALL_KS if p is not None and np.isfinite(p)])
    if len(ps):
        uni = st.kstest(ps, "uniform").pvalue
        record("summary", "KS p-values are uniform over all sample tests", uni > 1e-3 and ps.min() * len(ps) > 1e-3,
               tests=len(ps), uniformity_pvalue=uni, min_pvalue=ps.min(), bonferroni=ps.min() * len(ps))
    z = np.asarray([v for v in Z_LOGNORM if np.isfinite(v)])
    if len(z):
        record("summary", "z-scores of all probability estimates", np.std(z) < 1.5 and np.mean(np.abs(z) > 4) < 0.02,
               count=len(z), sd=np.std(z), mean=np.mean(z), frac_beyond_3=np.mean(np.abs(z) > 3),
               frac_beyond_4=np.mean(np.abs(z) > 4))
    failed = [r for r in RECORDS if not r["passed"]]
    print(f"{len(RECORDS) - len(failed)} of {len(RECORDS)} checks passed")
    for r in failed:
        print("  failed:", r["section"], "|", r["check"])


def merge(names):
    """Combines the files of sections run separately (in parallel) into the one result file, with the summary."""
    from benchmarks.common import load

    meta = dict(sections=[], seconds={})
    for name in names:
        part = load(f"stress_skew_linear_models_{name}")
        RECORDS.extend(part["records"])
        ALL_KS.extend(part["meta"]["ks_pvalues"])
        Z_LOGNORM.extend(part["meta"]["z_scores"])
        meta["sections"].append(name)
        meta["seconds"].update(part["meta"]["seconds"])
    summarize()
    save("stress_skew_linear_models", RECORDS, ks_threshold=P_KS, z_threshold=Z_MAX, **meta)


if __name__ == "__main__":
    warnings.simplefilter("ignore", RuntimeWarning)
    args = sys.argv[1:]
    if args[:1] == ["merge"]:
        merge(args[1:] or list(SECTIONS))
        sys.exit()
    names = args or list(SECTIONS)
    timing = {}
    for name in names:
        t0 = time.perf_counter()
        SECTIONS[name]()
        timing[name] = time.perf_counter() - t0
        print(f"section {name}: {timing[name]:.0f} s", flush=True)
    if names == list(SECTIONS):
        summarize()
        save("stress_skew_linear_models", RECORDS, sections=names, seconds=timing, ks_threshold=P_KS, z_threshold=Z_MAX)
    else:  # a part, for `merge`
        save("stress_skew_linear_models_" + "_".join(names), RECORDS, sections=names, seconds=timing,
             ks_pvalues=[_plain(p) for p in ALL_KS], z_scores=[_plain(z) for z in Z_LOGNORM])
