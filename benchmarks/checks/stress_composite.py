"""Adversarial check of the composite distributions, `TruncatedMixture` and `TruncatedUnion`, in float64.

Random problems (d = 1 to 6, K = 1 to 8 pieces, normal and Student-t with df down to 1): unions of boxes (random,
nested, identical, touching, with infinite bounds), complements of boxes, of polygons and of polytopes with at most or
more than d rows (dependent rows included), unions of polytopes, and mixtures with a shared box or one box per
component. Each is compared with naive rejection: every draw in the target set, KS tests of the coordinates and random
projections (eager and under `jit`, Bonferroni over all tests), `log_normalizer` against the naive acceptance rate (and
the calibration of `rel_err` over keys), `expectation` and `component_weights` against the naive means and labels,
`weighted_sample` (stratified, and with equal shares under `jit`) for P and the mean, `log_prob` pointwise against the
exact unnormalized density, and `jit`/`vmap` against eager calls.

Targeted checks with exact references: component frequencies by chi-square on separable components with even, dominant
and tiny q_k, with the natural round sizes and with forced small per-piece capacities (frequent round cuts); counts of a
piece with q_k = 1e-4 and 1e-6; gradients against closed forms (complements in 1-d and 2-d, a disjoint union, the
complement of a polytope with respect to loc and A, mixtures with respect to the weights and means, an expectation);
overlapping unions raising under `grad`; densities integrating to 1; edge cases (overlap detection, identical and
nested boxes, one-sided complements, tiny-mass components, input types); and hard problems (far tails, ill-conditioned
covariances, nearly dependent rows, the Cauchy in d = 5).

Every record has `ok`; `known_issue` marks the checks that failed when this script was written (see the report).
Runs in worker processes with one XLA thread each (the CPU is shared): about 15-25 minutes on 4 workers.

    uv run python -m benchmarks.checks.stress_composite             # writes benchmarks/results/stress_composite.json
    uv run python -m benchmarks.checks.stress_composite --workers 2 --count 4
    uv run python -m benchmarks.checks.stress_composite --rerun edges densities   # rerun some, merged into the results
"""

import os

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import argparse
import math
import multiprocessing as mp
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import scipy.stats as st
from scipy import integrate
from scipy.special import logsumexp

from benchmarks.common import load, save
from tiltax import TruncatedMixture, TruncatedMVN, TruncatedUnion, _composite

TOL = 1e-9  # membership tolerance of draws from polytope pieces, relative to 1 + |A| |x|
Z_MAX = 4.5  # |z| above this fails (several hundred z-scores in all)
N_SAMPLE, N_EST, WS_N, N_JIT, N_CAL = 20_000, 20_000, 100_000, 5000, 2048


def tolist(o):
    return float(o) if np.ndim(o) == 0 else np.asarray(o).tolist()


# ------------------------------------------------------------------------------------------------- random problems
def rand_cov(d, rng):
    B = rng.standard_normal((d, d)) / np.sqrt(d)
    s = np.exp(rng.uniform(-0.7, 0.7, d))
    c = B @ B.T + 0.4 * np.eye(d)
    c = c / np.sqrt(np.outer(np.diag(c), np.diag(c)))
    return c * np.outer(s, s)


def draw(rng, loc, cov, df, size):
    z = rng.standard_normal((size, len(loc))) @ np.linalg.cholesky(cov).T
    if df is not None:
        z *= np.sqrt(df / rng.chisquare(df, size=size))[:, None]
    return loc + z


def log_density(x, loc, cov, df):
    return st.multivariate_normal(loc, cov).logpdf(x) if df is None else st.multivariate_t(loc, cov, df=df).logpdf(x)


class Problem:
    """A union (one distribution, K sets), the complement of a set, or a mixture (K distributions, K boxes)."""

    def __init__(self, name, kind, **kw):
        self.name, self.kind = name, kind
        self.__dict__.update(kw)

    def member(self, x, tol=0.0):
        """(n, K): whether the points lie in each piece as the user gave it (boxes, or rows A (K, m, d))."""
        if self.sets == "boxes":
            return np.all((x[:, None] >= self.lowers - tol) & (x[:, None] <= self.uppers + tol), axis=-1)
        ax = np.einsum("kmd,nd->nkm", self.A, x)
        slack = tol * (1 + np.einsum("kmd,nd->nkm", np.abs(self.A), np.abs(x)))
        return np.all((ax >= self.lowers - slack) & (ax <= self.uppers + slack), axis=-1)

    def in_target(self, x, tol=0.0):
        if self.kind == "outside":  # outside the set: some row beyond its bound (by more than -tol)
            A = np.eye(self.d) if self.A_set is None else self.A_set
            ax = x @ A.T
            slack = tol * (1 + np.abs(x) @ np.abs(A).T)
            return ~np.all((ax > self.set_lo + slack) & (ax < self.set_up - slack), axis=1)
        if self.kind == "mixture":
            return self.member(x, tol).any(axis=1)
        return self.member(x, tol).any(axis=1)

    def dfs(self):
        return [None] * self.K if self.df is None else list(np.broadcast_to(self.df, (self.K,)))

    def build(self):
        if self.kind == "mixture":
            return TruncatedMixture.create(self.weights, self.locs, self.covs, self.lowers, self.uppers, df=self.df)
        if self.kind == "outside":
            return TruncatedUnion.outside(self.loc, self.cov, self.set_lo, self.set_up, A=self.A_set, df=self.df)
        A = None if self.sets == "boxes" else self.A_arg
        return TruncatedUnion.create(self.loc, self.cov, self.lowers, self.uppers, A=A, df=self.df)

    def naive(self, rng, want=40_000, max_draws=6_000_000, chunk=500_000):
        """Accepted draws of naive rejection, their components (mixtures) and the number of draws."""
        acc, labels, total = [], [], 0
        while sum(len(a) for a in acc) < want and total < max_draws:
            if self.kind == "mixture":
                k = rng.choice(self.K, size=chunk, p=self.weights / self.weights.sum())
                x = np.empty((chunk, self.d))
                for j, df in enumerate(self.dfs()):
                    x[k == j] = draw(rng, self.locs[j], self.covs[j], df, int(np.sum(k == j)))
                ok = np.all((x >= self.lowers[k]) & (x <= self.uppers[k]), axis=1)
                labels.append(k[ok])
            else:
                x = draw(rng, self.loc, self.cov, self.df, chunk)
                ok = self.in_target(x)
            acc.append(x[ok])
            total += chunk
        return np.concatenate(acc), (np.concatenate(labels) if labels else None), total

    def true_log_density(self, x):
        """The log of the unnormalized target density at x (n, d); -inf outside."""
        if self.kind == "mixture":
            w = self.weights / self.weights.sum()
            terms = np.stack([np.log(w[k]) + log_density(x, self.locs[k], self.covs[k], df)
                              for k, df in enumerate(self.dfs())])
            inside = np.all((x[None] >= self.lowers[:, None]) & (x[None] <= self.uppers[:, None]), axis=-1)
            return logsumexp(np.where(inside, terms, -np.inf), axis=0)
        return np.where(self.in_target(x), log_density(x, self.loc, self.cov, self.df), -np.inf)


def boxes_problem(rng, d, K, df, style):
    loc, cov = 0.3 * rng.standard_normal(d), rand_cov(d, rng)
    sd = np.sqrt(np.diag(cov))
    lowers = loc + sd * rng.uniform(-2.5, 1.0, (K, d))
    uppers = lowers + sd * rng.uniform(0.3, 2.5, (K, d))
    if style == "nested":  # box k inside box k - 1 for odd k
        for k in range(1, K, 2):
            w = uppers[k - 1] - lowers[k - 1]
            lowers[k] = lowers[k - 1] + w * rng.uniform(0.05, 0.4, d)
            uppers[k] = uppers[k - 1] - w * rng.uniform(0.05, 0.4, d)
    elif style == "identical":
        lowers[1], uppers[1] = lowers[0], uppers[0]
    elif style == "touching":  # stacked along coordinate 0
        for k in range(1, K):
            lowers[k], uppers[k] = lowers[k - 1].copy(), uppers[k - 1].copy()
            lowers[k, 0] = uppers[k - 1, 0]
            uppers[k, 0] = lowers[k, 0] + sd[0] * rng.uniform(0.2, 1.0)
    elif style == "infinite":
        lowers[rng.uniform(size=(K, d)) < 0.3] = -np.inf
        uppers[rng.uniform(size=(K, d)) < 0.3] = np.inf
    return Problem(f"union-boxes-{style}", "union", sets="boxes", d=d, K=K, loc=loc, cov=cov, df=df, lowers=lowers,
                   uppers=uppers)


def outside_problem(rng, d, df, infinite):
    loc, cov = 0.3 * rng.standard_normal(d), rand_cov(d, rng)
    half = np.sqrt(np.diag(cov)) * rng.uniform(0.8, 2.5, d)
    lo, up = loc - half * rng.uniform(0.5, 1.5, d), loc + half * rng.uniform(0.5, 1.5, d)
    if infinite:
        lo[rng.uniform(size=d) < 0.3] = -np.inf
        up[rng.uniform(size=d) < 0.3] = np.inf
        if not (np.isfinite(lo).any() or np.isfinite(up).any()):
            up[0] = loc[0] + 1.0
    return Problem(f"outside-box{'-inf' if infinite else ''}", "outside", sets="boxes", d=d, K=2 * d, loc=loc, cov=cov,
                   df=df, A_set=None, set_lo=lo, set_up=up)


def outside_polytope_problem(rng, d, m, df, kind):
    loc, cov = 0.3 * rng.standard_normal(d), rand_cov(d, rng)
    if kind == "hexagon":
        A = np.stack([np.cos(np.arange(6) * np.pi / 3), np.sin(np.arange(6) * np.pi / 3)], 1)
        lo, up = np.full(6, -1.0), np.full(6, 1.0)
    elif kind == "polygon":  # a x >= -r for m random directions: a random convex polygon (bounded if they surround 0)
        ang = np.sort(rng.uniform(0, 2 * np.pi, m))
        A = np.stack([np.cos(ang), np.sin(ang)], 1)
        lo, up = -rng.uniform(0.6, 1.8, m), np.full(m, np.inf)
    else:
        A = rng.standard_normal((m, d))
        if kind == "dependent":
            A[-1] = 2.0 * A[0] + (A[1] if m > 2 else 0.0)
        y_sd, c = np.sqrt(np.einsum("md,de,me->m", A, cov, A)), A @ loc
        lo, up = c - y_sd * rng.uniform(0.8, 2.5, m), c + y_sd * rng.uniform(0.8, 2.5, m)
        if kind == "random":
            lo[rng.uniform(size=m) < 0.2] = -np.inf
    return Problem(f"outside-polytope-{kind}-m{m}", "outside", sets="rows", d=d, K=2 * m, loc=loc, cov=cov, df=df,
                   A_set=A, set_lo=lo, set_up=up)


def polytope_union_problem(rng, d, K, m, df, shared, dependent=False):
    loc, cov = 0.3 * rng.standard_normal(d), rand_cov(d, rng)
    A = rng.standard_normal((m, d)) if shared else rng.standard_normal((K, m, d))
    if dependent:
        A[..., -1, :] = 1.5 * A[..., 0, :]
    Ak = np.array(np.broadcast_to(A, (K, m, d)))
    y_sd = np.sqrt(np.einsum("kmd,de,kme->km", Ak, cov, Ak))
    centers = loc + 0.8 * rng.standard_normal((K, d)) * np.sqrt(np.diag(cov))  # each polytope contains its center
    c = np.einsum("kmd,kd->km", Ak, centers)
    lo, up = c - y_sd * rng.uniform(0.3, 1.5, (K, m)), c + y_sd * rng.uniform(0.3, 1.5, (K, m))
    if dependent:  # loose, so that the dependent row is consistent
        lo[:, -1], up[:, -1] = -np.inf, c[:, -1] + 3 * y_sd[:, -1]
    tag = f"{'shared' if shared else 'perpiece'}{'-dep' if dependent else ''}"
    return Problem(f"union-polytope-m{'gt' if m > d else 'le'}d-{tag}", "union", sets="rows", d=d, K=K, loc=loc,
                   cov=cov, df=df, A=Ak, A_arg=A, lowers=lo, uppers=up)


def mixture_problem(rng, d, K, df, box, weights):
    locs = 1.2 * rng.standard_normal((K, d))
    covs = np.stack([rand_cov(d, rng) for _ in range(K)])
    w = np.maximum(rng.dirichlet(np.full(K, 0.7)), 1e-3) if weights == "dirichlet" else 10 ** rng.uniform(-3, 0, K)
    if box == "shared":
        lo = rng.uniform(-1.5, 0.0, d)
        up = lo + rng.uniform(0.8, 3.0, d)
        if rng.uniform() < 0.3:
            up[rng.integers(d)] = np.inf
        lowers, uppers = np.tile(lo, (K, 1)), np.tile(up, (K, 1))
    else:
        sd = np.sqrt(np.einsum("kii->ki", covs))
        lowers = locs + sd * rng.uniform(-2.0, 0.5, (K, d))
        uppers = lowers + sd * rng.uniform(0.4, 2.5, (K, d))
    if df == "mixed":
        df = rng.choice([1.0, 2.5, 6.0], size=K)
    return Problem(f"mixture-{box}-{weights}", "mixture", sets="boxes", d=d, K=K, weights=w, locs=locs, covs=covs,
                   lowers=lowers, uppers=uppers, df=df)


def make_problem(family, i, rng):
    if family == "boxes":
        style = ["random", "nested", "identical", "touching", "infinite"][i % 5]
        d, K = [1, 3, 5, 2, 6, 4][(i + i // 6) % 6], [8, 3, 6, 2, 5, 1][(i // 2) % 6]
        if style in ("nested", "identical", "touching"):
            K = max(K, 2)
        return boxes_problem(rng, d, K, [None, 1.0, 3.0, None][(i // 2) % 4], style)
    if family == "outside":
        return outside_problem(rng, [1, 2, 3, 5, 6][i % 5], [None, 1.0, None, 4.0][(i // 2) % 4], i % 3 == 1)
    if family == "polyout":
        kind, d, m = [("hexagon", 2, 6), ("polygon", 2, 5), ("random", 3, 3), ("dependent", 3, 3), ("random", 2, 4),
                      ("polygon", 2, 8), ("random", 4, 4), ("random", 3, 5)][i % 8]
        df = None if (m > d or kind != "random") else (3.0 if i % 8 == 6 else None)
        return outside_polytope_problem(rng, d, m, df, kind)
    if family == "polyunion":
        d, K, m, shared, dep = [(2, 2, 1, True, False), (3, 3, 2, True, False), (3, 4, 3, False, False),
                                (2, 3, 4, True, False), (3, 2, 5, False, False), (2, 3, 2, True, True),
                                (5, 3, 4, False, False), (3, 2, 3, False, True)][i % 8]
        df = None if (m > d or dep) else [2.0, None][(i // 8) % 2]
        return polytope_union_problem(rng, d, K, m, df, shared, dep)
    if family == "mixture":
        d, K = [1, 2, 3, 5][i % 4], [3, 8, 1, 6][(i + i // 4) % 4]
        df = [None, "mixed", 3.0, None][(i // 2) % 4]
        return mixture_problem(rng, d, K, df, ["shared", "per"][i % 2], ["dirichlet", "loguniform"][(i // 3) % 2])
    raise ValueError(family)


def ks_pvalues(x, ref, rng, n_proj=2):
    d = x.shape[1]
    dirs = [np.ones(1)] if d == 1 else list(np.eye(d)) + [v / np.linalg.norm(v) for v in rng.standard_normal((n_proj, d))]
    return [float(st.ks_2samp(x @ v, ref @ v).pvalue) for v in dirs]


def ident(z):
    return z


LN = jax.jit(lambda t, k: t.log_normalizer(k, N_EST))
LN_CAL = jax.jit(lambda t, k: t.log_normalizer(k, N_CAL))
LN_CAL_V = jax.jit(lambda t, ks: jax.vmap(lambda k: t.log_normalizer(k, N_CAL)[0])(ks))
WS_JIT = jax.jit(lambda t, k: t.weighted_sample(k, WS_N))
SAMPLE_JIT = jax.jit(lambda t, k: t.sample(k, N_JIT))


def check_problem(prob, seed, calib_reps=8):
    rng = np.random.default_rng(seed)
    rec = dict(check="random", family=prob.kind, name=prob.name, d=prob.d, K=prob.K, seed=seed,
               df=None if prob.df is None else np.atleast_1d(prob.df).tolist())
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t = prob.build()
    rec.update(warnings_create=[str(w.message)[:120] for w in caught], overlapping=bool(t.overlapping),
               components=type(t.components).__name__, K_built=int(t.num_components), converged=bool(t.converged))
    q = np.asarray(t.proposal_probs)
    rec["q_min"] = float(q[q > 0].min())
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.key(seed), 5)
    x, info = t.sample(k1, N_SAMPLE, return_info=True)
    x = np.asarray(x)
    finite = np.all(np.isfinite(x), axis=1)
    tol = 0.0 if prob.sets == "boxes" else TOL
    rec.update(num_accepted=int(info["num_accepted"]), bound_violations=int(info["bound_violations"]),
               acceptance_rate=float(info["acceptance_rate"]), rounds=int(info["rounds"]),
               nan_rows=int((~finite).sum()), outside_draws=int((~prob.in_target(x[finite], tol)).sum()))
    xr, lab, total = prob.naive(rng)
    p_ref = len(xr) / total
    se_ref = math.sqrt(p_ref * (1 - p_ref) / total)
    rec.update(naive_accepted=len(xr), naive_draws=total, p_ref=p_ref)
    if len(xr) < 2000:
        rec["skipped"] = "naive rejection too rare"
        return rec
    rec["ks_pvalues"] = ks_pvalues(x[finite], xr[:20_000], rng)
    # probability: against naive rejection, under jit, and the calibration of rel_err over keys (and vmap over them)
    log_p, rel = t.log_normalizer(k2, N_EST)
    p_hat = float(np.exp(log_p))
    rec.update(p_hat=p_hat, rel_err=float(rel), z_p=(p_hat - p_ref) / math.hypot(float(rel) * p_hat, se_ref),
               jit_diff=float(abs(float(LN(t, k2)[0]) - float(log_p))))
    keys = jax.random.split(k5, calib_reps)
    reps = [LN_CAL(t, k) for k in keys]
    ps, rels = np.exp([float(r[0]) for r in reps]), np.array([float(r[1]) for r in reps])
    rec["calib_ratio"] = (float(np.std(ps, ddof=1) / np.mean(ps) / np.sqrt(np.mean(rels**2)))
                          if np.mean(rels) > 1e-13 else None)  # spread of P-hat over keys / reported rel_err
    rec["vmap_diff"] = float(np.max(np.abs(np.asarray(LN_CAL_V(t, keys)) - np.log(ps))))
    rec["eager_jit_diff"] = float(abs(float(t.log_normalizer(keys[0], N_CAL)[0]) - np.log(ps[0])))
    # expectation and the component weights pi_k
    est, se, inf = t.expectation(k3, ident, N_EST, return_info=True)
    est, se = np.asarray(est), np.asarray(se)
    ref_mean, ref_se = xr.mean(0), xr.std(0) / np.sqrt(len(xr))
    rec["z_mean"] = ((est - ref_mean) / np.hypot(se, ref_se)).tolist()
    if prob.kind != "outside":
        if prob.kind == "mixture":
            ref_pi = np.bincount(lab, minlength=prob.K) / len(lab)
        else:  # pi_k = E[1{X in B_k} / N(X)]
            mem = prob.member(xr)
            ref_pi = (mem / np.maximum(mem.sum(1, keepdims=True), 1)).mean(0)
        pi = np.asarray(inf["component_weights"])
        rec["z_pi_max"] = float(np.max(np.abs(pi - ref_pi) / np.sqrt(np.maximum(ref_pi * (1 - ref_pi), 1e-12) / len(xr))))
    # weighted_sample: stratified (eager) and equal shares (jit); P = mean(w) exp(log_bound) and the weighted mean
    for tag, (xw, lw) in (("ws", t.weighted_sample(k4, WS_N)), ("ws_jit", WS_JIT(t, k4))):
        xw, w = np.asarray(xw), np.exp(np.asarray(lw))
        bound = float(np.exp(t.log_bound))
        rec[f"z_p_{tag}"] = (w.mean() * bound - p_ref) / math.hypot(w.std() / np.sqrt(len(w)) * bound, se_ref)
        mw = (w[:, None] * xw).sum(0) / w.sum()
        ess = w.sum() ** 2 / (w**2).sum()
        sd = np.sqrt((w[:, None] * (xw - mw) ** 2).sum(0) / w.sum())
        rec[f"z_mean_{tag}"] = ((mw - ref_mean) / np.hypot(sd / np.sqrt(ess), ref_se)).tolist()
        rec[f"{tag}_positive_weight_outside"] = int((~prob.in_target(xw[w > 0], tol)).sum())
    # log_prob pointwise against the exact unnormalized density, at accepted and at untruncated points
    other = (prob.locs[0], prob.covs[0]) if prob.kind == "mixture" else (prob.loc, prob.cov)
    pts = np.concatenate([xr[:2000], draw(rng, *other, None, 2000)])
    lp_t, lp_true = np.asarray(t.log_prob(pts, 0.0)), prob.true_log_density(pts)
    both = np.isfinite(lp_true) & np.isfinite(lp_t)
    rec["log_prob_support_mismatch"] = int(np.sum(np.isfinite(lp_true) != np.isfinite(lp_t)))
    rec["log_prob_max_diff"] = float(np.max(np.abs(lp_t[both] - lp_true[both]), initial=0.0))
    # sampling under jit (every piece draws batch_size proposals per round)
    xj = np.asarray(SAMPLE_JIT(t, k1))
    fin = np.all(np.isfinite(xj), axis=1)
    rec.update(jit_nan_rows=int((~fin).sum()), jit_outside_draws=int((~prob.in_target(xj[fin], tol)).sum()),
               ks_jit_pvalues=ks_pvalues(xj[fin], xr[:20_000], rng, n_proj=1))
    rec["seconds"] = time.perf_counter() - t0
    return rec


def judge_random(rec, ks_threshold):
    """Fail reasons of a random problem (the KS threshold is Bonferroni over all KS tests)."""
    if "error" in rec or "skipped" in rec:
        return [rec.get("error", rec.get("skipped"))] if "error" in rec else []
    bad = []
    if not rec["converged"]:
        bad.append("not converged")
    for k in ("bound_violations", "nan_rows", "outside_draws", "jit_nan_rows", "jit_outside_draws",
              "ws_positive_weight_outside", "ws_jit_positive_weight_outside", "log_prob_support_mismatch"):
        if rec[k]:
            bad.append(f"{k}={rec[k]}")
    if rec["num_accepted"] != N_SAMPLE:
        bad.append("incomplete")
    if min(rec["ks_pvalues"] + rec["ks_jit_pvalues"]) < ks_threshold:
        bad.append("KS")
    for k in ("z_p", "z_p_ws", "z_p_ws_jit"):
        if abs(rec[k]) > Z_MAX:
            bad.append(f"{k}={rec[k]:.1f}")
    for k in ("z_mean", "z_mean_ws", "z_mean_ws_jit"):
        if np.max(np.abs(rec[k])) > Z_MAX:
            bad.append(f"{k}")
    if rec.get("z_pi_max", 0) > Z_MAX + 0.5:
        bad.append("component_weights")
    if rec["log_prob_max_diff"] > 1e-8:
        bad.append("log_prob")
    if max(rec["jit_diff"], rec["vmap_diff"], rec["eager_jit_diff"]) > 1e-10:
        bad.append("jit/vmap")
    return bad


def run_family(family, start, count, seed):
    rng = np.random.default_rng([seed, start])
    out = []
    for i in range(start, start + count):
        p = make_problem(family, i, rng)
        try:
            out.append(check_problem(p, seed * 10_000 + i))
        except Exception as e:
            out.append(dict(check="random", family=p.kind, name=p.name, d=p.d, K=p.K, seed=seed * 10_000 + i,
                            error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-1500:]))
    return out


# ------------------------------------------------------------------------------------------------ exact references
def box_prob_diag(loc, sd, lo, up):
    return float(np.prod(st.norm.cdf((up - loc) / sd) - st.norm.cdf((lo - loc) / sd)))


def bvn_box(mu, S, lo, up):
    """P(lo <= Y <= up) for Y ~ N(mu, S) in 2-d, by quadrature over Y_0 (to about 1e-13)."""
    s0, beta = math.sqrt(S[0, 0]), S[1, 0] / S[0, 0]
    s1 = math.sqrt(S[1, 1] - S[1, 0] ** 2 / S[0, 0])

    def f(y0):
        m = mu[1] + beta * (y0 - mu[0])
        return st.norm.pdf(y0, mu[0], s0) * (st.norm.cdf((up[1] - m) / s1) - st.norm.cdf((lo[1] - m) / s1))

    return integrate.quad(f, max(lo[0], mu[0] - 40 * s0), min(up[0], mu[0] + 40 * s0), epsabs=0, epsrel=1e-13,
                          limit=500)[0]


def chi2_labels(counts, expected):
    keep = expected >= 5
    obs, ex = counts[keep], expected[keep]
    if (~keep).any():
        obs, ex = np.r_[obs, counts[~keep].sum()], np.r_[ex, expected[~keep].sum()]
    return float(st.chisquare(obs, ex * obs.sum() / ex.sum()).pvalue)


def lag1_permutation_p(lab, K, rng, reps=1000):
    """p-value of the chi-square statistic of the lag-1 transition table against its permutation distribution (the
    asymptotic test is invalid with rare components)."""

    def stat(v):
        T = np.zeros((K, K))
        np.add.at(T, (v[:-1], v[1:]), 1)
        E = T.sum(1, keepdims=True) * T.sum(0, keepdims=True) / T.sum()
        return float(np.sum(np.where(E > 0, (T - E) ** 2 / np.where(E > 0, E, 1.0), 0.0)))

    s0 = stat(lab)
    return (1 + sum(stat(rng.permutation(lab)) >= s0 for _ in range(reps))) / (1 + reps)


def labels_mixture():
    # Five components 12 sd apart along x0, diagonal covariances: pi_k = w_k P_k / P is exact, and a draw's component is
    # where it lies. Forced capacities (proposals per piece and round) make most rounds end at a cut.
    K = 5
    locs = np.stack([np.arange(K) * 12.0, np.zeros(K)], 1)
    sds = np.array([[1.0, 1.0], [0.7, 1.3], [1.2, 0.5], [0.9, 0.9], [1.0, 2.0]])
    covs = np.stack([np.diag(s**2) for s in sds])
    lowers = locs + np.array([[-0.5, -1.0], [0.3, -2.0], [-3.0, 0.2], [-1.0, -1.0], [1.5, -0.5]])
    uppers = locs + np.array([[2.0, 1.5], [2.0, 2.0], [3.0, 1.0], [0.5, 3.0], [3.0, 0.5]])
    pk = np.array([box_prob_diag(locs[k], sds[k], lowers[k], uppers[k]) for k in range(K)])
    out = []
    for wname, w in (("even", np.full(K, 0.2)), ("dominant", np.array([0.995, 0.003, 0.001, 0.0007, 0.0003])),
                     ("tail", np.array([0.3, 0.3, 0.3, 0.0999, 1e-4]))):
        w = w / w.sum()
        pi = w * pk / np.sum(w * pk)
        mix = TruncatedMixture.create(w, locs, covs, lowers, uppers)
        for cname, n, b, caps in (("natural", 200_000, None, None), ("cap1", 60_000, 256, (1,) * K),
                                  ("uneven", 60_000, 512, (64, 4, 1, 16, 1)), ("dom_small", 60_000, 1024, (16, 1, 1, 1, 1)),
                                  ("big_b", 60_000, 4096, (256, 64, 16, 16, 16))):
            if caps is None:
                x, info = mix.sample(jax.random.key(11), n, return_info=True)
            else:
                x, info = _composite._sample(jax.random.key(12), mix, n, b, caps, 1_000_000)
            x = np.asarray(x)
            lab = np.argmin(np.abs(x[:, :1] - locs[:, 0]), axis=1)
            counts = np.bincount(lab, minlength=K)
            ks = [float(st.kstest(x[lab == k, 0], st.truncnorm((lowers[k, 0] - locs[k, 0]) / sds[k, 0],
                                                                  (uppers[k, 0] - locs[k, 0]) / sds[k, 0], locs[k, 0],
                                                                  sds[k, 0]).cdf).pvalue)
                  for k in range(K) if counts[k] >= 50]
            dup = len(x) - len(np.unique(x, axis=0))
            r = dict(check="labels_mixture", case=f"{wname}/{cname}", counts=counts.tolist(),
                     expected=np.round(n * pi, 1).tolist(), q=np.asarray(mix.proposal_probs).tolist(),
                     rounds=int(info["rounds"]), chi2_p=chi2_labels(counts, n * pi), ks_min=min(ks),
                     lag1_p=lag1_permutation_p(lab, K, np.random.default_rng(0)), duplicates=dup,
                     in_box=bool(np.all(np.all((x >= lowers[lab]) & (x <= uppers[lab]), 1))))
            r["ok"] = bool(r["chi2_p"] > 1e-3 and r["ks_min"] > 1e-3 / len(ks) and r["lag1_p"] > 1e-3 and not dup
                           and r["in_box"] and int(info["num_accepted"]) == n)
            out.append(r)
    return out


def labels_union():
    # Separable clusters of a union of boxes (two clusters of two overlapping or nested boxes), diagonal covariance.
    loc, sd = np.zeros(2), np.array([1.0, 1.0])
    lowers = np.array([[-3.0, -1.0], [-0.5, -0.5], [0.0, -2.0], [2.5, -1.0], [2.7, -0.5], [5.0, -1.0]])
    uppers = np.array([[-2.0, 1.0], [0.5, 1.5], [1.0, 0.5], [4.0, 1.0], [3.5, 0.5], [7.0, 1.0]])
    centers = np.array([-2.5, 0.25, 3.25, 6.0])
    p = lambda lo, up: box_prob_diag(loc, sd, lo, up) if np.all(lo < up) else 0.0
    pair = lambda i, j: p(lowers[i], uppers[i]) + p(lowers[j], uppers[j]) - p(np.maximum(lowers[i], lowers[j]),
                                                                                np.minimum(uppers[i], uppers[j]))
    pc = np.array([p(lowers[0], uppers[0]), pair(1, 2), pair(3, 4), p(lowers[5], uppers[5])])
    u = TruncatedUnion.create(loc, np.diag(sd**2), lowers, uppers)
    lp, rel = u.log_normalizer(jax.random.key(0), 100_000)
    out = [dict(check="labels_union", case="log_normalizer", P=pc.sum(), P_hat=float(np.exp(lp)), rel_err=float(rel),
                z=(float(np.exp(lp)) - pc.sum()) / (float(rel) * pc.sum()), overlapping=bool(u.overlapping))]
    out[0]["ok"] = bool(abs(out[0]["z"]) < Z_MAX and u.overlapping)
    for cname, n, b, caps in (("natural", 200_000, None, None), ("cap1", 60_000, 256, (1,) * 6),
                              ("uneven", 60_000, 512, (1, 64, 4, 16, 1, 4))):
        if caps is None:
            x, info = u.sample(jax.random.key(1), n, return_info=True)
        else:
            x, info = _composite._sample(jax.random.key(2), u, n, b, caps, 1_000_000)
        x = np.asarray(x)
        lab = np.argmin(np.abs(x[:, :1] - centers), axis=1)
        counts = np.bincount(lab, minlength=4)
        c1 = x[lab == 1]  # the share of the intersection of the overlapping pair: no double counting
        lo, up = np.maximum(lowers[1], lowers[2]), np.minimum(uppers[1], uppers[2])
        frac, exact = np.mean(np.all((c1 >= lo) & (c1 <= up), 1)), p(lo, up) / pc[1]
        r = dict(check="labels_union", case=cname, counts=counts.tolist(), expected=np.round(n * pc / pc.sum(), 1).tolist(),
                 chi2_p=chi2_labels(counts, n * pc / pc.sum()), rounds=int(info["rounds"]),
                 intersection_z=(frac - exact) / math.sqrt(exact * (1 - exact) / len(c1)),
                 in_union=bool(np.all(np.any(np.all((x[:, None] >= lowers) & (x[:, None] <= uppers), -1), 1))))
        r["ok"] = bool(r["chi2_p"] > 1e-3 and abs(r["intersection_z"]) < Z_MAX and r["in_union"])
        out.append(r)
    return out


def tiny_q():
    out = []
    for qt, n in ((1e-4, 2_000_000), (1e-6, 10_000_000)):  # d = 1, equal P_k, so pi = w
        mix = TruncatedMixture.create(np.array([1 - qt, qt]), np.array([[0.0], [30.0]]), np.ones((2, 1, 1)),
                                      np.array([[-1.0], [29.0]]), np.array([[1.0], [31.0]]))
        x, info = mix.sample(jax.random.key(3), n, return_info=True)
        c, lam = int(np.sum(np.asarray(x)[:, 0] > 15)), n * qt
        r = dict(check="tiny_q", case=f"mixture q={qt:g}", count=c, expected=lam, rounds=int(info["rounds"]),
                 p=float(2 * min(st.poisson.cdf(c, lam), st.poisson.sf(c - 1, lam))))
        r["ok"] = r["p"] > 1e-3
        out.append(r)
        del x
    # a union with a piece of relative mass 4e-5 and one proposal per round for it (a cut in most rounds)
    u = TruncatedUnion.create(np.zeros(1), np.eye(1), np.array([[-1.0], [4.0]]), np.array([[1.0], [4.5]]))
    p0, p1 = st.norm.cdf(1) - st.norm.cdf(-1), st.norm.cdf(4.5) - st.norm.cdf(4.0)
    n = 4_000_000
    x, info = _composite._sample(jax.random.key(5), u, n, 8192, (8192, 1), 100_000)
    c, lam = int(np.sum(np.asarray(x)[:, 0] > 2)), n * p1 / (p0 + p1)
    r = dict(check="tiny_q", case="union cut on the tiny piece", count=c, expected=lam, rounds=int(info["rounds"]),
             p=float(2 * min(st.poisson.cdf(c, lam), st.poisson.sf(c - 1, lam))))
    r["ok"] = r["p"] > 1e-3
    out.append(r)
    return out


def gradients():
    key, h, out = jax.random.key(0), 1e-6, []

    def add(case, exact, grad, tol, **kw):
        exact, grad = np.asarray(exact, float), np.asarray(grad, float)
        err = float(np.max(np.abs(grad - exact)))
        out.append(dict(check="gradients", case=case, exact=exact.tolist(), grad=grad.tolist(), max_abs_err=err,
                        tol=tol, ok=bool(err <= tol), **kw))

    # complement of [a, b] in 1-d, normal and Student-t: d log P / d (mu, a, b, s)
    th = np.array([0.3, -1.2, 0.9, 1.3])
    for df in (None, 3.0, 1.0):
        dist = st.norm if df is None else st.t(df)
        P = lambda mu, a, b, s: dist.cdf((a - mu) / s) + dist.sf((b - mu) / s)
        exact = [(np.log(P(*(th + h * e))) - np.log(P(*(th - h * e)))) / (2 * h) for e in np.eye(4)]

        def lp(theta, df=df):
            mu, a, b, s = theta
            u = TruncatedUnion.outside(jnp.reshape(mu, (1,)), jnp.reshape(s**2, (1, 1)), a, b, df=df, pilot=0)
            return u.log_normalizer(key, 20_000)[0]

        add(f"outside 1-d log_normalizer df={df}", exact, jax.grad(lp)(jnp.asarray(th)), 1e-6 if df is None else 2e-3)
        if df is None:
            def lw(theta):
                mu, a, b, s = theta
                u = TruncatedUnion.outside(jnp.reshape(mu, (1,)), jnp.reshape(s**2, (1, 1)), a, b, pilot=0)
                return jnp.log(jnp.mean(jnp.exp(u.weighted_sample(key, 50_000)[1]))) + u.log_bound

            add("outside 1-d weighted_sample", exact, jax.grad(lw)(jnp.asarray(th)), 1e-6)
    # complement of a correlated box in 2-d (reference: bivariate quadrature)
    cov = np.array([[1.0, 0.6], [0.6, 1.5]])
    lo, up, loc, hh = np.array([-1.0, -1.5]), np.array([1.2, 0.8]), np.array([0.2, -0.3]), 1e-4
    P2 = lambda m: 1 - bvn_box(m, cov, lo, up)
    exact = [(np.log(P2(loc + hh * e)) - np.log(P2(loc - hh * e))) / (2 * hh) for e in np.eye(2)]
    f = lambda m: TruncatedUnion.outside(m, cov, lo, up, pilot=0).log_normalizer(key, 200_000)[0]
    add("outside 2-d correlated", exact, jax.grad(f)(jnp.asarray(loc)), 1e-4)
    # a disjoint union of three boxes (two touching), diagonal covariance: exact
    sd = np.array([1.0, 0.8])
    lowers, uppers = np.array([[-1.0, -1.0], [0.5, -1.0], [-2.0, 1.0]]), np.array([[0.5, 1.0], [1.5, 1.0], [2.0, 2.0]])
    Pu = lambda m: sum(box_prob_diag(m, sd, lowers[k], uppers[k]) for k in range(3))
    exact = [(np.log(Pu(loc + hh * e)) - np.log(Pu(loc - hh * e))) / (2 * hh) for e in np.eye(2)]
    fu = lambda m: TruncatedUnion.create(m, np.diag(sd**2), lowers, uppers, pilot=0).log_normalizer(key, 4096)[0]
    add("disjoint union 2-d", exact, jax.grad(fu)(jnp.asarray(loc)), 1e-6,
        overlapping=bool(TruncatedUnion.create(loc, np.diag(sd**2), lowers, uppers).overlapping))
    # complement of a polytope with 2 rows in 2-d, with respect to loc and A
    A = np.array([[1.0, 0.5], [-0.4, 1.0]])
    Pp = lambda m, A: 1 - bvn_box(A @ m, A @ cov @ A.T, lo, up)
    fp = lambda m, A: TruncatedUnion.outside(m, cov, lo, up, A=A, pilot=0).log_normalizer(key, 200_000)[0]
    gl, gA = jax.grad(fp, argnums=(0, 1))(jnp.asarray(loc), jnp.asarray(A))
    add("outside polytope 2-d d/dloc", [(np.log(Pp(loc + hh * e, A)) - np.log(Pp(loc - hh * e, A))) / (2 * hh)
                                        for e in np.eye(2)], gl, 1e-4)
    E = np.eye(4).reshape(4, 2, 2) * hh
    add("outside polytope 2-d d/dA", np.reshape([(np.log(Pp(loc, A + e)) - np.log(Pp(loc, A - e))) / (2 * hh)
                                                 for e in E], (2, 2)), gA, 1e-4)
    # mixtures: with respect to the unnormalized weights and the means, 1-d (normal, t) and 2-d per-component boxes
    w = np.array([0.5, 0.3, 0.2])
    locs, sds = np.array([[0.0], [1.0], [-1.5]]), np.array([1.0, 0.5, 2.0])
    for df in (None, 2.0):
        cdf = st.norm.cdf if df is None else (lambda z, df=df: st.t.cdf(z, df))
        Pm = lambda w, mus: float(np.sum(w / w.sum() * (cdf((1.4 - mus) / sds) - cdf((-0.7 - mus) / sds))))
        fm = lambda w_, l_, df=df: TruncatedMixture.create(w_, l_, (sds**2)[:, None, None], -0.7, 1.4, df=df,
                                                           pilot=0).log_normalizer(key, 4096)[0]
        gw, gl = jax.grad(fm, argnums=(0, 1))(jnp.asarray(w), jnp.asarray(locs))
        tol = 1e-6 if df is None else 2e-3
        add(f"mixture 1-d d/dw df={df}", [(np.log(Pm(w + hh * e, locs[:, 0])) - np.log(Pm(w - hh * e, locs[:, 0])))
                                          / (2 * hh) for e in np.eye(3)], gw, tol)
        add(f"mixture 1-d d/dloc df={df}", [(np.log(Pm(w, locs[:, 0] + hh * e)) - np.log(Pm(w, locs[:, 0] - hh * e)))
                                            / (2 * hh) for e in np.eye(3)], np.asarray(gl)[:, 0], tol)
    locs2 = np.array([[0.0, 0.5], [1.0, -1.0], [-1.0, 0.0]])
    sds2 = np.array([[1.0, 0.7], [0.5, 1.2], [1.5, 1.0]])
    lows2, ups2 = np.array([[-0.5, -1.0], [0.0, -2.0], [-2.0, -0.5]]), np.array([[1.0, 1.0], [2.0, 0.0], [0.0, 1.5]])
    covs2 = np.stack([np.diag(s**2) for s in sds2])
    Pm2 = lambda w, mus: sum(w[k] / w.sum() * box_prob_diag(mus[k], sds2[k], lows2[k], ups2[k]) for k in range(3))
    exw = [(np.log(Pm2(w + hh * e, locs2)) - np.log(Pm2(w - hh * e, locs2))) / (2 * hh) for e in np.eye(3)]
    exl = np.reshape([(np.log(Pm2(w, locs2 + e)) - np.log(Pm2(w, locs2 - e))) / (2 * hh)
                      for e in np.eye(6).reshape(6, 3, 2) * hh], (3, 2))
    fm2 = lambda w_, l_: TruncatedMixture.create(w_, l_, covs2, lows2, ups2, pilot=0).log_normalizer(key, 4096)[0]

    def fm2w(w_, l_):
        m = TruncatedMixture.create(w_, l_, covs2, lows2, ups2, pilot=0)
        return jnp.log(jnp.mean(jnp.exp(m.weighted_sample(key, 30_000)[1]))) + m.log_bound

    for name, fn in (("log_normalizer", fm2), ("weighted_sample", fm2w)):
        gw, gl = jax.grad(fn, argnums=(0, 1))(jnp.asarray(w), jnp.asarray(locs2))
        add(f"mixture 2-d {name} d/dw", exw, gw, 1e-6)
        add(f"mixture 2-d {name} d/dloc", exl, gl, 1e-6)
    # an expectation of a disjoint union: d E[X] / d mu for the complement of [a, b] in 1-d
    mean = lambda mu: mu + (st.norm.pdf(0.9 - mu) - st.norm.pdf(-1.2 - mu)) / (st.norm.cdf(-1.2 - mu) + st.norm.sf(0.9 - mu))
    fe = lambda m: TruncatedUnion.outside(jnp.reshape(m, (1,)), np.eye(1), -1.2, 0.9, pilot=0).expectation(
        key, lambda x: x[0], 200_000)[0]
    add("outside 1-d expectation", (mean(0.3 + 1e-5) - mean(0.3 - 1e-5)) / 2e-5, jax.grad(fe)(0.3), 2e-3)
    # overlapping unions raise under grad and jacfwd; log_prob stays differentiable in x
    lo_o, up_o = np.array([[-1.0, -1.0], [0.0, -0.5]]), np.array([[0.5, 1.0], [1.5, 1.5]])
    Ao = np.array([[[1.0, 1.0], [1.0, -1.0]], [[1.0, 0.0], [0.5, 1.0]]])
    for tag, mk in (("boxes", lambda m: TruncatedUnion.create(m, cov, lo_o, up_o, pilot=0)),
                    ("frames", lambda m: TruncatedUnion.create(m, cov, lo_o, up_o, A=Ao, pilot=0)),
                    ("boxes t", lambda m: TruncatedUnion.create(m, cov, lo_o, up_o, df=3.0, pilot=0))):
        res = {}
        for meth, transform, call in (
                ("log_normalizer", jax.grad, lambda t: t.log_normalizer(key, 1024)[0]),
                ("expectation", jax.grad, lambda t: t.expectation(key, lambda x: x[0], 1024)[0]),
                ("weighted_sample", jax.grad, lambda t: jnp.sum(jnp.exp(t.weighted_sample(key, 64)[1]))),
                ("log_normalizer jacfwd", jax.jacfwd, lambda t: t.log_normalizer(key, 1024)[0])):
            try:
                transform(lambda m: call(mk(m)))(jnp.asarray(loc))
                res[meth] = "no error"
            except TypeError as e:
                res[meth] = "raised" if "not differentiable" in str(e) else f"TypeError: {e}"
        t = mk(loc)
        gx = jax.grad(lambda x: t.log_prob(x, 0.0))(jnp.array([0.2, 0.1]))
        res["log_prob d/dx finite"] = bool(np.all(np.isfinite(np.asarray(gx))))
        out.append(dict(check="gradients", case=f"overlapping {tag} raises", result=res,
                        ok=all(v == "raised" for k, v in res.items() if k != "log_prob d/dx finite")
                        and res["log_prob d/dx finite"]))
    # the guide: pieces with more rows than dimensions need concrete arguments in `create`, so they have no gradients
    HEX = np.stack([np.cos(np.arange(6) * np.pi / 3), np.sin(np.arange(6) * np.pi / 3)], 1)
    try:
        g = jax.grad(lambda m: TruncatedUnion.outside(m, cov, -1.0, 1.0, A=HEX, pilot=0).log_normalizer(key)[0])(
            jnp.asarray(loc))
        res = f"gradient {np.asarray(g).tolist()}"
    except Exception as e:
        res = f"{type(e).__name__}: {str(e)[:150]}"
    out.append(dict(check="gradients", case="outside hexagon (m > d) d/dloc raises, as the guide states", result=res,
                    ok=res.startswith("ValueError") and "concrete" in res))
    return out


def densities():
    key, out = jax.random.key(0), []

    def integral_1d(t, lp, breaks):
        # Gauss-Legendre on theta = arctan(x) between the breakpoints (exact for the Cauchy, fine for the normal)
        th = np.r_[-np.pi / 2, np.arctan(sorted(b for b in breaks if np.isfinite(b))), np.pi / 2]
        g, gw = np.polynomial.legendre.leggauss(400)
        total = 0.0
        for a, b in zip(th[:-1], th[1:]):
            if b <= a:
                continue
            tt = 0.5 * (b - a) * g + 0.5 * (a + b)
            x = np.tan(tt)
            total += 0.5 * (b - a) * float(np.sum(gw * np.exp(np.asarray(t.log_prob(x[:, None], lp))) / np.cos(tt) ** 2))
        return total

    lowers, uppers = np.array([[-1.0], [0.0], [0.5], [3.0]]), np.array([[0.5], [2.0], [1.0], [np.inf]])
    for df in (None, 1.0):
        u = TruncatedUnion.create(np.array([0.2]), np.array([[1.3]]), lowers, uppers, df=df)
        lp, rel = u.log_normalizer(key, 100_000)
        dist = st.norm(0.2, math.sqrt(1.3)) if df is None else st.t(1.0, 0.2, math.sqrt(1.3))
        P = dist.cdf(2) - dist.cdf(-1) + dist.sf(3)
        tot = integral_1d(u, lp, [-1, 0.5, 0, 2, 1, 3])
        out.append(dict(check="densities", case=f"overlapping union 1-d df={df}", integral=tot, rel_err=float(rel),
                        z_P=(float(np.exp(lp)) - P) / (float(rel) * P),
                        ok=bool(abs(tot - 1) < 5 * float(rel) + 1e-6 and abs((float(np.exp(lp)) - P) / (float(rel) * P)) < Z_MAX)))
    o = TruncatedUnion.outside(np.array([0.2]), np.array([[1.3]]), -1.0, 0.5)
    lp, _ = o.log_normalizer(key, 4096)
    tot = integral_1d(o, lp, [-1.0, 0.5])
    out.append(dict(check="densities", case="outside 1-d", integral=tot, ok=bool(abs(tot - 1) < 1e-8)))
    m = TruncatedMixture.create(np.array([0.2, 0.5, 0.3]), np.array([[0.0], [1.0], [-2.0]]),
                                np.array([[[1.0]], [[0.3]], [[2.0]]]), np.array([[-1.0], [0.5], [-np.inf]]),
                                np.array([[1.0], [3.0], [0.0]]), df=np.array([1.0, 4.0, 2.0]))
    lp, rel = m.log_normalizer(key, 100_000)
    tot = integral_1d(m, lp, [-1, 1, 0.5, 3, 0])
    out.append(dict(check="densities", case="t mixture 1-d, one box per component", integral=tot, rel_err=float(rel),
                    ok=bool(abs(tot - 1) < 5 * float(rel) + 1e-6)))
    # 2-d: by importance sampling from the untruncated distribution g, int p = E_g[p(X) / g(X)] (a grid has errors of
    # ~5e-3 where the boundaries miss the grid lines); the tolerance includes the Monte Carlo error and rel_err
    cov, loc = np.array([[1.0, 0.4], [0.4, 0.8]]), np.array([0.3, -0.2])
    rng = np.random.default_rng(1)
    union_g = lambda df: (lambda n: draw(rng, loc, cov, df, n), lambda x: log_density(x, loc, cov, df))
    mw, ml, mc, mdf = (np.array([0.3, 0.7]), np.array([[0.0, 0.0], [1.0, -1.0]]), np.stack([cov, 0.5 * np.eye(2)]),
                       np.array([1.0, 3.0]))

    def mixture_draw(n):
        k = rng.choice(2, size=n, p=mw)
        x = np.empty((n, 2))
        for j in range(2):
            x[k == j] = draw(rng, ml[j], mc[j], mdf[j], int(np.sum(k == j)))
        return x

    mixture_g = (mixture_draw, lambda x: logsumexp([np.log(mw[j]) + log_density(x, ml[j], mc[j], mdf[j])
                                                    for j in range(2)], axis=0))
    HEX = np.stack([np.cos(np.arange(6) * np.pi / 3), np.sin(np.arange(6) * np.pi / 3)], 1)
    cases = {
        "overlapping boxes": (TruncatedUnion.create(loc, cov, np.array([[-1.0, -1.0], [0.0, -0.5], [-0.5, -0.5]]),
                                                    np.array([[0.5, 1.0], [1.5, 1.5], [0.2, 0.2]])), union_g(None)),
        "overlapping boxes, Cauchy": (TruncatedUnion.create(loc, cov, np.array([[-1.0, -1.0], [0.0, -0.5]]),
                                                            np.array([[0.5, 1.0], [1.5, 1.5]]), df=1.0), union_g(1.0)),
        "overlapping parallelograms": (TruncatedUnion.create(loc, cov, np.array([[-1.0, -1.0], [-0.5, -0.5]]),
                                                             np.array([[1.0, 1.0], [1.5, 1.0]]),
                                                             A=np.array([[[1.0, 1.0], [1.0, -1.0]], [[1.0, 0.0], [0.5, 1.0]]])),
                                       union_g(None)),
        "overlapping hexagons (m > d)": (TruncatedUnion.create(loc, cov, np.array([[-1.0] * 6, [-0.5] * 6]),
                                                               np.array([[1.0] * 6, [1.5] * 6]), A=HEX), union_g(None)),
        "outside hexagon": (TruncatedUnion.outside(loc, cov, -1.0, 1.0, A=HEX), union_g(None)),
        "outside one-sided box": (TruncatedUnion.outside(loc, cov, np.array([-1.0, -np.inf]), np.array([0.5, 0.3])),
                                  union_g(None)),
        "t mixture, one box per component": (TruncatedMixture.create(
            np.array([0.3, 0.7]), np.array([[0.0, 0.0], [1.0, -1.0]]), np.stack([cov, 0.5 * np.eye(2)]),
            np.array([[-1.0, -1.0], [0.0, -2.0]]), np.array([[1.0, 1.0], [2.0, 0.5]]), df=mdf), mixture_g),
    }
    for name, (t, (sampler, log_g)) in cases.items():
        lp, rel = t.log_normalizer(key, 100_000)
        x = sampler(2_000_000)
        ratio = np.exp(np.asarray(t.log_prob(x, lp)) - log_g(x))
        tot, se = float(ratio.mean()), float(ratio.std() / np.sqrt(len(ratio)))
        out.append(dict(check="densities", case=f"2-d {name}", integral=tot, mc_se=se, rel_err=float(rel),
                        ok=bool(abs(tot - 1) < Z_MAX * math.hypot(se, float(rel)))))
    return out


def edges():
    key, out = jax.random.key(0), []
    cov2, z2 = np.array([[1.0, 0.3], [0.3, 1.0]]), np.zeros(2)
    lo, up = np.array([[-1.0, -1.0]]), np.array([[1.0, 1.0]])
    U = lambda *a, **k: TruncatedUnion.create(z2, cov2, *a, **k).overlapping
    det = {"nested": (U(np.r_[lo, lo / 2], np.r_[up, up / 2]), True),
           "identical": (U(np.r_[lo, lo], np.r_[up, up]), True),
           "touching face": (U(np.array([[-1.0, -1.0], [1.0, -1.0]]), np.array([[1.0, 1.0], [2.0, 1.0]])), False),
           "touching corner": (U(np.array([[-1.0, -1.0], [1.0, 1.0]]), np.array([[1.0, 1.0], [2.0, 2.0]])), False),
           "infinite, overlapping": (U(np.array([[-np.inf, -1.0], [0.0, -np.inf]]), np.array([[1.0, np.inf], [np.inf, 0.0]])), True),
           "infinite, disjoint": (U(np.array([[-np.inf, -np.inf], [0.0, -np.inf]]), np.array([[0.0, np.inf], [np.inf, np.inf]])), False),
           "shared rows, disjoint": (U(np.array([[-1.0], [0.0]]), np.array([[0.0], [1.0]]), A=np.array([[1.0, 1.0]])), False),
           "rows per piece (assumed overlapping)": (U(np.array([[-1.0], [0.0]]), np.array([[0.0], [1.0]]),
                                                      A=np.array([[[1.0, 1.0]], [[1.0, 1.0]]])), True)}
    out.append(dict(check="edges", case="overlap detection", result={k: bool(v[0]) for k, v in det.items()},
                    ok=all(bool(v[0]) == v[1] for v in det.values())))
    single = TruncatedMVN.create(z2, cov2, lo[0], up[0])
    p1, r1 = single.log_normalizer(key, 50_000)
    y = np.asarray(single.sample(jax.random.key(9), 20_000))
    for name, lows, ups in (("2 identical boxes", np.repeat(lo, 2, 0), np.repeat(up, 2, 0)),
                            ("5 identical boxes", np.repeat(lo, 5, 0), np.repeat(up, 5, 0)),
                            ("nested pair", np.r_[lo, lo / 2], np.r_[up, up / 2]),
                            ("nested chain of 6", np.stack([lo[0] * (1 - 0.15 * k) for k in range(6)]),
                             np.stack([up[0] * (1 - 0.15 * k) for k in range(6)]))):
        u = TruncatedUnion.create(z2, cov2, lows, ups)
        p, r = u.log_normalizer(key, 50_000)
        x = np.asarray(u.sample(key, 20_000))
        z = (float(np.exp(p)) - float(np.exp(p1))) / (float(np.exp(p1)) * math.hypot(float(r), float(r1)))
        ks = [float(st.ks_2samp(x[:, i], y[:, i]).pvalue) for i in range(2)]
        out.append(dict(check="edges", case=f"union of {name} = the box", z_P=z, ks=ks,
                        ok=bool(abs(z) < Z_MAX and min(ks) > 1e-3)))
    u1 = TruncatedUnion.create(z2, cov2, lo, up)
    d1 = float(u1.log_normalizer(key, 50_000)[0] - single.log_normalizer(jax.random.split(key, 1)[0], 50_000)[0])
    out.append(dict(check="edges", case="union of one box = TruncatedMVN", log_bound_diff=float(u1.log_bound - single.log_bound),
                    log_p_diff=d1, ok=bool(abs(d1) < 1e-12 and float(u1.log_bound - single.log_bound) == 0)))
    # one-sided complements (closed forms); the empty pieces under jit's equal shares
    o = TruncatedUnion.outside(np.zeros(1), np.eye(1), -np.inf, 2.0)
    lp, _ = o.log_normalizer(key, 4096)
    x = np.asarray(o.sample(key, 20_000))
    ks = float(st.kstest(x[:, 0], st.truncnorm(2.0, np.inf).cdf).pvalue)
    _, lwj = jax.jit(lambda t, k: t.weighted_sample(k, 1000))(o, key)
    out.append(dict(check="edges", case="outside (-inf, 2] in 1-d", err=float(lp) - st.norm.logsf(2.0), ks=ks,
                    jit_weighted_sample_zero_weights=int(np.sum(np.isneginf(np.asarray(lwj)))),
                    ok=bool(abs(float(lp) - st.norm.logsf(2.0)) < 1e-12 and ks > 1e-3),
                    note="under jit, half of the proposals of weighted_sample go to the empty piece (weight 0)"))
    o2 = TruncatedUnion.outside(z2, np.diag([1.0, 4.0]), np.array([-np.inf, -1.0]), np.array([1.0, np.inf]))
    err = float(o2.log_normalizer(key, 4096)[0]) - math.log(1 - st.norm.cdf(1.0) * st.norm.sf(-0.5))
    out.append(dict(check="edges", case="outside a one-sided box in 2-d", err=err, ok=bool(abs(err) < 1e-12)))
    # a component with mass 1e-12 in the box; single and identical components; the Cauchy
    w, locs, covs = np.array([0.6, 0.4]), np.array([[0.0, 0.0], [9.0, 0.0]]), np.stack([np.eye(2)] * 2)
    m = TruncatedMixture.create(w, locs, covs, np.array([-1.0, -1.0]), np.array([2.0, 1.0]))
    pk = np.array([box_prob_diag(locs[k], np.ones(2), np.array([-1.0, -1.0]), np.array([2.0, 1.0])) for k in range(2)])
    lp, _ = m.log_normalizer(key, 50_000)
    pi = np.asarray(m.expectation(key, lambda x: x, 20_000, return_info=True)[2]["component_weights"])
    out.append(dict(check="edges", case="mixture component with mass 1e-12", rel_err_P=float(np.exp(lp)) / np.sum(w * pk) - 1,
                    pi=pi.tolist(), pi_exact=(w * pk / np.sum(w * pk)).tolist(),
                    ok=bool(abs(float(np.exp(lp)) / np.sum(w * pk) - 1) < 1e-10 and abs(pi[1] / (w[1] * pk[1] / np.sum(w * pk)) - 1) < 1e-6)))
    p_box = box_prob_diag(z2, np.ones(2), -np.ones(2), np.ones(2))
    p_cauchy = integrate.quad(lambda v: st.chi2.pdf(v, 1) * (2 * st.norm.cdf(np.sqrt(v)) - 1) ** 2, 0, np.inf,
                              epsabs=0, epsrel=1e-13, limit=500)[0]  # = 1/3
    for name, mk, P in (("single normal component", lambda: TruncatedMixture.create(np.ones(1), locs[:1], covs[:1], -1.0, 1.0), p_box),
                        ("8 identical components", lambda: TruncatedMixture.create(np.ones(8), np.repeat(locs[:1], 8, 0),
                                                                                    np.repeat(covs[:1], 8, 0), -1.0, 1.0), p_box),
                        ("single Cauchy component", lambda: TruncatedMixture.create(np.ones(1), locs[:1], covs[:1], -1.0, 1.0,
                                                                                     df=1.0), p_cauchy)):
        lp, rel = mk().log_normalizer(key, 50_000)
        z = (float(np.exp(lp)) - P) / max(float(rel) * P, 1e-14)
        out.append(dict(check="edges", case=name, z=z, rel_err=float(rel), ok=bool(abs(z) < Z_MAX)))
    # dependent rows in create: x0 in [-0.5, 0.5] or x0 in [0.5, 1.5] (rows x0 and 2 x0)
    u = TruncatedUnion.create(z2, np.eye(2), np.array([[-1.0, -1.0], [0.5, 0.5]]), np.array([[1.0, 1.0], [2.0, 3.0]]),
                              A=np.array([[1.0, 0.0], [2.0, 0.0]]))
    err = float(np.exp(u.log_normalizer(key, 20_000)[0])) - (st.norm.cdf(1.5) - st.norm.cdf(-0.5))
    out.append(dict(check="edges", case="dependent rows in create", components=type(u.components).__name__, err=err,
                    ok=bool(abs(err) < 1e-12)))
    # input handling (each found failing when this script was written)
    Af = np.array([[1.0, 0.5], [0.3, 1.0]])
    a = TruncatedUnion.create(np.array([0, 0]), np.eye(2), np.array([[-1.0, -1.0]]), np.array([[0.0, 0.0]]), A=Af)
    b = TruncatedUnion.create(np.array([0.0, 0.0]), np.eye(2), np.array([[-1.0, -1.0]]), np.array([[0.0, 0.0]]), A=Af)
    xa = np.asarray(a.sample(key, 5000))
    viol = float(np.mean(~np.all((xa @ Af.T >= -1 - 1e-9) & (xa @ Af.T <= 1e-9), 1)))
    out.append(dict(check="edges", case="integer loc with fractional A in create", rows=np.asarray(a.rows[0]).tolist(),
                    log_p_int=float(a.log_normalizer(key)[0]), log_p_float=float(b.log_normalizer(key)[0]),
                    fraction_of_draws_outside=viol, ok=viol == 0.0,
                    known_issue="A is cast to loc.dtype, so integer loc truncates A (_composite.py, create)"))
    u = TruncatedUnion.create(z2, np.eye(2), np.array([[-1.0, -1.0], [-0.5, 0.0]]), np.array([[1.0, 0.0], [0.5, 1.0]]),
                              A=np.array([[1.0, 0.0], [0.0, 0.0]]))
    P_hat = float(np.exp(u.log_normalizer(key, 20_000)[0]))
    out.append(dict(check="edges", case="zero row in a shared A: nested pieces", overlapping=bool(u.overlapping),
                    P_hat=P_hat, P=st.norm.cdf(1) - st.norm.cdf(-1), ok=bool(abs(P_hat / (st.norm.cdf(1) - st.norm.cdf(-1)) - 1) < 1e-3),
                    known_issue="_overlap sees the row intervals [-1, 0] and [0, 1] touch, but 0 x lies in both"))
    try:  # overlapping concrete boxes declared disjoint: an error (P doubled silently before)
        TruncatedUnion.create(z2, cov2, np.repeat(lo, 2, 0), np.repeat(up, 2, 0), disjoint=True)
        res = "accepted"
    except ValueError as e:
        res = f"ValueError: {e}"
    out.append(dict(check="edges", case="disjoint=True for overlapping concrete boxes", result=res[:200],
                    ok=res.startswith("ValueError")))
    try:
        TruncatedUnion.outside(np.zeros(1), np.eye(1), np.nan, 1.0)
        res = "accepted (NaN taken as -inf)"
    except ValueError as e:
        res = f"raised: {e}"
    out.append(dict(check="edges", case="outside with a NaN bound in 1-d", result=res, ok=res.startswith("raised"),
                    known_issue="NaN fails np.isfinite and is taken as an infinite bound"))
    # float32: draws stay in the union
    u32 = TruncatedUnion.create(z2, cov2, np.array([[-1.0, -1.0], [0.0, -0.5]]), np.array([[0.5, 1.0], [1.5, 1.5]])).astype(jnp.float32)
    x32 = np.asarray(u32.sample(key, 20_000))
    lows, ups = np.array([[-1.0, -1.0], [0.0, -0.5]], np.float32), np.array([[0.5, 1.0], [1.5, 1.5]], np.float32)
    n_out = int(np.sum(~np.any(np.all((x32[:, None] >= lows) & (x32[:, None] <= ups), -1), 1)))
    out.append(dict(check="edges", case="float32 union draws in the union", outside=n_out, ok=n_out == 0))
    return out


def transforms():
    key, out = jax.random.key(0), []
    cov = np.array([[1.0, 0.4, 0.1], [0.4, 1.2, -0.2], [0.1, -0.2, 0.8]])
    locs = np.array([[0.0, 0.1, -0.2], [0.3, -0.3, 0.2], [-0.5, 0.0, 0.4]])
    lo, up = np.array([-1.0, -1.5, -0.8]), np.array([1.2, 1.0, 1.5])
    f = lambda l: TruncatedUnion.outside(l, cov, lo, up, pilot=0).log_normalizer(key, 4096)[0]
    e = np.array([float(f(l)) for l in locs])
    diffs = dict(vmap_outside_create=float(np.max(np.abs(np.asarray(jax.vmap(f)(jnp.asarray(locs))) - e))),
                 jit_outside_create=float(abs(float(jax.jit(f)(jnp.asarray(locs[0]))) - e[0])))
    W, covs = np.array([0.2, 0.5, 0.3]), np.stack([cov, 0.5 * cov, np.eye(3)])
    g = lambda L: TruncatedMixture.create(W, L, covs, lo, up, pilot=0).log_normalizer(key, 4096)[0]
    Ls = np.stack([locs, locs + 0.2, locs - 0.3])
    diffs["vmap_mixture_create"] = float(np.max(np.abs(np.asarray(jax.vmap(g)(jnp.asarray(Ls))) - [float(g(L)) for L in Ls])))
    lowers, uppers = np.array([[-1.0, -1.0, -1.0], [0.0, -0.5, -2.0]]), np.array([[0.5, 1.0, 1.0], [1.5, 1.5, 0.0]])
    h = lambda lw: TruncatedUnion.create(locs[0], cov, lw, uppers, disjoint=False, pilot=0).log_normalizer(key, 4096)[0]
    diffs["jit_union_create"] = float(abs(float(jax.jit(h)(jnp.asarray(lowers))) - float(h(lowers))))
    u = TruncatedUnion.create(locs[0], cov, lowers, uppers)
    diffs["jit_expectation"] = float(np.max(np.abs(np.asarray(jax.jit(lambda t, k: t.expectation(k, jnp.sin, 4096)[0])(u, key))
                                                   - np.asarray(u.expectation(key, jnp.sin, 4096)[0]))))
    xe = np.asarray(u.sample(jax.random.key(99), 20_000))
    lp = u.log_normalizer(key, 4096)[0]
    diffs["jit_log_prob"] = float(np.max(np.abs(np.asarray(jax.jit(lambda t, x: t.log_prob(x, lp))(u, xe[:100]))
                                                - np.asarray(u.log_prob(xe[:100], lp)))))
    diffs["vmap_log_prob"] = float(np.max(np.abs(np.asarray(jax.vmap(lambda x: u.log_prob(x, lp))(xe[:100]))
                                                 - np.asarray(u.log_prob(xe[:100], lp)))))
    out.append(dict(check="transforms", case="jit and vmap against eager", diffs=diffs,
                    ok=bool(max(diffs.values()) < 1e-10)))
    xv = np.asarray(jax.vmap(lambda k: u.sample(k, 2500))(jax.random.split(key, 8))).reshape(-1, 3)
    inside = np.any(np.all((xv[:, None] >= lowers) & (xv[:, None] <= uppers), -1), 1)
    ks = [float(st.ks_2samp(xv[:, i], xe[:, i]).pvalue) for i in range(3)]
    out.append(dict(check="transforms", case="sample under vmap over keys", outside=int((~inside).sum()), ks=ks,
                    ok=bool(inside.all() and min(ks) > 1e-3)))
    # weighted_sample at small n (one proposal per piece and up), stratified and with equal shares, over 20000 keys
    m = TruncatedMixture.create(W, locs, covs, lo, up)
    P, bound = float(np.exp(m.log_normalizer(key, 100_000)[0])), float(np.exp(m.log_bound))
    keys = jax.random.split(key, 20_000)
    for n in (3, 5, 17):
        pw = np.asarray(jax.vmap(lambda k: jnp.mean(jnp.exp(m.weighted_sample(k, n)[1])))(keys)) * bound
        pj = np.asarray(jax.vmap(lambda k: jnp.mean(jnp.exp(jax.jit(lambda t, k: t.weighted_sample(k, n))(m, k)[1])))(keys)) * bound
        z, zj = (pw.mean() - P) / (pw.std() / math.sqrt(len(pw))), (pj.mean() - P) / (pj.std() / math.sqrt(len(pj)))
        out.append(dict(check="transforms", case=f"weighted_sample unbiased at n={n}", z=z, z_jit=zj,
                        counts=list(_composite._allocation(m.proposal_probs, n)), ok=bool(max(abs(z), abs(zj)) < Z_MAX)))
    return out


def hard():
    key, out = jax.random.key(0), []
    d, rho = 6, 0.9
    o = TruncatedUnion.outside(np.zeros(d), rho * np.ones((d, d)) + (1 - rho) * np.eye(d), -6.0, 6.0)
    x, info = o.sample(key, 20_000, return_info=True)
    lp, rel = o.log_normalizer(key, 20_000)
    s = math.sqrt(1 - rho)

    def integrand(w):
        q = st.norm.cdf((-6 - math.sqrt(rho) * w) / s) + st.norm.sf((6 - math.sqrt(rho) * w) / s)
        return st.norm.pdf(w) * -np.expm1(d * np.log1p(-min(q, 1 - 1e-16)))

    P = integrate.quad(integrand, -40, 40, epsabs=0, epsrel=1e-12, limit=500, points=[-6.3, 0.0, 6.3])[0]
    z = (float(np.exp(lp)) - P) / (float(rel) * P)
    ok_out = bool(np.all(np.any(np.abs(np.asarray(x)) > 6, 1)))
    out.append(dict(check="hard", case="outside [-6, 6]^6, rho 0.9 (P ~ 9e-9)", P=P, z=z, all_outside=ok_out,
                    bound_violations=int(info["bound_violations"]),
                    ok=bool(abs(z) < Z_MAX and ok_out and int(info["bound_violations"]) == 0)))
    rng = np.random.default_rng(3)
    Q, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    cov = Q @ np.diag([1e-3, 0.1, 1.0, 1e3]) @ Q.T
    lowers = rng.uniform(-2, 0, (4, 4))
    uppers = lowers + rng.uniform(1, 3, (4, 4))
    u = TruncatedUnion.create(np.zeros(4), cov, lowers, uppers)
    x, info = u.sample(key, 20_000, return_info=True)
    x = np.asarray(x)
    zz = rng.multivariate_normal(np.zeros(4), cov, size=4_000_000)
    ok = np.any(np.all((zz[:, None] >= lowers) & (zz[:, None] <= uppers), -1), 1)
    lp, rel = u.log_normalizer(key, 50_000)
    z = (float(np.exp(lp)) - ok.mean()) / math.hypot(float(rel) * ok.mean(), math.sqrt(ok.mean() * (1 - ok.mean()) / len(zz)))
    ks = [float(st.ks_2samp(x[:, i], zz[ok][:40_000, i]).pvalue) for i in range(4)]
    n_out = int(np.sum(~np.any(np.all((x[:, None] >= lowers) & (x[:, None] <= uppers), -1), 1)))
    out.append(dict(check="hard", case="union of 4 boxes, condition number 1e6", z_P=z, ks=ks, outside=n_out,
                    bound_violations=int(info["bound_violations"]),
                    ok=bool(abs(z) < Z_MAX and min(ks) > 1e-3 / 4 and n_out == 0 and int(info["bound_violations"]) == 0)))
    for eps in (1e-6, 1e-9):
        A = np.array([[1.0, 1.0, 0.0], [1.0, 1.0 + eps, 0.0]])
        u = TruncatedUnion.create(np.zeros(3), np.eye(3), np.array([[-1.0, -1.0]]), np.array([[1.0, 1.0]]), A=A)
        x, info = u.sample(key, 20_000, return_info=True)
        x = np.asarray(x)
        ax = x @ A.T
        viol = float(np.maximum(np.maximum(-1 - ax, ax - 1), 0).max())
        own = int(np.sum(np.isneginf(np.asarray(u.log_prob(x, 0.0)))))
        out.append(dict(check="hard", case=f"nearly dependent rows (1 + {eps:g})", components=type(u.components).__name__,
                        max_row_violation=viol, own_draws_with_zero_density=own, converged=bool(u.converged),
                        ok=bool(viol < 1e-8 and own == 0 and int(info["bound_violations"]) == 0)))
    cov = 0.5 * np.eye(5) + 0.5
    o = TruncatedUnion.outside(np.zeros(5), cov, -3.0, 3.0, df=1.0)
    x = np.asarray(o.sample(key, 20_000))
    zz = st.multivariate_t(np.zeros(5), cov, df=1.0, seed=np.random.default_rng(5)).rvs(2_000_000)
    ok = np.any(np.abs(zz) > 3, 1)
    lp, rel = o.log_normalizer(key, 50_000)
    z = (float(np.exp(lp)) - ok.mean()) / math.hypot(float(rel) * ok.mean(), math.sqrt(ok.mean() * (1 - ok.mean()) / len(zz)))
    ks = [float(st.ks_2samp(x[:, i], zz[ok][:40_000, i]).pvalue) for i in range(5)]
    out.append(dict(check="hard", case="Cauchy outside [-3, 3]^5", z_P=z, ks=ks,
                    ok=bool(abs(z) < Z_MAX and min(ks) > 1e-3 / 5 and np.all(np.any(np.abs(x) > 3, 1)))))
    return out


TARGETED = {f.__name__: f for f in (labels_mixture, labels_union, tiny_q, gradients, densities, edges, transforms, hard)}


def run_task(task):
    kind, args = task
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            out = run_family(*args) if kind == "family" else TARGETED[args]()
        except Exception as e:
            out = [dict(check=args if kind != "family" else "random", error=f"{type(e).__name__}: {e}",
                        traceback=traceback.format_exc()[-2000:], ok=False)]
    return task, out, time.perf_counter() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--count", type=int, default=10, help="random problems per family")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--rerun", nargs="*", default=None, help="targeted checks to rerun, merged into the saved results")
    args = ap.parse_args()
    families = ("boxes", "mixture", "outside", "polyout", "polyunion")
    chunk = 5
    tasks = [("targeted", name) for name in ("gradients", "densities", "labels_mixture", "hard", "edges", "transforms",
                                             "labels_union", "tiny_q")]
    tasks += [("family", (f, s, min(chunk, args.count - s), args.seed)) for f in families for s in range(0, args.count, chunk)]
    records, t_start = [], time.perf_counter()
    if args.rerun:
        records = [r for r in load("stress_composite")["records"] if r.get("check") not in args.rerun]
        tasks = [("targeted", name) for name in args.rerun]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
        for fut in as_completed([pool.submit(run_task, t) for t in tasks]):
            task, out, secs = fut.result()
            records += out
            print(f"{task} done in {secs:.0f}s", flush=True)
    random = [r for r in records if r.get("check") == "random"]
    all_ks = [p for r in random if "ks_pvalues" in r for p in r["ks_pvalues"] + r["ks_jit_pvalues"]]
    threshold = 0.01 / max(len(all_ks), 1)  # Bonferroni, family-wise level 1%
    for r in random:
        r["fail_reasons"] = judge_random(r, threshold)
        r["ok"] = not r["fail_reasons"] and "error" not in r
    calib = [r["calib_ratio"] for r in random if r.get("calib_ratio")]
    zs = [r["z_p"] for r in random if "z_p" in r]
    summary = dict(
        random_problems=len(random), random_failed=sum(not r["ok"] for r in random),
        random_skipped=sum("skipped" in r for r in random), random_errors=sum("error" in r for r in random),
        ks_tests=len(all_ks), ks_bonferroni_threshold=threshold, ks_min=min(all_ks, default=None),
        ks_uniformity_p=float(st.kstest(all_ks, "uniform").pvalue) if all_ks else None,
        z_p_mean=float(np.mean(zs)), z_p_sd=float(np.std(zs)), rel_err_calibration_median=float(np.median(calib)),
        targeted=len(records) - len(random), targeted_failed=[f"{r['check']}: {r.get('case', '')}" for r in records
                                                             if r.get("check") != "random" and not r.get("ok")],
        seconds=time.perf_counter() - t_start)
    print(summary)
    for r in random:
        if not r["ok"]:
            print("FAILED", r["name"], r.get("d"), r.get("K"), r.get("fail_reasons"), r.get("error", ""))
    save("stress_composite", records, summary=summary, count=args.count, seed=args.seed)
