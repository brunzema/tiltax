"""Adversarial stress checks of `OrderTruncatedMVN` and `PolytopeTruncatedMVN`, with `LinearTruncatedMVN` as a
cross-reference: exactness of the draws, the distribution against naive rejection, P against naive Monte Carlo and the
calibration of its error bar, the estimators, the density, jit/vmap/float32/gradients, invariances (orderings, bases,
scale and translation, redundant rows, padding) and edge cases, on many seeded random problems with d <= 8.

Every check records its numbers; a check fails when a statistic is beyond its threshold. The KS tests are judged with
a Bonferroni correction over all of them (`ks_family_alpha`). CPU, float64 unless stated.

    python -m benchmarks.checks.stress_order_polytope            # all suites (over an hour on 4 cores: mostly compiles)
    python -m benchmarks.checks.stress_order_polytope order poly  # some suites (merged with earlier results)
    python -m benchmarks.checks.stress_order_polytope --merge a.json b.json  # runs of separate processes

Run suites in parallel processes with their own TILTAX_RESULTS directories and merge the files (a later file replaces
the suites of earlier ones). `edge_chains` (d = 40 chain, 4 x 4 grid) samples at low acceptance rates and needs ~10 GB.
"""

import math
import sys
import time
import traceback
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import scipy.stats as st

jax.config.update("jax_enable_x64", True)
from benchmarks.common import save
from tiltax import LinearTruncatedMVN, OrderTruncatedMVN
from tiltax._polytope import PolytopeTruncatedMVN, pad_pieces

N_SAMPLE = 10_000  # exact draws per problem
N_REF = 10_000  # naive rejection draws per problem (at most)
NAIVE_BUDGET = 40_000_000  # proposals of naive rejection per problem
N_LOGP = 2**14  # points of log_normalizer / expectation
KS_FAMILY_ALPHA = 1e-3  # family-wise level of the KS tests (Bonferroni)
N_RANDOM_ORDER = 14  # random DAG problems of the order suite
N_RANDOM_POLY = 10  # random polytopes of the polytope suite
EXACT_TOL = 1e-10  # violations of a constraint, relative to the scale of the problem, that count as inexact

RECORDS = []
KS_PVALUES = []  # (suite, problem, test, p)


# ------------------------------------------------------------------------------------------------------------ helpers

def _num_pieces(t):
    """The largest number of real (finite) pieces of a lower and of an upper endpoint (the arrays are padded)."""
    offsets = (t.lower_offset, t.upper_offset)
    return [int(np.max(np.sum(np.isfinite(np.asarray(o)), axis=-1), initial=0)) for o in offsets]

def record(suite, problem, check, ok, **numbers):
    r = dict(suite=suite, problem=problem, check=check, ok=bool(ok), **{k: _jsonable(v) for k, v in numbers.items()})
    RECORDS.append(r)
    if not ok:
        print(f"  FAIL {suite}/{problem}/{check}: {numbers}", flush=True)
    return r


def _jsonable(v):
    if isinstance(v, (np.generic, jax.Array)):
        v = np.asarray(v).tolist()
    if isinstance(v, np.ndarray):
        v = v.tolist()
    if isinstance(v, float) and not math.isfinite(v):
        return str(v)
    if isinstance(v, (list, tuple)):
        return [_jsonable(a) for a in v]
    return v


def caught(f):
    """f() with warnings recorded: (result or exception, list of warning messages)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            out = f()
        except Exception as e:  # the checks record every failure
            out = e
    return out, [str(x.message) for x in w]


def gaussian_chunks(loc, cov, rng, total, chunk=1_000_000):
    L = np.linalg.cholesky(cov + 0.0 * np.eye(len(loc)))
    done = 0
    while done < total:
        n = min(chunk, total - done)
        yield loc + rng.standard_normal((n, len(loc))) @ L.T
        done += n


def naive_rejection(loc, cov, holds, rng, n_ref=N_REF, budget=NAIVE_BUDGET):
    """Exact draws by naive rejection from N(loc, cov) and the Monte Carlo estimate of P (accepted / proposed)."""
    acc, proposed, kept = 0, 0, []
    for z in gaussian_chunks(loc, cov, rng, budget):
        ok = holds(z, 0.0)
        acc += int(ok.sum())
        proposed += len(z)
        if sum(len(k) for k in kept) < n_ref:
            kept.append(z[ok])
        if acc >= max(n_ref, 20_000) and sum(len(k) for k in kept) >= n_ref:
            break
    ref = np.concatenate(kept)[:n_ref] if kept else np.zeros((0, len(loc)))
    return ref, acc, proposed


def ks_tests(suite, problem, x, ref, rng, projections=3):
    """KS tests of exact draws x against reference draws ref on the coordinates and random projections."""
    d = x.shape[1]
    dirs = [*np.eye(d), *(rng.standard_normal((projections, d)) if d > 1 else [])]
    ps = []
    for i, v in enumerate(dirs):
        p = st.ks_2samp(x @ v, ref @ v).pvalue
        KS_PVALUES.append((suite, problem, f"proj{i}", float(p)))
        ps.append(float(p))
    return ps


def prob_z(log_p, rel_err, acc, proposed):
    """z-score of tiltax's P against naive Monte Carlo with both errors combined."""
    p_mc = acc / proposed
    se_mc = math.sqrt(max(p_mc * (1 - p_mc), 1e-300) / proposed)
    p = math.exp(float(log_p))
    return (p - p_mc) / math.hypot(p * float(rel_err), se_mc), p_mc


def scale_of(cov):
    return float(np.sqrt(np.max(np.diag(cov))))


# ---------------------------------------------------------------------------------------------- problem generators
def order_holds(lower, upper, rel):
    def holds(x, tol):
        ok = np.all((x >= lower - tol) & (x <= upper + tol), axis=-1)
        if len(rel):
            ok &= np.all(x[..., rel[:, 0]] <= x[..., rel[:, 1]] + tol, axis=-1)
        return ok
    return holds


def order_violation(x, lower, upper, rel):
    """The largest violation of any bound or relation per point."""
    v = np.maximum(np.max(lower - x, axis=-1), np.max(x - upper, axis=-1))
    if len(rel):
        v = np.maximum(v, np.max(x[..., rel[:, 0]] - x[..., rel[:, 1]], axis=-1))
    return v


def random_cov(d, rng, kind="random"):
    if kind == "random":
        W = rng.standard_normal((d, d))
        return 0.3 * np.eye(d) + W @ W.T / d
    if kind == "corr99":  # equicorrelated 0.99
        return 0.01 * np.eye(d) + 0.99 * np.ones((d, d))
    if kind == "gp":  # smooth kernel with a small nugget: near-singular
        s = np.linspace(0, 1, d)
        return 0.5 * np.exp(-0.5 * (s[:, None] - s[None]) ** 2 / 0.4**2) + 1e-7 * np.eye(d)
    if kind == "neg":  # strong negative correlations
        W = rng.standard_normal((d, 2))
        c = W @ W.T + 0.05 * np.eye(d)
        dd = np.sqrt(np.diag(c))
        return c / dd[:, None] / dd[None]
    raise ValueError(kind)


def random_dag(d, rng, p=0.4):
    order = rng.permutation(d)
    rel = [(order[i], order[j]) for i in range(d) for j in range(i + 1, d) if rng.random() < p]
    return np.array(rel, int).reshape(-1, 2)


def chain(d):
    return np.stack([np.arange(d - 1), np.arange(1, d)], 1)


def grid_relations(n, m):
    idx = np.arange(n * m).reshape(n, m)
    return np.concatenate([np.stack([idx[:-1].ravel(), idx[1:].ravel()], 1),
                           np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()], 1)]).astype(int)


def order_problems(rng):
    """(name, loc, cov, relations, lower, upper, kwargs) for the order suite."""
    out = []
    for i in range(N_RANDOM_ORDER):  # random DAGs, random bounds
        d = int(rng.integers(2, 9))
        rel = random_dag(d, rng, p=rng.uniform(0.15, 0.6))
        if len(rel) == 0:
            rel = np.array([[0, 1]])
        lower = np.where(rng.random(d) < 0.6, rng.uniform(-1.5, 0.0, d), -np.inf)
        upper = np.where(rng.random(d) < 0.6, rng.uniform(0.0, 1.5, d), np.inf)
        cov = random_cov(d, rng, ["random", "random", "neg", "gp"][i % 4])
        out.append((f"dag{i}_d{d}", 0.4 * rng.standard_normal(d), cov, rel, lower, upper, {}))
    for d in (2, 5, 8):  # monotone chains in [0, 1]
        s = np.linspace(0, 1, d)
        out.append((f"chain_d{d}", 0.5 + 0.3 * np.sin(4 * s), random_cov(d, rng, "gp") * 0.3, chain(d), 0.0, 1.0, {}))
    out.append(("grid2x3", np.zeros(6), random_cov(6, rng), grid_relations(2, 3), -1.0, 1.0, {}))
    out.append(("grid2x4_onesided", 0.3 * rng.standard_normal(8), random_cov(8, rng), grid_relations(2, 4), 0.0,
                np.inf, {}))
    # ties: the upper bound of a predecessor equals the lower bound of its successor
    out.append(("tie_chain_d4", np.zeros(4), random_cov(4, rng), chain(4), np.array([-1.0, 0.0, 0.0, 0.5]),
                np.array([0.0, 0.5, 0.5, 1.5]), {}))
    out.append(("tie_equal_bounds_d5", np.zeros(5), random_cov(5, rng), random_dag(5, rng, 0.5), 0.0, 0.5, {}))
    out.append(("one_sided_lower_d6", 0.5 * rng.standard_normal(6), random_cov(6, rng), random_dag(6, rng, 0.4),
                rng.uniform(-1, 0.5, 6), np.inf, {}))
    out.append(("one_sided_upper_d6", 0.5 * rng.standard_normal(6), random_cov(6, rng), random_dag(6, rng, 0.4),
                -np.inf, rng.uniform(-0.5, 1, 6), {}))
    out.append(("no_bounds_chain_d5", np.zeros(5), random_cov(5, rng), chain(5), -np.inf, np.inf, {}))
    out.append(("no_bounds_dag_d7", 0.3 * rng.standard_normal(7), random_cov(7, rng), random_dag(7, rng, 0.3),
                -np.inf, np.inf, {}))
    out.append(("corr99_chain_d6", np.linspace(0.5, -0.5, 6), random_cov(6, rng, "corr99"), chain(6), -2.0, 2.0, {}))
    out.append(("corr99_dag_d5", np.zeros(5), random_cov(5, rng, "corr99"), random_dag(5, rng, 0.5), -1.0, np.inf,
                {}))
    out.append(("nearsingular_chain_d6", np.zeros(6), random_cov(6, rng, "gp"), chain(6)[::-1][:, ::-1], -1.0, 1.0,
                {}))
    out.append(("tiny_region_d3", np.zeros(3), random_cov(3, rng), chain(3), 0.0, 0.05, {}))
    out.append(("tiny_far_d2", np.array([3.0, -3.0]), np.eye(2), np.array([[0, 1]]), np.array([0.0, 0.0]),
                np.array([0.2, 0.2]), {}))
    out.append(("d1_bounds", np.array([0.3]), np.array([[2.0]]), np.zeros((0, 2), int), -0.5, 1.0, {}))
    out.append(("search_dag_d6", 0.3 * rng.standard_normal(6), random_cov(6, rng), random_dag(6, rng, 0.4), -1.0,
                1.0, dict(ordering="search")))
    out.append(("topological_dag_d7", 0.3 * rng.standard_normal(7), random_cov(7, rng), random_dag(7, rng, 0.4),
                -1.0, 1.0, dict(ordering="topological")))
    return out


def poly_holds(A, lower, upper):
    def holds(x, tol):
        ax = x @ A.T
        return np.all((ax >= lower - tol) & (ax <= upper + tol), axis=-1)
    return holds


def poly_violation(x, A, lower, upper):
    """The largest violation of any row per point, relative to the row's norm and to the size of A x."""
    ax = x @ A.T
    norms = np.linalg.norm(A, axis=1)
    v = np.maximum(lower - ax, ax - upper) / norms
    return np.max(v, axis=-1)


def random_polytope(d, m, rng, one_sided=0.5, radius=1.0):
    """m random unit rows around the origin, with distances in [0.5, 1.5] radius; a share of the rows one-sided."""
    A = rng.standard_normal((m, d))
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    upper = radius * rng.uniform(0.5, 1.5, m)
    lower = np.where(rng.random(m) < one_sided, -np.inf, -radius * rng.uniform(0.5, 1.5, m))
    return A, lower, upper


def poly_problems(rng):
    """(name, loc, cov, A, lower, upper, kwargs) for the polytope suite."""
    out = []
    for i in range(N_RANDOM_POLY):
        d = int(rng.integers(2, 7))
        m = int(rng.integers(d, 2 * d + 3))
        A, lower, upper = random_polytope(d, m, rng, one_sided=rng.uniform(0, 1))
        cov = random_cov(d, rng, ["random", "random", "neg", "gp"][i % 4])
        out.append((f"rand{i}_d{d}_m{m}", 0.5 * rng.standard_normal(d), cov, A, lower, upper, {}))
    for i, d in enumerate((2, 4)):  # unbounded: a cone and one-sided rows only
        A = rng.standard_normal((d + 1, d))
        out.append((f"unbounded{i}_d{d}", 0.3 * rng.standard_normal(d), random_cov(d, rng), A, -np.inf,
                    rng.uniform(0, 1, d + 1), {}))
    A, lower, upper = random_polytope(3, 6, rng, one_sided=0.0)
    out.append(("thin_d3", np.zeros(3), random_cov(3, rng), np.vstack([A, [1.0, 1.0, 0.0]]),
                np.r_[lower, -0.01], np.r_[upper, 0.01], {}))
    # the same polytope with rows of very different scales
    A, lower, upper = random_polytope(3, 7, rng, one_sided=0.3)
    s = 10.0 ** rng.uniform(-5, 5, 7)
    out.append(("rowscale_1e5_d3", np.zeros(3), random_cov(3, rng), A * s[:, None], lower * s, upper * s, {}))
    s = 10.0 ** rng.uniform(-9, 9, 7)
    out.append(("rowscale_1e9_d3", np.zeros(3), random_cov(3, rng), A * s[:, None], lower * s, upper * s, {}))
    # nearly parallel rows
    A = rng.standard_normal((3, 3))
    A = np.vstack([A, A + 1e-7 * rng.standard_normal((3, 3))])
    out.append(("nearparallel_d3", np.zeros(3), random_cov(3, rng), A, -1.0, np.r_[np.ones(3), 1.0 + 1e-4 *
                rng.standard_normal(3)], {}))
    # the max_rows fallback (folded walk)
    for mr in (1, 3, 10):
        A, lower, upper = random_polytope(4, 9, rng, one_sided=0.3)
        out.append((f"maxrows{mr}_d4", 0.3 * rng.standard_normal(4), random_cov(4, rng), A, lower, upper,
                    dict(max_rows=mr)))
    A, lower, upper = random_polytope(5, 12, rng, one_sided=0.5)
    out.append(("maxrows2_d5", 0.3 * rng.standard_normal(5), random_cov(5, rng), A, lower, upper, dict(max_rows=2)))
    out.append(("d1_rows", np.array([0.2]), np.array([[1.5]]), np.array([[1.0], [2.0], [-0.5]]),
                np.array([-1.0, -np.inf, -np.inf]), np.array([2.0, 1.5, 0.4]), {}))
    A, lower, upper = random_polytope(4, 8, rng)
    out.append(("corr99_d4", np.zeros(4), random_cov(4, rng, "corr99"), A, lower, upper, {}))
    A, lower, upper = random_polytope(5, 9, rng)
    out.append(("nearsingular_d5", np.zeros(5), random_cov(5, rng, "gp"), A, lower, upper, {}))
    # far from the mean (small P)
    A, lower, upper = random_polytope(3, 6, rng, one_sided=0.0, radius=0.5)
    out.append(("far_d3", np.array([1.5, -1.0, 0.5]), 0.3 * np.eye(3), A, lower, upper, {}))
    # random basis
    A, lower, upper = random_polytope(3, 7, rng)
    out.append(("randbasis_d3", np.zeros(3), random_cov(3, rng), A, lower, upper,
                dict(basis=rng.standard_normal((3, 3)))))
    return out


# ------------------------------------------------------------------------------------------------- the generic check
def check_problem(suite, name, make, loc, cov, holds, violation, rng, extra=None):
    """Creates the problem, samples, and checks exactness, distribution, P, the estimators and the info."""
    t0 = time.perf_counter()
    t, warns = caught(make)
    if isinstance(t, Exception):
        record(suite, name, "create", False, error=f"{type(t).__name__}: {t}", warnings=warns)
        return None
    converged = bool(t.converged)
    out, swarn = caught(lambda: t.sample(jax.random.key(1), N_SAMPLE, return_info=True))
    if isinstance(out, Exception):
        record(suite, name, "sample", False, error=f"{type(out).__name__}: {out}")
        return t
    x, info = out
    x = np.asarray(x)
    nan_rows = int(np.isnan(x).any(axis=1).sum())
    scale = scale_of(cov) + float(np.max(np.abs(loc)))
    xs = x[~np.isnan(x).any(axis=1)]
    viol = violation(xs, loc) if len(xs) else np.array([0.0])
    max_viol = float(np.max(viol)) / scale if len(viol) else 0.0
    bv = int(info["bound_violations"])
    if converged and len(xs):
        lpx = np.asarray(t.log_prob(xs, 0.0))
        record(suite, name, "log_prob_finite_on_draws", bool(np.all(np.isfinite(lpx))),
               n_not_finite=int(np.sum(~np.isfinite(lpx))))
    record(suite, name, "draws_inside", max_viol <= EXACT_TOL and bv == 0 and (nan_rows == 0 or not converged),
           max_violation_rel=max_viol, bound_violations=bv, nan_rows=nan_rows, converged=converged,
           num_accepted=int(info["num_accepted"]), acceptance_rate=float(info["acceptance_rate"]),
           create_warnings=warns, sample_warnings=swarn)
    if not converged or not len(xs):
        return t
    # naive rejection
    ref, acc, proposed = naive_rejection(loc, cov, holds, rng)
    lp, rel_err = t.log_normalizer(jax.random.key(2), N_LOGP)
    # exp(psi*) must bound P (else the accept-reject test is not exact): log P - log_bound <= 0 up to the error
    excess = float(lp - t.log_bound)
    record(suite, name, "bound_above_P", excess <= 4.5 * float(rel_err) + 1e-12, log_p_minus_log_bound=excess,
           rel_err=float(rel_err))
    z = float("nan")
    if acc >= 50:
        z, p_mc = prob_z(lp, rel_err, acc, proposed)
        record(suite, name, "P_vs_naive", abs(z) < 4.5, z=z, log_p=float(lp), rel_err=float(rel_err),
               p_naive=p_mc, naive_accepted=acc, naive_proposed=proposed)
    else:
        record(suite, name, "P_vs_naive", True, skipped="naive rejection accepted < 50", log_p=float(lp),
               rel_err=float(rel_err), naive_accepted=acc, naive_proposed=proposed)
    if len(ref) >= 500:
        ps = ks_tests(suite, name, xs, ref, rng)
        record(suite, name, "ks_min_p", True, min_p=min(ps), n_tests=len(ps), n_ref=len(ref))
    # estimators: expectation and weighted_sample against the sample mean of the exact draws
    mean_s, se_s = xs.mean(0), xs.std(0, ddof=1) / math.sqrt(len(xs))
    (e, e_se) = t.expectation(jax.random.key(3), lambda v: v, N_LOGP)
    e, e_se = np.asarray(e), np.asarray(e_se)
    z_e = np.max(np.abs(e - mean_s) / np.hypot(e_se, se_s))
    xw, lw = t.weighted_sample(jax.random.key(4), 4 * N_LOGP)
    xw, lw = np.asarray(xw), np.asarray(lw)
    w = np.exp(lw - np.max(lw))
    mw = (w[:, None] * xw).sum(0) / w.sum()
    ess = w.sum() ** 2 / (w * w).sum()
    se_w = np.sqrt(((w[:, None] * (xw - mw)) ** 2).sum(0)) / w.sum()
    z_w = np.max(np.abs(mw - mean_s) / np.hypot(se_w, se_s))
    wviol = float(np.max(violation(xw[lw > -np.inf], loc))) / scale if np.any(lw > -np.inf) else 0.0
    record(suite, name, "estimators", z_e < 4.5 and z_w < 4.5 and wviol <= EXACT_TOL and float(np.max(lw)) <= 1e-6,
           z_expectation=float(z_e), z_weighted=float(z_w), ess=float(ess), max_log_w=float(np.max(lw)),
           weighted_violation_rel=wviol, nan_weights=int(np.isnan(lw).sum()))
    if extra is not None:
        extra(t, xs, lp, rel_err)
    print(f"  {suite}/{name}: viol={max_viol:.1e} P z={z:.2f} z_e={z_e:.2f} z_w={z_w:.2f} "
          f"alpha={float(info['acceptance_rate']):.3f} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return t


# ---------------------------------------------------------------------------------------------------------- suites
def suite_order():
    rng = np.random.default_rng(101)
    for name, loc, cov, rel, lower, upper, kw in order_problems(rng):
        d = len(loc)
        lower, upper = np.broadcast_to(lower, (d,)).astype(float), np.broadcast_to(upper, (d,)).astype(float)
        holds = order_holds(lower, upper, rel)
        check_problem("order", name, lambda: OrderTruncatedMVN.create(loc, cov, rel, lower, upper, **kw), loc, cov,
                      holds, lambda x, _: order_violation(x, lower, upper, rel), rng)


def suite_poly():
    rng = np.random.default_rng(202)
    for name, loc, cov, A, lower, upper, kw in poly_problems(rng):
        m = A.shape[0]
        lower, upper = np.broadcast_to(lower, (m,)).astype(float), np.broadcast_to(upper, (m,)).astype(float)
        holds = poly_holds(A, lower, upper)

        def extra(t, xs, lp, rel_err, A=A, lower=lower, upper=upper, name=name, loc=loc, cov=cov):
            record("poly", name, "structure", True, projected=bool(t.projected), num_folded=int(t.num_folded),
                   pieces=_num_pieces(t))

        check_problem("poly", name, lambda: PolytopeTruncatedMVN.create(loc, cov, A, lower, upper, **kw), loc, cov,
                      holds, lambda x, _: poly_violation(x, A, lower, upper), rng, extra)


def log_p_of(t, n=2**15, key=7):
    lp, re = t.log_normalizer(jax.random.key(key), n)
    return float(lp), float(re)


def same_p(suite, name, estimates, tol_sigma=4.5):
    """Records whether the estimates {label: (log_p, rel_err)} of the same P agree (pairwise, errors combined)."""
    labels = list(estimates)
    worst = 0.0
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            (a, ea), (b, eb) = estimates[labels[i]], estimates[labels[j]]
            worst = max(worst, abs(a - b) / max(math.hypot(ea, eb), 1e-15))
    record(suite, name, "same_P", worst < tol_sigma, worst_z=worst,
           estimates={k: [v[0], v[1]] for k, v in estimates.items()})
    return worst


def suite_invariance():
    """Orderings, bases, classes, redundant rows and relations, scale and translation: the same P."""
    rng = np.random.default_rng(303)
    # 1. every ordering of OrderTruncatedMVN
    for name, loc, cov, rel, lower, upper in [
            ("dag_d6", 0.3 * rng.standard_normal(6), random_cov(6, rng), random_dag(6, rng, 0.5), -1.0, 1.0),
            ("grid2x3", np.zeros(6), random_cov(6, rng, "gp"), grid_relations(2, 3), 0.0, 1.0),
            ("tie_chain_d4", np.zeros(4), random_cov(4, rng), chain(4), np.array([-1.0, 0.0, 0.0, 0.5]),
             np.array([0.0, 0.5, 0.5, 1.5])),
            ("corr99_dag_d6", np.zeros(6), random_cov(6, rng, "corr99"), random_dag(6, rng, 0.5), -2.0, 0.5)]:
        est, bounds = {}, {}
        for ordering in ["greedy", "topological", "search", *[rng.permutation(len(loc)) for _ in range(3)]]:
            label = ordering if isinstance(ordering, str) else "perm" + "".join(map(str, ordering))
            t, w = caught(lambda: OrderTruncatedMVN.create(loc, cov, rel, lower, upper, ordering=ordering))
            if isinstance(t, Exception) or not bool(t.converged):
                record("invariance", f"order_{name}", f"ordering_{label}", False, error=str(t), warnings=w)
                continue
            est[label] = log_p_of(t)
            bounds[label] = float(t.log_bound)
            record("invariance", f"order_{name}", f"bound_{label}", est[label][0] <= bounds[label] + 4.5 *
                   est[label][1], log_p=est[label][0], log_bound=bounds[label])
        same_p("invariance", f"order_orderings_{name}", est)
    # 2. any basis of PolytopeTruncatedMVN, and the same P from LinearTruncatedMVN
    for i in range(2):
        d = int(rng.integers(2, 6))
        A, lower, upper = random_polytope(d, int(rng.integers(d + 1, 2 * d + 2)), rng)
        loc, cov = 0.3 * rng.standard_normal(d), random_cov(d, rng)
        est = {}
        bases = dict(default=None, reversed=PolytopeTruncatedMVN.default_basis(loc, cov, A, lower, upper)[::-1],
                     random=rng.standard_normal((d, d)),
                     scaled_rows=np.diag(10.0 ** rng.uniform(-3, 3, d)) @ rng.standard_normal((d, d)))
        for label, B in bases.items():
            t, w = caught(lambda: PolytopeTruncatedMVN.create(loc, cov, A, lower, upper, basis=B))
            if isinstance(t, Exception) or not bool(t.converged):
                record("invariance", f"poly{i}_d{d}", f"basis_{label}", False, error=str(t), warnings=w)
                continue
            est[label] = log_p_of(t)
            x = np.asarray(t.sample(jax.random.key(5), 4000))
            v = float(np.max(poly_violation(x, A, lower, upper))) / (scale_of(cov) + np.abs(loc).max())
            record("invariance", f"poly{i}_d{d}", f"basis_{label}_inside", v <= EXACT_TOL, max_violation_rel=v)
        lin = LinearTruncatedMVN.create(loc, cov, A, lower, upper)
        est["linear"] = log_p_of(lin, 2**16)
        same_p("invariance", f"poly_bases{i}_d{d}", est)
    # 3. order polytopes in all three classes, and redundant relations
    for i, (rel, lower, upper) in enumerate([(grid_relations(2, 3), -1.0, 1.0), (random_dag(5, rng, 0.5), -1.0,
                                                                                    np.inf)]):
        d = int(rel.max()) + 1
        loc, cov = 0.3 * rng.standard_normal(d), random_cov(d, rng)
        lo, up = np.broadcast_to(lower, (d,)).astype(float), np.broadcast_to(upper, (d,)).astype(float)
        D = np.zeros((len(rel), d))
        D[np.arange(len(rel)), rel[:, 0]], D[np.arange(len(rel)), rel[:, 1]] = -1.0, 1.0
        A = np.vstack([D, np.eye(d)])
        a_lo, a_up = np.r_[np.zeros(len(rel)), lo], np.r_[np.full(len(rel), np.inf), up]
        keep = np.isfinite(a_lo) | np.isfinite(a_up)
        A, a_lo, a_up = A[keep], a_lo[keep], a_up[keep]
        est = {}
        o = OrderTruncatedMVN.create(loc, cov, rel, lo, up)
        est["order"] = log_p_of(o)
        # the transitive closure and duplicates added: nothing changes
        closure_rel = np.argwhere(_closure_of(rel, d))
        o2 = OrderTruncatedMVN.create(loc, cov, np.vstack([closure_rel, rel]), lo, up)
        record("invariance", f"order_poly{i}", "redundant_relations_same_bound",
               abs(float(o2.log_bound) - float(o.log_bound)) < 1e-9, log_bound=float(o.log_bound),
               log_bound_redundant=float(o2.log_bound), n_relations=len(rel), n_redundant=len(closure_rel))
        p = PolytopeTruncatedMVN.create(loc, cov, A, a_lo, a_up)
        est["polytope"] = log_p_of(p)
        est["linear"] = log_p_of(LinearTruncatedMVN.create(loc, cov, A, a_lo, a_up), 2**16)
        same_p("invariance", f"order_poly{i}_classes", est)
    # 4. redundant rows added to a polytope: the same pieces, bound and P
    for i in range(2):
        d = 3
        A, lower, upper = random_polytope(d, 6, rng, one_sided=0.3)
        loc, cov = 0.3 * rng.standard_normal(d), random_cov(d, rng)
        t = PolytopeTruncatedMVN.create(loc, cov, A, lower, upper)
        W = rng.uniform(0, 1, (3, 6)) * np.isfinite(upper)[None]  # nonnegative combinations of the upper sides
        A_red = np.vstack([A, W @ A, 3.0 * A[:2], A[:1]])
        up_red = np.r_[upper, W @ np.where(np.isfinite(upper), upper, 0.0) + 0.1, 3.0 * upper[:2] + 1e-3, upper[:1]]
        lo_red = np.r_[lower, np.full(3, -np.inf), 3.0 * lower[:2] - 1e-3, lower[:1]]
        t2, w = caught(lambda: PolytopeTruncatedMVN.create(loc, cov, A_red, lo_red, up_red))
        if isinstance(t2, Exception):
            record("invariance", f"redundant_rows{i}", "create", False, error=str(t2))
            continue
        same = abs(float(t2.log_bound) - float(t.log_bound)) < 1e-9
        record("invariance", f"redundant_rows{i}", "same_bound", same, log_bound=float(t.log_bound),
               log_bound_redundant=float(t2.log_bound), pieces=[_num_pieces(t)[0], _num_pieces(t2)[0]])
        same_p("invariance", f"redundant_rows{i}", dict(plain=log_p_of(t), redundant=log_p_of(t2)))


def _closure_of(rel, d):
    c = np.zeros((d, d), bool)
    c[rel[:, 0], rel[:, 1]] = True
    for k in range(d):
        c |= c[:, k: k + 1] & c[k: k + 1, :]
    return c


def suite_scale():
    """Scale and translation equivariance: X -> s X + c maps the problem to an equivalent one with the same P, and
    draws must stay inside, relative to the scale."""
    rng = np.random.default_rng(404)
    A = np.array([[1.0, 0], [0, 1.0], [1.0, 1.0]])  # the unit box with a corner cut at x + y <= 1.005
    base = [("corner_cut_d2", np.array([0.9, 0.2]), np.array([[0.2, 0.05], [0.05, 0.2]]), A,
             np.array([0.0, 0.0, -np.inf]), np.array([1.0, 1.0, 1.005]))]
    Ar, lr, ur = random_polytope(3, 7, rng, one_sided=0.3)
    base.append(("random_d3", 0.2 * rng.standard_normal(3), random_cov(3, rng), Ar, lr, ur))
    for name, loc, cov, A, lower, upper in base:
        est = {}
        for s, c in [(1.0, 0.0), (1e-4, 0.0), (1e-6, 0.0), (1e-8, 0.0), (1e-9, 0.0), (1e-12, 0.0), (1e4, 0.0),
                     (1e8, 0.0), (1.0, 1e4), (1.0, 1e6), (1.0, 1e8), (1.0, 1e9), (1.0, 1e10)]:
            shift = np.full(len(loc), c) * np.where(np.arange(len(loc)) % 2, -1.0, 1.0)
            loc_s, cov_s = s * loc + shift, s * s * cov
            lo_s, up_s = s * lower + A @ shift, s * upper + A @ shift
            label = f"s{s:g}_c{c:g}"
            t, w = caught(lambda: PolytopeTruncatedMVN.create(loc_s, cov_s, A, lo_s, up_s))
            if isinstance(t, Exception):
                record("scale", f"poly_{name}", label, False, error=f"{type(t).__name__}: {t}")
                continue
            x, info = t.sample(jax.random.key(0), 20_000, return_info=True)
            x = (np.asarray(x) - shift) / s
            v = float(np.max(poly_violation(x, A, lower, upper)))
            frac = float(np.mean(poly_violation(x, A, lower, upper) > 1e-9))
            est[label] = log_p_of(t, 2**16)
            record("scale", f"poly_{name}", label, v <= 1e-8, max_violation_rel=v, fraction_outside=frac,
                   log_p=est[label][0], rel_err=est[label][1], converged=bool(t.converged),
                   pieces=_num_pieces(t),
                   bound_violations=int(info["bound_violations"]))
        same_p("scale", f"poly_{name}", est)
    # the same for OrderTruncatedMVN
    d = 5
    loc, cov, rel = 0.3 * rng.standard_normal(d), random_cov(d, rng), random_dag(d, rng, 0.5)
    lower, upper = np.array([-1.0, -np.inf, -0.5, -1.0, -np.inf]), np.array([1.0, 0.5, np.inf, 1.5, np.inf])
    est = {}
    for s, c in [(1.0, 0.0), (1e-6, 0.0), (1e-10, 0.0), (1e-15, 0.0), (1e6, 0.0), (1e12, 0.0), (1.0, 1e6),
                 (1.0, 1e10)]:
        label = f"s{s:g}_c{c:g}"
        t, w = caught(lambda: OrderTruncatedMVN.create(s * loc + c, s * s * cov, rel, s * lower + c, s * upper + c))
        if isinstance(t, Exception) or not bool(t.converged):
            record("scale", "order_dag_d5", label, False, error=str(t), warnings=w)
            continue
        x, info = t.sample(jax.random.key(0), 20_000, return_info=True)
        x = (np.asarray(x) - c) / s
        v = float(np.max(order_violation(x, lower, upper, rel)))
        est[label] = log_p_of(t, 2**16)
        record("scale", "order_dag_d5", label, v <= 1e-8 * (1 + c / s), max_violation_rel=v, log_p=est[label][0],
               rel_err=est[label][1], bound_violations=int(info["bound_violations"]))
    same_p("scale", "order_dag_d5", est)


def suite_padding():
    """pad_pieces: stacked problems under vmap match the single ones; a padded problem samples identically."""
    rng = np.random.default_rng(505)
    problems, specs = [], []
    for m in (4, 7, 9):
        A, lower, upper = random_polytope(3, m, rng, one_sided=0.4)
        loc, cov = 0.3 * rng.standard_normal(3), random_cov(3, rng)
        problems.append(PolytopeTruncatedMVN.create(loc, cov, A, lower, upper, pilot=0))
        specs.append((A, lower, upper))
    padded = pad_pieces(problems)
    batch = jax.tree.map(lambda *a: jnp.stack(a), *padded)
    keys = jax.random.split(jax.random.key(13), len(problems))
    lp_b, re_b = jax.vmap(lambda t, k: t.log_normalizer(k, 2**12))(batch, keys)
    x_b, info_b = jax.vmap(lambda t, k: t.sample(k, 2000, return_info=True))(batch, keys)
    e_b = jax.vmap(lambda t, k: t.expectation(k, jnp.sin, 2**12)[0])(batch, keys)
    for i, p in enumerate(problems):
        lp, re = p.log_normalizer(keys[i], 2**12)
        x1 = np.asarray(padded[i].sample(keys[i], 2000))
        x0 = np.asarray(p.sample(keys[i], 2000))
        e = np.asarray(p.expectation(keys[i], jnp.sin, 2**12)[0])
        A, lower, upper = specs[i]
        v = float(np.max(poly_violation(np.asarray(x_b[i]), A, lower, upper)))
        record("padding", f"stack{i}", "match", abs(float(lp_b[i]) - float(lp)) < 1e-10 and np.allclose(x1, x0,
               rtol=1e-12, atol=1e-12) and np.allclose(np.asarray(e_b[i]), e, rtol=1e-10, atol=1e-12)
               and v <= EXACT_TOL, log_p_batch=float(lp_b[i]), log_p=float(lp), padded_vs_plain_max_diff=float(
                   np.max(np.abs(x1 - x0))), batched_violation=v, num_accepted=int(info_b["num_accepted"][i]),
               expectation_diff=float(np.max(np.abs(np.asarray(e_b[i]) - e))))


def suite_transform():
    """jit and vmap against eager calls, and float32 sampling of problems prepared in float64."""
    rng = np.random.default_rng(606)
    # --- order
    d = 5
    loc, cov, rel = 0.3 * rng.standard_normal(d), random_cov(d, rng), random_dag(d, rng, 0.5)
    lower, upper = np.array([-1.0, -np.inf, -0.5, -1.0, -np.inf]), np.array([1.0, 0.5, np.inf, 1.5, np.inf])
    make_o = lambda m, c: OrderTruncatedMVN.create(m, c, rel, lower, upper, pilot=0)
    eager = make_o(loc, cov)
    jitted = jax.jit(make_o)(jnp.asarray(loc), jnp.asarray(cov))
    lp_e, lp_j = eager.log_normalizer(jax.random.key(1), 2**13)[0], jitted.log_normalizer(jax.random.key(1), 2**13)[0]
    locs = loc + 0.2 * rng.standard_normal((3, d))
    batch = jax.vmap(make_o, (0, None))(jnp.asarray(locs), jnp.asarray(cov))
    lps = jax.vmap(lambda t: t.log_normalizer(jax.random.key(1), 2**13)[0])(batch)
    singles = [float(make_o(l, cov).log_normalizer(jax.random.key(1), 2**13)[0]) for l in locs]
    xb = np.asarray(jax.vmap(lambda t, k: t.sample(k, 500))(batch, jax.random.split(jax.random.key(2), 3)))
    vb = float(np.max(order_violation(xb.reshape(-1, d), lower, upper, rel)))
    record("transform", "order", "jit_vmap", abs(float(lp_e) - float(lp_j)) < 1e-9 and
           np.allclose(np.asarray(lps), singles, rtol=1e-9, atol=1e-10) and vb <= EXACT_TOL,
           eager=float(lp_e), jitted=float(lp_j), vmapped=np.asarray(lps), singles=singles, vmapped_violation=vb)
    # --- polytope
    A, plo, pup = random_polytope(3, 7, rng, one_sided=0.4)
    ploc, pcov = 0.3 * rng.standard_normal(3), random_cov(3, rng)
    basis = PolytopeTruncatedMVN.default_basis(ploc, pcov, A, plo, pup)
    make_p = lambda m, c: PolytopeTruncatedMVN.create(m, c, A, plo, pup, basis=basis, pilot=0)
    eager = make_p(ploc, pcov)
    jitted = jax.jit(make_p)(jnp.asarray(ploc), jnp.asarray(pcov))
    lp_e, lp_j = eager.log_normalizer(jax.random.key(1), 2**13)[0], jitted.log_normalizer(jax.random.key(1), 2**13)[0]
    locs = ploc + 0.2 * rng.standard_normal((3, 3))
    batch = jax.vmap(make_p, (0, None))(jnp.asarray(locs), jnp.asarray(pcov))
    lps = jax.vmap(lambda t: t.log_normalizer(jax.random.key(1), 2**13)[0])(batch)
    singles = [float(make_p(l, pcov).log_normalizer(jax.random.key(1), 2**13)[0]) for l in locs]
    record("transform", "poly", "jit_vmap", abs(float(lp_e) - float(lp_j)) < 1e-9 and
           np.allclose(np.asarray(lps), singles, rtol=1e-9, atol=1e-10), eager=float(lp_e), jitted=float(lp_j),
           vmapped=np.asarray(lps), singles=singles)

    # --- float32 sampling of problems prepared in float64, on several problems of both classes
    f32_cases = []
    for name, loc_, cov_, rel_, lo_, up_, _kw in order_problems(np.random.default_rng(101))[14:19]:
        dd = len(loc_)
        lo_, up_ = np.broadcast_to(lo_, (dd,)).astype(float), np.broadcast_to(up_, (dd,)).astype(float)
        f32_cases.append((f"order_{name}", lambda l=loc_, c=cov_, r=rel_, a=lo_, b=up_: OrderTruncatedMVN.create(
            l, c, r, a, b), lambda x, a=lo_, b=up_, r=rel_: order_violation(x, a, b, r), loc_, cov_))
    for name, loc_, cov_, A_, lo_, up_, kw in poly_problems(np.random.default_rng(202))[:5]:
        m = A_.shape[0]
        lo_, up_ = np.broadcast_to(lo_, (m,)).astype(float), np.broadcast_to(up_, (m,)).astype(float)
        f32_cases.append((f"poly_{name}", lambda l=loc_, c=cov_, a_=A_, a=lo_, b=up_, k=kw: PolytopeTruncatedMVN.create(
            l, c, a_, a, b, **k), lambda x, a_=A_, a=lo_, b=up_: poly_violation(x, a_, a, b), loc_, cov_))
    for name, make, viol, loc_, cov_ in f32_cases:
        t, _ = caught(make)
        if isinstance(t, Exception) or not bool(t.converged):
            continue
        (x, info), w = caught(lambda: t.astype(jnp.float32).sample(jax.random.key(3), 20_000, return_info=True))
        x = np.asarray(x, np.float64)
        ok_rows = ~np.isnan(x).any(axis=1)
        scale = scale_of(cov_) + float(np.max(np.abs(loc_)))
        v = float(np.max(viol(x[ok_rows]))) / scale if ok_rows.any() else float("nan")
        y = np.asarray(t.sample(jax.random.key(4), 20_000))
        ps = [st.ks_2samp(x[ok_rows][:, j], y[:, j]).pvalue for j in range(x.shape[1])]
        for j, p in enumerate(ps):
            KS_PVALUES.append(("float32", name, f"coord{j}", float(p)))
        record("transform", name, "float32_inside", v <= 1e-5 and int(info["bound_violations"]) == 0 and
               ok_rows.all(), max_violation_rel=v, bound_violations=int(info["bound_violations"]),
               nan_rows=int((~ok_rows).sum()), min_ks_p=min(ps), warnings=w)



def suite_gradient():
    """Gradients of log P with respect to loc and cov against the score identities d log P / d loc = cov^-1 (E X - loc)
    and d log P / d cov[E] = tr(cov^-1 (M - cov) cov^-1 E) / 2 with M = E (X - loc)(X - loc)^T, both with E X and M from
    exact draws (independent of the gradient code), and against finite differences of the estimate with the same
    points and a fixed walk order (the tilt is recomputed, which only adds noise)."""
    rng = np.random.default_rng(606)  # the problems of suite_transform
    d = 5
    loc, cov, rel = 0.3 * rng.standard_normal(d), random_cov(d, rng), random_dag(d, rng, 0.5)
    lower, upper = np.array([-1.0, -np.inf, -0.5, -1.0, -np.inf]), np.array([1.0, 0.5, np.inf, 1.5, np.inf])
    rng.standard_normal((3, d))
    o_problem = (loc, cov, rel, lower, upper)
    A, plo, pup = random_polytope(3, 7, rng, one_sided=0.4)
    ploc, pcov = 0.3 * rng.standard_normal(3), random_cov(3, rng)
    basis = PolytopeTruncatedMVN.default_basis(ploc, pcov, A, plo, pup)
    rng.standard_normal((3, 3))
    p_problem = (ploc, pcov, A, plo, pup)

    def order_maker(rel, lower, upper, loc, cov):
        perm = OrderTruncatedMVN.create(loc, cov, rel, lower, upper).perm  # fixed: no reordering under FD
        return lambda m, c: OrderTruncatedMVN.create(m, c, rel, lower, upper, pilot=0, ordering=perm)

    def score_check(label, make, loc_, cov_, holds_x):
        n = 2**15
        dd = len(loc_)
        t = make(jnp.asarray(loc_), jnp.asarray(cov_))
        x = np.asarray(t.sample(jax.random.key(11), 40_000))
        prec = np.linalg.inv(cov_)
        r = x - loc_
        g_loc_ref = prec @ r.mean(0)
        se_loc = np.sqrt(np.diag(prec @ np.cov(r.T) @ prec) / len(x))
        E = rng.standard_normal((dd, dd))
        E = 0.1 * (E + E.T)
        q = np.einsum("ni,ij,nj->n", r, prec @ E @ prec, r)  # tr(prec r r^T prec E)
        g_cov_ref = 0.5 * (q.mean() - np.trace(prec @ E))
        se_cov = 0.5 * q.std(ddof=1) / math.sqrt(len(x))
        logp = lambda m, th, k: make(m, jnp.asarray(cov_) + th * E).log_normalizer(jax.random.key(k), n)[0]
        grads = [jax.grad(logp, argnums=(0, 1))(jnp.asarray(loc_), 0.0, k) for k in (21, 22, 23)]
        g_loc = np.mean([np.asarray(g[0]) for g in grads], 0)
        g_cov = float(np.mean([float(g[1]) for g in grads]))
        sd_loc = np.std([np.asarray(g[0]) for g in grads], 0, ddof=1) / math.sqrt(3)
        sd_cov = float(np.std([float(g[1]) for g in grads], ddof=1)) / math.sqrt(3)
        z_loc = float(np.max(np.abs(g_loc - g_loc_ref) / np.hypot(se_loc, sd_loc)))
        z_cov = abs(g_cov - g_cov_ref) / math.hypot(se_cov, sd_cov)
        # finite differences of the estimate with the same points (the tilt is recomputed, which only adds noise)
        h = 2e-3  # central differences: bias O(h^2); the noise of recomputing the tilt scales like 1/h
        fd_loc = np.array([(float(logp(jnp.asarray(loc_ + h * e), 0.0, 21)) - float(logp(jnp.asarray(loc_ - h * e),
                                                                                          0.0, 21))) / (2 * h)
                           for e in np.eye(dd)])
        fd_cov = (float(logp(jnp.asarray(loc_), h, 21)) - float(logp(jnp.asarray(loc_), -h, 21))) / (2 * h)
        g21 = grads[0]
        fd_err = float(np.max(np.abs(np.asarray(g21[0]) - fd_loc))) / (1e-3 + float(np.max(np.abs(fd_loc))))
        fd_err_cov = abs(float(g21[1]) - fd_cov) / (1e-3 + abs(fd_cov))
        # a step h E larger than the smallest eigenvalue of cov leaves the positive definite cone: no FD in cov there
        cov_fd_valid = bool(np.linalg.eigvalsh(cov_).min() > 50 * h * np.abs(np.linalg.eigvalsh(E)).max())
        if not cov_fd_valid:
            fd_err_cov = 0.0
        record("gradient", label, "gradient_score_identity", z_loc < 4.5 and z_cov < 4.5, z_loc=z_loc,
               z_cov=z_cov, grad_loc=g_loc, grad_loc_ref=g_loc_ref, grad_cov=g_cov, grad_cov_ref=g_cov_ref)
        record("gradient", label, "gradient_finite_difference", fd_err < 0.02 and fd_err_cov < 0.02,
               rel_err_loc=fd_err, rel_err_cov=fd_err_cov, grad_loc=np.asarray(g21[0]), fd_loc=fd_loc,
               grad_cov=float(g21[1]), fd_cov=fd_cov, cov_fd_valid=cov_fd_valid)

    loc, cov, rel, lower, upper = o_problem
    score_check("order", order_maker(rel, lower, upper, loc, cov), loc, cov, None)
    # the smallest case with an infinite endpoint: x0 <= x1 <= 1
    c2 = np.array([[1.0, 0.3], [0.3, 1.0]])
    score_check("order_onesided_d2", order_maker(np.array([[0, 1]]), np.full(2, -np.inf), np.ones(2), np.zeros(2),
                                                   c2), np.zeros(2), c2, None)
    # high correlation and a near-singular covariance
    d = 4
    loc4, cov4, rel4 = np.zeros(d), random_cov(d, rng, "corr99"), chain(d)
    score_check("order_corr99", order_maker(rel4, np.full(d, -1.0), np.ones(d), loc4, cov4), loc4, cov4, None)
    ploc, pcov, A, plo, pup = p_problem
    score_check("poly", lambda m, c: PolytopeTruncatedMVN.create(m, c, A, plo, pup, basis=basis, pilot=0), ploc,
                pcov, None)
    A5, l5, u5 = random_polytope(4, 8, rng, one_sided=0.3)
    loc5, cov5 = 0.2 * rng.standard_normal(4), random_cov(4, rng, "gp")
    b5 = PolytopeTruncatedMVN.default_basis(loc5, cov5, A5, l5, u5)
    score_check("poly_nearsingular", lambda m, c: PolytopeTruncatedMVN.create(m, c, A5, l5, u5, basis=b5, pilot=0),
                loc5, cov5, None)



def polygon_probability(loc, cov, A, lower, upper, x_min, x_max):
    """P(lower <= A X <= upper) for X ~ N(loc, cov) in 2-d with x_min <= X_0 <= x_max on the set, by a 1-d integral
    over X_0 of the conditional probability of the chord, with the vertices' X_0 as breakpoints (exact to ~1e-12)."""
    from scipy import integrate

    G, h = np.vstack([A, -A]), np.r_[upper, -lower]
    keep = np.isfinite(h)
    G, h = G[keep], h[keep]
    beta = cov[1, 0] / cov[0, 0]
    s = math.sqrt(cov[1, 1] - beta * cov[0, 1])

    def chord(x0):
        lo, up = -np.inf, np.inf
        for g, b in zip(G, h):  # g0 x0 + g1 x1 <= b
            if g[1] > 0:
                up = min(up, (b - g[0] * x0) / g[1])
            elif g[1] < 0:
                lo = max(lo, (b - g[0] * x0) / g[1])
            elif g[0] * x0 > b:
                return 0.0
        if up <= lo:
            return 0.0
        c = loc[1] + beta * (x0 - loc[0])
        return st.norm.pdf(x0, loc[0], math.sqrt(cov[0, 0])) * (st.norm.cdf((up - c) / s) - st.norm.cdf((lo - c) / s))

    points = []
    for i in range(len(G)):
        for j in range(i + 1, len(G)):
            M = np.array([G[i], G[j]])
            if abs(np.linalg.det(M)) > 1e-12:
                points.append(np.linalg.solve(M, [h[i], h[j]])[0])
    points = sorted(p for p in points if x_min < p < x_max)
    return integrate.quad(chord, x_min, x_max, points=points or None, epsabs=0, epsrel=1e-12, limit=400)[0]


def suite_density():
    """log_prob integrates to 1 (with the exact P from quadrature) in 1-d and 2-d, and the estimate of P is right."""
    from scipy import integrate

    cases = []
    # order, 2-d: x0 <= x1 in a box
    loc, cov = np.array([0.3, -0.2]), np.array([[1.0, 0.6], [0.6, 0.8]])
    lo, up = np.array([-1.0, -0.5]), np.array([1.2, 1.5])
    o = OrderTruncatedMVN.create(loc, cov, np.array([[0, 1]]), lo, up)
    rows = lambda r: (np.vstack([r, np.eye(2)]), np.r_[0.0, lo], np.r_[np.inf, up])  # the relation and the box
    cases.append(("order_d2", o, loc, cov, (lo, up), rows([-1.0, 1.0])))
    # order with high correlation
    cov99 = np.array([[1.0, 0.99], [0.99, 1.0]])
    o99 = OrderTruncatedMVN.create(loc, cov99, np.array([[1, 0]]), lo, up)
    cases.append(("order_d2_corr99", o99, loc, cov99, (lo, up), rows([1.0, -1.0])))
    # polytope, 2-d: a triangle and a box corner, unbounded side
    A = np.array([[1.0, 1.0], [-1.0, 0.0], [0.0, -1.0], [1.0, -2.0]])
    lower, upper = np.full(4, -np.inf), np.array([1.0, 0.5, 0.5, 0.7])
    p = PolytopeTruncatedMVN.create(loc, cov, A, lower, upper)
    cases.append(("poly_d2", p, loc, cov, (np.array([-0.5, -0.5]), np.array([1.5, 1.5])), (A, lower, upper)))
    for name, t, loc, cov, (lo, up), (A2, l2, u2) in cases:
        P = polygon_probability(loc, cov, A2, l2, u2, lo[0], up[0])
        k = 1200
        g = [np.linspace(lo[i], up[i], k + 1) for i in range(2)]
        mid = np.stack(np.meshgrid(*[(v[1:] + v[:-1]) / 2 for v in g], indexing="ij"), -1)
        cell = np.prod([(up[i] - lo[i]) / k for i in range(2)])
        total = float(np.exp(np.asarray(t.log_prob(mid, math.log(P)))).sum()) * cell
        lp, re = t.log_normalizer(jax.random.key(0), 2**16)
        z = (math.exp(float(lp)) / P - 1) / float(re)
        record("density", name, "normalized", abs(total - 1) < 5e-3 and abs(z) < 4.5, integral=total, P_exact=P,
               log_p=float(lp), rel_err=float(re), z=z)
    # 1-d: order without relations (a box) and a polytope from several rows
    for name, t, a, b, loc, sd in [
            ("order_d1", OrderTruncatedMVN.create(np.array([0.3]), np.array([[2.0]]), np.zeros((0, 2), int), -0.5,
                                                  1.0), -0.5, 1.0, 0.3, math.sqrt(2.0)),
            ("poly_d1", PolytopeTruncatedMVN.create(np.array([0.2]), np.array([[1.5]]), np.array([[1.0], [2.0],
                                                                                                    [-0.5]]),
                                                    np.array([-1.0, -np.inf, -np.inf]), np.array([2.0, 1.5, 0.4])),
             -0.8, 0.75, 0.2, math.sqrt(1.5))]:
        P = st.norm.cdf(b, loc, sd) - st.norm.cdf(a, loc, sd)
        total = integrate.quad(lambda x: math.exp(float(t.log_prob(np.array([x]), math.log(P)))), a - 1, b + 1,
                               points=[a, b], limit=200)[0]
        lp, re = t.log_normalizer(jax.random.key(0), 2**12)
        x = np.asarray(t.sample(jax.random.key(1), 20_000))[:, 0]
        ks = st.kstest(x, lambda v: (st.norm.cdf(v, loc, sd) - st.norm.cdf(a, loc, sd)) / P).pvalue
        KS_PVALUES.append(("density", name, "exact_cdf", float(ks)))
        record("density", name, "normalized", abs(total - 1) < 1e-6 and abs(float(lp) - math.log(P)) < 1e-10,
               integral=total, log_p=float(lp), log_p_exact=math.log(P), rel_err=float(re), ks_p=ks,
               log_bound=float(t.log_bound))


def suite_coverage():
    """Calibration of rel_err: over many seeds, |P-hat / P - 1| <= k rel_err about as often as for a t distribution
    with num_shifts - 1 = 11 degrees of freedom (QMC) or a normal (iid), on problems with exact P."""
    problems = []
    # exchangeable normal, no bounds: P(x_1 <= ... <= x_d) = 1 / d!
    for d in (4, 7):
        cov = 0.5 * np.eye(d) + 0.5
        o = OrderTruncatedMVN.create(np.zeros(d), cov, chain(d), -np.inf, np.inf)
        problems.append((f"order_chain_d{d}_exchangeable", o, -math.lgamma(d + 1)))
        o = OrderTruncatedMVN.create(np.zeros(d), cov, random_dag(d, np.random.default_rng(d), 1.0), -np.inf, np.inf)
        problems.append((f"order_random_total_order_d{d}", o, -math.lgamma(d + 1)))
    # equicorrelated orthant (rho = 1/2): P(X >= 0) = 1 / (d + 1), as a polytope with redundant rows and a random basis
    for d in (3, 5):
        cov = 0.5 * np.eye(d) + 0.5
        A = np.vstack([np.eye(d), np.ones((1, d))])
        lower, upper = np.r_[np.zeros(d), 0.0], np.full(d + 1, np.inf)
        p = PolytopeTruncatedMVN.create(np.zeros(d), cov, A, lower, upper)
        problems.append((f"poly_orthant_d{d}", p, -math.log(d + 1)))
        p = PolytopeTruncatedMVN.create(np.zeros(d), cov, A, lower, upper,
                                        basis=np.random.default_rng(d).standard_normal((d, d)))
        problems.append((f"poly_orthant_d{d}_random_basis", p, -math.log(d + 1)))
    # 2-d polygon by quadrature
    loc, cov = np.array([0.8, 0.9]), np.array([[0.8, 0.5], [0.5, 0.6]])
    A = np.array([[1.0, 1.0], [-1.0, 0.0], [0.0, -1.0], [1.0, -2.0]])
    upper = np.array([1.0, 0.5, 0.5, 0.7])
    P = polygon_probability(loc, cov, A, np.full(4, -np.inf), upper, -0.5, 1.5)
    problems.append(("poly_triangle_d2", PolytopeTruncatedMVN.create(loc, cov, A, -np.inf, upper), math.log(P)))
    problems.append(("poly_triangle_d2_maxrows1", caught(lambda: PolytopeTruncatedMVN.create(
        loc, cov, A, -np.inf, upper, max_rows=1))[0], math.log(P)))
    # order in a box, far in the tail (small P)
    o = OrderTruncatedMVN.create(np.zeros(2), np.eye(2), np.array([[1, 0]]), np.array([1.0, 1.0]),
                                 np.array([np.inf, np.inf]))
    problems.append(("order_tail_d2", o, math.log(0.5) + 2 * st.norm.logsf(1.0)))
    tq = st.t(11)
    expected = {k: float(tq.cdf(k) - tq.cdf(-k)) for k in (1, 2, 3)}
    expected_iid = {k: float(st.norm.cdf(k) - st.norm.cdf(-k)) for k in (1, 2, 3)}
    seeds = 150
    for name, t, log_p_exact in problems:
        for qmc, n in ((True, 2**10), (False, 2**10)):
            f = jax.jit(lambda k, t=t, qmc=qmc, n=n: t.log_normalizer(k, n, qmc=qmc))
            out = [f(jax.random.key(1000 + s)) for s in range(seeds)]
            lp = np.array([float(o[0]) for o in out])
            re = np.array([float(o[1]) for o in out])
            z = (np.exp(lp - log_p_exact) - 1) / np.maximum(re, 1e-300)
            cover = {k: float(np.mean(np.abs(z) <= k)) for k in (1, 2, 3)}
            ref = expected if qmc else expected_iid
            bias = float(np.mean(np.exp(lp - log_p_exact)) - 1)
            bias_se = float(np.std(np.exp(lp - log_p_exact), ddof=1) / math.sqrt(seeds))
            ok = cover[2] >= ref[2] - 0.08 and cover[3] >= ref[3] - 0.05 and abs(bias) < 4.5 * bias_se + 1e-12
            record("coverage", name, "qmc" if qmc else "iid", ok, coverage=cover, expected=ref, mean_rel_err=float(
                np.mean(re)), bias=bias, bias_se=bias_se, n=n, seeds=seeds, zero_err=int(np.sum(re == 0)))
            print(f"  coverage {name} qmc={qmc}: {cover} (expected {ref}) bias {bias:.2e}+-{bias_se:.1e} "
                  f"rel_err {np.mean(re):.1e}", flush=True)


def inside_and_finite(suite, name, t, violation, loc, cov, n=20_000):
    x, info = t.sample(jax.random.key(0), n, return_info=True)
    x = np.asarray(x)
    v = float(np.max(violation(x))) / (scale_of(cov) + float(np.max(np.abs(loc))))
    lpx = np.asarray(t.log_prob(x, 0.0))
    record(suite, name, "draws_inside_log_prob_finite", v <= EXACT_TOL and int(info["bound_violations"]) == 0 and
           np.all(np.isfinite(lpx)) and bool(t.converged), max_violation_rel=v, log_prob_not_finite=int(np.sum(
               ~np.isfinite(lpx))), bound_violations=int(info["bound_violations"]), converged=bool(t.converged),
           nan_rows=int(np.isnan(x).any(axis=1).sum()))
    return x


def suite_edge_chains():
    """OrderTruncatedMVN beyond naive rejection: a long chain, a 2-d grid, a near-singular GP and a correlated DAG,
    against LinearTruncatedMVN and another ordering (2000 draws each: the acceptance rates are low)."""
    rng = np.random.default_rng(707)
    # --- order: long chain, 2-d grid, near-singular GP, against the linear constraints
    for name, d, rel, nugget, lower, upper in [("chain_d40", 40, chain(40), 1e-6, 0.0, 1.0),
                                                ("grid4x4", 16, grid_relations(4, 4), 1e-4, 0.0, 1.0),
                                                ("chain_d20_nugget1e-10", 20, chain(20), 1e-10, -1.0, 1.0),
                                                ("dag_d12_corr99", 12, random_dag(12, rng, 0.3), None, -1.0, 2.0)]:
        if nugget is None:
            cov = random_cov(d, rng, "corr99")
            loc = 0.3 * rng.standard_normal(d)
        else:
            s = np.linspace(0, 1, d)
            cov = 0.3 * np.exp(-0.5 * (s[:, None] - s[None]) ** 2 / 0.2**2) + nugget * np.eye(d)
            loc = 0.5 + 0.3 * np.sin(4 * s) if lower == 0.0 else 0.3 * np.sin(4 * s)
        lo, up = np.full(d, lower), np.full(d, upper)
        est = {}
        for ordering in ("greedy", "topological"):
            t, w = caught(lambda: OrderTruncatedMVN.create(loc, cov, rel, lo, up, ordering=ordering))
            if isinstance(t, Exception) or not bool(t.converged):
                record("edge_chains", f"order_{name}", ordering, False, error=str(t), warnings=w)
                continue
            inside_and_finite("edge_chains", f"order_{name}_{ordering}", t, lambda x: order_violation(x, lo, up, rel),
                              loc, cov, 2000)
            est[ordering] = log_p_of(t, 2**15)
        D = np.zeros((len(rel), d))
        D[np.arange(len(rel)), rel[:, 0]], D[np.arange(len(rel)), rel[:, 1]] = -1.0, 1.0
        lin, w = caught(lambda: LinearTruncatedMVN.create(loc, cov, np.vstack([D, np.eye(d)]), np.r_[np.zeros(len(
            rel)), lo], np.r_[np.full(len(rel), np.inf), up]))
        if not isinstance(lin, Exception):
            est["linear"] = log_p_of(lin, 2**16)
        same_p("edge_chains", f"order_{name}", est)


def suite_edge():
    """PolytopeTruncatedMVN beyond the random suite: a near-singular covariance, thin slabs, folded walks against naive
    rejection, badly scaled and ill-conditioned bases, and the default basis on nearly parallel rows."""
    rng = np.random.default_rng(707)
    # --- polytope: near-singular covariance, thin slab, folded walks over seeds against naive rejection
    A, lower, upper = random_polytope(6, 10, rng, one_sided=0.3)
    s = np.linspace(0, 1, 6)
    cov = 0.5 * np.exp(-0.5 * (s[:, None] - s[None]) ** 2 / 0.5**2) + 1e-10 * np.eye(6)
    t, w = caught(lambda: PolytopeTruncatedMVN.create(np.zeros(6), cov, A, lower, upper))
    if isinstance(t, Exception):
        record("edge", "poly_nearsingular_d6", "create", False, error=str(t))
    else:
        inside_and_finite("edge", "poly_nearsingular_d6", t, lambda x: poly_violation(x, A, lower, upper),
                          np.zeros(6), cov)
        lin = LinearTruncatedMVN.create(np.zeros(6), cov, A, lower, upper)
        same_p("edge", "poly_nearsingular_d6", dict(polytope=log_p_of(t), linear=log_p_of(lin, 2**16)))
    for width in (1e-2, 1e-4, 1e-6):
        A, lower, upper = random_polytope(3, 6, rng, one_sided=0.0)
        A = np.vstack([A, [1.0, -1.0, 0.5]])
        lower, upper = np.r_[lower, -width], np.r_[upper, width]
        cov = random_cov(3, rng)
        t, w = caught(lambda: PolytopeTruncatedMVN.create(np.zeros(3), cov, A, lower, upper))
        if isinstance(t, Exception):
            record("edge", f"poly_thin_{width:g}", "create", False, error=str(t))
            continue
        inside_and_finite("edge", f"poly_thin_{width:g}", t, lambda x: poly_violation(x, A, lower, upper),
                          np.zeros(3), cov)
        lin = LinearTruncatedMVN.create(np.zeros(3), cov, A, lower, upper)
        same_p("edge", f"poly_thin_{width:g}", dict(polytope=log_p_of(t), linear=log_p_of(lin, 2**16)))
    for seed in range(4):
        r = np.random.default_rng(800 + seed)
        d = 5
        A, lower, upper = random_polytope(d, 11, r, one_sided=0.3)
        loc, cov = 0.3 * r.standard_normal(d), random_cov(d, r)
        t, w = caught(lambda: PolytopeTruncatedMVN.create(loc, cov, A, lower, upper, max_rows=int(r.integers(1, 6))))
        if isinstance(t, Exception) or not bool(t.converged):
            record("edge", f"poly_folded{seed}", "create", False, error=str(t), warnings=w)
            continue
        x = inside_and_finite("edge", f"poly_folded{seed}", t, lambda x: poly_violation(x, A, lower, upper), loc,
                              cov, 10_000)
        ref, acc, proposed = naive_rejection(loc, cov, poly_holds(A, lower, upper), r, budget=10_000_000)
        lp, re = t.log_normalizer(jax.random.key(1), N_LOGP)
        z, p_mc = prob_z(lp, re, acc, proposed)
        ps = ks_tests("edge", f"poly_folded{seed}", x[~np.isnan(x).any(1)], ref, r) if len(ref) > 500 else [1.0]
        record("edge", f"poly_folded{seed}", "P_vs_naive", abs(z) < 4.5, z=z, num_folded=int(t.num_folded),
               projected=bool(t.projected), min_ks_p=min(ps), log_p=float(lp), rel_err=float(re), p_naive=p_mc)
    # --- polytope bases: badly scaled rows and ill-conditioned bases (the box [-1, 1]^2 cut by x + y <= 0.5)
    A = np.array([[1.0, 0], [0, 1.0], [1.0, 1.0]])
    lo, up = np.array([-1.0, -1.0, -np.inf]), np.array([1.0, 1.0, 0.5])
    loc, cov = np.array([0.3, 0.2]), np.array([[0.5, 0.1], [0.1, 0.5]])
    est = dict(linear=log_p_of(LinearTruncatedMVN.create(loc, cov, A, lo, up), 2**16))
    for label, B in [*[(f"rowscale{r:g}", np.diag([1 / r, r])) for r in (1e3, 1e5, 1e6)],
                     *[(f"cond_eps{e:g}", np.array([[1.0, 1.0], [1.0, 1.0 + e]])) for e in (1e-4, 1e-6, 1e-7, 1e-8)]]:
        t, w = caught(lambda: PolytopeTruncatedMVN.create(loc, cov, A, lo, up, basis=B))
        if isinstance(t, Exception):
            record("edge", f"poly_basis_{label}", "create", False, error=f"{type(t).__name__}: {t}")
            continue
        x = inside_and_finite("edge", f"poly_basis_{label}", t, lambda x: poly_violation(x, A, lo, up), loc, cov)
        est[label] = log_p_of(t, 2**15)
        record("edge", f"poly_basis_{label}", "P_vs_linear", abs(est[label][0] - est["linear"][0]) < 4.5 * math.hypot(
            est[label][1], est["linear"][1]), log_p=est[label][0], rel_err=est[label][1], log_p_linear=est["linear"][0],
            cond=float(np.linalg.cond(B)), fraction_outside=float(np.mean(poly_violation(x, A, lo, up) > 1e-9)),
            warnings=w)
    # --- the default basis on nearly parallel rows (it takes the two tight ones); exact P to ~1e-7 is the box's
    for delta in (1e-5, 1e-7, 1e-8):
        A = np.array([[1.0, 0.0], [1.0, delta], [0.0, 1.0]])
        lo, up = np.array([-0.1, -0.1, -1.0]), np.array([0.1, 0.1, 1.0])
        exact = math.log(st.norm.cdf(0.1) - st.norm.cdf(-0.1)) + math.log(st.norm.cdf(1.0) - st.norm.cdf(-1.0))
        for cls in ("polytope", "linear"):
            t, w = caught(lambda: (PolytopeTruncatedMVN if cls == "polytope" else LinearTruncatedMVN).create(
                np.zeros(2), np.eye(2), A, lo, up))
            if isinstance(t, Exception):
                record("edge", f"nearparallel_default_basis_{delta:g}", cls, False, error=f"{type(t).__name__}: {t}")
                continue
            lp, re = log_p_of(t, 2**15)
            record("edge", f"nearparallel_default_basis_{delta:g}", cls, abs(lp - exact) < 4.5 * re + 5 * delta,
                   log_p=lp, rel_err=re, log_p_box=exact, error=lp - exact,
                   basis=np.asarray(t.basis) if cls == "polytope" else None)


def suite_edge_order():
    """OrderTruncatedMVN far in the tail (P ~ 1e-20), with bounds of very different magnitudes, and with correlations
    of 0.999999, against LinearTruncatedMVN and another ordering."""
    rng = np.random.default_rng(909)
    d = 8
    cases = [("antimonotone_tail_d8", np.linspace(2.0, -2.0, d), 0.1 * np.eye(d) + 0.05, chain(d), -np.inf, np.inf),
             ("bounds_1e6_d6", 0.3 * rng.standard_normal(6), random_cov(6, rng), random_dag(6, rng, 0.5),
              np.array([-1e6, -1.0, -np.inf, -1e-6, -3.0, -1e6]), np.array([1e6, 1.0, 2.0, np.inf, 1e-6, np.inf])),
             ("corr999999_chain_d5", np.zeros(5), 1e-6 * np.eye(5) + (1 - 1e-6), chain(5), -1.0, 1.0)]
    for name, loc, cov, rel, lower, upper in cases:
        dd = len(loc)
        lo, up = np.broadcast_to(lower, (dd,)).astype(float), np.broadcast_to(upper, (dd,)).astype(float)
        est = {}
        for ordering in ("greedy", "topological"):
            t, w = caught(lambda: OrderTruncatedMVN.create(loc, cov, rel, lo, up, ordering=ordering))
            if isinstance(t, Exception) or not bool(t.converged):
                record("edge_order", name, ordering, False, error=str(t), warnings=w)
                continue
            inside_and_finite("edge_order", f"{name}_{ordering}", t, lambda x: order_violation(x, lo, up, rel), loc,
                              cov, 5000)
            est[ordering] = log_p_of(t, 2**15)
            record("edge_order", f"{name}_{ordering}", "bound_above_P", est[ordering][0] <= float(t.log_bound) + 4.5 *
                   est[ordering][1], log_p=est[ordering][0], log_bound=float(t.log_bound))
        D = np.zeros((len(rel), dd))
        D[np.arange(len(rel)), rel[:, 0]], D[np.arange(len(rel)), rel[:, 1]] = -1.0, 1.0
        A = np.vstack([D, np.eye(dd)])
        a_lo, a_up = np.r_[np.zeros(len(rel)), lo], np.r_[np.full(len(rel), np.inf), up]
        keep = np.isfinite(a_lo) | np.isfinite(a_up)
        lin, w = caught(lambda: LinearTruncatedMVN.create(loc, cov, A[keep], a_lo[keep], a_up[keep]))
        if not isinstance(lin, Exception):
            est["linear"] = log_p_of(lin, 2**16)
        same_p("edge_order", name, est)


SUITES = dict(order=suite_order, poly=suite_poly, invariance=suite_invariance, scale=suite_scale, edge=suite_edge,
              edge_chains=suite_edge_chains, edge_order=suite_edge_order, gradient=suite_gradient,
              padding=suite_padding, transform=suite_transform, density=suite_density, coverage=suite_coverage)


def write_results(run, final=False):
    """Saves the records of the suites in `run` (this process) together with those of the other suites from an
    earlier run of this script, and the Bonferroni verdict over all KS tests; called after every suite."""
    import json

    from benchmarks.common import RESULTS
    records, pvalues, suites = list(RECORDS), list(KS_PVALUES), list(run)
    path = RESULTS / "stress_order_polytope.json"
    if path.exists():
        old = json.loads(path.read_text())
        mine = set(run) | ({"float32"} if "transform" in run else set())
        stale = lambda r: "gradient" in run and r["suite"] == "transform" and r["check"].startswith("gradient")
        kept = [r for r in old["records"] if r["suite"] not in mine and r["suite"] != "ks" and not stale(r)]
        records = kept + records
        pvalues = [tuple(k) for k in old["meta"].get("ks_pvalues", []) if k[0] not in mine] + pvalues
        suites = sorted(set(suites) | set(old["meta"].get("suites", [])))
    threshold = KS_FAMILY_ALPHA / max(len(pvalues), 1)
    ks_fail = [k for k in pvalues if k[3] < threshold]
    records.append(dict(suite="ks", problem="-", check="bonferroni", ok=not ks_fail, n_tests=len(pvalues),
                        threshold=threshold, min_p=min((k[3] for k in pvalues), default=1.0), failures=ks_fail))
    save("stress_order_polytope", records, suites=suites, ks_pvalues=pvalues, n_sample=N_SAMPLE, n_ref=N_REF,
         n_logp=N_LOGP, exact_tol=EXACT_TOL, ks_family_alpha=KS_FAMILY_ALPHA)
    if final:
        failed = [r for r in records if not r["ok"]]
        print(f"\n{len(records) - len(failed)} of {len(records)} checks passed; {len(pvalues)} KS tests, min p "
              f"{min((k[3] for k in pvalues), default=1.0):.2e} (Bonferroni threshold {threshold:.1e})")
        for r in failed:
            print("FAILED:", {k: v for k, v in r.items() if k not in ("create_warnings", "sample_warnings")})


def main(names):
    t0 = time.perf_counter()
    for i, name in enumerate(names):
        print(f"== {name}", flush=True)
        try:
            SUITES[name]()
        except Exception:  # a crashing suite is a finding too
            traceback.print_exc()
            record(name, "-", "suite_crashed", False, error=traceback.format_exc()[-2000:])
        write_results(names[: i + 1], final=i == len(names) - 1)
    print(f"{time.perf_counter() - t0:.0f} s")


def merge(paths):
    """Combines result files of runs in separate processes (`--merge a.json b.json ...`) into the result file."""
    import json
    from pathlib import Path

    for p in paths:  # a later file replaces the suites of earlier ones
        old = json.loads(Path(p).read_text())
        suites = {r["suite"] for r in old["records"]} - {"ks"}
        stale = lambda r: "gradient" in suites and r["suite"] == "transform" and r["check"].startswith("gradient")
        RECORDS[:] = [r for r in RECORDS if r["suite"] not in suites and not stale(r)]
        KS_PVALUES[:] = [k for k in KS_PVALUES if k[0] not in suites]
        RECORDS.extend(r for r in old["records"] if r["suite"] != "ks")
        KS_PVALUES.extend(tuple(k) for k in old["meta"]["ks_pvalues"])
    write_results(sorted({r["suite"] for r in RECORDS}), final=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--merge"]:
        merge(sys.argv[2:])
    else:
        main(sys.argv[1:] or list(SUITES))
