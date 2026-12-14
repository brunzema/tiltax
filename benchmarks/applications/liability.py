"""Liability threshold model with family history (LT-FH++): posterior genetic liabilities of a whole cohort at once.

Under the liability threshold model every person has a liability l = g + e, genetic part g ~ N(0, h2) and environment
e ~ N(0, 1 - h2), and is a case once l crosses a threshold. In the family of a genotyped proband o (two parents, m
siblings) Cov(l_i, l_j) = h2 r_ij, with r_ij the coefficient of relationship (1/2 between parent and child and between
siblings, 0 between the parents), so Sigma = (1 - h2) I + h2 R. LT-FH (Hujoel et al., 2020) and LT-FH++ (Pedersen et
al., 2022) replace the case-control status of each proband by the posterior mean genetic liability E[g_o | statuses of
the family], a more powerful GWAS phenotype. LT-FH++ personalizes the thresholds by age and sex: T(a) = Phi^-1(1 -
CIP(a)), with the logistic cumulative incidence CIP(a) = L / (1 + exp(-k (a - x0))). A control of age a has l < T(a);
a case with age of onset a has l >= T(a) (the LTFHPlus default; `--fixed-cases` fixes l = T(a) as in the paper's
simulations, and the fixed coordinates are then conditioned on in closed form). Since g_o given l is Gaussian with
mean w^T l, w = Sigma^-1 Cov(l, g_o),

    E[g_o | l in box] = w^T E[l | l in box],

the mean of a 3- to 7-dimensional truncated normal, one per proband. LTFHPlus runs a coordinate-wise Gibbs sampler per
family (burn-in 1000, rounds of 1e5 draws until the batch-means standard error is <= 0.01). Here all families are
padded to 7 members with independent, unconstrained dummies (which change nothing) and estimated in one
`jit(vmap(...))` of `TruncatedMVN.expectation`: no accept-reject, an estimate and a standard error per proband.

The cohort follows the LT-FH++ simulations (h2 = 0.5; lifetime prevalence L = 8% for men and 2% for women; k = 1/8,
x0 = 60; offspring aged U(10, 60), parents the proband's age + U(20, 35); cases by the lifetime threshold, with their
age of onset from inverting the CIP at 1 - Phi(l)), with 0-4 siblings instead of 0-2 and no ascertainment. Compared on
the same probands: a high-precision reference (tiltax, float64, many more points) on a subset, naive rejection
sampling on a few families, the LT-FH parents-only values, the LT-FH++ Gibbs sampler reimplemented in JAX (vmapped
over families, so it runs on the GPU too) and, if Rscript is available, CRAN LTFHPlus itself
(benchmarks/baselines/ltfhplus.R, installed by benchmarks/baselines/setup_envs.sh; Rscript from TILTAX_RSCRIPT).

The LT-FH++ boxes are not the exact posterior of the LT-FH++ simulation: a control's box l < T(age) is looser than the
lifetime threshold that made it a control, and a case's age of onset pins its liability. So the estimates are not
calibrated against the true g_o there (for any sampler); calibration is checked on a second cohort whose statuses are
those at the current age and whose cases are fixed at T(age of onset), where the boxes are exactly what the data reveal.

    python -m benchmarks.applications.liability --quick                    # 2,000 probands on a CPU, ~2 minutes
    python -m benchmarks.applications.liability [--r-workers 32]           # 1e5 and 1e6 probands (meant for a GPU)
"""

import argparse
import csv
import json
import math
import os
import subprocess
import tempfile
import time
from functools import partial
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import lax
from jax.scipy.special import ndtr, ndtri
from scipy import integrate
from scipy.stats import norm

from benchmarks.common import save, timed
from tiltax import TruncatedMVN
from tiltax._univariate import truncated_normal_icdf

H2 = 0.5
PREVALENCE = (0.08, 0.02)  # lifetime prevalence L of men and women (5% overall, as in LT-FH++)
RATE, MIDPOINT = 1 / 8, 60.0  # k and x0 of the logistic cumulative incidence
SIBS = 4
D = 3 + SIBS  # proband, mother, father, siblings
ROLES = ["o", "m", "f"] + [f"s{i + 1}" for i in range(SIBS)]
REL = np.full((D, D), 0.5)  # coefficients of relationship
REL[1, 2] = REL[2, 1] = 0.0
np.fill_diagonal(REL, 1.0)
SIGMA = (1 - H2) * np.eye(D) + H2 * REL
COV_G = H2 * REL[0]  # Cov(g_o, l)
TOL = 0.01  # LTFHPlus's default tolerance on the standard error
RSCRIPT = os.environ.get("TILTAX_RSCRIPT", str(Path.home() / "micromamba/envs/rbench/bin/Rscript"))
R_SCRIPT = Path(__file__).resolve().parents[1] / "baselines" / "ltfhplus.R"


def threshold(age, L):
    return norm.isf(L / (1 + np.exp(-RATE * (age - MIDPOINT))))


def onset_age(liab, L):
    # Inverse of the CIP at the liability's upper-tail mass, defined for 1 - Phi(l) < L, i.e. for cases.
    return MIDPOINT - np.log(L / norm.sf(liab) - 1) / RATE


def simulate(n, seed=0, fixed_cases=False, status_at="lifetime"):
    """LT-FH++-style cohort: liabilities from Mendelian transmission, statuses, ages and the resulting boxes.

    status_at="lifetime" is the LT-FH++ design: a case is anyone above the lifetime threshold, even if younger than
    their age of onset, so a control's box l < T(age) is looser than what made it a control and the estimand is not
    the exact posterior mean of this simulation. status_at="age" makes the statuses those at the current age (a case
    iff l >= T(age)), so that the boxes (with fixed cases) are exactly what the data reveal and the estimates are the
    posterior means, calibrated against the true g_o.
    """
    rng = np.random.default_rng(seed)
    sibs = rng.integers(0, SIBS + 1, n)
    member = np.arange(D) < 3 + sibs[:, None]
    male = rng.random((n, D)) < 0.5
    male[:, 1], male[:, 2] = False, True  # mother, father
    g_par = np.sqrt(H2) * rng.standard_normal((n, 2))
    g_kid = g_par.mean(1, keepdims=True) + np.sqrt(H2 / 2) * rng.standard_normal((n, 1 + SIBS))
    g = np.concatenate([g_kid[:, :1], g_par, g_kid[:, 1:]], axis=1)
    liab = g + np.sqrt(1 - H2) * rng.standard_normal((n, D))
    L = np.where(male, *PREVALENCE)
    age = rng.uniform(10, 60, (n, D))
    age[:, 1:3] = age[:, :1] + rng.uniform(20, 35, (n, 2))
    case = (liab > (norm.isf(L) if status_at == "lifetime" else threshold(age, L))) & member
    age[case] = onset_age(liab[case], L[case])
    t = threshold(age, L)  # for a case T(age of onset) = its liability, up to rounding
    lower = np.where(case, t, -np.inf)
    upper = np.where(case & (not fixed_cases), np.inf, t)
    lower[~member], upper[~member] = -np.inf, np.inf
    return dict(lower=lower, upper=upper, member=member, g=g[:, 0], case=case, sibs=sibs)


def family_moments(member):
    # Sigma and Cov(g_o, l) of a family padded to D members; dummies are independent N(0, 1).
    cov = jnp.where(member[:, None] & member[None, :], SIGMA, jnp.eye(D))
    return cov, jnp.where(member, COV_G, 0.0)


def _identity(x):
    return x


def tiltax_one(key, lower, upper, member, n, dtype):
    """E[g_o | l in box] = w^T E[l | box] for one proband.

    Returns the estimate, its standard error, log P(box) (of the free coordinates given the fixed ones), the number of
    dropped lattice shifts (see below) and whether the tilting setup converged.
    """
    cov, c = family_moments(member)
    w = jnp.linalg.solve(cov, c)
    # Fixed coordinates (lower = upper, LTFHPlus's rule) are conditioned on and become unconstrained dummies.
    fixed = upper - lower < 1e-4
    t = jnp.where(fixed, lower, 0.0)
    Q = jnp.linalg.inv(cov)
    S = jnp.linalg.inv(jnp.where(~fixed[:, None] & ~fixed[None, :], Q, jnp.eye(D)))
    S = 0.5 * (S + S.T)
    mean = -S @ jnp.where(fixed, 0.0, Q @ t)
    tm = TruncatedMVN.create(mean, S, jnp.where(fixed, -jnp.inf, lower), jnp.where(fixed, jnp.inf, upper), pilot=0)
    est, _, info = tm.astype(dtype).expectation(key, _identity, n, return_info=True)
    groups = jnp.where(fixed, t, info["group_estimates"].astype(cov.dtype)) @ w  # one estimate per lattice shift
    est = jnp.where(fixed, t, est.astype(cov.dtype)) @ w
    # A shift whose estimate is NaN would be dropped; none is expected (tiltax keeps lattice uniforms away from 0 and
    # 1, also in float32), and the count is reported.
    ok = jnp.isfinite(groups)
    k = jnp.sum(ok)
    mean_ok = jnp.sum(jnp.where(ok, groups, 0.0)) / k
    se = jnp.sqrt(jnp.sum(jnp.where(ok, groups - mean_ok, 0.0) ** 2) / (k - 1) / k)
    return (jnp.where(k == ok.size, est, mean_ok), se, info["log_normalizer"].astype(cov.dtype), ok.size - k,
            tm.converged)


@partial(jax.jit, static_argnames=("n", "dtype"))
def tiltax_batch(key, index, lower, upper, member, n, dtype):
    keys = jax.vmap(partial(jax.random.fold_in, key))(index)
    return jax.vmap(lambda k, lo, hi, m: tiltax_one(k, lo, hi, m, n, dtype))(keys, lower, upper, member)


def gibbs_setup(lower, upper, member):
    # LTFHPlus's rtmvnorm.gibbs on (g_o, l): x_j | x_-j ~ N(P[:, j]^T x, sd_j^2) truncated to [lo_j, hi_j], started at
    # the medians of the univariate truncated marginals. Dummies are held fixed (at 0); they are independent anyway.
    cov, c = family_moments(member)
    J = jnp.block([[jnp.full((1, 1), H2), c[None]], [c[:, None], cov]])
    Q = jnp.linalg.inv(J)
    q = jnp.diag(Q)
    P = jnp.where(jnp.eye(D + 1, dtype=bool), 0.0, -Q / q[None, :])
    lo, hi = jnp.r_[-jnp.inf, lower], jnp.r_[jnp.inf, upper]
    sd0 = jnp.sqrt(jnp.diag(J))
    x0 = sd0 * ndtri((ndtr(lo / sd0) + ndtr(hi / sd0)) / 2)
    fixed = (hi - lo < 1e-4) | ~jnp.r_[True, member]
    return P, 1 / jnp.sqrt(q), lo, hi, fixed, x0


def gibbs_chain(key, P, sd, lo, hi, fixed, x0, n_sim, burn_in):
    """One call of rtmvnorm.gibbs: `burn_in` + `n_sim` sweeps from x0; returns the batch means of g_o.

    Batches have size floor(sqrt(n_sim)) as in batchmeans::bm, which also leaves out the last n_sim mod b draws, so
    those are not drawn here.
    """
    d = x0.shape[0]
    b = math.isqrt(n_sim)

    def sweeps(x, key, m):  # m sweeps; returns the state and the sum of the g_o draws
        def sweep(i, carry):
            x, s = carry
            v = jax.random.uniform(jax.random.fold_in(key, i), (d,), x.dtype, minval=2.0**-32)  # tiny underflows
            for j in range(d):  # inverse-CDF draw of each full conditional, as in gibbs-sampler.cpp
                mu = P[:, j] @ x
                z, _ = truncated_normal_icdf((lo[j] - mu) / sd[j], (hi[j] - mu) / sd[j], v[j])
                x = x.at[j].set(jnp.where(fixed[j], x[j], mu + sd[j] * z))
            return x, s + x[0]

        return lax.fori_loop(0, m, sweep, (x, jnp.zeros((), x.dtype)))

    k_burn, k_batches = jax.random.split(key)
    x, _ = sweeps(x0, k_burn, burn_in)
    _, sums = lax.scan(lambda x, k: sweeps(x, k, b), x, jax.random.split(k_batches, n_sim // b))
    return sums / b


def gibbs_one(key, lower, upper, member, n_sim, burn_in, tol, max_rounds, dtype):
    """LTFHPlus's stopping rule: fresh chains of `n_sim` draws until the batch-means SE of g_o is <= tol."""
    setup = gibbs_setup(lower, upper, member)
    P, sd, lo, hi, x0 = (a.astype(dtype) for a in setup[:4] + setup[5:])
    fixed = setup[4]
    b = math.isqrt(n_sim)

    def body(c):
        y = gibbs_chain(jax.random.fold_in(key, c["rounds"]), P, sd, lo, hi, fixed, x0, n_sim, burn_in)
        y = y.astype(jnp.float64)
        # Pool the batch means of all rounds (Chan et al.'s update of count, mean and sum of squares).
        m, my = y.shape[0], jnp.mean(y)
        count = c["count"] + m
        delta = my - c["mean"]
        m2 = c["m2"] + jnp.sum((y - my) ** 2) + delta**2 * c["count"] * m / count
        rounds = c["rounds"] + 1
        se = jnp.sqrt(b * m2 / (count - 1) / (rounds * n_sim))  # bm: sqrt(b var(batch means) / n)
        return dict(count=count, mean=c["mean"] + delta * m / count, m2=m2, se=se, rounds=rounds)

    init = dict(count=jnp.zeros(()), mean=jnp.zeros(()), m2=jnp.zeros(()), se=jnp.full((), jnp.inf),
                rounds=jnp.zeros((), jnp.int32))
    c = lax.while_loop(lambda c: (c["se"] > tol) & (c["rounds"] < max_rounds), body, init)
    return c["mean"], c["se"], c["rounds"]


@partial(jax.jit, static_argnames=("n_sim", "burn_in", "tol", "max_rounds", "dtype"))
def gibbs_batch(key, index, lower, upper, member, n_sim, burn_in, tol, max_rounds, dtype):
    keys = jax.vmap(partial(jax.random.fold_in, key))(index)
    one = lambda k, lo, hi, m: gibbs_one(k, lo, hi, m, n_sim, burn_in, tol, max_rounds, dtype)
    return jax.vmap(one)(keys, lower, upper, member)


def compiled(jitted, key, chunk, **static):
    """AOT-compiles jitted(key, index, lower, upper, member, **static) for chunks of `chunk` probands.

    Returns the compile time and run(cohort, index), which processes any number of probands in such chunks (the last
    one padded by wrapping around, the outputs trimmed).
    """
    spec = [jax.ShapeDtypeStruct((chunk,), np.int64)]
    spec += [jax.ShapeDtypeStruct((chunk, D), t) for t in (np.float64, np.float64, np.bool_)]
    t0 = time.perf_counter()
    exe = jitted.lower(key, *spec, **static).compile()
    compile_time = time.perf_counter() - t0

    def run(cohort, index):
        outs = []
        for s in range(0, len(index), chunk):
            idx = index[np.arange(s, s + chunk) % len(index)]
            outs.append(exe(key, idx, cohort["lower"][idx], cohort["upper"][idx], cohort["member"][idx]))
        return tuple(np.concatenate(p)[: len(index)] for p in zip(*jax.device_get(outs)))

    return compile_time, run


def timed_run(f, reps=5, slow=2.0):
    """As common.median_time, with compilation ahead of time instead of a warm-up: the median of `reps` calls, or one
    call if it takes longer than `slow` seconds. Also returns the output."""
    t, out = timed(f)
    if t < slow:
        t = float(np.median([t] + [timed(f)[0] for _ in range(reps - 1)]))
    return t, out


def tiltax_runner(n, dtype, budget, num, key):
    # `budget` bounds the float32 elements of the proposals per chunk (n points x D coordinates per proband).
    chunk = int(min(num, max(1, budget * 4 // jnp.dtype(dtype).itemsize // (n * D))))
    return compiled(tiltax_batch, key, chunk, n=n, dtype=dtype)


def gibbs_runner(dtype, chunk, num, key, n_sim=100_000, burn_in=1000, tol=TOL, max_rounds=20):
    return compiled(gibbs_batch, key, min(chunk, num), n_sim=n_sim, burn_in=burn_in, tol=tol, max_rounds=max_rounds,
                    dtype=dtype)


def accuracy(est, se, ref, ref_se):
    err = est - ref
    z = err / np.sqrt(se**2 + ref_se**2)
    return dict(rmse=float(np.sqrt(np.mean(err**2))), max_abs_err=float(np.max(np.abs(err))),
                mean_se=float(np.mean(se)), max_se=float(np.max(se)), std_z=float(np.std(z)),
                frac_within_2se=float(np.mean(np.abs(z) < 2)))


def calibration(est, g):
    """Corr(g, est) and the regression of g on est, whose slope is 1 and intercept 0 for a calibrated posterior mean."""
    C = np.cov(est, g)
    slope = C[0, 1] / C[0, 0]
    return dict(corr=float(C[0, 1] / np.sqrt(C[0, 0] * C[1, 1])), slope=float(slope),
                slope_se=float(np.sqrt((C[1, 1] / C[0, 0] - slope**2) / (len(g) - 2))),
                intercept=float(np.mean(g) - slope * np.mean(est)))


def parents_only_quadrature(z, T):
    """E[g_o | statuses z of proband and parents, threshold T] by 2-D quadrature over the (independent) parents."""
    s = np.sqrt(1 - H2**2 / 2)  # sd of l_o given the parents
    w = np.linalg.solve(SIGMA[:3, :3], COV_G[:3])
    lims = lambda case: (T, 12.0) if case else (-12.0, T)

    def f(b, a, moment):
        mu = H2 / 2 * (a + b)
        lo, hi = (np.array(lims(z[0])) - mu) / s
        P = norm.sf(lo) - norm.sf(hi) if lo > 0 else norm.cdf(hi) - norm.cdf(lo)
        El = mu + s * (norm.pdf(lo) - norm.pdf(hi)) / P  # E[l_o | parents, status]
        dens = norm.pdf(a) * norm.pdf(b) * P
        return dens * (w[0] * El + w[1] * a + w[2] * b) if moment else dens

    Z, M = (integrate.dblquad(f, *lims(z[1]), *lims(z[2]), args=(m,), epsabs=0, epsrel=1e-10)[0] for m in (0, 1))
    return M / Z


def ltfh_check(n=2**16):
    """LT-FH's parents-only example (h2 = 0.5, K = 5% for everyone): -0.10, 0.39 and 1.56 in Hujoel et al."""
    T = norm.isf(0.05)
    configs = {"control, 0 affected parents": (0, 0, 0), "control, 1 affected parent": (0, 1, 0),
               "case, 2 affected parents": (1, 1, 1)}
    z = np.array(list(configs.values()), bool)
    cohort = dict(lower=np.full((3, D), -np.inf), upper=np.full((3, D), np.inf),
                  member=np.tile(np.arange(D) < 3, (3, 1)))
    cohort["lower"][:, :3] = np.where(z, T, -np.inf)
    cohort["upper"][:, :3] = np.where(z, np.inf, T)
    _, run = tiltax_runner(n, jnp.float64, 2**30, 3, jax.random.key(1))
    est, se, *_ = run(cohort, np.arange(3))
    return [dict(kind="ltfh_check", config=k, estimate=float(e), se=float(s), published=p,
                 quadrature=parents_only_quadrature(zk, T))
            for k, zk, e, s, p in zip(configs, z, est, se, (-0.10, 0.39, 1.56))]


def rejection(cohort, i, rng, target=200_000, max_draws=200_000_000, batch=1_000_000):
    """Naive rejection: draws (g_o, l) from the joint normal and keeps those with l in the box."""
    m = cohort["member"][i]
    c = COV_G[m]
    J = np.block([[np.full((1, 1), H2), c[None]], [c[:, None], SIGMA[np.ix_(m, m)]]])
    chol = np.linalg.cholesky(J)
    lo, hi = cohort["lower"][i][m], cohort["upper"][i][m]
    s, s2, k, drawn = 0.0, 0.0, 0, 0
    while k < target and drawn < max_draws:
        x = rng.standard_normal((batch, len(J))) @ chol.T
        ok = np.all((x[:, 1:] >= lo) & (x[:, 1:] <= hi), axis=1)
        s, s2, k, drawn = s + x[ok, 0].sum(), s2 + (x[ok, 0] ** 2).sum(), k + ok.sum(), drawn + batch
    mean = s / k
    return mean, np.sqrt((s2 / k - mean**2) / k), int(k), drawn


def write_ltfhplus_input(path, cohort, index):
    # LTFHPlus's long format: one row per family member, the proband with role "o"; LTFHPlus adds "g" itself.
    fmt = lambda v: "Inf" if v == np.inf else "-Inf" if v == -np.inf else repr(float(v))
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["fam_ID", "pid", "role", "lower", "upper"])
        for i in index:
            for j in np.flatnonzero(cohort["member"][i]):
                w.writerow([i, f"{i}_{ROLES[j]}", ROLES[j], fmt(cohort["lower"][i, j]), fmt(cohort["upper"][i, j])])


def run_ltfhplus(cohort, index, workers, tol=TOL, timeout=48 * 3600):
    """CRAN LTFHPlus::estimate_liability on the same families via Rscript; None if Rscript is not available."""
    if not Path(RSCRIPT).exists():
        print(f"skipping LTFHPlus: no Rscript at {RSCRIPT} (set TILTAX_RSCRIPT)", flush=True)
        return None
    with tempfile.TemporaryDirectory() as tmp:
        cohort_csv, out_csv = Path(tmp) / "cohort.csv", Path(tmp) / "out.csv"
        write_ltfhplus_input(cohort_csv, cohort, index)
        cmd = [RSCRIPT, R_SCRIPT, cohort_csv, out_csv, workers, tol, H2]
        proc = subprocess.run(list(map(str, cmd)), capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            print(f"LTFHPlus failed:\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}", flush=True)
            return None
        info = json.loads(Path(f"{out_csv}.json").read_text())
        with open(out_csv) as fh:
            rows = {int(r["fam_ID"]): (float(r["genetic_est"]), float(r["genetic_se"])) for r in csv.DictReader(fh)}
    est, se = np.array([rows[int(i)] for i in index]).T
    return est, se, info


def tagged(prefix, d):
    return {f"{prefix}_{k}": v for k, v in d.items()}


def compare(est, se, other, other_se):
    z = (est - other) / np.sqrt(se**2 + other_se**2)
    return dict(rms_diff=float(np.sqrt(np.mean((est - other) ** 2))), std_z=float(np.std(z)),
                max_abs_z=float(np.abs(z).max()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="small cohort for a CPU check (a few minutes)")
    parser.add_argument("--sizes", default=None, help="cohort sizes, comma-separated (default 100000,1000000)")
    parser.add_argument("--n", type=int, default=2**12, help="tiltax lattice points per proband")
    parser.add_argument("--fixed-cases", action="store_true", help="fix a case's liability at T(age of onset)")
    parser.add_argument("--dtype", default="float32", help="dtype of the expectation and of the Gibbs chains")
    parser.add_argument("--budget", type=int, default=None, help="float32 elements of the proposals per tiltax chunk")
    parser.add_argument("--gibbs-chunk", type=int, default=None, help="families per Gibbs call")
    parser.add_argument("--gibbs-max", type=int, default=None, help="largest cohort run with the Gibbs sampler")
    parser.add_argument("--r-families", type=int, default=None, help="families given to LTFHPlus (0: skip)")
    parser.add_argument("--r-workers", type=int,
                        default=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
                        help="LTFHPlus future workers (default: the CPUs this process may use)")
    parser.add_argument("--name", default="app_liability", help="result file name")
    parser.add_argument("--skip-gibbs", action="store_true", help="no Gibbs runs (e.g. for the R baseline on a CPU)")
    args = parser.parse_args()
    dtype = jnp.dtype(args.dtype).type
    q = args.quick
    sizes = [int(s) for s in (args.sizes or ("2000" if q else "100000,1000000")).split(",")]
    budget = args.budget or (2**24 if q else 2**28)
    gibbs_chunk = args.gibbs_chunk or (2**10 if q else 2**17)
    gibbs_max = args.gibbs_max or (128 if q else max(sizes))
    num_ref, n_ref = (128, 2**17) if q else (2048, 2**20)  # reference subset and its lattice points
    num_ref = min(num_ref, min(sizes))
    num_sweep = min(max(128 if q else 2**15, num_ref), max(sizes))  # error-vs-time sweep (errors on the first num_ref)
    num_cal = 10_000 if q else max(sizes)
    r_families = min(args.r_families if args.r_families is not None else (128 if q else 100_000), max(sizes))
    records = []

    def emit(rec):
        records.append(rec)
        print(rec, flush=True)

    for rec in ltfh_check():
        emit(rec)

    cohort = simulate(max(sizes), seed=0, fixed_cases=args.fixed_cases)
    ncases = cohort["case"].sum(1)
    emit(dict(kind="cohort", probands=max(sizes), mean_members=float(cohort["member"].sum(1).mean()),
              proband_case_rate=float(cohort["case"][:, 0].mean()), families_with_case=float(np.mean(ncases > 0)),
              fixed_cases=args.fixed_cases))

    # High-precision reference on the first num_ref probands (the cohort is iid, so this is a random subset).
    sub = np.arange(num_ref)
    _, run = tiltax_runner(n_ref, jnp.float64, budget, num_ref, jax.random.key(10))
    t_ref, (ref, ref_se, ref_logp, *_) = timed_run(lambda: run(cohort, sub))
    emit(dict(kind="reference", probands=num_ref, n=n_ref, dtype="float64", time=t_ref, mean_se=float(ref_se.mean()),
              max_se=float(ref_se.max())))

    # tiltax on the whole cohorts: one batched call per chunk, no accept-reject.
    estimates = {}
    for N in sizes:
        compile_time, run = tiltax_runner(args.n, dtype, budget, N, jax.random.key(1))
        wall, (est, se, logp, dropped, converged) = timed_run(lambda: run(cohort, np.arange(N)))
        estimates[N] = est, se
        emit(dict(kind="tiltax", probands=N, n=args.n, dtype=args.dtype, wall=wall, compile=compile_time,
                  per_proband=wall / N, mean_se=float(se.mean()), max_se=float(se.max()),
                  frac_se_le_tol=float(np.mean(se <= TOL)), min_log_p=float(np.nanmin(logp)),
                  probands_with_dropped_shift=int(np.sum(dropped > 0)), not_converged=int(np.sum(~converged)),
                  **tagged("ref", accuracy(est[sub], se[sub], ref, ref_se)), **calibration(est, cohort["g"][:N])))

    def tiltax_prefix(N):  # tiltax estimates of the first N probands
        return next((e[0][:N], e[1][:N]) for s, e in sorted(estimates.items()) if s >= N)

    # The LT-FH++ Gibbs sampler with its stopping rule on the same probands.
    gibbs = {}
    for N in [] if args.skip_gibbs else [s for s in sizes if s <= gibbs_max] or [gibbs_max]:
        compile_time, run = gibbs_runner(dtype, gibbs_chunk, N, jax.random.key(2))
        wall, (g_est, g_se, rounds) = timed_run(lambda: run(cohort, np.arange(N)))
        gibbs[N] = g_est, g_se
        k = min(N, num_ref)
        emit(dict(kind="gibbs", probands=N, n_sim=100_000, burn_in=1000, tol=TOL, dtype=args.dtype, wall=wall,
                  compile=compile_time, per_proband=wall / N, mean_se=float(g_se.mean()), max_se=float(g_se.max()),
                  rounds_hist=np.bincount(rounds).tolist(),
                  **tagged("vs_tiltax", compare(g_est, g_se, *tiltax_prefix(N))),
                  **tagged("ref", accuracy(g_est[:k], g_se[:k], ref[:k], ref_se[:k])),
                  **calibration(g_est, cohort["g"][:N])))

    # Error vs time on the first num_sweep probands: tiltax with more points, single Gibbs chains of more draws.
    sweep = np.arange(num_sweep)
    for n in [2**k for k in range(4, 15, 2)]:
        compile_time, run = tiltax_runner(n, dtype, budget, len(sweep), jax.random.key(3))
        wall, (est, se, *_) = timed_run(lambda: run(cohort, sweep))
        emit(dict(kind="sweep_tiltax", n=n, probands=len(sweep), wall=wall, compile=compile_time,
                  per_proband=wall / len(sweep), **accuracy(est[sub], se[sub], ref, ref_se)))
    for n_sim in [] if args.skip_gibbs else [1000, 10_000, 100_000]:
        compile_time, run = gibbs_runner(dtype, gibbs_chunk, len(sweep), jax.random.key(4), n_sim=n_sim, tol=0.0,
                                         max_rounds=1)
        wall, (est, se, _) = timed_run(lambda: run(cohort, sweep))
        emit(dict(kind="sweep_gibbs", n_sim=n_sim, burn_in=1000, probands=len(sweep), wall=wall, compile=compile_time,
                  per_proband=wall / len(sweep), **accuracy(est[sub], se[sub], ref, ref_se)))

    # Naive rejection on a few families: no cases, the proband a case, two or more cases (if not too improbable).
    rng = np.random.default_rng(5)
    free = ~np.any((cohort["upper"] - cohort["lower"] < 1e-4) & cohort["member"], axis=1)[sub]
    for label, pick in [("no cases", ncases == 0), ("proband case", cohort["case"][:, 0]), ("2+ cases", ncases >= 2)]:
        cand = np.flatnonzero(pick[sub] & free & (ref_logp > np.log(1e-3)))
        if len(cand):
            i = int(cand[0])
            mean, s, k, drawn = rejection(cohort, i, rng)
            emit(dict(kind="rejection", family=label, proband=i, members=int(cohort["member"][i].sum()),
                      cases=int(ncases[i]), log_p=float(ref_logp[i]), rejection=float(mean), rejection_se=float(s),
                      accepted=k, drawn=drawn, tiltax=float(ref[i]), tiltax_se=float(ref_se[i]),
                      z=float((ref[i] - mean) / np.hypot(s, ref_se[i]))))

    # Calibration where the boxes are exactly what the data reveal: statuses at the current age, cases fixed at
    # T(age of onset). Then E[g_o | data] is the posterior mean, and regressing g_o on it gives slope 1, intercept 0.
    cal = simulate(num_cal, seed=1, fixed_cases=True, status_at="age")
    _, run = tiltax_runner(args.n, dtype, budget, num_cal, jax.random.key(6))
    est, se, *_ = run(cal, np.arange(num_cal))
    emit(dict(kind="calibration", status_at="age", fixed_cases=True, probands=num_cal,
              proband_case_rate=float(cal["case"][:, 0].mean()), mean_se=float(se.mean()),
              **calibration(est, cal["g"])))
    cal_scatter = dict(g_true=cal["g"][:5000].tolist(), tiltax=est[:5000].tolist())

    # CRAN LTFHPlus on the first r_families probands, compared with tiltax and the reference.
    r_extra, G = None, min(gibbs, default=None)
    r_out = run_ltfhplus(cohort, np.arange(r_families), args.r_workers) if r_families else None
    if r_out is not None:
        r_est, r_se, info = r_out
        N = len(r_est)
        k, kg = min(N, num_ref), min(N, G or 0)
        vs_gibbs = compare(r_est[:kg], r_se[:kg], *(a[:kg] for a in gibbs[G])) if G else {}
        emit(dict(kind="ltfhplus", probands=N, workers=args.r_workers, wall=info["time"],
                  per_proband=info["time"] / N, per_proband_core=info["time"] * args.r_workers / N,
                  version=info.get("version"), mean_se=float(r_se.mean()), max_se=float(r_se.max()),
                  **tagged("vs_tiltax", compare(r_est, r_se, *tiltax_prefix(N))), vs_gibbs_probands=kg,
                  **tagged("vs_gibbs", vs_gibbs), **tagged("ref", accuracy(r_est[:k], r_se[:k], ref[:k], ref_se[:k])),
                  **calibration(r_est, cohort["g"][:N])))
        r_extra = dict(estimate=r_est[:num_ref].tolist(), se=r_se[:num_ref].tolist())

    # Raw values on the reference subset and a scatter of estimate vs truth, for the figures.
    t_est, t_se = estimates[sizes[0]]
    g_est = gibbs[min(gibbs)] if gibbs else (None, None)
    k = min(num_ref, len(g_est[0])) if gibbs else 0
    extra = dict(g_true=cohort["g"][:num_ref].tolist(), reference=ref.tolist(), reference_se=ref_se.tolist(),
                 tiltax=t_est[:num_ref].tolist(), tiltax_se=t_se[:num_ref].tolist(),
                 gibbs=g_est[0][:k].tolist() if k else None, gibbs_se=g_est[1][:k].tolist() if k else None,
                 cases=ncases[:num_ref].tolist(), sibs=cohort["sibs"][:num_ref].tolist(),
                 proband_case=cohort["case"][:num_ref, 0].tolist(), ltfhplus=r_extra,
                 scatter=dict(g_true=cohort["g"][:5000].tolist(), tiltax=t_est[:5000].tolist()),
                 scatter_calibrated=cal_scatter)
    save(args.name, records, h2=H2, prevalence=PREVALENCE, rate=RATE, midpoint=MIDPOINT, max_sibs=SIBS,
         fixed_cases=args.fixed_cases, quick=q, n=args.n, dtype=args.dtype,
         published_ltfhplus=dict(single_core_s_per_family=566.9451 / 10_000, families_350k_32_cores_s=1431.7833,
                                 source="Pedersen et al. 2022, Table S13"), extra=extra)


if __name__ == "__main__":
    main()
