"""Accuracy vs. time for estimating small orthant probabilities P(X_i >= a for all i).

    python -m benchmarks.speed.probability scipy           # Genz's QMC (scipy.stats.multivariate_normal.cdf)
    JAX_PLATFORMS=cpu python -m benchmarks.speed.probability cpu
    python -m benchmarks.speed.probability gpu

X is equicorrelated (rho = 1/2), for which the exact probability reduces to a 1-d integral. Every method runs SEEDS
independent repetitions per budget (for tiltax independent lattice shifts, for SciPy independent seeds), after an
untimed warm-up call; a record holds the median relative error and the median time of one call (setup included).
"""

import sys

import numpy as np
import scipy.stats as st

from benchmarks.common import exact_log_prob, orthant_problem, save, timed

PROBLEMS = [(10, 2.0), (50, 2.0), (100, 3.0), (1000, 2.0)]
SCIPY_MAXPTS = [10**3, 10**4, 10**5, 10**6, 10**7]
TILTAX_N = [10**3, 10**4, 10**5, 10**6, 10**7]
SEEDS = 10
BUDGET = 20.0  # stop increasing the budget once one call takes longer than this (seconds)


def run_scipy():
    records = []
    for d, a in PROBLEMS:
        if d > 100:
            continue
        mean, cov, lower, upper = orthant_problem(d, a)
        truth = exact_log_prob(d, a)
        for maxpts in SCIPY_MAXPTS:
            def cdf(seed):
                return st.multivariate_normal.cdf(upper, mean, cov, lower_limit=lower, maxpts=maxpts, abseps=0.0,
                                                  releps=1e-14, rng=seed)

            cdf(SEEDS)  # warm-up
            errs, times = [], []
            for seed in range(SEEDS):
                t, p = timed(lambda: cdf(seed))
                errs.append(abs(p / np.exp(truth) - 1.0))
                times.append(t)
            rec = dict(method="scipy-genz", d=d, a=a, budget=maxpts, time=float(np.median(times)),
                       rel_err=float(np.median(errs)), rel_err_q25=float(np.quantile(errs, 0.25)),
                       rel_err_q75=float(np.quantile(errs, 0.75)), log_prob_true=truth)
            print(rec, flush=True)
            records.append(rec)
            if rec["time"] > BUDGET:
                break
    return records


def run_tiltax(backend):
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from tiltax import TruncatedMVN

    records = []
    for dtype in [jnp.float64, jnp.float32]:
        for d, a in PROBLEMS:
            mean, cov, lower, upper = orthant_problem(d, a)
            truth = exact_log_prob(d, a)
            for n in TILTAX_N:
                def run(seed):
                    t = TruncatedMVN.create(mean, cov, lower, upper, pilot=0).astype(dtype)
                    return t.log_normalizer(jax.random.fold_in(jax.random.key(seed), n), n)

                timed(lambda: run(SEEDS))  # compile
                errs, reported, times = [], [], []
                for seed in range(SEEDS):
                    t, (log_p, rel_err) = timed(lambda: run(seed))
                    errs.append(abs(np.expm1(float(log_p) - truth)))
                    reported.append(float(rel_err))
                    times.append(t)
                rec = dict(method=f"tiltax-{backend}", dtype=jnp.dtype(dtype).name, d=d, a=a, budget=n,
                           time=float(np.median(times)), rel_err=float(np.median(errs)),
                           rel_err_q25=float(np.quantile(errs, 0.25)), rel_err_q75=float(np.quantile(errs, 0.75)),
                           reported_rel_err=float(np.median(reported)), log_prob_true=truth)
                print(rec, flush=True)
                records.append(rec)
                if rec["time"] > BUDGET:
                    break
    return records


if __name__ == "__main__":
    backend = sys.argv[1]
    records = run_scipy() if backend == "scipy" else run_tiltax(backend)
    save(f"probability_{backend}", records, problems=PROBLEMS, seeds=SEEDS, budget=BUDGET,
         timing="median over seeds of single calls after a warm-up; setup included")
