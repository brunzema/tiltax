"""The truncated multivariate Student-t: tiltax against Botev's own implementation in R TruncatedNormal.

    python -m benchmarks.baselines.tmvt r         # R TruncatedNormal: mvTqmc (probabilities), mvrandt (samples), CPU
    python -m benchmarks.baselines.tmvt tiltax    # tiltax on the default JAX device (GPU), float32 and float64

The problems are equicorrelated (rho = 1/2) t distributions truncated to T_i >= a, whose probabilities are exact by a
2-d integral (common.exact_t_log_prob). Protocol as speed/probability.py: SEEDS repetitions per budget after a warm-up,
median error and median time of one call; sampling times are medians of five calls (setup included for both, since
mvrandt has no separate setup). Sample means of R and tiltax are compared as a cross-check.
"""

import sys

import numpy as np

from benchmarks.common import exact_t_log_prob, save

PROBLEMS = [(10, 1.0, 3.0), (50, 1.0, 3.0), (100, 1.0, 3.0), (100, 1.0, 1.0), (500, 1.0, 5.0)]  # (d, a, df)
BUDGETS = [10**3, 10**4, 10**5, 10**6]
SAMPLES = [10**3, 10**4, 10**5]
SEEDS = 10
BUDGET = 60.0  # seconds per call; larger budgets are skipped after this


def run_r():
    from benchmarks.baselines.orthant import Failed, call

    records, notes = [], []
    for d, a, df in PROBLEMS:
        truth = exact_t_log_prob(d, a, df)
        for budget in BUDGETS:
            try:
                out = call("r", dict(task="tprob", d=d, a=a, df=df, budget=budget, seeds=list(range(SEEDS))))
            except Failed as e:
                notes.append(f"tprob d={d} df={df} budget={budget}: {e}")
                print(notes[-1], flush=True)
                break
            log_p = np.array([float(o["log_p"]) if o["log_p"] not in (None, "-Inf") else -np.inf for o in out])
            errs = np.abs(np.expm1(log_p - truth))
            rec = dict(part="probability", method="r-truncatednormal", d=d, a=a, df=df, budget=budget,
                       time=float(np.median([o["time"] for o in out])), rel_err=float(np.median(errs)),
                       log_prob_true=truth)
            print(rec, flush=True)
            records.append(rec)
            if rec["time"] > BUDGET:
                break
        for n in SAMPLES:
            try:
                out = call("r", dict(task="tsample", d=d, a=a, df=df, n=n, seed=0), d=d)
            except Failed as e:
                notes.append(f"tsample d={d} df={df} n={n}: {e}")
                print(notes[-1], flush=True)
                break
            x = out.pop("x")
            rec = dict(part="sampling", method="r-truncatednormal", d=d, a=a, df=df, n=n, time=out["sample"],
                       in_bounds=bool(out["in_bounds"]), warnings=out.get("warnings", []),
                       mean=x.mean(0)[:5].tolist(), sd=x.std(0)[:5].tolist())
            print(rec, flush=True)
            records.append(rec)
            if rec["time"] > BUDGET:
                break
    save("tmvt_r", records, problems=PROBLEMS, seeds=SEEDS, notes=notes)


def run_tiltax():
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from benchmarks.common import median_time, timed
    from tiltax import TruncatedMVT

    device = jax.devices()[0].platform
    records = []
    for dtype in [jnp.float64, jnp.float32]:
        dname = jnp.dtype(dtype).name
        for d, a, df in PROBLEMS:
            truth = exact_t_log_prob(d, a, df)
            shape = 0.5 * np.eye(d) + 0.5
            args = (np.zeros(d), shape, np.full(d, a), np.full(d, np.inf))
            for budget in BUDGETS:
                def prob(seed):
                    t = TruncatedMVT.create(*args, df=df, pilot=0).astype(dtype)
                    return t.log_normalizer(jax.random.fold_in(jax.random.key(seed), budget), budget)

                timed(lambda: prob(SEEDS))
                errs, times, reported = [], [], []
                for seed in range(SEEDS):
                    t, (lp, rel) = timed(lambda: prob(seed))
                    errs.append(abs(np.expm1(float(lp) - truth)))
                    times.append(t)
                    reported.append(float(rel))
                rec = dict(part="probability", method=f"tiltax-{device}", dtype=dname, d=d, a=a, df=df, budget=budget,
                           time=float(np.median(times)), rel_err=float(np.median(errs)),
                           reported_rel_err=float(np.median(reported)), log_prob_true=truth)
                print(rec, flush=True)
                records.append(rec)
                if rec["time"] > BUDGET:
                    break
            for n in SAMPLES:
                def sample():
                    return TruncatedMVT.create(*args, df=df).astype(dtype).sample(jax.random.key(0), n)

                time = median_time(sample)
                x = np.asarray(sample(), np.float64)
                t = TruncatedMVT.create(*args, df=df)
                rec = dict(part="sampling", method=f"tiltax-{device}", dtype=dname, d=d, a=a, df=df, n=n, time=time,
                           in_bounds=bool(np.all(x >= a - 1e-6)), mean=x.mean(0)[:5].tolist(),
                           sd=x.std(0)[:5].tolist(), acceptance=float(t.acceptance_rate),
                           converged=bool(t.converged))
                print(rec, flush=True)
                records.append(rec)
    save(f"tmvt_tiltax_{device}", records, problems=PROBLEMS, seeds=SEEDS)


if __name__ == "__main__":
    run_r() if sys.argv[1] == "r" else run_tiltax()
