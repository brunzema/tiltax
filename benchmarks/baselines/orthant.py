"""Third-party baselines (R, Julia, Python) on the problems of bench_sampling, bench_probability and bench_related.

    benchmarks/run_when_idle.sh benchmarks/baselines/orthant.py check         # correctness against exact references
    benchmarks/run_when_idle.sh benchmarks/baselines/orthant.py sampling      # exact samplers: setup and sampling time
    benchmarks/run_when_idle.sh benchmarks/baselines/orthant.py probability   # orthant probabilities: error vs. time
    benchmarks/run_when_idle.sh benchmarks/baselines/orthant.py mcmc          # MCMC samplers: ESS per second
    ... bench_baselines.py <part> <method> ...                              # rerun some methods, merged into the file

Each baseline runs as a subprocess in its own environment, installed in user space by baselines/setup_envs.sh:
R packages via Rscript (benchmarks/baselines/baselines.R), Julia (baselines.jl) and a separate Python venv for BlackJAX
and tmg-hmc (py_mcmc.py). Jobs and results go through files, and each baseline times itself in-process after a warm-up,
so start-up, package loading and I/O are excluded. This driver builds the jobs, computes the exact references (tiltax on
the CPU, tmvtnorm::mtmvnorm moments, exact_log_prob) and the metrics, and saves records shaped like ours.
"""

import os

_JAX_PLATFORMS = os.environ.get("JAX_PLATFORMS")
os.environ["JAX_PLATFORMS"] = "cpu"  # the driver only computes references; BlackJAX gets the GPU in its own process

import json
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import jax
import numpy as np
import scipy.stats as st

jax.config.update("jax_enable_x64", True)
from benchmarks.common import RESULTS, ess, exact_log_prob, exact_marginal, orthant_problem, save
from benchmarks.speed.probability import PROBLEMS, SEEDS
from benchmarks.speed.sampling import BUDGET, D_GRID, N_GRID, VS_D_SAMPLES, VS_N_DIMS
from tiltax import TruncatedMVN

HERE = Path(__file__).resolve().parent
RSCRIPT = os.environ.get("TILTAX_RSCRIPT", str(Path.home() / "micromamba/envs/rbench/bin/Rscript"))
JULIA = os.environ.get("TILTAX_JULIA", str(Path.home() / ".juliaup/bin/julia"))
PYTHON = os.environ.get("TILTAX_BASELINES_PYTHON", str(Path.home() / "venvs/tiltax-baselines/bin/python"))
TIMEOUT = 1800.0  # seconds per subprocess call; a call that runs out counts as over budget

# method -> (environment, job method); one-call APIs have no separate setup, so their records have setup = 0.
SAMPLERS = {
    "r-truncatednormal": ("r", "truncatednormal"),
    "julia-truncatedmvn": ("julia", "truncatedmvn"),
    "r-tmvtnorm-rejection": ("r", "tmvtnorm-rejection"),
    "r-vecctmvn": ("r", "vecctmvn"),
}
ONE_CALL = {"r-tmvtnorm-rejection", "r-vecctmvn"}
# method -> (environment, job method, budgets: QMC points or maxpts, as in bench_probability.py)
PROBABILITIES = {
    "r-truncatednormal-qmc": ("r", "truncatednormal-qmc", [10**3, 10**4, 10**5, 10**6, 10**7]),
    "r-mvtnorm-genzbretz": ("r", "mvtnorm-genzbretz", [10**3, 10**4, 10**5, 10**6, 10**7]),
    "r-mvtnorm-lpmvnorm": ("r", "mvtnorm-lpmvnorm", [10**3, 10**4, 10**5, 10**6, 10**7]),
    "r-tlrmvnmvt-genz": ("r", "tlrmvnmvt-genz", [10**3, 10**4, 10**5, 10**6, 10**7]),
    "r-tlrmvnmvt-tlrqmc": ("r", "tlrmvnmvt-tlrqmc", [10**3, 10**4, 10**5, 10**6, 10**7]),
    "r-vecctmvn-pmvn": ("r", "vecctmvn-pmvn", [10**3, 10**4, 10**5, 10**6, 10**7]),
}
PROB_BUDGET = 60.0  # as bench_probability.BUDGET
# method -> (environment, job method, settings); all chains start at x0 = a + 0.5 and the time includes burn-in.
MCMC_DIMS = [10, 50, 100, 200]  # as bench_related.py
MCMC = {  # sized from measured costs per iteration at d = 200 (single chain: Gibbs ~1 ms, tmg-hmc ~5 ms, others less)
    "r-tmvtnorm-gibbs": ("r", "tmvtnorm-gibbs", dict(chains=4, burnin=1000, draws=5000)),
    "r-tmg": ("r", "tmg", dict(chains=4, burnin=100, draws=5000)),
    "r-hdtg-harmonic": ("r", "hdtg-harmonic", dict(chains=4, burnin=100, draws=5000)),
    "r-hdtg-zigzag": ("r", "hdtg-zigzag", dict(chains=4, burnin=100, draws=5000)),
    "tmg-hmc": ("py", "tmg-hmc", dict(chains=4, burnin=100, draws=1000)),
    # Chains of 4000 draws: the ESS estimator needs chains much longer than the autocorrelation time (~90 at d = 200).
    "blackjax-ess-float64": ("py", "blackjax-ess", dict(chains=256, burnin=1000, draws=4000, dtype="float64")),
    "blackjax-ess-float32": ("py", "blackjax-ess", dict(chains=256, burnin=1000, draws=4000, dtype="float32")),
}


class Failed(Exception):
    pass


def call(env, job, d=None, timeout=TIMEOUT):
    """Runs one job in its environment; returns its JSON answer and, if `d` is given, its draws as an (m, d) array."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        job = dict(job, a=float(job.get("a", 1.0)))
        if d is not None:
            job["samples"] = str(tmp / "samples.bin")
        (tmp / "job.json").write_text(json.dumps(job))
        cmd = dict(r=[RSCRIPT, HERE / "baselines.R"],
                   julia=[JULIA, "--startup-file=no", f"--project={HERE / 'julia'}", HERE / "baselines.jl"],
                   py=[PYTHON, HERE / "py_mcmc.py"])[env]
        child_env = {k: v for k, v in os.environ.items() if k != "JAX_PLATFORMS"}
        if _JAX_PLATFORMS is not None:
            child_env["JAX_PLATFORMS"] = _JAX_PLATFORMS
        proc = subprocess.Popen([*map(str, cmd), str(tmp / "job.json"), str(tmp / "out.json")], env=child_env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        try:
            log, _ = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            raise Failed(f"no result within {timeout:.0f} s") from None
        if proc.returncode != 0 or not (tmp / "out.json").exists():
            raise Failed(f"exit {proc.returncode}: {log.strip()[-2000:]}")
        out = json.loads((tmp / "out.json").read_text())
        if d is not None:
            out["x"] = np.fromfile(tmp / "samples.bin", np.float64).reshape(-1, d)
        return out


def versions():
    out = {}
    for env, label in [("r", "R"), ("julia", "Julia"), ("py", "python_baselines")]:
        try:
            out[label] = call(env, dict(task="versions"), timeout=600)
        except Failed as e:
            out[label] = f"unavailable: {e}"
    return out


def tiltax_draws(d, n, seed, a=1.0):
    mean, cov, lower, upper = orthant_problem(d, a)
    return np.asarray(TruncatedMVN.create(mean, cov, lower, upper).sample(jax.random.key(seed), n))


def finish(name, part, records, notes, methods, **meta):
    """Saves, or with a method subset merges into the existing file (replacing those methods' records)."""
    if methods and (RESULTS / f"{name}.json").exists():
        old = json.loads((RESULTS / f"{name}.json").read_text())
        records = [r for r in old["records"] if r["method"] not in methods] + records
        notes = [n for n in old["meta"].get("notes", []) if n.split(":")[0] not in methods] + notes
    save(name, records, part=part, notes=notes, versions=versions(), **meta)


def run_check(methods):
    """Exact samplers against the exact marginal law (one-sample KS per coordinate, means and variances; d = 10, 100),
    tmvtnorm::mtmvnorm against the same exact moments, MCMC means against the exact means (z-scores with the ESS), and
    one probability per method against the exact value."""
    records, notes = [], []
    n = 10**5
    exact = {d: exact_marginal(d, 1.0) for d in [10, 100]}
    mtm = call("r", dict(task="moments", d=10, a=1.0), timeout=3600)
    mtm_check = dict(exact_mean=exact[10][0], exact_var=exact[10][1],
                     mtmvnorm_max_rel_dev_mean=float(np.max(np.abs(np.asarray(mtm["mean"]) / exact[10][0] - 1.0))),
                     mtmvnorm_max_rel_dev_var=float(np.max(np.abs(np.asarray(mtm["var"]) / exact[10][1] - 1.0))))
    print(mtm_check, flush=True)

    def compare(method, d, x):
        m, v, cdf = exact[d]
        p = np.array([st.kstest(x[:, j], cdf).pvalue for j in range(d)])
        z = (x.mean(0) - m) / np.sqrt(v / len(x))
        rec = dict(part="sampling", method=method, d=d, n=len(x), in_bounds=bool(np.all(x >= 1.0 - 1e-9)),
                   ks_min_p=float(p.min()), ks_min_p_bonferroni=float(min(1.0, p.min() * d)),
                   ks_median_p=float(np.median(p)), max_abs_z_mean=float(np.abs(z).max()), mean_z=float(z.mean()),
                   max_rel_dev_var=float(np.max(np.abs(x.var(0) / v - 1.0))),
                   mean_rel_dev_var=float(np.mean(x.var(0) / v - 1.0)))
        print(rec, flush=True)
        records.append(rec)

    samplers = {**SAMPLERS, "r-truncatednormal-mvrandn": ("r", "truncatednormal-mvrandn")}  # + the one-call API
    for d in [10, 100]:
        if not methods:
            compare("tiltax-cpu", d, tiltax_draws(d, n, seed=1))
        for method, (env, job_method) in samplers.items():
            if (methods and method not in methods) or (method == "r-tmvtnorm-rejection" and d > 10):  # too slow
                continue
            try:
                compare(method, d, call(env, dict(task="sample", method=job_method, d=d, n=n, seed=3), d=d)["x"])
            except Failed as e:
                notes.append(f"{method}: check d={d} failed: {e}")
                print(notes[-1], flush=True)

    d = 10
    m, v, _ = exact[d]
    for method, (env, job_method, cfg) in MCMC.items():
        if methods and method not in methods:
            continue
        cfg = dict(cfg, draws=min(cfg["draws"], 2000))
        try:
            out = call(env, dict(task="mcmc", method=job_method, d=d, seed=3, **cfg), d=d)
        except Failed as e:
            notes.append(f"{method}: check failed: {e}")
            print(notes[-1], flush=True)
            continue
        draws = out["x"].reshape(cfg["chains"], cfg["draws"], d)
        e = np.array([ess(draws[:, :, j]) for j in range(d)])
        rec = dict(part="mcmc", method=method, d=d, ess_min=float(e.min()), in_bounds=bool(out["in_bounds"]),
                   max_abs_z_mean=float(np.max(np.abs(draws.reshape(-1, d).mean(0) - m) / np.sqrt(v / e))))
        print(rec, flush=True)
        records.append(rec)

    for method, (env, job_method, _) in PROBABILITIES.items():
        if methods and method not in methods:
            continue
        for d, a in [(10, 2.0), (100, 3.0)]:
            truth = exact_log_prob(d, a)
            try:
                out = call(env, dict(task="prob", method=job_method, d=d, a=a, budget=10**5, seeds=[0]))[0]
            except Failed as e:
                notes.append(f"{method}: check failed: {e}")
                print(notes[-1], flush=True)
                continue
            rec = dict(part="probability", method=method, d=d, a=a, budget=10**5, log_p=_float(out["log_p"]),
                       log_prob_true=truth, rel_err=float(abs(np.expm1(_float(out["log_p"]) - truth))))
            print(rec, flush=True)
            records.append(rec)
    finish("baselines_check", "check", records, notes, methods, n=n, mtmvnorm=dict(mtm, **mtm_check),
           exact={d: dict(mean=v[0], var=v[1]) for d, v in exact.items()})


def _float(x):
    try:
        return float(x)  # R's jsonlite may write -Inf as "-Inf"
    except (TypeError, ValueError):
        return float("nan")


def run_sampling(methods):
    records, notes = [], []
    for method, (env, job_method) in SAMPLERS.items():
        if methods and method not in methods:
            continue

        def one(d, n):
            try:
                out = call(env, dict(task="sample", method=job_method, d=d, n=n, seed=0))
            except Failed as e:
                notes.append(f"{method}: d={d} n={n}: {e}")
                print(notes[-1], flush=True)
                return float("inf")
            rec = dict(method=method, dtype="float64", d=d, n=n, setup=out["setup"], sample=out["sample"],
                       one_call=method in ONE_CALL, in_bounds=bool(out["in_bounds"]),
                       **{k: out[k] for k in ["acceptance", "converged"] if k in out})
            print(rec, flush=True)
            records.append(rec)
            return rec["setup"] + rec["sample"]

        for d in VS_N_DIMS:
            for n in N_GRID:
                if one(d, n) > BUDGET:
                    break
        for d in D_GRID:
            if one(d, VS_D_SAMPLES) > BUDGET:
                break
    finish("baselines_sampling", "sampling", records, notes, methods, n_grid=N_GRID, d_grid=D_GRID,
           vs_d_samples=VS_D_SAMPLES, budget=BUDGET, one_call=sorted(ONE_CALL))


def run_probability(methods):
    records, notes = [], []
    for method, (env, job_method, budgets) in PROBABILITIES.items():
        if methods and method not in methods:
            continue
        for d, a in PROBLEMS:
            truth = exact_log_prob(d, a)
            prev = None
            for budget in budgets:
                if prev and prev["time"] * budget / prev["budget"] > 10 * PROB_BUDGET:
                    notes.append(f"{method}: d={d} a={a} budget={budget}: skipped, predicted > 10 x budget")
                    print(notes[-1], flush=True)
                    break
                try:
                    out = call(env, dict(task="prob", method=job_method, d=d, a=a, budget=budget,
                                         seeds=list(range(SEEDS))))
                except Failed as e:
                    notes.append(f"{method}: d={d} a={a} budget={budget}: {e}")
                    print(notes[-1], flush=True)
                    break
                log_p = np.array([_float(o["log_p"]) for o in out])
                errs = np.abs(np.expm1(log_p - truth))  # an estimate of 0 (log_p = -inf) has rel_err = 1
                rec = dict(method=method, d=d, a=a, budget=budget, time=float(np.median([o["time"] for o in out])),
                           rel_err=float(np.median(errs)), log_prob_true=truth, log_p=log_p.tolist())
                print(rec, flush=True)
                records.append(rec)
                prev = rec
                if rec["time"] > PROB_BUDGET:
                    break
    finish("baselines_probability", "probability", records, notes, methods, problems=PROBLEMS, seeds=SEEDS,
           budget=PROB_BUDGET, timing="median over seeds of single calls after a warm-up (as scipy-genz)")


def run_mcmc(methods):
    records, notes = [], []
    for d in MCMC_DIMS:
        ref_mean, ref_var, _ = exact_marginal(d, 1.0)  # exact, and exchangeable: the same for every coordinate
        ref_sd = np.sqrt(ref_var)
        for method, (env, job_method, cfg) in MCMC.items():
            if methods and method not in methods:
                continue
            try:
                out = call(env, dict(task="mcmc", method=job_method, d=d, seed=0, **cfg), d=d)
            except Failed as e:
                notes.append(f"{method}: d={d}: {e}")
                print(notes[-1], flush=True)
                continue
            draws = out.pop("x").reshape(cfg["chains"], cfg["draws"], d)
            e = np.array([ess(draws[:, :, j]) for j in range(d)])
            z = (draws.reshape(-1, d).mean(0) - ref_mean) / (ref_sd / np.sqrt(e))
            rec = dict(part="sampling", method=method, d=d, draws=cfg["chains"] * cfg["draws"], burnin=cfg["burnin"],
                       chains=cfg["chains"], wall=out["wall"], ess_min=float(e.min()), ess_median=float(np.median(e)),
                       ess_per_s_min=float(e.min() / out["wall"]), max_abs_z=float(np.abs(z).max()),
                       in_bounds=bool(out["in_bounds"]), **{k: out[k] for k in ["device"] if k in out})
            print(rec, flush=True)
            records.append(rec)
    finish("baselines_mcmc", "mcmc", records, notes, methods, dims=MCMC_DIMS,
           settings={k: v[2] for k, v in MCMC.items()}, reference="exact marginal mean and variance (1-d integrals)")


if __name__ == "__main__":
    part, methods = sys.argv[1], sys.argv[2:]
    dict(check=run_check, sampling=run_sampling, probability=run_probability, mcmc=run_mcmc)[part](methods)
