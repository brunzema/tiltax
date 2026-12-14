"""Runs the benchmark campaign (on a workstation or as Slurm jobs): every result file behind the report and the README.

    python -m benchmarks.campaign list                  # jobs and their status
    python -m benchmarks.campaign run --lane gpu        # run the GPU lane's pending jobs, one after another
    python -m benchmarks.campaign run --lane cpu        # ... the CPU lane's (start both for the full campaign)
    python -m benchmarks.campaign run --only NAME ...   # selected jobs, whatever their status

Each job goes through benchmarks/run_when_idle.sh (waits until no other user needs the machine; skipped under Slurm)
and benchmarks/run_guarded.sh (lane lock, GPU check, CPU pinning; skipped under Slurm). Status lines go to
benchmarks/logs/campaign.log and each job's output to benchmarks/logs/<name>.log. The job list below is re-read before
every job, so it can be edited while a campaign runs.
"""

import argparse
import os
import runpy
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "benchmarks" / "logs"


def job(name, module, *args, lane="gpu", env=None, hold=False):
    return dict(name=name, cmd=["-m", f"benchmarks.{module}", *map(str, args)], lane=lane, env=env or {}, hold=hold)


def jobs():
    j = [job("tests_gpu", "checks.run_tests")]
    # Speed of tiltax and of the original NumPy sampler.
    j += [job("sampling_gpu", "speed.sampling", "gpu"), job("batch_gpu", "speed.batch", "gpu"),
          job("probability_gpu", "speed.probability", "gpu"), job("profile_gpu", "speed.profile"),
          job("sample_overhead", "speed.overhead"), job("warp_check", "speed.warp"),
          job("saturation", "speed.saturation", env={"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.95"}),  # JAX caps at 75%
          job("multi_gpu", "speed.multi_gpu"),
          job("setup_gpu", "speed.setup", "gpu"),
          # ablations of the setup and walk changes; the old libraries are extracted into $TILTAX_LEGACY (common.py)
          job("ablation_setup", "speed.ablation_setup"), job("ablation_walk", "speed.ablation_walk")]
    # (the report uses only the GPU setup profile: setup_cpu is held)
    j += [job("setup_cpu", "speed.setup", "cpu", lane="cpu", hold=True),
          job("sampling_cpu", "speed.sampling", "cpu", lane="cpu"), job("batch_cpu", "speed.batch", "cpu", lane="cpu"),
          job("probability_cpu", "speed.probability", "cpu", lane="cpu"),
          job("profile_cpu", "speed.profile", lane="cpu"),
          job("sampling_original", "speed.sampling", "original", lane="cpu"),
          job("batch_original", "speed.batch", "original", lane="cpu"),
          job("profile_original", "speed.profile", "original", lane="cpu"),
          job("probability_scipy", "speed.probability", "scipy", lane="cpu")]
    # Third-party baselines: CPU samplers and probability codes, MCMC (R and BlackJAX), BoTorch on the GPU, ellipsoids.
    j += [job("baselines_check", "baselines.orthant", "check", lane="cpu"),
          job("baselines_sampling", "baselines.orthant", "sampling", lane="cpu"),
          job("baselines_probability", "baselines.orthant", "probability", lane="cpu"),
          job("baselines_mcmc", "baselines.orthant", "mcmc"), job("related", "baselines.gpu"),
          job("tmvt_r", "baselines.tmvt", "r", lane="cpu", hold=True),  # Student-t: not in the report
          job("tmvt_tiltax", "baselines.tmvt", "tiltax", hold=True),
          job("ellipsoid_baselines", "baselines.ellipsoid")]
    # Orders chosen by the bound, on hard problems.
    j += [job("ordering", "speed.ordering")]
    # All-core CPU throughput for the energy comparison: the whole machine.
    j += [job("cpu_parallel", "speed.cpu_parallel", lane="all")]
    # Published constrained-GP experiments: tiltax on the GPU, the papers' samplers on the CPU.
    j += [job("papers_tiltax", "papers.run", "maatouk", "additive", "agrell"),
          job("papers_mcqmc", "papers.run", "mcqmc"),
          job("papers_baselines", "baselines.constrained_gp", lane="cpu")]
    # Ablations of the defaults and correctness/acceptance checks.
    j += [job(f"ablation_{p}", "speed.ablations", p) for p in ["block", "shifts", "newton", "pilot", "ordering"]]
    j += [job("check_expectation_gain", "checks.expectation_gain"),
          job("check_gpc_expectation", "checks.gpc_expectation"),
          job("check_more_constraints", "checks.more_constraints"),
          job("order_acceptance", "checks.order_acceptance"),
          job("polytope_acceptance", "checks.polytope_acceptance"),
          job("polytope_basis_auto", "checks.polytope_basis_auto"),
          job("random_acceptance", "checks.random_acceptance"),
          job("rare_event_efficiency", "checks.rare_event_efficiency", lane="cpu"),
          job("scale_mixture", "checks.scale_mixture"),
          job("smoothing_temperature", "checks.smoothing_temperature", lane="cpu"),
          job("stress_composite", "checks.stress_composite", lane="cpu"),
          job("stress_ellipsoid_scale_core", "checks.stress_ellipsoid_scale_core", lane="cpu"),
          job("stress_order_polytope", "checks.stress_order_polytope", lane="cpu"),
          job("stress_skew_linear_models", "checks.stress_skew_linear_models", lane="cpu")]
    # Applications.
    for name in ["probit", "gp_classification", "gpc_hyperparameters", "censored_gp", "prob_best",
                 "batch_mes", "batch_mes_suite", "hard_wall", "state_estimation", "climate_extremes",
                 "drone_gates", "chance_squeeze", "credit_risk"]:
        j.append(job(f"app_{name}", f"applications.{name}"))
    # The liability cohort on the GPU; CRAN LTFHPlus on 10^4 of its families on the CPU lane.
    j += [job("app_liability", "applications.liability", "--r-families", 0),
          job("app_liability_r", "applications.liability", "--sizes", 10000, "--skip-gibbs", "--r-families", 10000,
              "--name", "app_liability_r", lane="cpu")]
    # Gaussian mixtures from truncated samples, with its CPU baselines on cores of the GPU job.
    j += [job("app_truncated_mixture", "applications.truncated_mixture", "gpu"),
          job("app_truncated_mixture_examples", "applications.truncated_mixture_examples")]
    # Agrell's robot-arm search run until its target (up to 1000 virtual points, hours): an optional extension.
    j += [job("papers_agrellfull", "papers.run", "agrellfull", hold=True)]
    return j


def status():
    out = {}
    if (LOGS / "campaign.log").exists():
        for line in (LOGS / "campaign.log").read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] in ("done:", "FAILED:"):
                out[parts[1]] = parts[0][:-1]
    return out


def run_one(j):
    LOGS.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, LANE=j["lane"], **j["env"])
    with open(LOGS / f"{j['name']}.log", "w") as log:
        code = subprocess.call([str(ROOT / "benchmarks" / "run_when_idle.sh"), *j["cmd"]], cwd=ROOT, env=env,
                               stdout=log, stderr=subprocess.STDOUT)
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    line = f"{'done' if code == 0 else 'FAILED'}: {j['name']} {stamp}"
    with open(LOGS / "campaign.log", "a") as fh:
        fh.write(line + "\n")
    print(line, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["list", "run"])
    ap.add_argument("--lane", choices=["gpu", "cpu", "all"])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--retry-failed", action="store_true")
    args = ap.parse_args()
    if args.action == "list":
        st = status()
        for j in jobs():
            print(f"{j['lane']:4} {st.get(j['name'], 'hold' if j['hold'] else 'pending'):8} {j['name']}")
        return
    if args.only:
        for name in args.only:
            run_one(next(j for j in jobs() if j["name"] == name))
        return
    tried = set()
    while True:
        current = runpy.run_path(__file__)["jobs"]()  # re-read, to pick up edits of the job list
        st = status()
        pending = [j for j in current if j["name"] not in tried and not j["hold"]
                   and (args.lane is None or j["lane"] == args.lane or (args.lane == "cpu" and j["lane"] == "all"))
                   and (j["name"] not in st or (args.retry_failed and st[j["name"]] == "FAILED"))]
        if not pending:
            break
        tried.add(pending[0]["name"])
        run_one(pending[0])


if __name__ == "__main__":
    main()
