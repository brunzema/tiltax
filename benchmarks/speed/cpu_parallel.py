"""All-core CPU throughput of the CPU samplers, for a fair comparison with the GPU.

Comparing a GPU with one CPU core is unfair to the CPU. Here every CPU sampler runs as P independent copies at once,
one per core (pinned with taskset), each drawing n exact samples of the orthant problem after its own warm-up; all
copies start together, and the throughput of the whole CPU is P n divided by the slowest copy's sampling time.
Energy per sample charges the CPU its rated power (CPU_WATTS, the TDP), because the package power counters are not
readable without root on the benchmark machine; the GPU's energy is measured with NVML (speed/sampling.py). A GPU
and a CPU of equal power are then compared by samples per joule.

    python -m benchmarks.speed.cpu_parallel             # all samplers
    python -m benchmarks.speed.cpu_parallel worker ...  # one copy (internal)
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from benchmarks.common import ROOT, orthant_problem, save

# Rated TDP of the machine's CPUs, by model: the workstation's AMD Ryzen 9 9950X (its default package power limit, PPT,
# is 230 W) and the two Intel Xeon Platinum 8468 of a cluster CPU node (350 W each).
TDP = {"AMD Ryzen 9 9950X": 170.0, "Intel(R) Xeon(R) Platinum 8468": 2 * 350.0}
CPU_MODEL = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                  if line.startswith("model name")), "") if Path("/proc/cpuinfo").exists() else ""
CPU_WATTS = TDP.get(CPU_MODEL, float("nan"))
CONFIGS = [(10, 10**5), (100, 10**5)]
CORES = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(os.cpu_count()))
# Copies, up to one per CPU of this process (a workstation: 32 = 16 cores with SMT; the cluster CPU node: 96 cores).
P_GRID = sorted({p for p in (1, 4, 16, len(CORES) // 2, len(CORES)) if p >= 1})
# Time given to every copy for start-up and warm-up before the common start (Julia compiles for a while, and 32 copies
# compiling at once are slower still).
WARMUP_SECONDS = {"julia-truncatedmvn": 300.0}
DEFAULT_WARMUP = 90.0
BASELINES = Path(__file__).resolve().parents[1] / "baselines"
RSCRIPT = os.environ.get("TILTAX_RSCRIPT", str(Path.home() / "micromamba/envs/rbench/bin/Rscript"))
JULIA = os.environ.get("TILTAX_JULIA", str(Path.home() / ".juliaup/bin/julia"))
SAMPLERS = ["original", "tiltax-cpu-float64", "tiltax-cpu-float32", "r-truncatednormal", "julia-truncatedmvn"]


def worker(method, d, n, start_at, out):
    """One copy: warm up, wait for the common start, then time setup and sampling (median of 3 calls)."""
    from benchmarks.common import median_time

    mean, cov, lower, upper = orthant_problem(d)
    if method == "original":
        from minimax_tilting_sampler import TruncatedMVN

        TruncatedMVN(*orthant_problem(5), seed=0).sample(100)
        time.sleep(max(0.0, start_at - time.time()))
        ref = TruncatedMVN(mean, cov.copy(), lower, upper, seed=0)
        t0 = time.perf_counter()
        ref.compute_factors()
        setup = time.perf_counter() - t0
        sample = median_time(lambda: ref.sample(n), reps=3, warmup=False)
    else:
        import jax

        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp

        from tiltax import TruncatedMVN

        dtype = jnp.float32 if method.endswith("float32") else jnp.float64
        t = TruncatedMVN.create(mean, cov, lower, upper).astype(dtype)
        key = jax.random.key(0)
        jax.block_until_ready(t.sample(key, n))  # compilation
        time.sleep(max(0.0, start_at - time.time()))
        setup = median_time(lambda: TruncatedMVN.create(mean, cov, lower, upper), reps=3)
        sample = median_time(lambda: t.sample(key, n), reps=3)
    Path(out).write_text(json.dumps(dict(setup=setup, sample=sample, cpu=sorted(os.sched_getaffinity(0)))))


def launch(method, d, n, core, start_at, out, tmp):
    pin = ["taskset", "-c", str(CORES[core])]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               JULIA_NUM_THREADS="1", JAX_PLATFORMS="cpu",
               XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    if method in ("r-truncatednormal", "julia-truncatedmvn"):
        job = Path(tmp) / f"job{core}.json"
        job.write_text(json.dumps(dict(task="sample", method="truncatednormal" if method.startswith("r") else
                                       "truncatedmvn", d=d, n=n, a=1.0, seed=core, start_at=start_at)))
        cmd = ([RSCRIPT, str(BASELINES / "baselines.R")] if method.startswith("r") else
               [JULIA, "--startup-file=no", f"--project={BASELINES / 'julia'}", str(BASELINES / "baselines.jl")])
        cmd += [str(job), str(out)]
    else:
        cmd = [sys.executable, "-m", "benchmarks.speed.cpu_parallel", "worker", method, str(d), str(n), str(start_at),
               str(out)]
    return subprocess.Popen(pin + cmd, env=env, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def run_all():
    records = []
    for d, n in CONFIGS:
        for method in SAMPLERS:
            for P in P_GRID:
                with tempfile.TemporaryDirectory() as tmp:
                    start_at = time.time() + WARMUP_SECONDS.get(method, DEFAULT_WARMUP)
                    outs = [Path(tmp) / f"out{c}.json" for c in range(P)]
                    procs = [launch(method, d, n, c, start_at, outs[c], tmp) for c in range(P)]
                    logs = [p.communicate()[0] for p in procs]
                    if not all(o.exists() for o in outs):
                        print(f"{method} d={d} P={P} failed:", next(lg for lg, o in zip(logs, outs) if not o.exists())
                              [-1500:], flush=True)
                        continue
                    res = [json.loads(o.read_text()) for o in outs]
                slowest = max(r["sample"] for r in res)
                rec = dict(method=method, d=d, n=n, copies=P, sample_max=slowest,
                           sample_median=sorted(r["sample"] for r in res)[P // 2],
                           setup_max=max(r["setup"] for r in res), throughput=P * n / slowest,
                           joules_per_sample=CPU_WATTS * slowest / (P * n), cpu_watts=CPU_WATTS)
                print(rec, flush=True)
                records.append(rec)
    save("cpu_parallel", records, configs=CONFIGS, copies=P_GRID, cpu_watts=CPU_WATTS, cpu_model=CPU_MODEL,
         note="P pinned single-threaded copies started together after their warm-ups; throughput = P n / slowest "
              "copy; energy charged at the rated TDP")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        _, _, method, d, n, start_at, out = sys.argv
        worker(method, int(d), int(n), float(start_at), out)
    else:
        run_all()
