"""Throughput against the size of one call on one GPU: where it saturates, and where device memory ends.

    python -m benchmarks.speed.saturation                         # every sweep, each in a fresh process
    python -m benchmarks.speed.saturation --name saturation_rtx5090   # the same, saved under another name
    python -m benchmarks.speed.saturation one TASK D DTYPE OUT    # one sweep (internal)

For the orthant problem in d = 10, 100 and 1000 (float32: the recommended recipe, setup in float64; and float64), n
grows in steps of 1, 2 and 5 per decade from 10^3 until one call no longer fits in device memory or takes longer than
BUDGET: n exact draws (`sample`) and n points of the probability estimator (`log_normalizer`). The setup is done once
and not timed. Each sweep runs in its own process, so that the allocator's peak (`peak_bytes_in_use`, which never
decreases within a process) is the peak of the current call, the largest so far. Times are medians of five calls after
a warm-up (common.median_time; one call beyond 2 s). The campaign raises JAX's cap on device memory from 75% to 95%
(XLA_PYTHON_CLIENT_MEM_FRACTION).
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from benchmarks.common import median_time, orthant_problem, save

TASKS = ["sample", "log_normalizer"]
DIMS = [10, 100, 1000]
DTYPES = ["float32", "float64"]
N_MIN, N_MAX = 10**3, 10**10
BUDGET = 60.0  # seconds: stop a sweep once one call takes longer


def grid():
    n = N_MIN
    while n <= N_MAX:
        yield from (n, 2 * n, 5 * n)
        n *= 10


def sweep(task, d, dtype_name, out):
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from tiltax import TruncatedMVN

    dtype = jnp.dtype(dtype_name)
    device = jax.devices()[0]
    mean, cov, lower, upper = orthant_problem(d)
    t = TruncatedMVN.create(mean, cov, lower, upper).astype(dtype)
    key = jax.random.key(0)
    call = (lambda n: t.sample(key, n)) if task == "sample" else (lambda n: t.log_normalizer(key, n))
    records, failed = [], None
    for n in grid():
        try:
            seconds = median_time(lambda: call(n))
        except Exception as e:  # XLA raises its own error types
            if "RESOURCE_EXHAUSTED" not in str(e) and "out of memory" not in str(e).lower():
                raise
            failed = n
            print(f"{task} d={d} {dtype_name} n={n}: out of memory", flush=True)
            break
        stats = device.memory_stats() or {}
        rec = dict(task=task, d=d, dtype=dtype_name, n=n, time=seconds, per_second=n / seconds,
                   values_per_second=n * d / seconds, peak_bytes=stats.get("peak_bytes_in_use"),
                   output_bytes=n * d * dtype.itemsize if task == "sample" else None)
        print(rec, flush=True)
        records.append(rec)
        if seconds > BUDGET:
            break
    Path(out).write_text(json.dumps(dict(records=records, out_of_memory=failed, device=str(device.device_kind),
                                         bytes_limit=(device.memory_stats() or {}).get("bytes_limit"))))


def main(name="saturation"):
    records, out_of_memory, device, limit = [], [], None, None
    for task in TASKS:
        for d in DIMS:
            for dtype in DTYPES:
                with tempfile.TemporaryDirectory() as tmp:
                    out = Path(tmp) / "out.json"
                    subprocess.run([sys.executable, "-m", "benchmarks.speed.saturation", "one", task, str(d), dtype,
                                    str(out)], check=True)
                    res = json.loads(out.read_text())
                records += res["records"]
                device, limit = res["device"], res["bytes_limit"]
                if res["out_of_memory"]:
                    out_of_memory.append(dict(task=task, d=d, dtype=dtype, n=res["out_of_memory"]))
    save(name, records, out_of_memory=out_of_memory, device=device, bytes_limit=limit, budget=BUDGET,
         note="one call per n after an untimed setup; peak = allocator peak of the sweep's process")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "one":
        _, _, task, d, dtype, out = sys.argv
        sweep(task, int(d), dtype, out)
    elif len(sys.argv) == 3 and sys.argv[1] == "--name":
        main(sys.argv[2])
    else:
        main()
