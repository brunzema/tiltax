"""Sampling and probability estimation split over the GPUs of one node (`devices=`): 1, 2 and 4 GPUs.

    python -m benchmarks.speed.multi_gpu                                       # every sweep, each in a fresh process
    python -m benchmarks.speed.multi_gpu one TASK D DTYPE BACKEND OUT          # one sweep (internal)

For the orthant problem in d = 10, 100 and 1000 (float32: setup in float64, the recommended recipe; and float64) and
the backends "jax" and "warp", `sample(key, n, devices=jax.devices()[:D])` (n exact draws, n / D per GPU) and
`log_normalizer(key, n, devices=...)` (n points, every lattice split over the GPUs), for D = 1, 2 and 4. Sampling
runs n = 10^5, 10^6, ... below N and then N, 2N and 4N up to D N, with N the largest n that fit on one GPU in
saturation.json (or until a call does not fit); the estimator runs n = 10^5, 10^6, ... while a call is predicted (10x
the last one) to take at most BUDGET. The problem and the key are placed on the GPUs once, so that a call does not copy
them, and the setup is not timed. Times are medians of five calls after a warm-up (common.median_time; one call beyond
2 s). Each (task, backend, dtype, d) runs in its own process, and the results are saved after each; JAX's cap on device
memory is raised to 95% as in the saturation runs (XLA_PYTHON_CLIENT_MEM_FRACTION).
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from benchmarks.common import load, median_time, orthant_problem, save

TASKS = ["sample", "log_normalizer"]
BACKENDS = ["jax", "warp"]
DTYPES = ["float32", "float64"]
DIMS = [10, 100, 1000]
DEVICES = [1, 2, 4]
DECADES = [10**k for k in range(5, 11)]
BUDGET = 5.0  # seconds: the longest call of the estimator, predicted from the last one
TIMEOUT = 900  # seconds per sweep: an out-of-memory error on one device leaves the others waiting in a collective


def one_gpu():
    """The largest n of `sample` that fit on one GPU, by (d, dtype), from saturation.json."""
    top = {}
    for r in load("saturation")["records"]:
        if r["task"] == "sample":
            top[r["d"], r["dtype"]] = max(top.get((r["d"], r["dtype"]), 0), r["n"])
    return top


def grid(task, top, parts):
    if task == "log_normalizer":
        return DECADES
    return sorted({n for n in DECADES if n < top} | {top * k for k in DEVICES if k <= parts})


def out_of_memory(e):
    return "RESOURCE_EXHAUSTED" in str(e) or "out of memory" in str(e).lower()


def sweep(task, d, dtype_name, backend, out):
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from tiltax import TruncatedMVN

    dtype = jnp.dtype(dtype_name)
    top = one_gpu()[d, dtype_name]
    t64 = TruncatedMVN.create(*orthant_problem(d))
    records, failed = [], []
    fit = top
    for parts in DEVICES:
        if parts > 1:  # beyond what fit on one device, one device may fail alone and leave the others hanging
            top = fit
        devices = jax.devices()[:parts]
        if len(devices) < parts:
            print(f"only {len(devices)} devices", flush=True)
            break
        replicated = NamedSharding(Mesh(np.array(devices), ("devices",)), P())
        t, key = jax.device_put((t64.astype(dtype), jax.random.key(0)), replicated)
        if task == "sample":
            call = lambda n: t.sample(key, n, backend=backend, devices=devices)
        else:
            call = lambda n: t.log_normalizer(key, n, backend=backend, devices=devices)
        last = None
        for n in grid(task, top, parts):  # top: the largest n that fit on one device here (sample)
            if task == "log_normalizer" and last is not None and 10 * last > BUDGET:
                break
            try:
                seconds = median_time(lambda: call(n))
            except Exception as e:  # XLA raises its own error types
                if not out_of_memory(e):
                    raise
                failed.append(dict(task=task, d=d, dtype=dtype_name, backend=backend, devices=parts, n=n))
                print("out of memory:", failed[-1], flush=True)
                break
            last = seconds
            if parts == 1:
                fit = n
            rec = dict(task=task, d=d, dtype=dtype_name, backend=backend, devices=parts, n=n, time=seconds,
                       per_second=n / seconds, values_per_second=n * d / seconds)
            print(rec, flush=True)
            records.append(rec)
    Path(out).write_text(json.dumps(dict(records=records, out_of_memory=failed,
                                         device=str(jax.devices()[0].device_kind), num_devices=len(jax.devices()))))


def run_one(task, d, dtype, backend):
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out.json"
        try:
            run = subprocess.run([sys.executable, "-m", "benchmarks.speed.multi_gpu", "one", task, str(d), dtype,
                                  backend, str(out)], timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            return None, "timeout"
        return (None, run.returncode) if run.returncode else (json.loads(out.read_text()), None)


def main(resume=False):
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95")
    records, failed, errors, device = [], [], [], None
    if resume:  # keep the sweeps of an earlier run
        old = load("multi_gpu")
        records, failed, device = old["records"], old["meta"]["out_of_memory"], old["meta"]["device"]
    done = {(r["task"], r["d"], r["dtype"], r["backend"]) for r in records}
    for task in TASKS:
        for backend in BACKENDS:
            for dtype in DTYPES:
                for d in DIMS:
                    if (task, d, dtype, backend) in done:
                        continue
                    res, code = run_one(task, d, dtype, backend)
                    if res is None:  # keep going, and say so in the results
                        errors.append(dict(task=task, d=d, dtype=dtype, backend=backend, code=code))
                    else:
                        records += res["records"]
                        failed += res["out_of_memory"]
                        device = res["device"]
                    save("multi_gpu", records, out_of_memory=failed, errors=errors, device=device, devices=DEVICES,
                         budget=BUDGET, timeout=TIMEOUT, note="one call per n after an untimed setup; the problem "
                         "and the key are replicated on the devices beforehand")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "one":
        _, _, task, d, dtype, backend, out = sys.argv
        sweep(task, int(d), dtype, backend, out)
    else:
        main(resume=sys.argv[1:] == ["resume"])
