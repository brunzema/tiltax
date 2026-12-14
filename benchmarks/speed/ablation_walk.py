"""Ablation of the Warp walk (sec:warp, sec:method-warp; commit 29d92e4): its variants and design choices against the
JAX walk and against the kernel before it, on the orthant problem (GPU only).

    python -m benchmarks.speed.ablation_walk [part ...]    # parts: backend block unroll uniforms vmap (default: all)

    backend   the walk on given uniforms: JAX, the fused and the per-block Warp walk, and the kernel of e1cb500
              (29d92e4's parent: float32, blocks of 16 rows, one XLA product per block, 1.8 kB stack per thread),
              loaded from that commit by `benchmarks.common.legacy_source` and run alongside; d = 10, 100, 1000,
              float32 and float64, n = 10^4 and 10^6; also the kernels per call and the GPU busy time
    block     rows per block, 16 against 32: the fused walk at d = 100, the per-block walk at d = 100 and 1000
    unroll    rows of Z loaded at a time in the fused walk's loop over earlier blocks, 1 against 4 (d = 100, 192, 256)
    uniforms  uniforms drawn in the kernel (`tilted_walk_from_key`, as `sample` does) against uniforms drawn by JAX
              and passed in, with the walk of the default plan; both include drawing the uniforms
    vmap      a batch of B = 100 and 1000 problems (d = 50, n = 1000 each) under vmap: one launch for the batch
              (_warp.VMAP_METHOD = "broadcast_all", the default) against one per problem ("sequential", as the kernel
              of e1cb500), for the walk alone and for `sample`, and the JAX walk

The variants are the private arguments of `_warp.tilted_walk` (`block_size`, `fused`, `unroll`) and the module constant
VMAP_METHOD (with jax.clear_caches() when it changes). n is capped at 2^27 / d (the largest round of `sample`), so
n = 134217 at d = 1000. Times are medians of jitted calls (`benchmarks.common.median_time`), under
default_matmul_precision("highest") as in the library's estimators; `max_dz` is the largest deviation of Z from the
JAX walk on the same uniforms.
"""

import importlib.util
import sys

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from benchmarks.common import legacy_source, median_time, orthant_problem, random_problem, save
from benchmarks.speed.setup import device_trace
from tiltax import TruncatedMVN, _warp
from tiltax._univariate import open_uniforms
from tiltax._walk import tilted_walk

LEGACY = "e1cb500e634b20748558dee3ee6868c868e1db24"  # 29d92e4~1, the Warp walk before its rewrite
DIMS = [10, 100, 1000]
COUNTS = [10**4, 10**6]
DTYPES = [jnp.float32, jnp.float64]
CAP = 2**27  # n * d
BATCH_D, BATCH_N, BATCHES = 50, 1000, [100, 1000]
REPS = 7


def legacy_kernel():
    """The module tiltax._warp of LEGACY (self-contained), or None."""
    try:
        path = legacy_source(LEGACY) / "tiltax" / "_warp.py"
    except RuntimeError as e:
        print(f"skipping the legacy kernel: {e}", flush=True)
        return None
    spec = importlib.util.spec_from_file_location("tiltax_legacy_warp", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_problems = {}


def problem(d, dtype):
    if d not in _problems:  # prepared in float64, as the library recommends, then cast
        _problems[d] = TruncatedMVN.create(*(jnp.asarray(a) for a in orthant_problem(d)))
    return _problems[d].astype(dtype)


def size(n, d):
    return min(n, CAP // d)


def time_walks(walks, x, rec, kernels=False):
    """Records of the jitted walks {label: f(x) -> (Z, logw)} on the same input, the first being the reference."""
    out, ref = [], None
    with jax.default_matmul_precision("highest"):
        for label, f in walks.items():
            walk = jax.jit(f)
            Z, _ = walk(x)
            ref = Z if ref is None else ref
            r = dict(rec, variant=label, time=median_time(lambda walk=walk: walk(x), reps=REPS),
                     max_dz=float(jnp.max(jnp.abs(Z.astype(jnp.float64) - ref.astype(jnp.float64)))))
            trace = device_trace(lambda walk=walk: walk(x)) if kernels else None
            if trace is not None:
                r.update(kernels=trace["kernels"], busy=trace["busy"])
            out.append(r)
            print({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    return out


def backend(legacy):
    records = []
    for d in DIMS:
        for dtype in DTYPES:
            t = problem(d, dtype)
            args = (t.factor, t.scaled_lower, t.scaled_upper, t.tilt)
            _, fused, _ = _warp._plan(d, dtype)
            walks = {"jax": lambda v: tilted_walk(*args, v, narrow=t.narrow),
                     "fused": lambda v: _warp.tilted_walk(*args, v, None, t.narrow, True)}
            if d > _warp.SINGLE_UP_TO:  # a single block otherwise: the fused walk
                walks["per-block"] = lambda v: _warp.tilted_walk(*args, v, None, t.narrow, False)
            if legacy is not None and dtype == jnp.float32:
                walks["legacy"] = lambda v: legacy.tilted_walk(*args, v)
            for n in COUNTS:
                n = size(n, d)
                v = open_uniforms(jax.random.key(0), (d, n), dtype)
                rec = dict(part="backend", d=d, n=n, dtype=jnp.dtype(dtype).name,
                           default="fused" if fused or d <= _warp.SINGLE_UP_TO else "per-block")
                records += time_walks(walks, v, rec, kernels=True)
    return records


def block():
    records = []
    for d, fused in [(100, True), (100, False), (1000, False)]:
        for dtype in DTYPES:
            t = problem(d, dtype)
            args = (t.factor, t.scaled_lower, t.scaled_upper, t.tilt)
            walks = {"jax": lambda v: tilted_walk(*args, v, narrow=t.narrow)}
            for b in (16, 32):
                walks[f"b{b}"] = lambda v, b=b: _warp.tilted_walk(*args, v, b, t.narrow, fused)
            n = size(10**6, d)
            default, _, _ = _warp._plan(d, dtype, fused=fused)
            rec = dict(part="block", d=d, n=n, dtype=jnp.dtype(dtype).name, walk="fused" if fused else "per-block",
                       default=f"b{default}")
            records += time_walks(walks, open_uniforms(jax.random.key(0), (d, n), dtype), rec)
    return records


def unroll():
    records = []
    for d in (100, 192, 256):
        for dtype in DTYPES:
            t = problem(d, dtype)
            args = (t.factor, t.scaled_lower, t.scaled_upper, t.tilt)
            walks = {"jax": lambda v: tilted_walk(*args, v, narrow=t.narrow)}
            for u in (1, 4):
                walks[f"u{u}"] = lambda v, u=u: _warp.tilted_walk(*args, v, 16, t.narrow, True, u)
            n = size(10**6, d)
            rec = dict(part="unroll", d=d, n=n, dtype=jnp.dtype(dtype).name,
                       default=f"u{_warp.FUSED_UNROLL[jnp.dtype(dtype)]}")
            records += time_walks(walks, open_uniforms(jax.random.key(0), (d, n), dtype), rec)
    return records


def uniforms():
    records = []
    for d in DIMS:
        for dtype in DTYPES:
            t = problem(d, dtype)
            args = (t.factor, t.scaled_lower, t.scaled_upper, t.tilt)
            n = size(10**6, d)
            walks = {"jax": lambda k: tilted_walk(*args, open_uniforms(k, (d, n), dtype), narrow=t.narrow),
                     "passed": lambda k: _warp.tilted_walk(*args, open_uniforms(k, (d, n), dtype), None, t.narrow),
                     "in-kernel": lambda k: _warp.tilted_walk_from_key(*args, k, n, None, t.narrow)}
            rec = dict(part="uniforms", d=d, n=n, dtype=jnp.dtype(dtype).name, default="in-kernel")
            records += time_walks(walks, jax.random.key(3), rec)
    return records


def vmap_method(method):
    if method != _warp.VMAP_METHOD:
        _warp.VMAP_METHOD = method
        jax.clear_caches()


def vmap():
    records = []
    variants = [("jax", "jax", "broadcast_all"), ("one launch", "warp", "broadcast_all"),
                ("per problem", "warp", "sequential")]
    for dtype in DTYPES:
        for B in BATCHES:
            rng = np.random.default_rng(0)
            parts = [np.stack(a) for a in zip(*(random_problem(BATCH_D, rng) for _ in range(B)))]
            t = jax.jit(jax.vmap(TruncatedMVN.create))(*parts).astype(dtype)
            keys = jax.random.split(jax.random.key(0), B)
            ref = None
            for label, backend, method in variants:
                vmap_method(method)
                walk = jax.jit(jax.vmap(lambda t, k, b=backend: t._walk_from_key(k, BATCH_N, b)))
                sample = jax.jit(jax.vmap(lambda t, k, b=backend: t.sample(k, BATCH_N, return_info=True, backend=b)))
                with jax.default_matmul_precision("highest"):
                    Z, _ = walk(t, keys)
                ref = Z if ref is None else ref
                rec = dict(part="vmap", d=BATCH_D, B=B, n=BATCH_N, dtype=jnp.dtype(dtype).name, variant=label,
                           default="one launch", walk=median_time(lambda: walk(t, keys), reps=REPS),
                           sample=median_time(lambda: sample(t, keys), reps=REPS),
                           max_dz=float(jnp.max(jnp.abs(Z.astype(jnp.float64) - ref.astype(jnp.float64)))))
                trace = device_trace(lambda: walk(t, keys))
                if trace is not None:
                    rec.update(kernels=trace["kernels"])
                records.append(rec)
                print({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
    vmap_method("broadcast_all")
    return records


if __name__ == "__main__":
    parts = sys.argv[1:] or ["backend", "block", "unroll", "uniforms", "vmap"]
    records = []
    for part in parts:
        if part == "backend":
            records += backend(legacy_kernel())
        else:
            records += dict(block=block, unroll=unroll, uniforms=uniforms, vmap=vmap)[part]()
    save("ablation_walk" if parts == ["backend", "block", "unroll", "uniforms", "vmap"] else
         f"ablation_walk_{'_'.join(parts)}", records, parts=parts, legacy=LEGACY, cap=CAP,
         device=str(jax.devices()[0].device_kind))
