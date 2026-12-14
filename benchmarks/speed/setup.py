"""Where the setup time goes: `TruncatedMVN.create` by stage, its Newton iterations, and a vmapped batch.

    python -m benchmarks.speed.setup [tag]

Stages, each jitted and timed alone on device arrays: the reordered Cholesky factorization (`cholperm`, and
`_factorize` around it), the Newton solve for the saddle point (its steps, line-search evaluations and the time per
step, from the slope of the time against max_iter), the whole jitted `prepare`, and the pilot; the host work is what
remains of `create`. Also `create` + `sample(10^4)` with either backend, and `jit(vmap(create))` over a batch of random
problems (`benchmarks.speed.batch`). The tag (default "now") names the result file, for before/after comparisons.
"""

import glob
import sys
import tempfile
from collections import Counter

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import lax

from benchmarks.common import block, median_time, orthant_problem, random_problem, save
from tiltax import TruncatedMVN, _tilting
from tiltax._engine import _log_normalizer, standardize

DIMS = [10, 30, 100, 300, 1000]
B_GRID = [1, 10, 100, 1000]
BATCH_DIMS = [10, 50]
N_SAMPLE = 10**4


def newton_counts(L, lt, ut, tol, max_iter, y0):
    # _tilting._newton with counters: Newton steps and merit (gradient) evaluations of the line search.
    fun = lambda y, jac=False: _tilting._grad_psi(y, L, lt, ut, jac)
    floor = lambda y: _tilting._floor_psi(y, L, lt, ut)
    small = lambda g, y: jnp.all(jnp.abs(g) <= tol + floor(y))

    def merit(y):
        g = fun(y)
        f = 0.5 * jnp.sum(g * g)
        return jnp.where(~jnp.isnan(f), f, jnp.inf)

    def body(carry):
        y, it, evals, _ = carry
        g, jac = fun(y, True)
        converged = small(g, y)
        step = jnp.linalg.solve(jac, -g)
        step = jnp.where(jnp.all(jnp.isfinite(step)), step, -g)
        f0 = 0.5 * jnp.sum(g * g)

        def ls_body(state):
            t, _, e = state
            return t * 0.5, merit(y + 0.5 * t * step), e + 1

        t, f, evals = lax.while_loop(lambda s: (s[1] > (1.0 - 1e-4 * s[0]) * f0) & (s[0] > 1e-8), ls_body,
                                     (jnp.ones((), y.dtype), merit(y + step), evals + 1))
        stalled = ~(f < f0)
        return jnp.where(converged | stalled, y, y + t * step), it + 1, evals, converged | stalled

    _, it, evals, _ = lax.while_loop(lambda c: (~c[3]) & (c[1] < max_iter), body, (y0, 0, 0, jnp.asarray(False)))
    return it, evals


def kernel_count(f, *args):
    # Kernels of the compiled program: fusions and library calls (cuBLAS, cuSOLVER), copies, in all computations.
    text = jax.jit(f).lower(*args).compile().as_text()
    return sum(text.count(f" {op}(") for op in ("fusion", "custom-call", "copy", "dynamic-update-slice", "gather",
                                                   "scatter", "reduce", "dot", "sort"))


def device_trace(f, reps=5):
    """Kernels (and copies) per call of f, the time the GPU is busy with them, and the most frequent ones, from a
    profiler trace; None off GPUs."""
    if jax.devices()[0].platform != "gpu":
        return None
    from jax.profiler import ProfileData

    block(f())
    with tempfile.TemporaryDirectory() as tmp:
        with jax.profiler.trace(tmp):
            for _ in range(reps):
                block(f())
        data = ProfileData.from_file(glob.glob(f"{tmp}/**/*.xplane.pb", recursive=True)[0])
    events = [(e.start_ns, e.duration_ns, e.name) for plane in data.planes if plane.name.startswith("/device:GPU")
              for line in plane.lines if line.name.startswith("Stream") for e in line.events]
    events.sort()
    busy, end = 0.0, -1.0
    for start, duration, _ in events:  # the union of the intervals
        busy += max(0.0, start + duration - max(start, end))
        end = max(end, start + duration)
    names = Counter(name.split("(")[0][:60] for _, _, name in events)
    return dict(kernels=len(events) / reps, busy=busy * 1e-9 / reps,
                top=[(n, c / reps) for n, c in names.most_common(8)])


def stages(d, dtype):
    mean, cov, lower, upper = (jnp.asarray(a, dtype) for a in orthant_problem(d))
    tol = _tilting.default_tol(dtype)
    rec = dict(d=d, dtype=jnp.dtype(dtype).name, problem="orthant")
    rec["create"] = median_time(lambda: TruncatedMVN.create(mean, cov, lower, upper))
    rec["create_no_pilot"] = median_time(lambda: TruncatedMVN.create(mean, cov, lower, upper, pilot=0))
    host_args = [np.asarray(a) for a in (mean, cov, lower, upper)]
    rec["create_numpy"] = median_time(lambda: TruncatedMVN.create(*host_args))
    rec["standardize"] = median_time(lambda: standardize("TruncatedMVN", ("loc", "cov"), mean, cov, lower, upper))
    with jax.default_matmul_precision("highest"):
        prepare = lambda: _tilting.prepare_jit(mean, cov, lower, upper, tol, 100)
        rec["prepare"] = median_time(prepare)
        cholperm = jax.jit(_tilting.cholperm)
        rec["cholperm"] = median_time(lambda: cholperm(cov, lower - mean, upper - mean))
        factorize = jax.jit(lambda *a: _tilting._factorize(*a, None))
        rec["factorize"] = median_time(lambda: factorize(mean, cov, lower, upper))
        chol, perm, L, lt, ut, z, _ = factorize(mean, cov, lower, upper)
        y0 = jnp.concatenate([z[: d - 1], jnp.zeros(d - 1, dtype)])
        solve = jax.jit(_tilting.solve_tilting, static_argnames="max_iter")
        rec["newton"] = median_time(lambda: solve(L, lt, ut, tol, 100, y0))
        y, converged, steps = solve(L, lt, ut, tol, 100, y0)
        it, evals = jax.jit(newton_counts, static_argnames="max_iter")(L, lt, ut, tol, 100, y0)
        rec.update(newton_steps=int(steps), line_search_evals=int(evals), converged=bool(converged))
        # time per Newton step: the slope of the time against max_iter (each step is one Jacobian, one solve and the
        # line search's evaluations)
        times = [median_time(lambda k=k: solve(L, lt, ut, tol, k, y0)) for k in range(int(steps) + 1)]
        rec["newton_times"] = times
        rec["newton_fixed"] = times[0]  # the final gradient check, without steps
        rec["newton_per_step"] = (times[-1] - times[0]) / max(int(steps), 1)
        grad_jac = jax.jit(lambda y: _tilting._grad_psi(y, L, lt, ut, True))
        rec["jacobian"] = median_time(lambda: grad_jac(y))
        lin = jax.jit(lambda y: jnp.linalg.solve(*grad_jac(y)[::-1]))
        rec["jacobian_and_solve"] = median_time(lambda: lin(y))
        grad = jax.jit(lambda y: _tilting._grad_psi(y, L, lt, ut))
        rec["gradient"] = median_time(lambda: grad(y))
        rec["kernels_cholperm"] = kernel_count(_tilting.cholperm, cov, lower - mean, upper - mean)
        rec["kernels_newton"] = kernel_count(lambda *a: _tilting.solve_tilting(*a, tol, 100, y0), L, lt, ut)
    rec["trace_create"] = device_trace(lambda: TruncatedMVN.create(mean, cov, lower, upper))
    t = TruncatedMVN.create(mean, cov, lower, upper, pilot=0)
    try:  # the pilot as create runs it (with the Warp walk on GPUs, where available)
        from tiltax._engine import _pilot_rate, fast_backend

        rec["pilot"] = median_time(lambda: _pilot_rate(t, 256, fast_backend(t)))
    except ImportError:
        rec["pilot"] = median_time(lambda: _log_normalizer(jax.random.key(0), t, 256, False, 1))
    rec["host"] = rec["create"] - rec["prepare"] - rec["pilot"]
    key = jax.random.key(1)
    for backend in ("jax", "warp"):
        if backend == "warp" and jax.devices()[0].platform != "gpu":
            continue
        rec[f"sample_{backend}"] = median_time(lambda b=backend: t.sample(key, N_SAMPLE, backend=b))
        rec[f"create_sample_{backend}"] = median_time(
            lambda b=backend: TruncatedMVN.create(mean, cov, lower, upper).sample(key, N_SAMPLE, backend=b))
    # create inside a differentiated function (the applications' pattern): log P and its gradient in loc and cov
    log_p = lambda m, c: TruncatedMVN.create(m, c, lower, upper, pilot=0).log_normalizer(key, 1000)[0]
    value, grad = jax.jit(log_p), jax.jit(jax.grad(log_p, argnums=(0, 1)))
    rec["jit_log_normalizer"] = median_time(lambda: value(mean, cov))
    rec["jit_grad_log_normalizer"] = median_time(lambda: grad(mean, cov))
    print({k: (f"{v * 1e3:.3f} ms" if isinstance(v, float) else v) for k, v in rec.items() if k != "newton_times"},
          flush=True)
    return rec


def batch(B, d, dtype):
    rng = np.random.default_rng(0)
    args = [jnp.asarray(np.stack(a), dtype) for a in zip(*(random_problem(d, rng) for _ in range(B)))]
    create = jax.jit(jax.vmap(TruncatedMVN.create))
    create_no_pilot = jax.jit(jax.vmap(lambda *a: TruncatedMVN.create(*a, pilot=0)))
    rec = dict(d=d, B=B, dtype=jnp.dtype(dtype).name, problem="random")
    rec["create"] = median_time(lambda: create(*args))
    rec["create_no_pilot"] = median_time(lambda: create_no_pilot(*args))
    t = create(*args)
    rec["converged"] = bool(np.all(t.converged))
    keys = jax.random.split(jax.random.key(0), B)
    sample = jax.jit(jax.vmap(lambda t, k: t.sample(k, 1000, return_info=True)))
    rec["create_sample_1000"] = median_time(lambda: sample(create(*args), keys))
    print({k: (f"{v * 1e3:.3f} ms" if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
    return rec


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "now"
    dims = [int(a) for a in sys.argv[2].split(",")] if len(sys.argv) > 2 else DIMS
    records = [stages(d, dtype) for dtype in (jnp.float64, jnp.float32) for d in dims]
    batches = [batch(B, d, dtype) for dtype in (jnp.float64, jnp.float32) for d in BATCH_DIMS for B in B_GRID]
    save(f"setup_{jax.devices()[0].platform}_{tag}", records, batches=batches, device=str(jax.devices()[0].device_kind))
