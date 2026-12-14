"""Many independent problems at once: B random d-dimensional problems, n samples each.

    python -m benchmarks.speed.batch original
    JAX_PLATFORMS=cpu python -m benchmarks.speed.batch cpu
    python -m benchmarks.speed.batch gpu

The original sampler has to loop over problems in Python; tiltax `vmap`s setup and sampling over the batch.
"""

import sys

import numpy as np

from benchmarks.common import gpu_energy, median_time, random_problem, save, timed

B_GRID = [1, 10, 100, 1000, 10000]
DIMS = [10, 50]
N = 1000
BUDGET = 120.0

OUT_OF_MEMORY = []  # configurations that did not fit in device memory

def problems(B, d):
    rng = np.random.default_rng(0)
    return [np.stack(a) for a in zip(*(random_problem(d, rng) for _ in range(B)))]


def run_original():
    from minimax_tilting_sampler import TruncatedMVN

    means, covs, lowers, uppers = problems(1, 10)  # an untimed first call, as for the other methods
    TruncatedMVN(means[0], covs[0].copy(), lowers[0], uppers[0], seed=0).sample(N)
    records = []
    for d in DIMS:
        for B in B_GRID:
            means, covs, lowers, uppers = problems(B, d)

            def loop():
                return [TruncatedMVN(means[i], covs[i].copy(), lowers[i], uppers[i], seed=i).sample(N)
                        for i in range(B)]

            total, _ = timed(loop)
            rec = dict(method="original", dtype="float64", d=d, B=B, n=N, total=total)
            print(rec, flush=True)
            records.append(rec)
            if total > BUDGET:
                break
    return records


def run_tiltax(backend):
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from tiltax import TruncatedMVN

    create = jax.jit(jax.vmap(TruncatedMVN.create))
    records = []
    for dtype in [jnp.float64, jnp.float32]:
        for d in DIMS:
            for B in B_GRID:
                means, covs, lowers, uppers = problems(B, d)
                keys = jax.random.split(jax.random.key(0), B)
                sample = jax.jit(jax.vmap(lambda t, k: t.sample(k, N, return_info=True)))

                def run():
                    t = create(means, covs, lowers, uppers).astype(dtype)
                    return sample(t, keys)

                try:
                    compile_time, (_, info) = timed(run)
                except jax.errors.JaxRuntimeError as e:  # all B x n draws and a round are kept in device memory
                    if "RESOURCE_EXHAUSTED" not in str(e):
                        raise
                    OUT_OF_MEMORY.append(dict(method=f"tiltax-{backend}", dtype=jnp.dtype(dtype).name, d=d, B=B, n=N))
                    print("out of memory:", OUT_OF_MEMORY[-1], flush=True)
                    break
                total = median_time(run)
                setup = median_time(lambda: create(means, covs, lowers, uppers))
                rec = dict(method=f"tiltax-{backend}", dtype=jnp.dtype(dtype).name, d=d, B=B, n=N, total=total,
                           setup=setup, compile=compile_time - total,
                           max_rounds=int(np.max(info["rounds"])), all_accepted=bool(np.all(info["num_accepted"] == N)))
                if backend == "gpu" and B >= 100:
                    rec["energy"] = gpu_energy(run)
                print(rec, flush=True)
                records.append(rec)
                if total > BUDGET:
                    break
    return records


if __name__ == "__main__":
    backend = sys.argv[1]
    records = run_original() if backend == "original" else run_tiltax(backend)
    save(f"batch_{backend}", records, b_grid=B_GRID, dims=DIMS, n=N, out_of_memory=OUT_OF_MEMORY)
