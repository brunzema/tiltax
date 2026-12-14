"""Setup and sampling time vs. number of samples n and dimension d.

    python -m benchmarks.speed.sampling original            # the NumPy reference implementation (CPU)
    JAX_PLATFORMS=cpu python -m benchmarks.speed.sampling cpu
    python -m benchmarks.speed.sampling gpu

The problem is Botev's equicorrelated orthant: X ~ N(0, 0.5 I + 0.5 11^T) truncated to X_i >= 1. "float32" means the
recommended GPU recipe: setup in float64, sampling in float32. Times are medians of five calls after a warm-up call
(common.median_time), compilation is recorded separately, and on the GPU the board energy per call is measured with
NVML for n >= 10^4 (common.gpu_energy).
"""

import sys

from benchmarks.common import gpu_energy, median_time, orthant_problem, save, timed

N_GRID = [10**2, 10**3, 10**4, 10**5, 10**6, 10**7]
D_GRID = [2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000]
VS_N_DIMS = [10, 100]
VS_D_SAMPLES = 10**4
BUDGET = 120.0  # skip a configuration once the previous, smaller one took longer than this (seconds)
OUT_OF_MEMORY = []  # configurations that did not fit in device memory (all n draws and a round are kept in memory)


def run_original():
    from minimax_tilting_sampler import TruncatedMVN

    TruncatedMVN(*orthant_problem(10), seed=0).sample(1000)  # an untimed first call, as for the other methods
    records = []

    def one(d, n):
        mean, cov, lower, upper = orthant_problem(d)
        ref = TruncatedMVN(mean, cov.copy(), lower, upper, seed=0)
        setup, _ = timed(ref.compute_factors)
        sample = median_time(lambda: ref.sample(n))
        rec = dict(method="original", dtype="float64", d=d, n=n, setup=setup, sample=sample)
        print(rec, flush=True)
        records.append(rec)
        return setup + sample

    for d in VS_N_DIMS:
        for n in N_GRID:
            if one(d, n) > BUDGET:
                break
    for d in D_GRID:
        if one(d, VS_D_SAMPLES) > BUDGET:
            break
    return records


def run_tiltax(backend):
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from tiltax import TruncatedMVN

    records = []

    def one(d, n, dtype, sampler="jax"):
        mean, cov, lower, upper = orthant_problem(d)
        compile_setup, t64 = timed(lambda: TruncatedMVN.create(mean, cov, lower, upper))
        setup = median_time(lambda: TruncatedMVN.create(mean, cov, lower, upper))
        t = t64.astype(dtype)
        key = jax.random.key(0)
        compile_sample, (_, info) = timed(lambda: t.sample(key, n, return_info=True, backend=sampler))
        sample = median_time(lambda: t.sample(key, n, backend=sampler))
        method = f"tiltax-{backend}" + ("-warp" if sampler == "warp" else "")
        rec = dict(method=method, dtype=jnp.dtype(dtype).name, d=d, n=n, setup=setup, sample=sample,
                   compile_setup=compile_setup - setup, compile_sample=compile_sample - sample,
                   acceptance=float(info["acceptance_rate"]))
        if backend == "gpu" and n >= 10**4:
            rec["energy"] = gpu_energy(lambda: t.sample(key, n, backend=sampler))
        print(rec, flush=True)
        records.append(rec)
        return setup + sample

    def fits(d, n, dtype, sampler):
        """Runs one configuration; False once it is over budget or does not fit in device memory."""
        try:
            return one(d, n, dtype, sampler) <= BUDGET
        except jax.errors.JaxRuntimeError as e:
            if "RESOURCE_EXHAUSTED" not in str(e):
                raise
            method = f"tiltax-{backend}" + ("-warp" if sampler == "warp" else "")
            OUT_OF_MEMORY.append(dict(method=method, dtype=jnp.dtype(dtype).name, d=d, n=n))
            print("out of memory:", OUT_OF_MEMORY[-1], flush=True)
            return False

    configs = [(jnp.float64, "jax"), (jnp.float32, "jax")] + ([(jnp.float32, "warp")] if backend == "gpu" else [])
    for dtype, sampler in configs:
        for d in VS_N_DIMS:
            for n in N_GRID:
                if not fits(d, n, dtype, sampler):
                    break
        for d in D_GRID:
            if not fits(d, VS_D_SAMPLES, dtype, sampler):
                break
    return records


if __name__ == "__main__":
    backend = sys.argv[1]
    records = run_original() if backend == "original" else run_tiltax(backend)
    save(f"sampling_{backend}", records, n_grid=N_GRID, d_grid=D_GRID, vs_d_samples=VS_D_SAMPLES,
         out_of_memory=OUT_OF_MEMORY)
