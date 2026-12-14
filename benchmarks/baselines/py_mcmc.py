"""Python MCMC baselines for benchmarks/baselines/orthant.py, run in their own environment (BlackJAX, tmg-hmc):

    ~/venvs/tiltax-baselines/bin/python benchmarks/baselines/py_mcmc.py job.json out.json

The problem is Botev's equicorrelated orthant, X ~ N(0, (1 - rho) I + rho 11^T) truncated to X_i >= a. All chains
start at x0 = a + 0.5. `wall` is measured in-process after a warm-up (for BlackJAX: after compilation) and covers
setup, burn-in and the kept draws, which go to job["samples"] as raw float64 in (chains, draws, d) order.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np


def covariance(d, rho):
    return (1.0 - rho) * np.eye(d) + rho * np.ones((d, d))


def blackjax_ess(job):
    """Elliptical slice sampling (Murray et al., 2010) with the box indicator as likelihood; parallel chains (vmap)."""
    import jax

    jax.config.update("jax_enable_x64", job["dtype"] == "float64")  # with x64 on, float32 states get promoted
    import blackjax
    import jax.numpy as jnp

    dtype = jnp.dtype(job["dtype"])
    d, a = job["d"], job["a"]
    chains, burnin, draws = job["chains"], job["burnin"], job["draws"]

    @jax.jit
    def run(key):
        cov = jnp.asarray(covariance(d, job["rho"]), dtype)
        algo = blackjax.elliptical_slice(lambda x: jnp.where(jnp.all(x >= a), 0.0, -jnp.inf).astype(dtype),
                                         mean=jnp.zeros(d, dtype), cov=cov)

        def chain(key):
            def step(state, k):
                state, _ = algo.step(k, state)
                return state, state.position

            _, xs = jax.lax.scan(step, algo.init(jnp.full(d, a + 0.5, dtype)), jax.random.split(key, burnin + draws))
            return xs[burnin:]

        return jax.vmap(chain)(jax.random.split(key, chains))

    jax.block_until_ready(run(jax.random.key(job["seed"] + 1000)))  # compile
    t0 = time.perf_counter()
    x = jax.block_until_ready(run(jax.random.key(job["seed"])))
    return time.perf_counter() - t0, np.asarray(x, np.float64), dict(device=str(jax.devices()[0].device_kind))


def tmg_hmc(job):
    """Exact HMC (Pakman & Paninski, 2014) as packaged by tmg-hmc; one constraint x_i - a >= 0 per coordinate."""
    from tmg_hmc import TMGSampler

    def run(d, chains, burnin, draws):
        sampler = TMGSampler(mu=np.zeros(d), Sigma=covariance(d, job["rho"]))
        for i in range(d):
            f = np.zeros(d)
            f[i] = 1.0
            sampler.add_constraint(f=f, c=-job["a"])
        x0 = np.full(d, job["a"] + 0.5)
        return np.stack([sampler.sample(x0, n_samples=draws, burn_in=burnin) for _ in range(chains)])

    run(min(job["d"], 5), 1, 5, 5)  # warm-up
    np.random.seed(job["seed"])  # noqa: NPY002 (seeds the global generator, for tmg-hmc)
    t0 = time.perf_counter()
    x = run(job["d"], job["chains"], job["burnin"], job["draws"])
    return time.perf_counter() - t0, x, {}


def versions():
    import blackjax
    import jax
    import scipy
    import tmg_hmc

    return dict(python=sys.version.split()[0], blackjax=blackjax.__version__, tmg_hmc=tmg_hmc.__version__,
                jax=jax.__version__, numpy=np.__version__, scipy=scipy.__version__)


if __name__ == "__main__":
    job = json.loads(Path(sys.argv[1]).read_text())
    job.setdefault("rho", 0.5)
    job.setdefault("seed", 0)
    if job["task"] == "versions":
        out = versions()
    else:
        wall, x, extra = {"blackjax-ess": blackjax_ess, "tmg-hmc": tmg_hmc}[job["method"]](job)
        np.ascontiguousarray(x, np.float64).tofile(job["samples"])
        out = dict(wall=wall, in_bounds=bool(np.all(x >= job["a"] - 1e-6)), **extra)
    Path(sys.argv[2]).write_text(json.dumps(out))
