"""Bayesian probit regression: exact iid posterior samples vs. the Albert-Chib Gibbs sampler.

With prior beta ~ N(0, nu^2 I) and latent utilities z = X beta + eps, eps ~ N(0, I), the posterior of beta given y is
the law of beta conditioned on (2y - 1) * z > 0 (Durante, 2019). With x = (beta, eps), that is a linear constraint
A x > 0 with A = [diag(2y - 1) X, I], so `LinearTruncatedMVN` gives exact iid posterior draws: an n_obs-dimensional
truncated normal, sampled by minimax tilting. Gibbs runs many chains in parallel on the same device.

    python -m benchmarks.applications.probit [--n-obs 100] [--p 200]
"""

import argparse
import time

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from benchmarks.common import ess, save
from tiltax import LinearTruncatedMVN, truncated_normal


def make_data(n_obs, p, seed=0):
    rng = np.random.default_rng(seed)
    corr = 0.5 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))  # AR(1)-correlated features
    X = rng.standard_normal((n_obs, p)) @ np.linalg.cholesky(corr).T
    beta = np.zeros(p)
    beta[:10] = rng.choice([-2.0, 2.0], 10)
    y = (X @ beta + rng.standard_normal(n_obs) > 0).astype(float)
    return X, y


def exact_posterior(X, y, nu2, key, num_samples):
    n_obs, p = X.shape
    A = np.hstack([(2 * y - 1)[:, None] * X, np.eye(n_obs)])
    cov = np.diag(np.r_[np.full(p, nu2), np.ones(n_obs)])
    t = LinearTruncatedMVN.create(np.zeros(p + n_obs), cov, A, np.zeros(n_obs), np.full(n_obs, np.inf))
    x, info = t.astype(jnp.float32).sample(key, num_samples, return_info=True)  # prepared in float64
    return x[:, :p].astype(jnp.float64), info


def gibbs(X, y, nu2, key, num_chains, num_iters):
    """Albert & Chib (1993) data augmentation, with `num_chains` chains run in parallel."""
    n_obs, p = X.shape
    X = jnp.asarray(X)
    V = jnp.linalg.inv(X.T @ X + jnp.eye(p) / nu2)
    L = jnp.linalg.cholesky(V)
    lower = jnp.where(y > 0, 0.0, -jnp.inf)
    upper = jnp.where(y > 0, jnp.inf, 0.0)

    def step(beta, key):
        kz, kb = jax.random.split(key)
        m = X @ beta
        z = m + truncated_normal(kz, lower - m, upper - m)
        beta = V @ (X.T @ z) + L @ jax.random.normal(kb, (p,))
        return beta, beta

    def chain(key):
        return jax.lax.scan(step, jnp.zeros(p), jax.random.split(key, num_iters))[1]

    return jax.vmap(chain)(jax.random.split(key, num_chains))  # (chains, iters, p)


def run(n_obs, p, nu2=25.0, num_samples=10_000, num_chains=100, num_iters=20_000, burn_in=5_000):
    X, y = make_data(n_obs, p)
    def sample(k):  # not jitted: `sample` then sizes its rounds from the concrete acceptance-rate estimate
        return exact_posterior(X, y, nu2, k, num_samples)
    gibbs_run = jax.jit(lambda k: gibbs(X, y, nu2, k, num_chains, num_iters))
    jax.block_until_ready(sample(jax.random.key(99)))  # compile
    jax.block_until_ready(gibbs_run(jax.random.key(99)))

    t0 = time.perf_counter()
    beta_iid, info = jax.block_until_ready(sample(jax.random.key(0)))
    t_iid = time.perf_counter() - t0
    t0 = time.perf_counter()
    draws = jax.block_until_ready(gibbs_run(jax.random.key(1)))
    t_gibbs = time.perf_counter() - t0

    beta_iid = np.asarray(beta_iid)
    draws = np.asarray(draws)[:, burn_in:]
    ess_gibbs = np.array([ess(draws[:, :, j]) for j in range(p)])
    pooled = draws.reshape(-1, p)
    se = np.sqrt(beta_iid.var(0) / num_samples + pooled.var(0) / ess_gibbs)
    z = (beta_iid.mean(0) - pooled.mean(0)) / se
    rec = dict(n_obs=n_obs, p=p, nu2=nu2, num_samples=num_samples, time_iid=t_iid,
               acceptance=float(info["acceptance_rate"]), num_accepted=int(info["num_accepted"]),
               rounds=int(info["rounds"]), num_chains=num_chains, num_iters=num_iters,
               burn_in=burn_in, time_gibbs=t_gibbs, ess_gibbs_min=float(ess_gibbs.min()),
               ess_gibbs_median=float(np.median(ess_gibbs)), ess_per_s_iid=num_samples / t_iid,
               ess_per_s_gibbs_min=float(ess_gibbs.min() / t_gibbs),
               ess_per_s_gibbs_median=float(np.median(ess_gibbs) / t_gibbs),
               max_abs_z_mean_diff=float(np.abs(z).max()))
    print(rec, flush=True)
    # A few lag autocorrelations of the slowest-mixing coordinate, for the figure.
    j = int(np.argmin(ess_gibbs))
    x = draws[:, :, j] - draws[:, :, j].mean()
    acf = [float(np.mean(x[:, : x.shape[1] - k] * x[:, k:]) / np.mean(x * x)) for k in range(0, 101)]
    return rec, dict(acf_worst=acf, posterior_mean_iid=beta_iid.mean(0)[:20].tolist(),
                     posterior_mean_gibbs=pooled.mean(0)[:20].tolist(), trace=draws[0, :500, j].tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", default="50x20,100x50,100x200,200x400")
    args = parser.parse_args()
    records, extras = [], []
    for cfg in args.configs.split(","):
        n_obs, p = map(int, cfg.split("x"))
        rec, extra = run(n_obs, p)
        records.append(rec)
        extras.append(extra)
    save("app_probit", records, extras=extras)
