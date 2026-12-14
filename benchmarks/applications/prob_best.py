"""Probability that each candidate is the maximizer of a GP posterior: N orthant probabilities at once.

For f ~ N(m, K) over N candidates, P(f_i >= f_j for all j) = P(D_i f >= 0) with D_i f = (f_i - f_j)_{j != i}, an
(N - 1)-dimensional orthant probability. tiltax prepares and estimates all N of them in one vmapped call; the
baselines are counting argmax frequencies over posterior draws (Monte Carlo) and SciPy's Genz algorithm in a loop.

    python -m benchmarks.applications.prob_best
"""

import time

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import scipy.stats as st

from benchmarks.common import save
from tiltax import TruncatedMVN


def objective(x):
    return np.sin(3 * x) + 0.6 * np.cos(7 * x) - 0.3 * x


def gp_posterior(N, num_obs=7, lengthscale=0.25, noise=0.05, seed=1):
    rng = np.random.default_rng(seed)
    x_obs = rng.uniform(0, 2, num_obs)
    y_obs = objective(x_obs) + noise * rng.standard_normal(num_obs)
    x = np.linspace(0, 2, N)

    def k(a, b):
        return np.exp(-0.5 * (a[:, None] - b[None]) ** 2 / lengthscale**2)

    K_oo = k(x_obs, x_obs) + noise**2 * np.eye(num_obs)
    K_xo = k(x, x_obs)
    mean = K_xo @ np.linalg.solve(K_oo, y_obs)
    cov = k(x, x) - K_xo @ np.linalg.solve(K_oo, K_xo.T) + 1e-6 * np.eye(N)
    return x, mean, cov, x_obs, y_obs


def difference_problems(mean, cov):
    """Mean and covariance of (f_i - f_j)_{j != i} for every i: arrays (N, N-1) and (N, N-1, N-1)."""
    N = len(mean)
    D = np.stack([np.delete(np.eye(N)[i] - np.eye(N), i, axis=0) for i in range(N)])  # (N, N-1, N)
    return D @ mean, D @ cov @ D.transpose(0, 2, 1)


def tiltax_probs(means, covs, n, key):
    N, d = means.shape
    zeros, infs = jnp.zeros((N, d)), jnp.full((N, d), jnp.inf)
    t = jax.vmap(TruncatedMVN.create)(means, covs, zeros, infs)
    keys = jax.random.split(key, N)
    # All N problems at once up to N = 128; above that, batches of 32 keep N = 200 (199 dimensions, n points each)
    # within the 32 GB of an RTX 5090.
    return jax.lax.map(lambda a: a[0].log_normalizer(a[1], n), (t, keys), batch_size=N if N <= 128 else 32)


def run(N=100, n=20_000, mc_draws=10**7, genz_maxpts=10**5):
    x, mean, cov, x_obs, y_obs = gp_posterior(N)
    means, covs = difference_problems(mean, cov)

    f = jax.jit(lambda k: tiltax_probs(means, covs, n, k))
    t0 = time.perf_counter()
    jax.block_until_ready(f(jax.random.key(0)))
    compile_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    log_p, rel_err = jax.block_until_ready(f(jax.random.key(1)))
    t_tiltax = time.perf_counter() - t0
    p = np.exp(np.asarray(log_p))

    # Monte Carlo: argmax frequencies over posterior draws (on the same device, in chunks).
    chol = jnp.linalg.cholesky(jnp.asarray(cov))

    @jax.jit
    def counts(key):
        def body(c, k):
            fs = mean + jax.random.normal(k, (10**6, N)) @ chol.T
            return c + jnp.bincount(jnp.argmax(fs, axis=1), length=N), None
        return jax.lax.scan(body, jnp.zeros(N, jnp.int64), jax.random.split(key, mc_draws // 10**6))[0]

    jax.block_until_ready(counts(jax.random.key(2)))
    t0 = time.perf_counter()
    c = np.asarray(jax.block_until_ready(counts(jax.random.key(3))))
    t_mc = time.perf_counter() - t0
    p_mc = c / mc_draws

    # SciPy (Genz) on the 10 candidates with the largest probability and 10 in the tail, timed per call.
    order = np.argsort(-p)
    idx = np.r_[order[:10], order[-10:]]
    p_genz, t_genz = np.full(N, np.nan), []
    for i in idx:
        t0 = time.perf_counter()
        p_genz[i] = st.multivariate_normal.cdf(np.full(N - 1, np.inf), means[i], covs[i],
                                               lower_limit=np.zeros(N - 1), maxpts=genz_maxpts, rng=0,
                                               allow_singular=True)
        t_genz.append(time.perf_counter() - t0)
    rec = dict(N=N, n=n, time_tiltax=t_tiltax, compile_tiltax=compile_time - t_tiltax, sum_p=float(p.sum()),
               max_rel_err=float(np.max(np.asarray(rel_err))), mc_draws=mc_draws, time_mc=t_mc,
               genz_maxpts=genz_maxpts, time_genz_per_problem=float(np.mean(t_genz)),
               time_genz_all_extrapolated=float(np.mean(t_genz) * N),
               min_p=float(p.min()), num_p_below_mc_resolution=int(np.sum(p < 1.0 / mc_draws)))
    print(rec, flush=True)
    extra = dict(x=x.tolist(), mean=mean.tolist(), sd=np.sqrt(np.diag(cov)).tolist(), x_obs=x_obs.tolist(),
                 y_obs=y_obs.tolist(), p=p.tolist(), rel_err=np.asarray(rel_err).tolist(), p_mc=p_mc.tolist(),
                 p_genz=[None if np.isnan(v) else float(v) for v in p_genz])
    return rec, extra


if __name__ == "__main__":
    records, extras = [], []
    for N in [50, 100, 200]:
        rec, extra = run(N)
        records.append(rec)
        extras.append(extra)
    save("app_prob_best", records, extras=extras)
