"""Batch MES against GIBBON on many random GP problems: is the gap of app_batch_mes.py systematic?

Each problem draws an objective from a GP prior on a dense grid (1-d: 512 points on [0, 2]; 2-d: 32 x 32 on [0, 1]^2),
observes it with noise at 4-12 random points, and builds greedy batches of up to eight candidates (1-d: 64 grid points;
2-d: a 10 x 10 subgrid) with the exact criterion and with GIBBON, both on the same 64 samples of f*. Every batch is
then scored by the exact criterion on an independent set of 256 samples of f*, so the exact greedy batch gets no
advantage from having been selected on the samples it is scored with.

    python -m benchmarks.applications.batch_mes_suite
"""

import time

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from benchmarks.applications.batch_mes import exact_gain, gibbon, max_value_samples
from benchmarks.common import save

NOISE = 0.05


def se_kernel(A, B, ell):
    d2 = np.sum((A[:, None] - B[None]) ** 2, axis=-1)
    return np.exp(-0.5 * d2 / ell**2)


def problem(dim, seed):
    rng = np.random.default_rng(seed)
    if dim == 1:
        dense = np.linspace(0, 2, 512)[:, None]
        cand = np.arange(0, 512, 8)                                    # 64 candidates
        ell = rng.uniform(0.15, 0.35)
    else:
        g = np.linspace(0, 1, 32)
        dense = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
        sub = np.arange(1, 32, 3)                                      # 11 -> take 10
        cand = (sub[:10, None] * 32 + sub[None, :10]).ravel()          # 100 candidates
        ell = rng.uniform(0.15, 0.3)
    K = se_kernel(dense, dense, ell) + 1e-8 * np.eye(len(dense))
    f = np.linalg.cholesky(K) @ rng.standard_normal(len(dense))
    obs = rng.choice(len(dense), rng.integers(4, 13), replace=False)
    y = f[obs] + NOISE * rng.standard_normal(len(obs))
    Koo = K[np.ix_(obs, obs)] + NOISE**2 * np.eye(len(obs))
    Kdo = K[:, obs]
    mean = Kdo @ np.linalg.solve(Koo, y)
    cov = K - Kdo @ np.linalg.solve(Koo, Kdo.T)
    cov = 0.5 * (cov + cov.T) + 1e-8 * np.eye(len(dense))
    return dict(ell=ell, num_obs=len(obs), dense_mean=mean, dense_cov=cov, cand=cand)


def run(dims=(1, 2), per_dim=10, q_max=8, num_fstar=64, num_fstar_eval=256):
    records = []
    for dim in dims:
        for seed in range(per_dim):
            pr = problem(dim, 1000 * dim + seed)
            dm, dc = jnp.asarray(pr["dense_mean"]), jnp.asarray(pr["dense_cov"])
            c = pr["cand"]
            mean, cov = dm[c], dc[np.ix_(c, c)]
            N = len(c)
            fstars = max_value_samples(jax.random.key(seed), dm, dc, num_fstar)
            fstars_eval = max_value_samples(jax.random.key(10_000 + seed), dm, dc, num_fstar_eval)

            def exact_scores(idx, fs, key):
                keys = jax.random.split(key, idx.shape[0] * len(fs)).reshape(idx.shape[0], len(fs))

                def one(args):
                    b, ks = args
                    g, _ = jax.vmap(lambda f, k: exact_gain(mean[b], cov[b][:, b], f, k, NOISE**2))(fs, ks)
                    return jnp.mean(g), jnp.std(g) / jnp.sqrt(len(fs)), g

                return jax.lax.map(one, (idx, keys), batch_size=8)

            exact_jit = jax.jit(exact_scores)
            gibbon_jit = jax.jit(jax.vmap(lambda b: gibbon(mean[b], cov[b][:, b], fstars, NOISE**2)))
            t0 = time.perf_counter()
            batches = {}
            for name in ("exact", "gibbon"):
                batch = []
                for q in range(1, q_max + 1):
                    rest = [j for j in range(N) if j not in batch]
                    idx = jnp.asarray([batch + [j] for j in rest])
                    s = exact_jit(idx, fstars, jax.random.key(100 + q))[0] if name == "exact" else gibbon_jit(idx)
                    batch.append(rest[int(jnp.argmax(s))])
                batches[name] = batch
            t_select = time.perf_counter() - t0
            per_fstar = {}
            for name, batch in batches.items():
                gains, ses, per_fstar[name] = [], [], []
                for q in range(1, q_max + 1):  # every prefix of the batch, on the independent samples of f*
                    g, se, g_all = exact_jit(jnp.asarray([batch[:q]]), fstars_eval, jax.random.key(999))
                    gains.append(float(g[0]))
                    ses.append(float(se[0]))
                    per_fstar[name].append(np.asarray(g_all[0]))
                records.append(dict(dim=dim, seed=seed, method=name, lengthscale=pr["ell"], num_obs=pr["num_obs"],
                                    candidates=N, gains=gains, ses=ses, batch=[int(j) for j in batch],
                                    same_prefix=int(next((k for k in range(q_max) if batches["exact"][k] !=
                                                          batches["gibbon"][k]), q_max)),
                                    time_select_both=t_select))
            # Both batches are scored on the same samples of f*: the paired standard error of the difference.
            diff = [per_fstar["exact"][q] - per_fstar["gibbon"][q] for q in range(q_max)]
            for r in records[-2:]:
                r["paired_diff"] = [float(x.mean()) for x in diff]
                r["paired_se"] = [float(x.std(ddof=1) / np.sqrt(len(x))) for x in diff]
            e, g = records[-2]["gains"], records[-1]["gains"]
            print(f"dim {dim} seed {seed}: exact greedy {e[-1]:.3f}, GIBBON greedy {g[-1]:.3f} nats at q={q_max} "
                  f"(same first {records[-1]['same_prefix']} points; {t_select:.1f} s)", flush=True)
    return records


if __name__ == "__main__":
    save("app_batch_mes_suite", run())
