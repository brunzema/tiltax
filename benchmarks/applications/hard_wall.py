"""Gaussian fields above a hard wall: exact samples of random walks and free fields conditioned to stay positive.

1-d. A Gaussian random walk bridge of N = n + 1 unit-variance steps from 0 to 0, conditioned on S_k > 0 at its n
interior points, is the truncated normal N(0, Q^-1) on the positive orthant, with Q the path Laplacian (covariance
min(i, j)(N - max(i, j)) / N). As N grows, S_{sN} / sqrt(N) converges to the Brownian excursion, whose mean is
E[e_s] = 2 sqrt(2 s (1 - s) / pi). Because positivity is imposed only at the grid points, the walk sits below the
rescaled excursion by a constant: sqrt(N) E[e_s] - E[S_{sN}] -> beta = -zeta(1/2) / sqrt(2 pi) = 0.5826, the
discretization correction of Siegmund and of Asmussen, Glynn and Pitman (1995). Exact iid samples should show it.

2-d. The lattice Gaussian free field on an L x L grid with zero boundary (precision: the discrete Laplacian, 4 on the
diagonal) conditioned on h_x >= 0 everywhere: a membrane above a hard wall. The probability of the event is tiny
(about 1e-33 at L = 32), exact samples come from tiltax, and the conditioned field is pushed away from the wall
(entropic repulsion). Where accept-reject gets too slow, mean heights come from `expectation` (importance weights).

    python -m benchmarks.applications.hard_wall
"""

import time

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from benchmarks.common import save, timed
from tiltax import TruncatedMVN

BETA = 0.5825971579390106  # -zeta(1/2) / sqrt(2 pi)


def bridge_cov(n):
    i = np.arange(1, n + 1)
    N = n + 1
    return np.minimum.outer(i, i) * (N - np.maximum.outer(i, i)) / N


def gff_cov(L):
    T = 2 * np.eye(L) - np.eye(L, k=1) - np.eye(L, k=-1)
    return np.linalg.inv(np.kron(T, np.eye(L)) + np.kron(np.eye(L), T))


def positive(cov, **kw):
    d = len(cov)
    return TruncatedMVN.create(np.zeros(d), cov, np.zeros(d), np.full(d, np.inf), **kw)


def sample_exact(t, key, n):
    """Exact draws in float32 with rounds sized from the QMC acceptance estimate; returns draws, info, acceptance."""
    log_p, rel_err = t.log_normalizer(jax.random.key(1), 16_384)
    acceptance = float(jnp.exp(log_p - t.log_bound))
    d = t.dim
    batch = int(min(max(1, 2**26 // d), max(n, np.ceil(1.25 * n / acceptance))))
    x, info = t.astype(jnp.float32).sample(key, n, batch_size=batch, max_rounds=100_000, return_info=True)
    return np.asarray(x, np.float64), info, float(log_p), float(rel_err), acceptance


def one_dim(records, extra, sizes=(100, 300, 1000), n=1_000_000):
    profiles = {}
    for m in sizes:
        t0 = time.perf_counter()
        t = positive(bridge_cov(m), pilot=0)
        x, info, log_p, rel_err, acc = jax.block_until_ready(sample_exact(t, jax.random.key(0), n))
        wall = time.perf_counter() - t0
        N = m + 1
        s = np.arange(1, m + 1) / N
        theory = np.sqrt(N) * 2 * np.sqrt(2 * s * (1 - s) / np.pi)
        mean, se = x.mean(0), x.std(0) / np.sqrt(n)
        gap = theory - mean
        mid = (s > 0.2) & (s < 0.8)
        # The error of the gap averaged over the middle of the path: positions are strongly correlated, so it comes
        # from the per-draw path averages, not from the pointwise errors.
        path_avg = x[:, mid].mean(1)
        records.append(dict(part="1d", n=m, draws=n, time=wall, log_p=log_p, log_p_rel_err=rel_err, acceptance=acc,
                            num_accepted=int(info["num_accepted"]),
                            gap_mid_mean=float(theory[mid].mean() - path_avg.mean()),
                            gap_mid_se=float(path_avg.std() / np.sqrt(n)), beta=BETA))
        print(records[-1], flush=True)
        keep = np.unique(np.linspace(0, m - 1, 200).astype(int))
        profiles[str(m)] = dict(s=s[keep].tolist(), mean=(mean[keep] / np.sqrt(N)).tolist(), gap=gap[keep].tolist(),
                                gap_se=se[keep].tolist())
    extra["profiles_1d"] = profiles


def two_dim(records, extra, sizes=(8, 12, 16, 20, 24, 28, 32), weighted_sizes=(36, 40, 48), n=2000):
    surfaces = {}
    for L in sizes:
        cov = gff_cov(L)
        t0 = time.perf_counter()
        t = positive(cov, pilot=0)
        x, info, log_p, rel_err, acc = jax.block_until_ready(sample_exact(t, jax.random.key(0), n))
        wall = time.perf_counter() - t0
        h = x.reshape(n, L, L)
        c = (L - 1) // 2
        free_sd = float(np.sqrt(cov.reshape(L, L, L, L)[c, c, c, c]))
        records.append(dict(part="2d", L=L, d=L * L, draws=n, time=wall, log_p=log_p, log_p_rel_err=rel_err,
                            acceptance=acc, num_accepted=int(info["num_accepted"]),
                            complete=int(info["num_accepted"]) >= n,
                            center_mean=float(h[:, c, c].mean()), center_se=float(h[:, c, c].std() / np.sqrt(n)),
                            mean_height=float(h.mean()), free_center_sd=free_sd))
        print(records[-1], flush=True)
        if L in (16, 32):
            free = np.asarray(jax.random.multivariate_normal(jax.random.key(2), jnp.zeros(L * L), jnp.asarray(cov)))
            surfaces[str(L)] = dict(conditioned=h[0].tolist(), free=free.reshape(L, L).tolist(),
                                    mean=h.mean(0).tolist())
    # Larger fields: mean heights without accept-reject, by importance weighting (`expectation`).
    for L in sizes[-1:] + tuple(weighted_sizes):
        cov = gff_cov(L)
        c = (L - 1) // 2
        t = positive(cov, pilot=0)
        f = lambda z, L=L, c=c: jnp.stack([z[c * L + c], jnp.mean(z)])
        wall, (est, se, info) = timed(lambda: t.expectation(jax.random.key(3), f, 2**18, return_info=True))
        log_p, rel_err = t.log_normalizer(jax.random.key(4), 16_384)
        records.append(dict(part="2d-weighted", L=L, d=L * L, proposals=2**18, time=wall,
                            center_mean=float(est[0]), center_se=float(se[0]), mean_height=float(est[1]),
                            mean_height_se=float(se[1]), ess=float(info["effective_sample_size"]),
                            log_p=float(log_p), log_p_rel_err=float(rel_err),
                            acceptance=float(jnp.exp(log_p - t.log_bound)),
                            free_center_sd=float(np.sqrt(cov.reshape(L, L, L, L)[c, c, c, c]))))
        print(records[-1], flush=True)
    extra["surfaces_2d"] = surfaces


if __name__ == "__main__":
    import json
    import sys

    from benchmarks.common import RESULTS

    # `python app_hard_wall.py 1d` reruns only the 1-d part and keeps the 2-d records of the last run.
    parts = sys.argv[1:] or ["1d", "2d"]
    path = RESULTS / "app_hard_wall.json"
    old = json.loads(path.read_text()) if path.exists() else dict(records=[], meta=dict(extra={}))
    records = [r for r in old["records"] if r["part"].split("-")[0] not in parts]
    extra = {k: v for k, v in old["meta"].get("extra", {}).items() if not k.endswith(tuple(f"_{p}" for p in parts))}
    if "1d" in parts:
        one_dim(records, extra)
    if "2d" in parts:
        two_dim(records, extra)
    save("app_hard_wall", records, extra=extra, beta=BETA)
