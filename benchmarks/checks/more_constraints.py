"""More constraints than dimensions: how much the rejection step costs, with and without `reduce_constraints`.

GP posteriors on a grid of d points (8 noisy observations of a monotone function in [0, 1]), conditioned to be in
[0, 1] and non-decreasing: 3d - 1 one-sided bounds on 2d - 1 rows. `LinearTruncatedMVN` tilts on d of them and
rejects on the rest; `reduce_constraints` first drops the implied ones. Records the acceptance of the tilted part,
the pass rate of the rejection step and the time of the reduction (CPU, SciPy's HiGHS).

    python -m benchmarks.checks.more_constraints
"""

import time

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
from benchmarks.common import save
from tiltax import LinearTruncatedMVN, reduce_constraints


def gp_posterior(d, n_obs=8, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    g, xo = np.linspace(0, 1, d), rng.uniform(0, 1, n_obs)
    yo = 1 / (1 + np.exp(-12 * (xo - 0.5))) + noise * rng.standard_normal(n_obs)
    k = lambda a, b: 0.3 * np.exp(-0.5 * (a[:, None] - b[None]) ** 2 / 0.15**2)
    Koo, Kgo = k(xo, xo) + noise**2 * np.eye(n_obs), k(g, xo)
    return Kgo @ np.linalg.solve(Koo, yo), k(g, g) - Kgo @ np.linalg.solve(Koo, Kgo.T) + 1e-8 * np.eye(d)


if __name__ == "__main__":
    records = []
    for d in (20, 50, 100):
        mean, cov = gp_posterior(d)
        A = np.vstack([np.eye(d), np.diff(np.eye(d), axis=0)])
        lo, up = np.r_[np.zeros(d), np.zeros(d - 1)], np.r_[np.ones(d), np.full(d - 1, np.inf)]
        t0 = time.perf_counter()
        reduced = reduce_constraints(A, lo, up)
        t_reduce = time.perf_counter() - t0
        for name, (A_, lo_, up_) in (("all rows", (A, lo, up)), ("reduced", reduced)):
            t = LinearTruncatedMVN.create(mean, cov, A_, lo_, up_)
            _, info = t.sample(jax.random.key(0), 20_000, return_info=True)
            lp, _ = t.projected.log_normalizer(jax.random.key(1), 20_000)
            records.append(dict(d=d, constraints=name, rows=len(A_),
                                one_sided=int(np.isfinite(lo_).sum() + np.isfinite(up_).sum()),
                                rejection_rows=int(t.extra_A.shape[0]),
                                tilting_acceptance=float(np.exp(lp - t.projected.log_bound)),
                                extra_acceptance=float(info["extra_acceptance"]), time_reduce=t_reduce))
            print(records[-1], flush=True)
    save("check_more_constraints", records)
