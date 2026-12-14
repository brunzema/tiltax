"""Acceptance rates of random correlated box problems (common.random_problem) against the dimension: how fast the
bound of the sequential proposal loosens where no constraint rows are checked by rejection.

    python -m benchmarks.checks.random_acceptance   # writes benchmarks/results/random_acceptance.json
"""

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from benchmarks.common import random_problem, save
from tiltax import TruncatedMVN

DIMS, SEEDS, POINTS = (10, 50, 100, 200), 5, 2**16

if __name__ == "__main__":
    records = []
    for d in DIMS:
        for seed in range(SEEDS):
            mean, cov, lower, upper = random_problem(d, np.random.default_rng(seed))
            t = TruncatedMVN.create(mean, cov, lower, upper, pilot=0)
            log_p, rel_err = t.log_normalizer(jax.random.key(seed), POINTS)
            records.append(dict(d=d, seed=seed, log_p=float(log_p), rel_err=float(rel_err),
                                log_bound=float(t.log_bound), acceptance=float(np.exp(log_p - t.log_bound))))
            print(records[-1], flush=True)
    save("random_acceptance", records, points=POINTS)
