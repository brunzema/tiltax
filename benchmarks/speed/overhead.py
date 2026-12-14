"""Overhead of sample()'s check for unaccepted rows (one device-to-host read of the accepted count): the same call
with return_info=True (no check) and without (check), at small and medium sizes where fixed costs show.

    python -m benchmarks.speed.overhead
"""

import jax
import jax.numpy as jnp

from benchmarks.common import median_time, orthant_problem, save
from tiltax import TruncatedMVN

if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    records = []
    for d, n in [(2, 10**4), (10, 10**2), (10, 10**4), (10, 10**6), (100, 10**4)]:
        t = TruncatedMVN.create(*orthant_problem(d)).astype(jnp.float32)
        key = jax.random.key(0)
        with_info = median_time(lambda: t.sample(key, n, return_info=True), reps=21)
        checked = median_time(lambda: t.sample(key, n), reps=21)
        records.append(dict(d=d, n=n, return_info=with_info, checked=checked, overhead=checked - with_info))
        print(records[-1], flush=True)
    save("sample_overhead", records)
