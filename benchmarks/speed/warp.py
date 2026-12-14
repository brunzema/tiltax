"""Checks the Warp walk against the JAX walk on identical uniforms and times both (GPU only).

    python -m benchmarks.speed.warp
"""

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from benchmarks.common import median_time, save
from tiltax import TruncatedMVN
from tiltax._univariate import open_uniforms as uniforms
from tiltax._walk import tilted_walk

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    records = []
    for d in [5, 10, 32, 50, 100, 200, 500, 1000]:
        A = rng.standard_normal((d, d)) / np.sqrt(d)
        cov = 0.5 * np.eye(d) + 0.5 if d > 50 else A @ A.T + 0.3 * np.eye(d)
        lower = np.where(rng.random(d) < 0.5, 1.0, -0.5)
        t = TruncatedMVN.create(np.zeros(d), cov, lower, np.full(d, np.inf)).astype(jnp.float32)
        for n in [10**4, 10**6]:
            if d * n > 2 * 10**8:
                continue
            v = uniforms(jax.random.key(0), (d, n), jnp.float32)
            with jax.default_matmul_precision("highest"):
                walks = {b: jax.jit(lambda v, b=b: tilted_walk(t.factor, t.scaled_lower, t.scaled_upper, t.tilt, v,
                                                               backend=b)) for b in ("jax", "warp")}
                (Zj, wj), (Zw, ww) = walks["jax"](v), walks["warp"](v)
                times = {b: median_time(lambda f=f: f(v)) for b, f in walks.items()}
            dz, dw = np.abs(np.asarray(Zw) - np.asarray(Zj)), np.abs(np.asarray(ww) - np.asarray(wj))
            records.append(dict(d=d, n=n, median_abs_dz=float(np.median(dz)), q99_abs_dz=float(np.quantile(dz, 0.99)),
                                median_abs_dlogw=float(np.median(dw)), jax=times["jax"], warp=times["warp"]))
            print(records[-1], flush=True)
    save("warp_check", records)
