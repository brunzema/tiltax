import jax
import jax.numpy as jnp
from tiltax import (OrderTruncatedMVN, PolytopeTruncatedMVN,
                    TruncatedMVN, TruncatedUnion)

loc = jnp.array([0.3, -0.2])
cov = jnp.array([[1.0, 0.6], [0.6, 1.0]])
A = jnp.array([[1, 0], [0.5, 0.87], [-0.5, 0.87]])  # hexagon

dists = {
    "box": TruncatedMVN.create(loc, cov, [-0.5, 0], [1.5, 2]),
    "hexagon": PolytopeTruncatedMVN.create(loc, cov, A, -1, 1),
    "order": OrderTruncatedMVN.create(loc, cov, [[0, 1]], -2, 1),
    "outside": TruncatedUnion.outside(loc, cov, -1, 1),
}
k1, k2, k3 = jax.random.split(jax.random.key(0), 3)
for name, dist in dists.items():              # one interface:
    x = dist.sample(k1, 1000)                 # exact iid draws
    log_p, rel_err = dist.log_normalizer(k2)  # log P(X in set)
    m, _ = dist.expectation(k3, lambda z: z)  # E[X | X in set]
    print(f"{name:7} P = {jnp.exp(log_p):.4f} ± {rel_err:.0e}",
          f"  E[X] = ({m[0]:+.2f}, {m[1]:+.2f})")
