import jax
import jax.numpy as jnp
from tiltax import truncated_normal

key, n = jax.random.key(0), (100_000,)
for a, b in [(-12, -11), (8, 9), (25, jnp.inf)]:
    old = jax.random.truncated_normal(key, a, b, n).mean()
    new = truncated_normal(key, a, b, n).mean()
    print(f"{a:>4}{b:>5}{old:8.4g}{new:8.4g}")
