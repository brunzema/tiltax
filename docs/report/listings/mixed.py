import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from tiltax import TruncatedMVN

# GP prior on a grid: RBF kernel plus 1e-6 jitter
d = 200
s = jnp.linspace(0.0, 1.0, d)
K = jnp.exp(-0.5 * (s[:, None] - s) ** 2 / 0.1**2)
K = K + 1e-6 * jnp.eye(d)
args = (jnp.zeros(d), K, jnp.ones(d), jnp.full(d, jnp.inf))

# float32 setup: the factorization breaks down
try:
    TruncatedMVN.create(*(a.astype(jnp.float32) for a in args))
except ValueError as e:  # NotPositiveDefiniteError
    print(str(e).split(":")[0])

# float64 setup, float32 sampling
t64 = TruncatedMVN.create(*args)
t32 = t64.astype(jnp.float32)
f = t32.sample(jax.random.key(0), 100_000)
print(bool(t64.converged), f"{t64.log_bound:.4f}")
print(f.shape, f.dtype, f"{f.min():.4f}")
