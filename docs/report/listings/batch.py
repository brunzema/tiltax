import jax
import jax.numpy as jnp
from tiltax import TruncatedMVN

B, d = 1000, 10                                   # 1000 problems
locs = jax.random.normal(jax.random.key(0), (B, d))
cov = 0.5 * jnp.eye(d) + 0.5
create_all = jax.vmap(TruncatedMVN.create, in_axes=(0, None, None, None))
batch = create_all(locs, cov, 0.0, jnp.inf)       # one pytree, axis B

keys = jax.random.split(jax.random.key(1), B)
x = jax.jit(jax.vmap(lambda t, k: t.sample(k, 100)))(batch, keys)
log_p, rel_err = jax.vmap(lambda t, k: t.log_normalizer(k))(batch, keys)
print(x.shape, log_p.shape, f"max rel. err. {rel_err.max():.0e}")
