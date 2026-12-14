import jax
import jax.numpy as jnp
from tiltax import TruncatedMVN

d = 100
loc, cov = jnp.zeros(d), 0.5 * jnp.eye(d) + 0.5   # equicorrelated
tmvn = TruncatedMVN.create(loc, cov, lower=0.0, upper=jnp.inf)

x = tmvn.sample(jax.random.key(0), 10_000)        # exact iid draws
log_p, rel_err = tmvn.log_normalizer(jax.random.key(1))
print(x.shape, bool((x >= 0).all()))
print(f"(d+1) P = {(d + 1) * jnp.exp(log_p):.4f} ± {rel_err:.0e}")

def log_p_of(shift):                              # log P(X + shift >= 0)
    t = TruncatedMVN.create(loc + shift, cov, 0.0, jnp.inf)
    return t.log_normalizer(jax.random.key(1))[0]

print(jax.vmap(jax.grad(log_p_of))(jnp.array([0.0, 1.0, 2.0])))
