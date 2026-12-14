import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from tiltax import UnifiedSkewNormal

n_obs, p, nu2 = 100, 5, 25.0
kx, ke = jax.random.split(jax.random.key(42))
X = jax.random.normal(kx, (n_obs, p))
y = X @ jnp.ones(p) + jax.random.normal(ke, (n_obs,)) > 0
Xs = (2.0 * y - 1.0)[:, None] * X

# beta | y ~ SUN(0, Om, Delta, 0, Gamma), Durante (2019)
Om = nu2 * jnp.eye(p)
post = UnifiedSkewNormal.create(
    jnp.zeros(p), Om, Om @ Xs.T / jnp.sqrt(nu2),
    jnp.zeros(n_obs), Xs @ Om @ Xs.T + jnp.eye(n_obs))

beta = post.sample(jax.random.key(0), 10_000)
print("mean", beta.mean(0).round(2))
log_evidence, rel_err = post.log_normalizer(jax.random.key(1))
print(f"log p(y) = {log_evidence:.3f} ± {rel_err:.0e}")
