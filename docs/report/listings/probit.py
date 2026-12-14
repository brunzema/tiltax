import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from tiltax import LinearTruncatedMVN

n_obs, p, nu2 = 100, 5, 25.0
kx, ke = jax.random.split(jax.random.key(42))
X = jax.random.normal(kx, (n_obs, p))
y = X @ jnp.ones(p) + jax.random.normal(ke, (n_obs,)) > 0
s = 2.0 * y - 1.0

# (beta, eps) ~ N(0, diag(nu2 I, I)), s*(X beta+eps) > 0
A = jnp.hstack([s[:, None] * X, jnp.eye(n_obs)])
cov = jnp.diag(jnp.r_[jnp.full(p, nu2), jnp.ones(n_obs)])
post = LinearTruncatedMVN.create(
    jnp.zeros(p + n_obs), cov, A,
    jnp.zeros(n_obs), jnp.full(n_obs, jnp.inf))

print(f"acceptance {post.acceptance_rate:.2g}")
beta = post.sample(jax.random.key(0), 10_000)[:, :p]
print("mean", beta.mean(0).round(2))
print("sd  ", beta.std(0).round(2))
log_evidence, rel_err = post.log_normalizer(jax.random.key(1))
print(f"log p(y) = {log_evidence:.3f} ± {rel_err:.0e}")
