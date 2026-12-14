import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from tiltax import mvn_box_log_prob

d = 100
loc, cov = jnp.zeros(d), 0.5 * jnp.eye(d) + 0.5
inf = jnp.full(d, jnp.inf)
key = jax.random.key(0)

# Orthant P(X > 0) is exactly 1 / (d + 1) here.
log_p, rel_err = mvn_box_log_prob(key, loc, cov, jnp.zeros(d), inf)
print(f"(d+1) P = {jnp.exp(log_p) * (d + 1):.5f} ± {rel_err:.0e}")

# P(X > 3): far beyond plain Monte Carlo.
log_p, rel_err = mvn_box_log_prob(key, loc, cov, jnp.full(d, 3.0),
                                  inf, n=1_000_000)
print(f"log10 P = {log_p / jnp.log(10):.4f} ± {rel_err:.0e}")
