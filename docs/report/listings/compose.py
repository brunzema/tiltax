import jax
import jax.numpy as jnp
from tiltax import mvn_box_log_prob

X = jnp.linspace(-3.0, 3.0, 40)               # inputs
y = jnp.sign(jnp.sin(2.0 * X) + 0.3)          # labels in {-1, 1}

@jax.jit
@jax.vmap
@jax.value_and_grad
def log_evidence(log_ell):                    # log p(y | ell), probit
    K = jnp.exp(-0.5 * (X[:, None] - X) ** 2 / jnp.exp(2 * log_ell))
    cov = (K + jnp.eye(40)) * y[:, None] * y  # Z = y (f + eps)
    key = jax.random.key(0)                   # common random numbers
    return mvn_box_log_prob(key, jnp.zeros(40), cov, 0.0, jnp.inf)[0]

ells = jnp.array([0.1, 0.3, 1.0, 3.0])
val, slope = log_evidence(jnp.log(ells))      # 4 problems, 1 call
for e, v, g in zip(ells, val, slope):
    print(f"ell = {e:.1f}   log p(y) = {v:7.3f}   slope {g:+6.3f}")
