import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from tiltax import mvn_box_log_prob
from tiltax.models import (censored_log_likelihood,
                           multinomial_probit_constraints)

# multinomial probit: P(choice = argmax U), U ~ N(v, S)
v = jnp.array([0.5, 0.2, 0.0, 0.0])
S = jnp.eye(4).at[2, 3].set(0.9).at[3, 2].set(0.9)
def log_p(choice, key):  # the choice may be traced
    A, lo, up = multinomial_probit_constraints(choice, 4)
    return mvn_box_log_prob(key, A @ v, A @ S @ A.T, lo, up)
keys = jax.random.split(jax.random.key(0), 4)
lp, _ = jax.vmap(log_p)(jnp.arange(4), keys)
print("P(choice)", jnp.exp(lp).round(4))

# censored t_df: y_0, y_1 observed, y_2, y_3 below 0
t = jnp.arange(4)
shape = 0.7 ** jnp.abs(t[:, None] - t[None, :])
y = jnp.array([0.4, 1.1, jnp.nan, jnp.nan])
obs = jnp.array([True, True, False, False])
def log_lik(df):
    return censored_log_likelihood(jax.random.key(1),
        jnp.zeros(4), shape, y, -jnp.inf, 0.0, obs, df=df)[0]
val, grad = jax.value_and_grad(log_lik)(4.0)
print(f"log L = {val:.4f}, d log L / d df = {grad:.4f}")
