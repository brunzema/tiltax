import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from tiltax import TruncatedMixture

w = jnp.array([0.35, 0.3, 0.35])
locs = jnp.array([[-1.3, -1.6], [1.0, -0.4], [2.1, 1.5]])
covs = jnp.array([[[1.0, 0.9], [0.9, 1.0]],
                  [[0.25, -0.12], [-0.12, 0.5]],
                  [[0.4, -0.25], [-0.25, 0.4]]])
lower, upper = jnp.array([-0.5, -1.0]), jnp.array([2.0, 1.5])

mix = TruncatedMixture.create(w, locs, covs, lower, upper)
x, info = mix.sample(jax.random.key(0), 100_000,
                     return_info=True)
print(f"acceptance {info['acceptance_rate']:.3f}")
log_p, rel_err = mix.log_normalizer(jax.random.key(1))
print(f"P = {jnp.exp(log_p):.4f} ± {rel_err:.0e}")
print("log f:", mix.log_prob(x[:3], log_p).round(3))
_, _, info = mix.expectation(jax.random.key(2),
                             lambda z: z, return_info=True)
print("pi_k:", info["component_weights"].round(3))

# Student-t components, 4 degrees of freedom
tmix = TruncatedMixture.create(w, locs, covs, lower,
                               upper, df=4.0)
print(tmix.sample(jax.random.key(3), 5).shape)
