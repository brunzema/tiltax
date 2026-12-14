import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from tiltax import OrderTruncatedMVN, PolytopeTruncatedMVN

t = jnp.linspace(0, 1, 50)                           # grid, d = 50
s, y = jnp.array([.1, .3, .5, .7, .9]), jnp.array([.3, .1, .2, .4, .9])
def gp(ell):                                         # GP posterior on t
    k = lambda a, b: jnp.exp(-0.5 * (a[:, None] - b) ** 2 / ell**2)
    G = jnp.linalg.solve(k(s, s) + 0.01 * jnp.eye(5), k(s, t)).T
    return G @ y, k(t, t) - G @ k(s, t) + 1e-8 * jnp.eye(50)

chain = [(i, i + 1) for i in range(49)]              # f[i] <= f[i+1]
A = jnp.vstack([jnp.diff(jnp.eye(50), 2, axis=0), jnp.eye(50)])
up = jnp.r_[jnp.full(48, jnp.inf), jnp.ones(50)]     # convex, 0 <= f <= 1
inc = lambda ell: OrderTruncatedMVN.create(*gp(ell), chain, 0.0, 1.0)
cvx = PolytopeTruncatedMVN.create(*gp(0.3), A, 0.0, up)
for name, n, dist in [("increasing", 1, inc(0.3)), ("convex", 2, cvx)]:
    f = dist.sample(jax.random.key(0), 1000)         # exact iid draws
    log_p, rel_err = dist.log_normalizer(jax.random.key(1), 2**18)
    ok = (jnp.diff(f, n) >= 0).all() & (f >= 0).all() & (f <= 1).all()
    print(f"{name:10} P = {jnp.exp(log_p):.2e} ± {rel_err:.1%}",
          f" acceptance {jnp.exp(log_p - dist.log_bound):.2f}  {ok}")

log_p_of = lambda ell: inc(ell).log_normalizer(jax.random.key(1))[0]
v, g = jax.vmap(jax.value_and_grad(log_p_of))(jnp.array([0.2, 0.3, 0.5]))
print("log P", v.round(2), "  d/d ell", g.round(2))
