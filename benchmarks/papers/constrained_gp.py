"""Gaussian-process regression under inequality constraints at virtual points, sampled exactly with tiltax.

Constraints act on linear functionals of the GP at "virtual" locations v_j: the value f(v), a partial derivative
df/dx_i(v) (monotonicity), or a second derivative d2f/dx_i^2(v) (convexity), each bounded below and/or above
(Da Veiga & Marrel 2012; Riihimaeki & Vehtari 2010; Agrell 2019). Given noisy observations, the predictions and
the constrained functionals are jointly Gaussian; conditioning on lower <= L f(V) <= upper gives a truncated
normal whose dimension is the number of constraints, sampled with `LinearTruncatedMVN`. Cross-covariances of
derivatives come from automatic differentiation of the kernel, so any differentiable kernel works.
"""

from functools import partial

import jax
import jax.numpy as jnp

from tiltax import LinearTruncatedMVN


def rbf(x1, x2, lengthscale, variance):
    return variance * jnp.exp(-0.5 * jnp.sum(((x1 - x2) / lengthscale) ** 2))


def _functional(k, op, which):
    """Applies op = ("value",) | ("d", i) | ("dd", i) to argument `which` (0 or 1) of k(x1, x2)."""
    if op[0] == "value":
        return k
    i = op[1]

    def first(x1, x2):
        g = jax.grad(k, argnums=which)(x1, x2)
        return g[i]

    if op[0] == "d":
        return first
    if op[0] == "dd":
        def second(x1, x2):
            return jax.grad(first, argnums=which)(x1, x2)[i]
        return second
    raise ValueError(op)


def cross_cov(kernel, X1, ops1, X2, ops2):
    """Covariance between L1 f(X1) and L2 f(X2) for per-row operators ops1/ops2 (lists of tuples)."""
    blocks = []
    for op1 in sorted(set(ops1)):
        row = []
        for op2 in sorted(set(ops2)):
            k = _functional(_functional(kernel, op1, 0), op2, 1)
            row.append(jax.vmap(lambda a: jax.vmap(lambda b: k(a, b))(X2))(X1))
        blocks.append(row)
    # Assemble in the requested row/column order.
    keys1, keys2 = sorted(set(ops1)), sorted(set(ops2))
    out = jnp.zeros((len(ops1), len(ops2)))
    for a, op1 in enumerate(keys1):
        r = jnp.asarray([i for i, o in enumerate(ops1) if o == op1])
        for b, op2 in enumerate(keys2):
            c = jnp.asarray([j for j, o in enumerate(ops2) if o == op2])
            out = out.at[jnp.ix_(r, c)].set(blocks[a][b][jnp.ix_(r, c)])
    return out


def constrained_posterior(kernel, X, y, noise, X_test, V, ops, lower, upper, jitter=1e-8):
    """Posterior of f(X_test) given y = f(X) + noise and lower <= L f(V) <= upper, as a LinearTruncatedMVN.

    The random vector is (f(X_test), L f(V)); the constraints select its last len(V) entries. Returns the
    distribution and the dimension split (number of test points).
    """
    n_test = X_test.shape[0]
    Z = jnp.concatenate([X_test, V])
    zops = [("value",)] * n_test + list(ops)
    xops = [("value",)] * X.shape[0]
    K_xx = cross_cov(kernel, X, xops, X, xops) + noise**2 * jnp.eye(X.shape[0])
    K_zx = cross_cov(kernel, Z, zops, X, xops)
    K_zz = cross_cov(kernel, Z, zops, Z, zops)
    chol = jnp.linalg.cholesky(K_xx)
    gain = jax.scipy.linalg.cho_solve((chol, True), K_zx.T).T
    mean = gain @ y
    cov = K_zz - gain @ K_zx.T
    cov = 0.5 * (cov + cov.T) + jitter * jnp.eye(cov.shape[0])
    A = jnp.concatenate([jnp.zeros((len(ops), n_test)), jnp.eye(len(ops))], axis=1)
    return LinearTruncatedMVN.create(mean, cov, A, lower, upper), n_test


@partial(jax.jit, static_argnames=("n", "n_test"))
def sample_predictions(dist, key, n, n_test):
    return dist.sample(key, n)[:, :n_test]
