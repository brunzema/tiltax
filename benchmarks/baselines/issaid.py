"""Ben Issaid, Alouini & Tempone's (2021) importance sampler for the left tail of positive Gaussian quadratic forms.

    P = P(Q <= x),  Q = sum_i lam_i (Z_i + delta_i)^2,  Z ~ N(0, I),  lam_i > 0.

Their proposal (eqs. 16-18 of arXiv:2009.03677v1, the only arXiv version) draws Z_i ~ N(-delta_i, sigma_i^2) with
sigma_i^2 = x / (N lam_i), N the number of positive lam_i (their Remark 1: zero eigenvalues are dropped). Then
Y_i = Z_i + delta_i ~ N(0, sigma_i^2) is centred at the centre of the ellipsoid, and E*[Q] = x (their eq. 17 with
sigma_i^2 = theta x / lam_i, theta = 1/N). The estimator (eq. 12) is the average of 1{Q <= x} L(Z) over M iid
proposals, L = prod_i phi(Z_i) / f*_i(Z_i) = prod_i sigma_i exp((Y_i / sigma_i)^2 / 2 - Z_i^2 / 2) (eq. 20).

Differences from the paper, none of which changes the estimator: L is computed in log space (the paper does not say how
it evaluates L; in log space probabilities far below the floating-point range of L stay representable), the error bar
is the plain relative standard error s / (sqrt(M) mean) (the paper's eq. 15 scales it by C = 1.96 for a 95% interval),
and the input is the reduced form (lam, delta) for a general centre c, delta = V^T R^-1 (loc - c), where the paper has
c = 0. The published version (IEEE Wireless Commun. Lett. 10(3), 2021) was not available to us; this follows the arXiv
text.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


def estimate_numpy(lam, delta, x, n, rng):
    """(log P-hat, relative standard error) from n iid proposals, in NumPy (vectorized as MATLAB code would be).

    Args:
        lam: (N,) eigenvalues; those <= 0 are dropped (Remark 1).
        delta: (N,) offsets of the quadratic form.
        x: the threshold gamma_0 = r^2.
        n: the number of proposals M*.
        rng: a numpy Generator.

    Returns:
        log P-hat (-inf if no proposal falls into the ellipsoid) and the relative standard error (NaN then).
    """
    lam, delta = np.asarray(lam, float), np.asarray(delta, float)
    keep = lam > 0
    lam, delta = lam[keep], delta[keep]
    sigma = np.sqrt(x / (len(lam) * lam))  # eq. 18
    u = rng.standard_normal((n, len(lam)))  # Y_i / sigma_i
    y = sigma * u
    z = y - delta
    log_w = np.sum(np.log(sigma)) + 0.5 * np.sum(u * u - z * z, axis=1)  # log L, eq. 20
    log_w = np.where((y * y) @ lam <= x, log_w, -np.inf)
    m = np.max(log_w)
    if not np.isfinite(m):
        return -np.inf, np.nan
    w = np.exp(log_w - m)
    mean = w.mean()
    return float(m + np.log(mean)), float(w.std(ddof=1) / (np.sqrt(n) * mean))


@partial(jax.jit, static_argnums=4)
def estimate_jax(key, lam, delta, x, n):
    """As `estimate_numpy`, jitted in JAX (any device, the dtype of lam).

    Eigenvalues below 16 d eps times the largest count as zero and are dropped (masked), as in tiltax's reduction.
    """
    d = lam.shape[0]
    keep = lam > 16 * d * jnp.finfo(lam.dtype).eps * jnp.max(lam)
    sigma = jnp.where(keep, jnp.sqrt(x / (jnp.sum(keep) * jnp.where(keep, lam, 1.0))), 1.0)
    u = jax.random.normal(key, (n, d), lam.dtype)
    y = sigma * u
    z = y - delta
    log_w = jnp.sum(jnp.where(keep, jnp.log(sigma) + 0.5 * (u * u - z * z), 0.0), axis=1)
    log_w = jnp.where(jnp.sum(jnp.where(keep, lam * y * y, 0.0), axis=1) <= x, log_w, -jnp.inf)
    m = jnp.max(log_w)
    m = jnp.where(jnp.isfinite(m), m, 0.0)  # no proposal inside: log P-hat = -inf, error NaN
    w = jnp.exp(log_w - m)
    mean = jnp.mean(w)
    return m + jnp.log(mean), jnp.std(w, ddof=1) / (jnp.sqrt(n) * mean)
