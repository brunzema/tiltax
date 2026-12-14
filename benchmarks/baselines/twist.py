"""The exponential twist of the quadratic form (Glasserman, Heidelberger & Shahabuddin 2000), for the left tail.

For Y ~ N(delta, I) and Q = sum_k lam_k Y_k^2, the twisted law g_theta(y) ~ phi(y - delta) exp(-theta Q / 2),
theta >= 0, has independent coordinates Y_k ~ N(delta_k / a_k, 1 / a_k), a_k = 1 + theta lam_k, and likelihood ratio
phi / g_theta = Z(theta) exp(theta Q / 2), log Z(theta) = sum_k [-log(a_k) / 2 - theta lam_k delta_k^2 / (2 a_k)]
(Z(theta) = E[exp(-theta Q / 2)]). GHS (2000) twist the delta-gamma form, Q with a linear part, for its right tail; with
the opposite sign of their parameter this is the same family for the left tail.

- Probability: the importance-sampling estimate P-hat = mean of 1{Q <= x} Z(theta) exp(theta Q / 2) over n iid
  proposals.
- Exact samples: on {Q <= x} the ratio is at most B(theta) = Z(theta) exp(theta x / 2), the Chernoff bound of P, so
  accepting a proposal inside with probability exp(theta (Q - x) / 2) gives exact draws; the acceptance rate is
  P / B(theta).
- theta minimizes log B(theta), the saddle point of the cumulant generating function: E_theta[Q] =
  sum_k lam_k (1 / a_k + delta_k^2 / a_k^2) = x, or theta = 0 where E[Q] <= x already (then the sampler is naive
  rejection). E_theta[Q] decreases in theta, so the root is found by bisection in log theta.

Rounds of the samplers are sized as in tiltax (`tiltax._engine.default_batch_size`) from a pilot estimate of the
acceptance rate from 256 proposals.
"""

import math
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from scipy.optimize import brentq

from tiltax._engine import default_batch_size

PILOT = 256


def _mean_q(theta, lam, delta):
    with np.errstate(over="ignore"):  # a = inf at the end of the bracket: E_theta[Q] = 0
        a = 1.0 + theta * lam
        return np.sum(lam * (1.0 / a + delta**2 / a**2))


def chernoff_theta(lam, delta, x):
    """theta >= 0 with E_theta[Q] = x (0 if E[Q] <= x)."""
    if _mean_q(0.0, lam, delta) <= x:
        return 0.0
    f = lambda u: math.log(_mean_q(math.exp(u), lam, delta)) - math.log(x)
    lo, hi = -60.0, 709.0
    return math.exp(brentq(f, lo, hi, xtol=1e-12, rtol=1e-14)) if f(lo) > 0 > f(hi) else math.exp(hi)


def log_z(theta, lam, delta):
    a = 1.0 + theta * lam
    return float(np.sum(-0.5 * np.log1p(theta * lam) - 0.5 * theta * lam * delta**2 / a))


def log_chernoff_bound(lam, delta, x):
    """(theta*, log B(theta*)): the twist and the log of the Chernoff bound P <= B, the accept-reject constant."""
    theta = chernoff_theta(lam, delta, x)
    return theta, log_z(theta, lam, delta) + 0.5 * theta * x


def estimate_numpy(lam, delta, x, n, rng):
    """(log P-hat, relative standard error, theta*) from n iid twisted proposals, in NumPy."""
    theta = chernoff_theta(lam, delta, x)
    a = 1.0 + theta * lam
    y = delta / a + rng.standard_normal((n, len(lam))) / np.sqrt(a)
    q = (y * y) @ lam
    log_w = np.where(q <= x, log_z(theta, lam, delta) + 0.5 * theta * q, -np.inf)
    m = np.max(log_w)
    if not np.isfinite(m):
        return -np.inf, np.nan, theta
    w = np.exp(log_w - m)
    mean = w.mean()
    return float(m + np.log(mean)), float(w.std(ddof=1) / (np.sqrt(n) * mean)), theta


def sample_numpy(lam, delta, x, to_x, center, m, rng):
    """m exact draws X = center + to_x Y, Y from N(delta, I) given Q <= x, by rejection from the twisted normal.

    Returns (X (m, d), number of proposals, number accepted among them)."""
    theta = chernoff_theta(lam, delta, x)
    a = 1.0 + theta * lam
    mean, sd, d = delta / a, 1.0 / np.sqrt(a), len(lam)

    def propose(size):
        y = mean + sd * rng.standard_normal((size, d))
        q = (y * y) @ lam
        return y[(q <= x) & (np.log(rng.random(size)) <= 0.5 * theta * (q - x))]

    n_pilot = len(propose(PILOT))
    size = default_batch_size(max(n_pilot, 1) / PILOT, m, d)
    out, got, proposed = [], 0, PILOT
    while got < m:
        y = propose(size)
        out.append(y)
        got += len(y)
        proposed += size
    return center + np.concatenate(out)[:m] @ to_x.T, proposed, got + n_pilot


@jax.jit
def chernoff_theta_jax(lam, delta, x):
    """As `chernoff_theta`, by 200 bisection steps in log theta (traceable)."""
    def mean_q(u):
        a = 1.0 + jnp.exp(u) * lam
        return jnp.sum(lam * (1.0 / a + delta**2 / a**2))

    def body(_, b):
        lo, hi = b
        mid = 0.5 * (lo + hi)
        big = mean_q(mid) > x
        return jnp.where(big, mid, lo), jnp.where(big, hi, mid)

    lo, hi = lax.fori_loop(0, 200, body, (jnp.asarray(-60.0, lam.dtype), jnp.asarray(800.0, lam.dtype)))
    return jnp.where(jnp.sum(lam * (1.0 + delta**2)) <= x, 0.0, jnp.exp(0.5 * (lo + hi)))


def _log_z_jax(theta, lam, delta):
    return jnp.sum(-0.5 * jnp.log1p(theta * lam) - 0.5 * theta * lam * delta**2 / (1.0 + theta * lam))


@partial(jax.jit, static_argnums=4)
def estimate_jax(key, lam, delta, x, n):
    """As `estimate_numpy`, jitted (any device, the dtype of lam): (log P-hat, relative standard error)."""
    theta = chernoff_theta_jax(lam, delta, x)
    a = 1.0 + theta * lam
    y = delta / a + jax.random.normal(key, (n, lam.shape[0]), lam.dtype) / jnp.sqrt(a)
    q = (y * y) @ lam
    log_w = jnp.where(q <= x, _log_z_jax(theta, lam, delta) + 0.5 * theta * q, -jnp.inf)
    m = jnp.max(log_w)
    m = jnp.where(jnp.isfinite(m), m, 0.0)
    w = jnp.exp(log_w - m)
    mean = jnp.mean(w)
    return m + jnp.log(mean), jnp.std(w, ddof=1) / (jnp.sqrt(n) * mean)


@partial(jax.jit, static_argnames=("size", "m"))
def _round(key, buf, got, mean, sd, lam, x, theta, *, size, m):
    k1, k2 = jax.random.split(key)
    y = mean + sd * jax.random.normal(k1, (size, lam.shape[0]), lam.dtype)
    q = (y * y) @ lam
    ok = (q <= x) & (jnp.log(jax.random.uniform(k2, (size,), lam.dtype)) <= 0.5 * theta * (q - x))
    idx = jnp.nonzero(ok, size=m, fill_value=0)[0]  # the first m accepted rows (and padding)
    buf = lax.dynamic_update_slice(buf, y[idx], (got, 0))  # buf has 2m rows, got < m
    return buf, got + jnp.minimum(jnp.sum(ok), m), jnp.sum(ok)


def sample_jax(key, lam, delta, x, to_x, center, m):
    """As `sample_numpy`, in JAX on the default device; the rounds are driven from the host (one scalar read each).

    Returns (X (m, d), number of proposals, number accepted among them)."""
    theta = chernoff_theta_jax(lam, delta, x)
    a = 1.0 + theta * lam
    mean, sd, d = delta / a, 1.0 / jnp.sqrt(a), lam.shape[0]
    keys = iter(jax.random.split(key, 10_000))
    buf = jnp.zeros((2 * m, d), lam.dtype)
    n_pilot = int(_round(next(keys), buf, 0, mean, sd, lam, x, theta, size=PILOT, m=PILOT)[2])
    size = default_batch_size(max(n_pilot, 1) / PILOT, m, d)
    got, proposed, accepted = jnp.asarray(0), PILOT, n_pilot
    while int(got) < m:
        buf, got, k = _round(next(keys), buf, got, mean, sd, lam, x, theta, size=size, m=m)
        proposed += size
        accepted += int(k)
    return center + buf[:m] @ to_x.T, proposed, accepted
