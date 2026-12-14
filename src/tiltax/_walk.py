# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""The tilted sequential proposal: uniforms in, proposals and their log likelihood ratios out.

Row k of a proposal is z_k = mu_k + T_k with T_k ~ N(0, 1) truncated to [l_k - c_k - mu_k, u_k - c_k - mu_k], where
c_k = L[k, :k] @ z[:k]. Every draw is an exact inverse CDF, so a proposal is a fixed function of its uniforms, which
gives static shapes, reproducible batches and quasi-Monte Carlo.
"""

import math
from functools import cache

import jax.numpy as jnp
import numpy as np
from jax import lax

from tiltax._univariate import scale_bound, truncated_normal_icdf

# Up to this dimension the walk is one sequential scan; above, it runs in blocks of BLOCK_SIZE rows (chosen on an RTX
# 5090; see benchmarks/speed/ablations.py).
SEQUENTIAL_UP_TO = 48
BLOCK_SIZE = 16
# From this many proposals on, a float64 walk on an even number of them takes one more (see `tilted_walk`).
ODD_FROM = 2**18


def default_block_size(d):
    return d if d <= SEQUENTIAL_UP_TO else BLOCK_SIZE


def _sequential_walk(L, lower, upper, tilt, v, offset, logw, scale, narrow):
    # Draws z_k ~ tilted N(mu_k, 1) truncated to the k-th conditional interval, one row at a time. `offset` holds
    # contributions to L @ z from earlier rows that are not in `L` (zero when L is the full factor); `scale` (n,), if
    # given, multiplies the bounds of every proposal (the radial variable of the Student-t).
    b, n = v.shape

    def step(carry, inp):
        Z, logw = carry
        k, Lk, ck, lk, uk, muk, vk = inp
        c = ck + Lk @ Z  # rows >= k of Z are still zero and Lk has zero diagonal
        if scale is not None:
            lk, uk = scale_bound(lk, scale), scale_bound(uk, scale)
        x, logm = truncated_normal_icdf(lk - muk - c, uk - muk - c, vk, narrow)
        z = muk + x
        return (Z.at[k].set(z), logw + logm + 0.5 * muk**2 - muk * z), None

    xs = (jnp.arange(b), L, offset, lower, upper, tilt, v)
    (Z, logw), _ = lax.scan(step, (jnp.zeros_like(v), logw), xs)
    return Z, logw


def tilted_walk(factor, lower, upper, tilt, v, *, scale=None, logw=None, block_size=None, backend="jax",
                narrow=True):
    """Maps uniforms v (d, n) to tilted proposals Z (d, n) and their log likelihood ratios psi(Z; mu) (n,).

    `factor` is the scaled Cholesky factor with zero diagonal, `lower`/`upper` the scaled bounds and `tilt` mu (all in
    the reordered coordinates). Row k needs L[k, :k] @ Z[:k], so a plain row-by-row walk re-reads all of Z d times. The
    blocked walk instead adds the contributions of all earlier blocks with one matrix product per block and walks row
    by row only within a block, which cuts memory traffic from O(d^2 n) to O(d^2 n / b + d b n). `narrow=False`
    (static) skips the inverse CDF's narrow-interval branches (see `truncated_normal_icdf`).
    """
    d, n = v.shape
    if logw is None:
        logw = jnp.zeros((n,), v.dtype)
    if backend == "warp":
        if scale is not None:
            raise NotImplementedError("The Warp backend supports the truncated normal only; use backend='jax'.")
        try:
            from tiltax import _warp
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError("backend='warp' needs NVIDIA Warp: pip install 'tiltax[warp]'.") from e

        Z, lw = _warp.tilted_walk(factor, lower, upper, tilt, v, block_size, narrow)
        return Z, logw + lw
    if backend != "jax":
        raise ValueError(f"Unknown backend {backend!r}; use 'jax' or 'warp'.")
    if n >= ODD_FROM and n % 2 == 0 and jnp.dtype(v.dtype).itemsize == 8:
        # XLA runs an elementwise GPU kernel with 4 (2) elements per thread when its size is a multiple of 4 (2) and
        # fills the device (on an H100 from between 2.5e5 and 3e5 elements, jaxlib 0.11). For the float64 inverse CDF
        # of one row that kernel is twice as slow on an H100 (register pressure, presumably). One extra proposal, of
        # uniforms 1/2 and dropped at the end, keeps the size odd; below ODD_FROM it would only cost the copies.
        scale = None if scale is None else jnp.pad(scale, (0, 1), constant_values=1.0)
        Z, logw = tilted_walk(factor, lower, upper, tilt, jnp.pad(v, ((0, 0), (0, 1)), constant_values=0.5),
                              scale=scale, logw=jnp.pad(logw, (0, 1)), block_size=block_size, narrow=narrow)
        return Z[:, :n], logw[:n]
    b = default_block_size(d) if block_size is None else min(block_size, d)
    if b >= d:
        return _sequential_walk(factor, lower, upper, tilt, v, jnp.zeros_like(v), logw, scale, narrow)

    # Pad to whole blocks with unconstrained dimensions that touch nothing else and add zero log weight.
    nb = -(-d // b)
    pad = nb * b - d
    L = jnp.pad(factor, ((0, pad), (0, pad)))
    lower = jnp.pad(lower, (0, pad), constant_values=-jnp.inf).reshape(nb, b)
    upper = jnp.pad(upper, (0, pad), constant_values=jnp.inf).reshape(nb, b)
    tilt = jnp.pad(tilt, (0, pad)).reshape(nb, b)
    v = jnp.pad(v, ((0, pad), (0, 0)), constant_values=0.5).reshape(nb, b, n)
    panels = L.reshape(nb, b, nb * b)
    blocks = jnp.arange(nb)
    diag = L.reshape(nb, b, nb, b)[blocks, :, blocks, :]

    def block_step(carry, inp):
        Z, logw = carry
        i, panel, Lii, lo, hi, mu, vi = inp
        offset = panel @ Z.reshape(nb * b, n)  # blocks >= i of Z are still zero
        Zi, logw = _sequential_walk(Lii, lo, hi, mu, vi, offset, logw, scale, narrow)
        return (Z.at[i].set(Zi), logw), None

    (Z, logw), _ = lax.scan(block_step, (jnp.zeros_like(v), logw), (blocks, panels, diag, lower, upper, tilt, v))
    return Z.reshape(nb * b, n)[:d], logw


def primes(k):
    """The first k primes, by a sieve of Eratosthenes."""
    limit = max(16, int(k * (math.log(k + 1) + math.log(math.log(k + 2)) + 2)))  # above the k-th prime
    sieve = np.ones(limit + 1, bool)
    sieve[:2] = False
    for p in range(2, math.isqrt(limit) + 1):
        if sieve[p]:
            sieve[p * p :: p] = False
    return np.flatnonzero(sieve)[:k].astype(np.float64)


@cache
def _lattice_generator(k):
    return np.floor(np.sqrt(primes(k)) % 1.0 * 2.0**32).astype(np.uint32)


def lattice_generator(k):
    """Richtmyer generator {sqrt(p_i)} of a rank-1 lattice in k dimensions, as 32-bit fixed-point fractions."""
    return jnp.asarray(_lattice_generator(k))


def lattice_uniforms(alpha, shift, start, count, dtype, pad=0):
    """Points start+1, ..., start+count of a randomly shifted Richtmyer lattice with the tent (baker's) transform.

    As in Botev's mvnprqmc. The points are generated in 32-bit fixed point: the generator is sqrt(p) mod 1 truncated to
    32 bits, and i times it modulo 1 is exact for every i < 2^32, in any float precision. `pad` rows of 1/2 are
    appended, for coordinates whose draws do not affect the weights.
    """
    i = start + jnp.arange(1, count + 1, dtype=jnp.uint32)
    pts = i[None, :] * alpha[:, None] + shift[:, None]  # wraps modulo 2^32
    u = jnp.abs(2.0 * (pts.astype(dtype) * 2.0**-32) - 1.0)
    # Exact 0 (e.g. a float32 coordinate that rounds to 1/2) and 1 would reach the inverse CDF; see open_uniforms.
    u = jnp.clip(u, 0.5 * float(jnp.finfo(dtype).eps), 1.0 - float(jnp.finfo(dtype).epsneg))
    if not pad:
        return u
    return jnp.concatenate([u, jnp.full((pad, count), 0.5, dtype)])
