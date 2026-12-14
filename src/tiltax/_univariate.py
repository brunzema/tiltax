# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""Univariate building blocks: log-masses and an exact inverse-CDF sampler for N(0, 1) truncated to [l, u].

Botev's reference implementation samples the univariate truncated normals with accept-reject loops whose length
varies per element. That is awkward under `jit`/`vmap` and wasteful on GPUs, so here every draw is a fixed,
branch-free sequence of operations: the inverse CDF evaluated in log space (`ndtri_exp`), which stays exact far into
the tails where `jax.random.truncated_normal` saturates.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import erf, ndtr
from jax.scipy.special import log_ndtr as _jax_log_ndtr
from jax.typing import ArrayLike

_LOG_HALF = math.log(0.5)
_SQRT_HALF = math.sqrt(0.5)
_SQRT_2PI = math.sqrt(2.0 * math.pi)
_LOG_1M_EXP_M2 = math.log1p(-math.exp(-2.0))  # log(1 - e^-2)

# Cephes `ndtri` rational approximations (also used by jax.scipy.special.ndtri), highest degree first.
_P0 = (-5.99633501014107895267e1, 9.80010754185999661536e1, -5.66762857469070293439e1,
       1.39312609387279679503e1, -1.23916583867381258016e0)
_Q0 = (1.0, 1.95448858338141759834e0, 4.67627912898881538453e0, 8.63602421390890590575e1,
       -2.25462687854119370527e2, 2.00260212380060660359e2, -8.20372256168333339912e1,
       1.59056225126211695515e1, -1.18331621121330003142e0)
_P1 = (4.05544892305962419923e0, 3.15251094599893866154e1, 5.71628192246421288162e1,
       4.40805073893200834700e1, 1.46849561928858024014e1, 2.18663306850790267539e0,
       -1.40256079171354495875e-1, -3.50424626827848203418e-2, -8.57456785154685413611e-4)
_Q1 = (1.0, 1.57799883256466749731e1, 4.53907635128879210584e1, 4.13172038254672030440e1,
       1.50425385692907503408e1, 2.50464946208309415979e0, -1.42182922854787788574e-1,
       -3.80806407691578277194e-2, -9.33259480895457427372e-4)
_P2 = (3.23774891776946035970e0, 6.91522889068984211695e0, 3.93881025292474443415e0,
       1.33303460815807542389e0, 2.01485389549179081538e-1, 1.23716634817820021358e-2,
       3.01581553508235416007e-4, 2.65806974686737550832e-6, 6.23974539184983293730e-9)
_Q2 = (1.0, 6.02427039364742014255e0, 3.67983563856160859403e0, 1.37702099489081330271e0,
       2.16236993594496635890e-1, 1.34204006088543189037e-2, 3.28014464682127739104e-4,
       2.89247864745380683936e-6, 6.79019408009981274425e-9)


def log_ndtr(x):
    """log Phi(x); with six terms of the asymptotic series below -20 (JAX's default of three is accurate only to
    about 1e-11 relative there)."""
    return _jax_log_ndtr(x, series_order=6)


def _horner(coeffs, x):
    out = jnp.full_like(x, coeffs[0])
    for c in coeffs[1:]:
        out = out * x + c
    return out


def log1mexp(x):
    """Computes log(1 - exp(x)) for x <= 0 without cancellation (Maechler, 2012)."""
    return jnp.where(x > _LOG_HALF, jnp.log(-jnp.expm1(x)), jnp.log1p(-jnp.exp(x)))


def ndtri_exp(y):
    """Inverse of `log_ndtr`: returns x such that log(Phi(x)) = y, for y <= 0.

    Works directly on the log-probability, so it stays accurate when Phi(x) underflows (x far below -38 in float64 or
    -13 in float32). Mirrors `scipy.special.ndtri_exp`.
    """
    small = y <= -2.0  # Phi(x) <= e^-2: lower-tail rational approximation in z = sqrt(-2 log p)
    big = y > _LOG_1M_EXP_M2  # Phi(x) >= 1 - e^-2: same approximation applied to the upper tail
    central = ~(small | big)

    log_tail = jnp.where(big, jnp.log(-jnp.expm1(jnp.where(big, y, -1.0))), y)
    log_tail = jnp.where(central, -2.0, log_tail)
    z = jnp.sqrt(-2.0 * log_tail)
    iz = 1.0 / z
    correction = jnp.where(z >= 8.0, _horner(_P2, iz) / _horner(_Q2, iz), _horner(_P1, iz) / _horner(_Q1, iz))
    x_tail = z - jnp.log(z) / z - correction * iz

    w = jnp.exp(jnp.where(central, y, _LOG_HALF)) - 0.5
    ww = w * w
    x_central = _SQRT_2PI * (w + w * ww * _horner(_P0, ww) / _horner(_Q0, ww))

    x = jnp.where(small, -x_tail, jnp.where(big, x_tail, x_central))
    x = jnp.where(y == -jnp.inf, -jnp.inf, x)
    return jnp.where(y >= 0.0, jnp.inf, x)


def _flip_to_upper(l, u):
    # For u < 0 the interval sits in the lower tail; reflect it so the tail formulas only see a >= 0.
    flip = u < 0.0
    a = jnp.where(flip, -u, l)
    b = jnp.where(flip, -l, u)
    return flip, a, b


def _upper_tail_parts(a, b):
    # log Phic(a), log Phic(b) and log(1 - Phic(b)/Phic(a)); valid for a >= 0 and used only there. An infinite b
    # takes a finite stand-in, so its derivative under autodiff is 0 rather than 0/0.
    la = log_ndtr(-a)
    inf_b = jnp.isinf(b)
    lb = jnp.where(inf_b, -jnp.inf, log_ndtr(-jnp.where(inf_b, 0.0, b)))
    return la, lb, log1mexp(lb - la)


def _central_mass(a, b):
    # Phi(b) - Phi(a) for a < 0 < b: both erf terms are non-negative, so there is no cancellation.
    return 0.5 * (erf(-a * _SQRT_HALF) + erf(b * _SQRT_HALF))


def _central_inputs(tail, a, b):
    # Where the tail formulas are used, the central ones still run and get differentiated; give them a harmless
    # interval there, since Phi(b) - Phi(a) can round to 0 in the tail and its log would make the gradient NaN.
    return jnp.where(tail, -1.0, a), jnp.where(tail, 1.0, b)


def _narrow(l, u, power):
    # Intervals narrower than eps^power, where the formulas above lose relative precision (they resolve the mass only
    # to eps relative to the mass beyond the interval): the mask, the midpoint c and the width h, with harmless
    # stand-ins elsewhere (so that gradients through the unused branch stay finite). The log mass below is accurate to
    # O(h^4), so it takes over below eps^(1/4); the inverse CDF, accurate to O(h^3) in position, below eps^(1/3).
    h = u - l
    narrow = (h > 0.0) & (h < float(jnp.finfo(h.dtype).eps) ** power)
    return narrow, jnp.where(narrow, 0.5 * (l + u), 0.0), jnp.where(narrow, h, 1e-3)


def _narrow_log_mass(c, h):
    # log P(c - h/2 < Z < c + h/2) = log phi(c) + log h + log sinhc(y) + log(1 - E[s^2] / 2) + O(h^4), y = c h / 2,
    # expanding exp(-s^2 / 2) under the density proportional to exp(-c s) on [-h/2, h/2], where
    # E[s^2] = (h / 2)^2 (1 + 2 / y^2 - 2 coth(y) / y) (h^2 / 12 for y -> 0).
    # For |y| < 1e-2 by their series (to y^6 and y^4), elsewhere directly; the direct branch gets a stand-in where the
    # series is used, so that neither branch makes the other's gradient NaN.
    y = 0.5 * c * h
    yy = y * y
    small = jnp.abs(y) < 1e-2
    ys = jnp.where(small, 1.0, jnp.abs(y))
    log_sinhc = jnp.where(small, yy * (1.0 / 6.0 - yy * (1.0 / 180.0 - yy / 2835.0)),
                          ys + jnp.log1p(-jnp.exp(-2.0 * ys)) - jnp.log(2.0 * ys))
    g = jnp.where(small, 1.0 / 3.0 + yy * (2.0 / 45.0 - yy * 4.0 / 945.0),
                  1.0 + 2.0 / ys**2 - 2.0 / (jnp.tanh(ys) * ys))
    return (-0.5 * c * c - 0.5 * math.log(2.0 * math.pi) + jnp.log(h) + log_sinhc
            + jnp.log1p(-0.125 * h * h * g))


def normal_box_log_prob(lower: ArrayLike, upper: ArrayLike) -> jax.Array:
    """Computes log P(lower < Z < upper) for a standard normal Z, elementwise.

    Accurate for any lower < upper, including infinite bounds, intervals far in the tails, where
    log(ndtr(upper) - ndtr(lower)) cancels to log 0, and very narrow intervals. Differentiable, with zero derivative
    for infinite bounds.

    Args:
        lower: lower bounds (an array or a scalar, broadcast with `upper`); -inf for intervals bounded above only.
        upper: upper bounds; inf for intervals bounded below only.

    Returns:
        The log-probabilities, in the broadcast shape and the floating dtype of the bounds.
    """
    lower, upper = jnp.asarray(lower), jnp.asarray(upper)
    dtype = jnp.result_type(lower, upper, float)
    lower, upper = lower.astype(dtype), upper.astype(dtype)
    _, a, b = _flip_to_upper(lower, upper)
    tail = a >= 0.0
    la, _, log1mr = _upper_tail_parts(a, b)
    out = jnp.where(tail, la + log1mr, jnp.log(_central_mass(*_central_inputs(tail, a, b))))
    narrow, c, h = _narrow(lower, upper, 0.25)
    # An empty interval has mass 0. The tail formula would give log(1 - exp(lb - la)) with lb - la = 0 in exact
    # arithmetic, but when the two terms are fused differently (fused multiply-adds on x86) it can come out an ulp
    # above 0, and its log NaN (lower > upper stays NaN).
    return jnp.where(upper == lower, -jnp.inf, jnp.where(narrow, _narrow_log_mass(c, h), out))


MILLS_CUTOFF = 40.0  # beyond this many standard deviations, tail quantities come from the asymptotic Mills series


def mills_series(x):
    """S(x) = x Phic(x) / phi(x) and T(x) = x^2 (1 - S(x)), by their asymptotic series in u = 1/x^2.

    Accurate to double precision for x >= MILLS_CUTOFF, where formulas through log_ndtr cancel: e.g. for x = 1e6 the
    inverse Mills ratio phi(x) / Phic(x) = x / S(x) is otherwise wrong in the fifth digit.
    """
    u = 1.0 / (x * x)
    T = 1.0 - u * (3.0 - u * (15.0 - u * (105.0 - u * (945.0 - u * 10395.0))))
    return 1.0 - u * T, T


def upper_tail_offset(a, v):
    """r >= 0 with P(Z < a + r | Z > a) = v for Z ~ N(0, 1) and a >= MILLS_CUTOFF, without forming a + r - a.

    Solves a r + r^2 / 2 + log(1 + r / a) - log S(a + r) + log S(a) = -log(1 - v) by Newton's method from the
    exponential approximation r = -log(1 - v) / a, which is already accurate to O(1 / a^2).
    """
    target = -jnp.log1p(-v)
    log_sa = jnp.log(mills_series(a)[0])
    r = target / a
    for _ in range(3):
        y = a + r
        sy, ty = mills_series(y)
        f = a * r + 0.5 * r * r + jnp.log1p(r / a) - jnp.log(sy) + log_sa - target
        # d/dr of -log S(y), approximately: S' ~ (2 / y^3) T (d/du of S is -T - u T', of which -T dominates), which
        # is enough for the Newton steps to converge
        fp = y + 1.0 / y - 2.0 * ty / (y**3 * sy)
        r = r - f / fp
    return jnp.maximum(r, 0.0)


def scale_bound(bound, s):
    """bound * s for s > 0, with infinite bounds passed through, so that their derivative is 0 rather than 0 * inf."""
    inf = jnp.isinf(bound)
    return jnp.where(inf, bound, jnp.where(inf, 0.0, bound) * s)


def shift_bound(bound, shift):
    """bound - shift, with infinite bounds passed through, so that they do not depend on the shift: their first and
    second derivatives are 0 rather than NaN (autodiff of an infinite endpoint gives 0 * inf)."""
    inf = jnp.isinf(bound)
    return jnp.where(inf, bound, jnp.where(inf, 0.0, bound) - shift)


NARROW = float(jnp.finfo(jnp.float32).eps) ** 0.25  # intervals below this width may need the narrow-interval branches


def truncated_normal_icdf(l, u, v, narrow=True):
    """Maps uniforms `v` in (0, 1) to N(0, 1) truncated to [l, u]; also returns log P(l < Z < u).

    Exact up to floating point for any bounds, including intervals deep in the tails, where the uniform is pushed
    through the inverse CDF of whichever tail keeps full relative precision. `narrow=False` (static) skips the
    branches for intervals narrower than eps^(1/4) (see below), which cost about 15% of the time; pass it only if no
    interval is narrower than `NARROW`.
    """
    flip, a, b = _flip_to_upper(l, u)
    tail = a >= 0.0

    # Tail case (a >= 0): solve Phic(x) = Phic(a) * (1 - v * (1 - Phic(b) / Phic(a))) in log space.
    la, lb, log1mr = _upper_tail_parts(a, b)
    tail_logmass = la + log1mr
    y_tail = la + jnp.log1p(-v * jnp.exp(log1mr))

    # Central case (a < 0 < b): invert from whichever side of 1/2 the target probability lies on.
    ac, bc = _central_inputs(tail, a, b)
    mass = _central_mass(ac, bc)
    p = ndtr(ac) + v * mass
    q = jnp.exp(lb) + (1.0 - v) * mass
    lower_half = p < 0.5
    y_central = jnp.log(jnp.where(lower_half, p, q))

    y = jnp.where(tail, y_tail, y_central)
    sign = jnp.where(tail, -1.0, jnp.where(lower_half, 1.0, -1.0)) * jnp.where(flip, -1.0, 1.0)
    x = sign * ndtri_exp(y)
    log_mass = jnp.where(tail, tail_logmass, jnp.log(mass))
    if not narrow:
        return jnp.clip(x, l, u), log_mass

    # Intervals narrower than eps^(1/3): the target probability above is resolved only to eps relative to the mass
    # beyond the interval, so the draws would fall on a coarse grid (e.g. 15 values on [1e-6, 2e-6] in float32).
    # There, linearize the log density about the midpoint c, log phi(c + s) = const - c s + O(h^2), and invert exactly:
    # s = -h/2 - log1p(v expm1(-c h)) / c, which is accurate to O(h^3).
    small, c, h = _narrow(l, u, 1.0 / 3.0)
    vn = jnp.where(flip, 1.0 - v, v)  # the same orientation as above, which is decreasing for reflected intervals
    x = jnp.clip(jnp.where(small, c + _narrow_offset(c, h, vn), x), l, u)
    small, c, h = _narrow(l, u, 0.25)
    return x, jnp.where(small, _narrow_log_mass(c, h), log_mass)


def _narrow_offset(c, h, vn):
    # The offset from the midpoint c of the draw with uniform vn on [c - h/2, c + h/2], for intervals narrower than
    # eps^(1/3); for |c h| < eps^(1/4) the formula cancels (in value and derivative), and its series in k = c h to k^3
    # is used.
    k = c * h
    flat = jnp.abs(k) < float(jnp.finfo(h.dtype).eps) ** 0.25
    w = vn * (vn - 1.0)
    series = h * ((vn - 0.5) + k * (0.5 * w + k * (w * (2.0 * vn - 1.0) / 6.0
                                                    + k * vn * (((6.0 * vn - 12.0) * vn + 7.0) * vn - 1.0) / 24.0)))
    c_safe = jnp.where(flat, 1.0, c)
    exact = -0.5 * h - jnp.log1p(vn * jnp.expm1(-c_safe * h)) / c_safe
    return jnp.where(flat, series, exact)


def _narrow_at(mid, width, power):
    # As `_narrow`, from the midpoint and the width of the interval.
    narrow = (width > 0.0) & (width < float(jnp.finfo(width.dtype).eps) ** power)
    return narrow, jnp.where(narrow, mid, 0.0), jnp.where(narrow, width, 1e-3)


def centered_box_log_prob(mid, width):
    """`normal_box_log_prob` of the interval mid +- width / 2, accurate also where its endpoints round (a width far
    below the rounding of mid): narrow intervals take their mass from the midpoint and the width directly."""
    narrow, c, h = _narrow_at(mid, width, 0.25)
    return jnp.where(narrow, _narrow_log_mass(c, h), normal_box_log_prob(mid - 0.5 * width, mid + 0.5 * width))


def centered_truncated_normal_icdf(mid, width, v):
    """`truncated_normal_icdf` on the interval mid +- width / 2, returning the draw's offset from mid and the log mass,
    accurate also where the endpoints round (see `centered_box_log_prob`): an interval much narrower than its distance
    from 0 (e.g. width 1e-16 at mid 0.5) keeps the resolution of its width."""
    lo, hi = mid - 0.5 * width, mid + 0.5 * width
    x, log_mass = truncated_normal_icdf(lo, hi, v)
    flip = _flip_to_upper(lo, hi)[0]
    small, c, h = _narrow_at(mid, width, 1.0 / 3.0)
    offset = jnp.where(small, _narrow_offset(c, h, jnp.where(flip, 1.0 - v, v)), x - mid)
    narrow, c, h = _narrow_at(mid, width, 0.25)
    return jnp.clip(offset, -0.5 * width, 0.5 * width), jnp.where(narrow, _narrow_log_mass(c, h), log_mass)


def open_uniforms(key, shape, dtype):
    """Uniforms in (0, 1) for the inverse CDF: a zero is replaced by half the spacing of the uniforms.

    Not the smallest normal number: for an interval with an infinite lower bound the inverse CDF forms
    v * P(l < Z < u), which would then be a denormal that the accelerator flushes to zero, and the draw -inf.
    """
    return jnp.maximum(jax.random.uniform(key, shape, dtype), 0.5 * float(jnp.finfo(dtype).eps))


def truncated_normal(key: jax.Array, lower: ArrayLike, upper: ArrayLike, shape: Sequence[int] | None = None,
                     dtype=None) -> jax.Array:
    """Samples N(0, 1) truncated to [lower, upper], accurately even far in the tails.

    Drop-in alternative to `jax.random.truncated_normal`, which loses all accuracy once the interval lies beyond a few
    standard deviations (e.g. [8, 9] in float32). Every draw is the exact inverse CDF of one uniform.

    Args:
        key: a JAX random key.
        lower: lower bounds (an array or a scalar, broadcast with `upper`); -inf for intervals bounded above only.
        upper: upper bounds; inf for intervals bounded below only.
        shape: output shape (default: the broadcast shape of the bounds).
        dtype: floating dtype (default: that of the bounds, at least the default float type).

    Returns:
        An array of shape `shape`.
    """
    lower, upper = jnp.asarray(lower), jnp.asarray(upper)
    if dtype is None:
        dtype = jnp.result_type(lower, upper, float)
    lower = jnp.asarray(lower, dtype)
    upper = jnp.asarray(upper, dtype)
    if shape is None:
        shape = jnp.broadcast_shapes(np.shape(lower), np.shape(upper))
    x, _ = truncated_normal_icdf(lower, upper, open_uniforms(key, shape, dtype))
    return x
