# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""Truncated normal scale mixtures X = loc + Z / S (generalized hyperbolic, normal inverse Gaussian, slash), sampled
with minimax tilting and a radial variable as the Student-t of Botev and L'Ecuyer (2015)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.scipy.special import gammainc, gammaln
from jax.typing import ArrayLike

from tiltax import _tilting
from tiltax._engine import Tilted, _check_pilot, _is_concrete, check_setup, run_setup, standardize, whitened_norm
from tiltax._univariate import (
    MILLS_CUTOFF,
    normal_box_log_prob,
    scale_bound,
    shift_bound,
    truncated_normal_icdf,
    upper_tail_offset,
)
from tiltax._walk import tilted_walk

_LOG_2PI = math.log(2.0 * math.pi)


# ------------------------------------------------------------------------------------------------- Bessel function
def log_bessel_k(nu: ArrayLike, z: ArrayLike) -> jax.Array:
    """log K_nu(z), the modified Bessel function of the second kind, for real nu and z > 0, elementwise.

    By the trapezoidal rule on K_nu(z) = 1/2 int exp(nu t - z cosh t) dt over the real line (K is even in nu). The
    integrand is log-concave with its maximum at t* = asinh(|nu| / z); the nodes (256 in float64, 128 in float32)
    cover the interval where it exceeds e^-C times that maximum (C = 40 in float64, 20 in float32), whose ends come
    from Newton steps that approach them from outside. For such integrands the rule converges geometrically in the
    node spacing, and the interval is longest, 2 log(2 C / z), for small z: in float64 the error is a few eps
    relative to max(1, |log K|) for z >= 1e-12, any nu (tested up to nu = 1000 and z = 1e5), and about 1e-9 at
    z = 1e-30; in float32 a few eps for z >= 1e-12. Differentiable in nu and z: the nodes are held fixed, so the
    derivatives are the same rule applied to the derivatives of the integrand.
    """
    nu, z = jnp.asarray(nu), jnp.asarray(z)
    dtype = jnp.result_type(nu, z, float)
    nu, z = jnp.broadcast_arrays(jnp.abs(nu.astype(dtype)), z.astype(dtype))
    float64 = jnp.dtype(dtype) == jnp.float64
    nodes, C = (256, 40.0) if float64 else (128, 20.0)
    tstar, lo, hi, peak = lax.stop_gradient(_bessel_interval(nu, z, C))
    u = (jnp.arange(nodes, dtype=dtype) + 0.5) / nodes  # the midpoint rule, the trapezoidal rule shifted by half a step
    t = (tstar + lo)[..., None] + (hi - lo)[..., None] * u
    log_half_z = jnp.log(0.5 * z)[..., None]
    logf = nu[..., None] * t - jnp.exp(log_half_z + t) - jnp.exp(log_half_z - t) - peak[..., None]
    return jnp.log(0.5 * (hi - lo) / nodes) + peak + jnp.log(jnp.sum(jnp.exp(logf), axis=-1))


def _log_cosh_m1(x):
    # log(cosh x - 1) = x - log 2 + 2 log(1 - e^-x) for x > 0, without overflow for large x
    return x - math.log(2.0) + 2.0 * jnp.log(-jnp.expm1(-x))


def _log_sinh(x):
    return x - math.log(2.0) + jnp.log(-jnp.expm1(-2.0 * x))


def _bessel_interval(nu, z, C):
    """t*, the ends lo < 0 < hi of the interval around it where e(tau) = h(t* + tau) - h(t*) >= -C for
    h(t) = nu t - z cosh t, and h(t*). With A = sqrt(z^2 + nu^2) (z cosh t* = A, z sinh t* = nu),
    e(tau) = -A (cosh tau - 1) - nu (sinh tau - tau) for tau > 0 and, with s = -tau,
    e = -(A - nu)(cosh s - 1) - nu (s + expm1(-s)), both without cancellation. Both are concave and decreasing in
    |tau|, so Newton steps from beyond a root stay beyond it."""
    tiny = jnp.finfo(z.dtype).tiny
    A = jnp.hypot(z, nu)
    log_A = jnp.log(A)
    log_Am = 2.0 * jnp.log(z) - jnp.log(A + nu)  # log(A - nu), as z^2 / (A + nu)
    # Starting points beyond the roots, where one term of e alone reaches -C: s = 1 + C / nu for the linear one, and
    # log(2 (1 + y)) >= acosh(1 + y), y = C / A or C / (A - nu), for the others (computed without overflow).
    hi = math.log(2.0) + jnp.logaddexp(0.0, math.log(C) - log_A)
    lo = jnp.minimum(1.0 + C / jnp.maximum(nu, tiny), math.log(2.0) + jnp.logaddexp(0.0, math.log(C) - log_Am))
    for _ in range(8):
        f = -jnp.exp(log_A + _log_cosh_m1(hi)) - nu * (jnp.sinh(hi) - hi) + C
        df = -jnp.exp(log_A + _log_sinh(hi)) - nu * (jnp.cosh(hi) - 1.0)
        hi = hi - f / df
        f = -jnp.exp(log_Am + _log_cosh_m1(lo)) - nu * (lo + jnp.expm1(-lo)) + C
        df = -jnp.exp(log_Am + _log_sinh(lo)) + nu * jnp.expm1(-lo)
        lo = lo - f / df
    tstar = jnp.arcsinh(nu / z)
    return tstar, -lo, hi, nu * tstar - A


def _log_radial_normalizer(nu, omega):
    """log int_0^inf r^(2 nu - 1) exp(-r^2 / 2 - omega / (2 r^2)) dr = log(omega^(nu / 2) K_nu(sqrt(omega))), with its
    limit log(2^(nu - 1) Gamma(nu)) at omega = 0 (finite for nu > 0)."""
    positive = omega > 0
    om = jnp.where(positive, omega, 1.0)  # stand-ins, so that the unused branch has finite gradients
    nu0 = jnp.where(positive, 1.0, nu)
    return jnp.where(positive, 0.5 * nu * jnp.log(om) + log_bessel_k(nu, jnp.sqrt(om)),
                     (nu0 - 1.0) * math.log(2.0) + gammaln(nu0))


# --------------------------------------------------------------------------------------------------- radial laws
# A radial law is the mixing variable in the coordinate that the proposal draws (r = sqrt(chi) S for GIG mixing, S
# itself for the slash) and its tilted proposal: the bound scale r -> S, the log likelihood ratio rho(r; tilt) of the
# law to the proposal, the proposal's inverse CDF, its domain, and the start of the saddle-point solve. `p` are the
# law's parameters: (lam, chi, psi) for GIG mixing, (q,) for the slash.


class _GIG:
    """W = S^-2 ~ GIG(lam, chi, psi), density proportional to w^(lam - 1) exp(-(chi / w + psi w) / 2). With
    r = sqrt(chi) S, f_R(r) is proportional to r^kappa exp(-r^2 / 2 - omega / (2 r^2)), kappa = -2 lam - 1,
    omega = chi psi. The proposal is N(eta, tau^2) truncated to r > 0, with tau = 1 for kappa >= 0 and
    1 / tau^2 = 1 - kappa^2 / (12 omega) for kappa < 0, which makes rho concave in r (see `_terms`)."""

    @staticmethod
    def check(p):
        lam, chi, psi = p
        proper = jnp.isfinite(lam) & jnp.isfinite(chi) & jnp.isfinite(psi) & (chi > 0) & (psi >= 0)
        return proper & ((psi > 0) | (lam < 0)), _GIG._terms(p)[3]

    @staticmethod
    def _terms(p):
        # kappa, omega, beta = 1 - 1 / tau^2, and whether the bound is certified. rho'' = -kappa / r^2 - 3 omega / r^4
        # - beta, and max_r (-kappa / r^2 - 3 omega / r^4) = kappa^2 / (12 omega) for kappa < 0. Without a certified
        # bound (only possible under tracing) the proposal takes tau = 1.
        lam, chi, psi = p
        kappa, omega = -2.0 * lam - 1.0, chi * psi
        om = jnp.where(omega > 0, omega, 1.0)
        need = jnp.where(kappa >= 0, 0.0, jnp.where(omega > 0, kappa**2 / (12.0 * om), jnp.inf))
        certified = need < 1.0
        return kappa, omega, jnp.where(certified, need, 0.0), certified

    @staticmethod
    def scale(r, p):
        return r / jnp.sqrt(p[1])

    @staticmethod
    def log_weight(r, eta, p):
        # log f_R(r) - log g(r) = kappa log r - beta r^2 / 2 - omega / (2 r^2) - r e / tau + (e^2 / 2 + log Phi(e))
        # + log tau + log(2 pi) / 2 - log N, e = eta / tau, N the normalizer of f_R; e^2 / 2 + log Phi(e) by the Mills
        # series far in the tails (see `radial_terms`).
        kappa, omega, beta, _ = _GIG._terms(p)
        log_tau = -0.5 * jnp.log1p(-beta)
        tau = jnp.exp(log_tau)
        e = eta / tau
        # omega = 0 (t mixing, or psi = 0): no omega term, also where r underflowed (0 / 0 in float32)
        return (kappa * jnp.log(r) - 0.5 * beta * r**2 - 0.5 * omega / jnp.where(omega > 0, r**2, 1.0) - r * e / tau
                + _tilting.radial_terms(e)[2] + log_tau + 0.5 * _LOG_2PI
                - _log_radial_normalizer(0.5 * (kappa + 1.0), omega))

    @staticmethod
    def draw(eta, v, p):
        # R = tau (e + T), T ~ N(0, 1) truncated to T > -e; far in the tails as in `TruncatedMVT._walk`.
        tau = 1.0 / jnp.sqrt(1.0 - _GIG._terms(p)[2])
        e = eta / tau
        x, _ = truncated_normal_icdf(-e, jnp.inf, v)
        far = e < -MILLS_CUTOFF
        R = tau * jnp.where(far, upper_tail_offset(jnp.where(far, -e, MILLS_CUTOFF), v), e + x)
        return jnp.maximum(R, float(jnp.finfo(v.dtype).tiny))

    @staticmethod
    def admissible(r, p):
        return r > 0

    @staticmethod
    def start(p):
        # The mode of log R, where r^4 - (kappa + 1) r^2 - omega = 0 (sqrt(nu) for the t, Botev's start), with the
        # tilt at the radius; and the fallback far in the tails: radius r1 (bounds of order one) and
        # eta = -tau^2 / r1, for which the proposal's mean is about r1.
        kappa, omega, beta, _ = _GIG._terms(p)
        k1 = kappa + 1.0
        r0 = jnp.sqrt(0.5 * (k1 + jnp.sqrt(k1**2 + 4.0 * omega)))
        return r0, r0, lambda r1: -1.0 / ((1.0 - beta) * r1)

    @staticmethod
    def radius(s, p):  # the radial coordinate of bound scale s
        return s * jnp.sqrt(p[1])


class _Slash:
    """S = U^(1/q), U ~ U(0, 1), so f_S(s) = q s^(q - 1) on (0, 1); the radial coordinate is S. The proposal is the
    exponential tilt g(s) = theta e^(theta s) / expm1(theta) on (0, 1), so rho = log q + (q - 1) log s - theta s +
    log(expm1(theta) / theta) is concave in s for q >= 1."""

    @staticmethod
    def check(p):
        (q,) = p
        return jnp.isfinite(q) & (q > 0), q >= 1

    @staticmethod
    def scale(s, p):
        return s

    @staticmethod
    def log_weight(s, theta, p):
        (q,) = p
        return jnp.log(q) + (q - 1.0) * jnp.log(s) - theta * s + 0.5 * theta + _log_sinhc(0.5 * theta)

    @staticmethod
    def draw(theta, v, p):
        return _truncated_exponential_icdf(theta, v)

    @staticmethod
    def admissible(s, p):
        return (s > 0) & (s < 1)

    @staticmethod
    def start(p):
        # The mean q / (q + 1) of S, with the tilt whose log density has the slope of f_S there; far in the tails,
        # s1 with theta = -1 / s1, for which the proposal's mean is about s1.
        (q,) = p
        s0 = q / (q + 1.0)
        return s0, (q - 1.0) / s0, lambda s1: -1.0 / s1

    @staticmethod
    def radius(s, p):
        return 0.5 * s  # strictly inside (0, 1)


def _log_sinhc(x):
    """log(sinh(x) / x), by its series for |x| < 1e-2."""
    xx = x * x
    small = jnp.abs(x) < 1e-2
    a = jnp.where(small, 1.0, jnp.abs(x))  # stand-in, so that the unused branch has finite gradients
    return jnp.where(small, xx * (1.0 / 6.0 - xx * (1.0 / 180.0 - xx / 2835.0)),
                     a + jnp.log1p(-jnp.exp(-2.0 * a)) - jnp.log(2.0 * a))


def _truncated_exponential_icdf(theta, v):
    """s in (0, 1) with G(s) = expm1(theta s) / expm1(theta) = v, the inverse CDF of the density
    theta e^(theta s) / expm1(theta) on (0, 1): s = log1p(v expm1(theta)) / theta, accurate in relative terms for every
    v; for theta > 40, where expm1(theta) may overflow, as 1 + log1p((1 - v) expm1(-theta)) / theta; and for
    |theta| < sqrt(eps) by the series v + theta v (1 - v) / 2."""
    eps = float(jnp.finfo(v.dtype).eps)
    flat = jnp.abs(theta) < math.sqrt(eps)
    big = theta > 40.0
    th = jnp.where(flat, 1.0, theta)
    direct = jnp.log1p(v * jnp.expm1(jnp.where(big, 1.0, th))) / jnp.where(big, 1.0, th)
    upper = 1.0 + jnp.log1p((1.0 - v) * jnp.expm1(-jnp.where(big, th, 41.0))) / jnp.where(big, th, 41.0)
    s = jnp.where(flat, v + 0.5 * theta * v * (1.0 - v), jnp.where(big, upper, direct))
    return jnp.clip(s, float(jnp.finfo(v.dtype).tiny), 1.0)


_LAWS = {"gh": _GIG, "nig": _GIG, "t": _GIG, "slash": _Slash}
_PARAMS = {"gh": ("lam", "chi", "psi"), "nig": ("alpha", "delta"), "t": ("df",), "slash": ("q",)}


def radial_params(mixing, params):
    """The parameters of the radial law: (lam, chi, psi) of the GIG mixing law for 'gh', 'nig' (lam = -1/2,
    chi = delta^2, psi = alpha^2) and 't' (lam = -df / 2, chi = df, psi = 0); (q,) for 'slash'."""
    if mixing == "nig":  # a negative delta or alpha (unchecked under tracing) is improper, not its absolute value
        alpha, delta = params["alpha"], params["delta"]
        return (-0.5 * jnp.ones_like(delta), jnp.where(delta > 0, delta**2, jnp.nan),
                jnp.where(alpha >= 0, alpha**2, jnp.nan))
    if mixing == "t":
        df = params["df"]
        return -0.5 * df, df, jnp.zeros_like(df)
    if mixing == "gh":
        return params["lam"], params["chi"], params["psi"]
    return (params["q"],)


# ----------------------------------------------------------------------------------------------------------- setup
def psi_radial(y, L, lower, upper, p, law):
    """psi for a radial law, y = (x[:-1], r, mu[:-1], tilt) as in `_tilting.psi_t`; bounds scaled by diag(chol)."""
    d = lower.shape[0]
    x, r, mu, tilt = _tilting._split_t(y, d)
    s = law.scale(r, p)
    shift = mu + L @ x
    lt, ut = shift_bound(scale_bound(lower, s), shift), shift_bound(scale_bound(upper, s), shift)
    return jnp.sum(normal_box_log_prob(lt, ut) + 0.5 * mu**2 - x * mu) + law.log_weight(r, tilt, p)


def prepare_radial(law, loc, shape, lower, upper, p, tol, max_iter, perm=None):
    """Runs all one-off computations for sampling loc + Z / S, S from `law` with parameters p, truncated to
    [lower, upper]: the order and factor of the normal with matrix `shape`, and the saddle point by autodiff Newton."""
    d = loc.shape[0]
    chol, perm, L, lt, ut, z, positive = _tilting._factorize(loc, shape, lower, upper, perm)
    # An improper mixing law (checked in `create` outside of tracing) makes all results NaN. Without a certified bound
    # the saddle point still gives unbiased probabilities, but `converged` is False, so that `sample` returns NaN.
    proper, certified = law.check(p)
    chol, L = jnp.where(proper, chol, jnp.nan), jnp.where(proper, L, jnp.nan)
    r0, tilt0, fallback_tilt = law.start(p)
    s0 = law.scale(r0, p)
    # The conditional means of the ordering, computed for the unscaled bounds, scaled like the bounds.
    y0 = jnp.concatenate([z[: d - 1] * s0, r0[None], jnp.zeros(d - 1, z.dtype), tilt0[None]])
    L_, lt_, ut_, p_, y0 = lax.stop_gradient((L, lt, ut, p, y0))

    psi_fn = lambda y: psi_radial(y, L_, lt_, ut_, p_, law)

    def solve(y0):
        # Far in the tails the gradient's terms are large (omega / r^3 at a small radius, Mills ratios of distant
        # bounds), and the iteration stalls with a gradient that is only rounding; `split` (the concave block (x, r)
        # comes first, then (mu, tilt)) lets the Newton decrements decide then.
        return _tilting.solve_saddle(psi_fn, y0, tol, max_iter, admissible=lambda y: law.admissible(y[d - 1], p_),
                                     split=d)[:2]

    y, converged = solve(y0)
    # Far in the tails the saddle point has a small radius, which the start above does not reach (see `prepare_t`):
    # then start where the scaled bounds are of order one.
    reach = jnp.max(jnp.where(jnp.isinf(lt_), 0.0, jnp.abs(lt_)), initial=1.0)
    reach = jnp.maximum(reach, jnp.max(jnp.where(jnp.isinf(ut_), 0.0, jnp.abs(ut_)), initial=1.0))
    s1 = 1.0 / reach
    r1 = law.radius(s1, p_)
    s1 = law.scale(r1, p_)
    y1 = lax.stop_gradient(jnp.concatenate([z[: d - 1] * s1, r1[None], jnp.zeros(d - 1, z.dtype),
                                            fallback_tilt(r1)[None]]))
    y, converged = lax.stop_gradient(lax.cond(converged, lambda: (y, converged), lambda: solve(y1)))
    x, r, mu, tilt = _tilting._split_t(y, d)
    log_bound = psi_radial(y, L, lt, ut, p, law)
    converged = converged & positive & jnp.isfinite(log_bound) & law.admissible(r, p) & certified
    return dict(chol=chol, perm=perm, factor=L, scaled_lower=lt, scaled_upper=ut, tilt=mu, radial_tilt=tilt,
                log_bound=log_bound, converged=converged, positive_definite=positive)


_SETUP = {law: _tilting._compiled(partial(prepare_radial, law)) for law in (_GIG, _Slash)}


# ---------------------------------------------------------------------------------------------------- densities
def _gh_log_density(x, loc, chol, perm, p):
    """log density of loc + Z / S at x (..., d), W = S^-2 ~ GIG(lam, chi, psi): with c = chi + Q(x),
    (2 pi)^(-d/2) |shape|^(-1/2) chi^(-lam) c^(lam - d/2) N(d/2 - lam, psi c) / N(-lam, chi psi), N as in
    `_log_radial_normalizer` (this is the usual form with K_(lam - d/2), also at psi = 0)."""
    lam, chi, psi = p
    d = x.shape[-1]
    q, logdet = whitened_norm(chol, perm, loc, x)
    c = chi + q
    return (-0.5 * d * _LOG_2PI - 0.5 * logdet - lam * jnp.log(chi) + (lam - 0.5 * d) * jnp.log(c)
            + _log_radial_normalizer(0.5 * d - lam, psi * c) - _log_radial_normalizer(-lam, chi * psi))


def _log_power_moment(a, q):
    """log int_0^1 s^(a - 1) exp(-s^2 q / 2) ds = -log a - x + log 1F1(1; b + 1; x) with b = a / 2 and x = q / 2, by
    the series of 1F1 for x <= b / 2 (where the regularized incomplete gamma P(b, x) may underflow; the terms fall by
    at least 1/2 each) and by log P(b, x) + gammaln(b) + b log(1 / x) - log 2 otherwise."""
    dtype = jnp.result_type(a, q)
    terms = 60 if jnp.dtype(dtype) == jnp.float64 else 30
    b, x = 0.5 * a, 0.5 * q
    series = x <= 0.5 * b
    xs = jnp.where(series, x, 0.0)
    term, total = jnp.ones_like(xs), jnp.ones_like(xs)
    for k in range(1, terms):
        term = term * xs / (b + k)
        total = total + term
    xg = jnp.where(series, b, x)  # stand-in, so that the unused branch has finite gradients
    direct = jnp.log(gammainc(b, xg)) + gammaln(b) - b * jnp.log(xg) - math.log(2.0)
    return jnp.where(series, -jnp.log(a) - x + jnp.log(total), direct)


def _slash_log_density(x, loc, chol, perm, p):
    """log density of loc + Z / U^(1/q) at x (..., d): (2 pi)^(-d/2) |shape|^(-1/2) q int_0^1 s^(q + d - 1)
    exp(-s^2 Q(x) / 2) ds, which is q / (q + d) times the normal's at x = loc."""
    (q,) = p
    d = x.shape[-1]
    Q, logdet = whitened_norm(chol, perm, loc, x)
    return -0.5 * d * _LOG_2PI - 0.5 * logdet + jnp.log(q) + _log_power_moment(q + d, Q)


# ------------------------------------------------------------------------------------------------------- the class
@partial(
    jax.tree_util.register_dataclass,
    data_fields=["loc", "lower", "upper", "params", "chol", "perm", "factor", "scaled_lower", "scaled_upper", "tilt",
                 "radial_tilt", "log_bound", "acceptance_rate", "converged"],
    meta_fields=["mixing"],
)
@dataclass(frozen=True, repr=False, init=False)
class TruncatedNormalScaleMixture(Tilted):
    """A normal scale mixture X = loc + Z / S truncated to lower <= X <= upper, prepared for exact sampling.

    Z ~ N(0, shape) and S > 0 are independent. Given S = s, the box is s (lower - loc) <= Z <= s (upper - loc), a
    cone in (Z, S), so the proposal of Botev and L'Ecuyer's Student-t carries over: it draws a radial variable from a
    tilted proposal, then Z by the tilted walk of the normal case with the bounds scaled by S. The accept-reject bound
    is valid (certified) when the log likelihood ratio of the radial law to its proposal is concave, which holds in
    these cases:

    - `mixing="gh"` (generalized hyperbolic, parameters `lam`, `chi` > 0, `psi` >= 0, and lam < 0 if psi = 0): the
      variance W = S^-2 ~ GIG(lam, chi, psi), with density proportional to w^(lam - 1) exp(-(chi / w + psi w) / 2).
      The radial variable r = sqrt(chi) S, with density proportional to r^kappa exp(-r^2 / 2 - omega / (2 r^2)),
      kappa = -2 lam - 1 and omega = chi psi, is proposed from N(eta, tau^2) truncated to r > 0. Certified for
      lam <= -1/2 (tau = 1), and for lam > -1/2 if chi psi > (2 lam + 1)^2 / 12 (with
      1 / tau^2 = 1 - (2 lam + 1)^2 / (12 chi psi)); otherwise `create` raises. The multivariate hyperbolic law is
      lam = (d + 1) / 2.
    - `mixing="nig"` (symmetric normal inverse Gaussian, parameters `alpha` >= 0 and `delta` > 0): GH with
      lam = -1/2, chi = delta^2, psi = alpha^2; always certified.
    - `mixing="t"` (parameter `df` >= 1): GH with lam = -df / 2, chi = df, psi = 0, the Student-t of `TruncatedMVT`
      (which is faster and handles very large df; this is mainly a cross-check).
    - `mixing="slash"` (parameter `q` >= 1): X = loc + Z / U^(1/q) with U ~ U(0, 1), so S on (0, 1) has density
      q s^(q - 1); proposed from the exponential tilt theta e^(theta s) / expm1(theta) on (0, 1). Certified for
      q >= 1.

    Not covered: chi = 0 (variance-gamma and Laplace mixing, W ~ Gamma). There S = W^-1/2 has a polynomial right tail,
    E e^(c S) = infinity for every c > 0, and then no radial proposal has a bounded likelihood ratio for a box that
    contains loc (the scaled box covers everything as S grows, and a mean-shifted walk has an unbounded ratio against
    an untruncated normal).

    Far in the tails, the acceptance rate of GIG mixing with psi > 0 falls roughly like a^(-1/2) in the distance a of
    the box in scale units (univariate NIG with alpha = delta = 1: 0.35, 0.15, 0.05 and 0.01 at a = 2, 10, 100 and
    1000), since the radial variable given the box concentrates while its truncated-normal proposal near 0 is nearly
    exponential (and tau < 1 would break the bound). The t and the slash level off at acceptance rates of 0.3 to 0.4.

    Build it with `TruncatedNormalScaleMixture.create`; the methods are those of `TruncatedMVN`, with gradients also
    with respect to the mixing parameters (`lam` included). The attributes are those of `TruncatedMVT` without `df`,
    with `mixing` (the string given), `params` (the dict of mixing parameters given) and `radial_tilt` (eta, or theta
    for the slash).

    References:
        Botev, Z. I. and L'Ecuyer, P. (2015). Efficient probability estimation and simulation of the truncated
        multivariate Student-t distribution. Proceedings of the 2015 Winter Simulation Conference, 380-391.
        Barndorff-Nielsen, O. E. (1997). Normal inverse Gaussian distributions and stochastic volatility modelling.
        Scandinavian Journal of Statistics, 24(1), 1-13.
        Wang, J. and Genton, M. G. (2006). The multivariate skew-slash distribution. Journal of Statistical Planning
        and Inference, 136(1), 209-220.
    """

    loc: jax.Array
    lower: jax.Array
    upper: jax.Array
    params: dict
    chol: jax.Array
    perm: jax.Array
    factor: jax.Array
    scaled_lower: jax.Array
    scaled_upper: jax.Array
    tilt: jax.Array
    radial_tilt: jax.Array
    log_bound: jax.Array
    acceptance_rate: jax.Array
    converged: jax.Array
    mixing: str = "gh"

    @classmethod
    def create(cls, loc: ArrayLike, shape: ArrayLike, lower: ArrayLike, upper: ArrayLike, *, mixing: str,
               tol: float | None = None, max_iter: int = 100, pilot: int = 256, ordering: str | ArrayLike = "greedy",
               **params: ArrayLike) -> TruncatedNormalScaleMixture:
        """Prepares loc + Z / S, Z ~ N(0, shape), truncated to [lower, upper] for sampling and probability estimation.

        Args:
            loc: (d,) location (the center of symmetry) of the untruncated distribution.
            shape: (d, d) positive definite shape matrix, the covariance of Z.
            lower: (d,) lower bounds or a scalar; -inf for unbounded coordinates.
            upper: (d,) upper bounds or a scalar; inf for unbounded coordinates. Requires lower < upper.
            mixing: the law of S (keyword-only): "gh", "nig", "t" or "slash" (see the class docstring).
            tol: as in `TruncatedMVN.create`.
            max_iter: as in `TruncatedMVN.create`.
            pilot: as in `TruncatedMVN.create`.
            ordering: as in `TruncatedMVN.create`.
            **params: the scalar mixing parameters: `lam`, `chi`, `psi` for "gh"; `alpha`, `delta` for "nig"; `df`
                for "t"; `q` for "slash".

        Returns:
            The prepared `TruncatedNormalScaleMixture`.

        Raises:
            ValueError: as in `TruncatedMVN.create`; for an unknown `mixing` or missing or unexpected parameters;
                and, outside of tracing, for parameters outside the ranges of the class docstring (an improper
                mixing law, or one without a certified bound). Under tracing, an improper law gives NaN results and
                an uncertified one `converged=False` (so `sample` returns NaN, while probabilities and expectations
                remain valid estimates).
        """
        dtype, loc, shape, lower, upper = standardize("TruncatedNormalScaleMixture", ("loc", "shape"), loc, shape,
                                                      lower, upper)
        _check_pilot(pilot)
        params = _check_params(mixing, params, dtype)
        p = radial_params(mixing, params)
        if tol is None:
            tol = _tilting.default_tol(dtype)
        greedy, searched = _SETUP[_LAWS[mixing]]
        parts = run_setup(greedy, searched, ordering, (loc, shape, lower, upper, p), tol, max_iter)
        parts = check_setup(parts, dtype, ("loc", "shape"), max_iter)
        t = cls(loc=loc, lower=lower, upper=upper, params=params, acceptance_rate=jnp.full((), jnp.nan, dtype),
                mixing=mixing, **parts)
        return t._with_pilot(pilot)

    def __repr__(self):
        return self._describe(self.chol.shape[:-2], self.chol.dtype, mixing=repr(self.mixing))

    # Interface of the shared engine (tiltax._engine): the first uniform of a proposal draws the radial variable, the
    # others the walk.
    @property
    def _rows(self):
        return self.dim + 1

    @property
    def _weight_rows(self):
        return self.dim

    def _log_density(self, x):
        p = radial_params(self.mixing, self.params)
        if self.mixing == "slash":
            return _slash_log_density(x, self.loc, self.chol, self.perm, p)
        return _gh_log_density(x, self.loc, self.chol, self.perm, p)

    def _walk(self, v, backend="jax"):
        law, p = _LAWS[self.mixing], radial_params(self.mixing, self.params)
        r = law.draw(self.radial_tilt, v[0], p)
        s = law.scale(r, p)
        Z, logw = tilted_walk(self.factor, self.scaled_lower, self.scaled_upper, self.tilt, v[1:], scale=s,
                              logw=law.log_weight(r, self.radial_tilt, p))
        return Z / s, logw


def _check_params(mixing, params, dtype):
    """The mixing parameters as scalars of `dtype`, checked (values only outside of tracing)."""
    if mixing not in _PARAMS:
        raise ValueError(f"Unknown mixing {mixing!r}; use one of {', '.join(map(repr, _PARAMS))}.")
    names = _PARAMS[mixing]
    if set(params) != set(names):
        raise ValueError(f"mixing={mixing!r} takes the parameters {', '.join(names)}; got "
                         f"{', '.join(sorted(params)) or 'none'}.")
    params = {k: jnp.asarray(params[k], dtype) for k in names}
    for k, v in params.items():
        if v.ndim != 0:
            raise ValueError(f"{k} must be a scalar; got shape {v.shape}.")
    if not _is_concrete(*params.values()):
        return params
    v = {k: float(a) for k, a in params.items()}
    if not all(np.isfinite(list(v.values()))):
        raise ValueError(f"The mixing parameters must be finite; got {v}.")
    if mixing == "slash":
        if v["q"] < 1:
            raise ValueError(f"q must be at least 1 (got {v['q']}): for q < 1 the density of S is unbounded at 0 and "
                             "the exponential tilt gives no bound.")
        return params
    if mixing == "t" and v["df"] < 1:
        raise ValueError(f"df must be at least 1 (got {v['df']}): for df < 1 the likelihood ratio of R is unbounded.")
    if mixing == "nig" and (v["alpha"] < 0 or v["delta"] <= 0):
        raise ValueError(f"NIG needs alpha >= 0 and delta > 0; got alpha = {v['alpha']}, delta = {v['delta']}.")
    if mixing == "gh":
        lam, chi, psi = v["lam"], v["chi"], v["psi"]
        if chi == 0:
            raise ValueError("chi = 0 (variance-gamma or Laplace mixing) is not supported: S then has a polynomial "
                             "right tail, and no radial proposal has a bounded likelihood ratio for boxes that "
                             "contain loc.")
        if chi < 0 or psi < 0:
            raise ValueError(f"GIG mixing needs chi > 0 and psi >= 0; got chi = {chi}, psi = {psi}.")
        if psi == 0 and lam >= 0:
            raise ValueError(f"GIG mixing with psi = 0 needs lam < 0; got lam = {lam}.")
        kappa, omega = -2.0 * lam - 1.0, chi * psi
        if kappa < 0 and omega <= kappa**2 / 12.0:
            raise ValueError(
                f"No certified accept-reject bound for lam = {lam} > -1/2 with chi * psi = {omega:.6g} <= "
                f"(2 lam + 1)^2 / 12 = {kappa**2 / 12.0:.6g}: the log likelihood ratio of the radial variable to "
                "any truncated-normal proposal is then not concave.")
    return params
