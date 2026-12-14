# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""Helpers that turn common statistical models into tiltax problems.

Each helper returns the bounds, constraint matrices or conditional parameters that the models' likelihoods and latent
variables need, for `TruncatedMVN`, `TruncatedMVT`, `LinearTruncatedMVN`, `mvn_box_log_prob` and `mvt_box_log_prob`.

Probit family, with latent utilities U ~ N(mu, cov):
    probit_bounds: binary outcomes y = 1{U > 0} -> the orthant of U (multivariate probit).
    ordinal_bounds: ordered categories y = k iff cutpoints[k - 1] < U <= cutpoints[k] -> intervals (ordinal probit).
    multinomial_probit_constraints: a choice y = argmax_j U_j -> the J - 1 rows U_y - U_j > 0.
    rank_ordered_constraints: a ranking U_pi1 > U_pi2 > ... > U_piJ -> its J - 1 rows.

Censoring (Tobit-type models), normal or Student-t:
    condition_on_observed: the law of the unobserved coordinates given the observed ones, and the observed density.
    censored_log_likelihood: log density of the observed coordinates plus log P(censored ones in their intervals |
        observed ones), estimated by minimax tilting.

Monotone transforms:
    gaussian_copula_bounds: margin probabilities F(l-), F(u) -> bounds of the latent normal of a Gaussian copula.
    lognormal_bounds: bounds of a log-normal X = exp(Y) -> bounds of Y.

All helpers work under `jit`, `vmap` and `grad`; the arguments that fix shapes (`num_alternatives`, the `observed`
mask, `n`) must be static. Values are checked only outside of tracing, as in the rest of tiltax.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import ndtri
from jax.typing import ArrayLike

from tiltax._engine import NotPositiveDefiniteError, _is_concrete
from tiltax._tmvn import mvn_box_log_prob
from tiltax._tmvt import _log_gamma_ratio, mvt_box_log_prob

__all__ = ["Conditional", "censored_log_likelihood", "condition_on_observed", "gaussian_copula_bounds",
           "lognormal_bounds", "multinomial_probit_constraints", "ordinal_bounds", "probit_bounds",
           "rank_ordered_constraints"]


# ------------------------------------------------------------------------------------------------------- probit family


def probit_bounds(y: ArrayLike) -> tuple[jax.Array, jax.Array]:
    """The orthant of the latent normal U of a probit model with binary outcomes y = 1{U > 0}.

    For U ~ N(mu, cov), P(Y = y) = P(lower <= U <= upper) with lower = 0, upper = inf where y = 1 and lower = -inf,
    upper = 0 where y = 0. So the likelihood of one observation of a multivariate probit model (Chib and Greenberg,
    1998) is `mvn_box_log_prob(key, mu, cov, *probit_bounds(y))`, and the latent U given y is
    `TruncatedMVN.create(mu, cov, *probit_bounds(y))`.

    Args:
        y: binary outcomes (0/1 or booleans), an array of any shape.

    Returns:
        `(lower, upper)`, float arrays of the shape of y (weakly typed: they take the dtype of the other arrays of a
        problem).

    Raises:
        ValueError: outside of tracing, if y has values other than 0 and 1.
    """
    y = jnp.asarray(y)
    if _is_concrete(y) and not np.isin(np.asarray(y), [0, 1]).all():
        raise ValueError("y must be binary (0/1 or booleans).")
    y = y.astype(bool)
    return jnp.where(y, 0.0, -jnp.inf), jnp.where(y, jnp.inf, 0.0)


def ordinal_bounds(y: ArrayLike, cutpoints: ArrayLike) -> tuple[jax.Array, jax.Array]:
    """The interval of the latent normal U of an ordinal probit model: y = k iff cutpoints[k - 1] < U <= cutpoints[k].

    With J categories 0, ..., J - 1 and increasing cutpoints c_1 < ... < c_(J-1), category k is the interval
    (c_k, c_(k+1)] with c_0 = -inf and c_J = inf, so the likelihood of a (multivariate) ordinal probit observation is
    `mvn_box_log_prob(key, mu, cov, *ordinal_bounds(y, cutpoints))`. The bounds are differentiable in the cutpoints:
    gradients flow through the finite bounds. To keep the cutpoints increasing during optimization, parameterize
    them, e.g. as `c1 + jnp.cumsum(jnp.r_[0.0, jnp.exp(log_gaps)])`. Outcomes with fewer categories than others can
    share an array of cutpoints padded with inf.

    Args:
        y: categories in 0, ..., J - 1, an integer array of any shape.
        cutpoints: (..., J - 1) increasing cutpoints: (J - 1,) to share them, or one row per entry of y in any shape
            that broadcasts with y, e.g. (d, J - 1) for d outcomes with cutpoints of their own.

    Returns:
        `(lower, upper)` in the broadcast shape of y and `cutpoints[..., 0]`.

    Raises:
        ValueError: if cutpoints is a scalar, or, outside of tracing, if y is not an integer in 0, ..., J - 1.
    """
    y, cutpoints = jnp.asarray(y), jnp.asarray(cutpoints)
    cutpoints = cutpoints.astype(jnp.result_type(cutpoints, float))
    if cutpoints.ndim == 0:
        raise ValueError("cutpoints must have shape (..., J - 1), the last axis over the cutpoints.")
    num_categories = cutpoints.shape[-1] + 1
    if _is_concrete(y):
        v = np.asarray(y)
        if not (np.all(v == np.round(v)) and np.all((v >= 0) & (v < num_categories))):
            raise ValueError(f"y must be an integer category in 0, ..., {num_categories - 1}.")
    shape = jnp.broadcast_shapes(y.shape, cutpoints.shape[:-1])
    inf = jnp.full(cutpoints.shape[:-1] + (1,), jnp.inf, cutpoints.dtype)
    edges = jnp.broadcast_to(jnp.concatenate([-inf, cutpoints, inf], axis=-1), shape + (num_categories + 1,))
    k = jnp.broadcast_to(y.astype(jnp.int32), shape)[..., None]
    return jnp.take_along_axis(edges, k, axis=-1)[..., 0], jnp.take_along_axis(edges, k + 1, axis=-1)[..., 0]


def multinomial_probit_constraints(choice: ArrayLike, num_alternatives: int) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The constraints A U > 0 of a multinomial probit choice: choice = argmax_j U_j.

    The rows of A are U_choice - U_j for the other alternatives j in increasing order (A has full row rank J - 1), with
    lower = 0 and upper = inf (McCulloch and Rossi, 1994). For utilities U ~ N(mu, cov), the choice probability is the
    orthant probability of the differences A U ~ N(A mu, A cov A^T) in J - 1 dimensions,
    `mvn_box_log_prob(key, A @ mu, A @ cov @ A.T, lower, upper)`, and `LinearTruncatedMVN.create(mu, cov, A, lower,
    upper)` draws the utilities given the choice. Only differences of utilities are identified, and their covariance
    only up to scale.

    Args:
        choice: the index of the chosen alternative in 0, ..., J - 1, or an integer array of them of any shape. It may
            be traced, e.g. under `vmap` over observations.
        num_alternatives: the number of alternatives J >= 2 (static).

    Returns:
        `(A, lower, upper)`: A of shape `choice.shape + (J - 1, J)` with entries 0, 1 and -1, and lower (zeros) and
        upper (inf) of shape `choice.shape + (J - 1,)`.

    Raises:
        ValueError: if num_alternatives is not an int >= 2, or, outside of tracing, if a choice is out of range.
    """
    num_alternatives = _static_int(num_alternatives, "num_alternatives")
    choice = jnp.asarray(choice)
    if _is_concrete(choice):
        v = np.asarray(choice)
        if not (np.all(v == np.round(v)) and np.all((v >= 0) & (v < num_alternatives))):
            raise ValueError(f"choice must be an integer in 0, ..., {num_alternatives - 1}.")
    choice = choice.astype(jnp.int32)[..., None]
    k = jnp.arange(num_alternatives - 1)
    others = k + (k >= choice)  # the alternatives other than the choice, in increasing order
    A = _one_hot(choice, num_alternatives) - _one_hot(others, num_alternatives)
    return A, *_orthant(A.shape[:-1])


def rank_ordered_constraints(ranking: ArrayLike) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The constraints A U > 0 of a complete ranking U_ranking[0] > U_ranking[1] > ... > U_ranking[J - 1].

    Row k of A is U_ranking[k] - U_ranking[k + 1], so A has J - 1 linearly independent rows, with lower = 0 and upper =
    inf. As for `multinomial_probit_constraints`, the probability of the ranking under U ~ N(mu, cov) is
    `mvn_box_log_prob(key, A @ mu, A @ cov @ A.T, lower, upper)` (the rank-ordered probit).

    Args:
        ranking: (..., J) a permutation of 0, ..., J - 1 (best first) in its last axis, J >= 2. It may be traced.

    Returns:
        `(A, lower, upper)`: A of shape `ranking.shape[:-1] + (J - 1, J)`, lower (zeros) and upper (inf) of shape
        `ranking.shape[:-1] + (J - 1,)`.

    Raises:
        ValueError: if the last axis has fewer than 2 entries, or, outside of tracing, if it is not a permutation.
    """
    ranking = jnp.asarray(ranking)
    if ranking.ndim == 0 or ranking.shape[-1] < 2:
        raise ValueError(f"ranking must have shape (..., J) with J >= 2; got {ranking.shape}.")
    num_alternatives = ranking.shape[-1]
    if _is_concrete(ranking) and not np.array_equal(np.sort(np.asarray(ranking), axis=-1),
                                                    np.broadcast_to(np.arange(num_alternatives), ranking.shape)):
        raise ValueError(f"ranking must be a permutation of 0, ..., {num_alternatives - 1} in its last axis.")
    ranking = ranking.astype(jnp.int32)
    A = _one_hot(ranking[..., :-1], num_alternatives) - _one_hot(ranking[..., 1:], num_alternatives)
    return A, *_orthant(A.shape[:-1])


def _one_hot(index, size):
    # weakly typed, so that A takes the dtype of the other arrays of a problem
    return jnp.where(index[..., None] == jnp.arange(size), 1.0, 0.0)


def _orthant(shape):
    return jnp.full(shape, 0.0), jnp.full(shape, jnp.inf)  # weakly typed, as A


def _static_int(value, name):
    if isinstance(value, jax.core.Tracer) or int(value) != value or int(value) < 2:
        raise ValueError(f"{name} must be a (static) integer >= 2; got {value!r}.")
    return int(value)


# ----------------------------------------------------------------------------------------------------------- censoring


class Conditional(NamedTuple):
    """The law of the unobserved coordinates given the observed ones, returned by `condition_on_observed`.

    Attributes:
        loc: (c,) the conditional mean (the location for the Student-t).
        cov: (c, c) the conditional covariance (the shape matrix for the Student-t).
        df: the conditional degrees of freedom, df + p for the Student-t; None for the normal.
        log_density: the log density of the observed values under their marginal distribution (a scalar).
    """

    loc: jax.Array
    cov: jax.Array
    df: jax.Array | None
    log_density: jax.Array


@jax.default_matmul_precision("highest")
def condition_on_observed(loc: ArrayLike, cov: ArrayLike, observed: ArrayLike, values: ArrayLike, *,
                          df: ArrayLike | None = None) -> Conditional:
    """Conditions N(loc, cov), or the Student-t t_df(loc, cov), on the values of the observed coordinates.

    With O the p observed and C the c other coordinates, and K = cov_CO cov_OO^-1:

    - normal: Y_C | y_O ~ N(loc_C + K (y_O - loc_O), cov_CC - K cov_OC), and y_O has the density of N(loc_O, cov_OO);
    - Student-t with shape matrix cov: Y_C | y_O ~ t_(df + p)(loc_C + K (y_O - loc_O), (df + delta) / (df + p)
      (cov_CC - K cov_OC)), with delta = (y_O - loc_O)^T cov_OO^-1 (y_O - loc_O) (e.g. Ding, 2016), and y_O has the
      density of t_df(loc_O, cov_OO).

    Box probabilities of the unobserved coordinates are then those of `mvn_box_log_prob(key, c.loc, c.cov, ...)` or
    `mvt_box_log_prob(key, c.loc, c.cov, ..., df=c.df)`, and `TruncatedMVN.create(c.loc, c.cov, ...)` (or
    `TruncatedMVT`) draws them exactly: this is the imputation step of censored data.

    Args:
        loc: (d,) mean (location of the Student-t).
        cov: (d, d) positive definite covariance (shape matrix of the Student-t); symmetrized.
        observed: (d,) boolean mask of the observed coordinates, static (a NumPy array or a list; it fixes shapes).
        values: (d,) values; those of the unobserved coordinates are ignored (they may be NaN).
        df: degrees of freedom of the Student-t, a scalar > 0 (keyword-only, traceable and differentiable); None
            (default) for the normal.

    Returns:
        A `Conditional` `(loc, cov, df, log_density)`. With no observed coordinate it is the distribution itself and
        log_density is 0; with none unobserved, loc and cov have shapes (0,) and (0, 0).

    Raises:
        ValueError: for inconsistent shapes or a traced mask; and, as `tiltax.NotPositiveDefiniteError`, outside of
            tracing, if cov restricted to the observed coordinates is not positive definite.
    """
    loc, cov, values = (jnp.asarray(a) for a in (loc, cov, values))
    dtype = jnp.result_type(loc, cov, values, float)
    loc, cov, values = (a.astype(dtype) for a in (loc, cov, values))
    if loc.ndim != 1 or cov.shape != loc.shape * 2 or values.shape != loc.shape:
        raise ValueError(f"loc and values must have shape (d,) and cov shape (d, d); got {loc.shape}, {values.shape} "
                         f"and {cov.shape}. For many observations, vmap over values.")
    obs, rest = _split(observed, loc.shape[0])
    p = obs.size
    cov = 0.5 * (cov + cov.T)
    chol = jnp.linalg.cholesky(cov[np.ix_(obs, obs)])
    if p and _is_concrete(chol) and not np.all(np.isfinite(np.asarray(chol))):
        raise NotPositiveDefiniteError("cov restricted to the observed coordinates is not positive definite.")
    w = jax.scipy.linalg.solve_triangular(chol, values[obs] - loc[obs], lower=True)
    gain = jax.scipy.linalg.solve_triangular(chol, cov[np.ix_(obs, rest)], lower=True)  # chol^-1 cov_OC
    cond_loc = loc[rest] + gain.T @ w
    cond_cov = cov[np.ix_(rest, rest)] - gain.T @ gain
    cond_cov = 0.5 * (cond_cov + cond_cov.T)
    delta = w @ w
    logdet = 2.0 * jnp.sum(jnp.log(jnp.diagonal(chol)))
    if df is None:
        return Conditional(cond_loc, cond_cov, None, -0.5 * (delta + logdet + p * math.log(2 * math.pi)))
    df = jnp.asarray(df, dtype)
    if df.ndim != 0:
        raise ValueError(f"df must be a scalar; got shape {df.shape}.")
    # log Gamma((df + p) / 2) - log Gamma(df / 2) - (p / 2) log(df pi), without the cancellation of the gammaln
    # difference at large df (as in `student_t_log_density`)
    log_density = (_log_gamma_ratio(0.5 * df, 0.5 * p) - 0.5 * p * math.log(2.0 * math.pi) - 0.5 * logdet
                   - 0.5 * (df + p) * jnp.log1p(delta / df))
    return Conditional(cond_loc, (df + delta) / (df + p) * cond_cov, df + p, log_density)


def censored_log_likelihood(key: jax.Array, loc: ArrayLike, cov: ArrayLike, values: ArrayLike, lower: ArrayLike,
                            upper: ArrayLike, observed: ArrayLike, *, df: ArrayLike | None = None,
                            n: int = 10_000) -> tuple[jax.Array, jax.Array]:
    """Estimates the log-likelihood of partly censored data: log f(y_O) + log P(lower_C <= Y_C <= upper_C | y_O).

    The likelihood of a Tobit-type model (Tobin, 1958) for Y ~ N(loc, cov) or t_df(loc, cov), with the coordinates O
    observed exactly and the others, C, only known to lie in intervals: left-censored at a detection limit a
    (lower = -inf, upper = a), right-censored (lower = a, upper = inf) or interval-censored. The density of y_O and the
    conditional law of Y_C come from `condition_on_observed`; the probability is estimated by minimax tilting with
    `mvn_box_log_prob` or `mvt_box_log_prob` (with df + p degrees of freedom), so exp(log_lik) is an unbiased estimate
    of the likelihood, differentiable with respect to loc, cov, the observed values, finite bounds and df. Summed over
    many observations, log_lik is biased by about -0.5 * sum(rel_err**2) (see `mvn_box_log_prob`). For other options
    of the estimator (`ordering="search"`, `qmc`), call those two functions directly.

    Args:
        key: a JAX random key.
        loc: (d,) mean (location of the Student-t).
        cov: (d, d) covariance (shape matrix of the Student-t).
        values: (d,) values; those of the censored coordinates are ignored (they may be NaN).
        lower: (d,) lower bounds of the censored coordinates, or a scalar; ignored for observed coordinates.
        upper: (d,) upper bounds of the censored coordinates, or a scalar; ignored for observed coordinates.
        observed: (d,) static boolean mask of the observed coordinates (NumPy). Observations with different
            censoring patterns need one call (and one compilation under `jit`) per pattern; `vmap` over observations
            that share a pattern.
        df: degrees of freedom of the Student-t (keyword-only); None (default) for the normal. With no observed
            coordinate, df must be at least 1, as in `TruncatedMVT`.
        n: number of points of the estimate (static).

    Returns:
        `(log_lik, rel_err)`: the estimate of the log-likelihood and the relative standard error of the likelihood
        (0 if no coordinate is censored).
    """
    c = condition_on_observed(loc, cov, observed, values, df=df)
    d = jnp.shape(loc)[0]
    _, rest = _split(observed, d)
    if rest.size == 0:
        return c.log_density, jnp.zeros_like(c.log_density)
    lower, upper = (jnp.broadcast_to(jnp.asarray(a), (d,))[rest] for a in (lower, upper))
    if df is None:
        log_p, rel_err = mvn_box_log_prob(key, c.loc, c.cov, lower, upper, n)
    else:
        log_p, rel_err = mvt_box_log_prob(key, c.loc, c.cov, lower, upper, n, df=c.df)
    return c.log_density + log_p, rel_err


def _split(observed, d):
    # indices of the observed and the other coordinates, from a static mask
    if isinstance(observed, jax.core.Tracer):
        raise ValueError("observed must be a static boolean mask (e.g. a NumPy array), not traced: it fixes the "
                         "shapes. Close over it, or pass it as a static argument of jit.")
    observed = np.asarray(observed)
    if observed.shape != (d,) or not np.isin(observed, [0, 1]).all():
        raise ValueError(f"observed must be a boolean mask of shape ({d},); got shape {observed.shape}.")
    observed = observed.astype(bool)
    return np.flatnonzero(observed), np.flatnonzero(~observed)


# ------------------------------------------------------------------------------------------------- monotone transforms


def gaussian_copula_bounds(cdf_lower: ArrayLike, cdf_upper: ArrayLike) -> tuple[jax.Array, jax.Array]:
    """Bounds of the latent normal of a Gaussian copula: Phi^-1(F(l-)) and Phi^-1(F(u)), elementwise.

    In a Gaussian copula model X_i = F_i^-1(Phi(Y_i)) with Y ~ N(0, R), R a correlation matrix, and margins F_i, the
    event l <= X <= u is the box lower < Y <= upper with these bounds, given cdf_lower = F(l-) = P(X < l) and
    cdf_upper = F(u). For discrete margins this makes the probability mass function a box probability; with integer
    margins (Masarotto and Varin, 2012; Nikoloulopoulos, 2013),

        P(X = x) = P(Phi^-1(F_i(x_i - 1)) < Y_i <= Phi^-1(F_i(x_i)) for all i), e.g. with Poisson margins:

        lower, upper = gaussian_copula_bounds(poisson.cdf(x - 1, rate), poisson.cdf(x, rate))
        log_pmf, rel_err = mvn_box_log_prob(key, jnp.zeros(d), R, lower, upper)

    with `jax.scipy.stats.poisson`. Gradients with respect to the margins' parameters flow through the finite bounds,
    those with respect to R through the estimate. Probabilities 0 and 1 map to -inf and inf exactly, with derivative 0.
    A cell of probability 0 (F(l-) = F(u)) is an empty box, which `create` rejects; its probability is 0.

    Phi^-1 is accurate far into the lower tail (`jax.scipy.special.ndtri`, e.g. -37.05 at 1e-300). Far in the upper
    tail, where F rounds to 1, use the survival probabilities S(l-) = P(X >= l) and S(u) = P(X > u) instead: with
    `a, b = gaussian_copula_bounds(S(u), S(l-))`, the bounds are `lower, upper = -b, -a`.

    Args:
        cdf_lower: F(l-), probabilities in [0, 1] of any shape (0 for no lower bound).
        cdf_upper: F(u), probabilities in [0, 1] (1 for no upper bound).

    Returns:
        `(lower, upper)`, the latent bounds, in the shapes of the inputs.
    """
    return _std_normal_quantile(cdf_lower), _std_normal_quantile(cdf_upper)


def lognormal_bounds(lower: ArrayLike, upper: ArrayLike) -> tuple[jax.Array, jax.Array]:
    """Bounds of Y = log X for the bounds of a log-normal X = exp(Y): log(lower) and log(upper), elementwise.

    For Y ~ N(mu, cov), the truncated multivariate log-normal X | lower <= X <= upper is exp(Y) for Y truncated to
    these bounds: `jnp.exp(TruncatedMVN.create(mu, cov, *lognormal_bounds(lower, upper)).sample(key, n))` draws it
    exactly, P(lower <= X <= upper) is the normalizer of Y, and the density of X is f_Y(log x) / prod(x) inside the
    box. Bounds lower <= 0 map to -inf (X > 0 always); an upper bound <= 0 maps to -inf, an empty box.

    Args:
        lower: lower bounds of X, of any shape (-inf or 0 for none).
        upper: upper bounds of X (inf for none).

    Returns:
        `(lower, upper)` of Y, differentiable in the positive finite bounds.
    """
    return _safe_log(lower), _safe_log(upper)


def _std_normal_quantile(p):
    p = jnp.asarray(p)
    p = p.astype(jnp.result_type(p, float))
    inside = (p > 0) & (p < 1)
    x = ndtri(jnp.where(inside, p, 0.5))  # the double where keeps the derivative at 0 and 1 finite (0)
    return jnp.where(inside, x, jnp.where(p <= 0, -jnp.inf, jnp.where(p >= 1, jnp.inf, jnp.nan)))


def _safe_log(x):
    x = jnp.asarray(x)
    x = x.astype(jnp.result_type(x, float))
    positive = x > 0
    return jnp.where(positive, jnp.log(jnp.where(positive, x, 1.0)), jnp.where(jnp.isnan(x), jnp.nan, -jnp.inf))
