# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""Truncated multivariate Student-t distribution sampled with minimax tilting (Botev and L'Ecuyer, 2015)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaln
from jax.typing import ArrayLike

from tiltax import _tilting
from tiltax._engine import Tilted, _check_pilot, _is_concrete, check_setup, run_setup, standardize, whitened_norm
from tiltax._univariate import MILLS_CUTOFF, truncated_normal_icdf, upper_tail_offset
from tiltax._walk import tilted_walk


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["loc", "lower", "upper", "df", "chol", "perm", "factor", "scaled_lower", "scaled_upper", "tilt",
                 "radial_tilt", "log_bound", "acceptance_rate", "converged"],
    meta_fields=[],
)
@dataclass(frozen=True, repr=False, init=False)
class TruncatedMVT(Tilted):
    """The multivariate Student-t t_df(loc, shape) truncated to lower <= X <= upper, prepared for exact sampling.

    X = loc + sqrt(df) Z / R with Z ~ N(0, shape) and R ~ chi_df independent. The minimax-tilting proposal draws R
    from a normal N(radial_tilt, 1) truncated to R > 0, then Z by the tilted sequential walk of the normal case with
    the bounds scaled by R / sqrt(df), so every method of `TruncatedMVN` (exact samples, probabilities, expectations,
    gradients, `vmap`) works the same way, with gradients also with respect to `df`. Requires df >= 1, for which the
    accept-reject bound is valid.

    Build it with `TruncatedMVT.create`. The attributes are those of `TruncatedMVN`, with `df` for the degrees of
    freedom and `radial_tilt` for the tilt of R; `chol` factors the reordered `shape` matrix.

    Reference:
        Botev, Z. I. and L'Ecuyer, P. (2015). Efficient probability estimation and simulation of the truncated
        multivariate Student-t distribution. Proceedings of the 2015 Winter Simulation Conference, 380-391.
    """

    loc: jax.Array
    lower: jax.Array
    upper: jax.Array
    df: jax.Array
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

    @classmethod
    def create(cls, loc: ArrayLike, shape: ArrayLike, lower: ArrayLike, upper: ArrayLike, *, df: ArrayLike,
               tol: float | None = None, max_iter: int = 100, pilot: int = 256,
               ordering: str | ArrayLike = "greedy") -> TruncatedMVT:
        """Prepares t_df(loc, shape) truncated to [lower, upper] for sampling and probability estimation.

        Args:
            loc: (d,) location of the untruncated distribution (its mean if df > 1).
            shape: (d, d) positive definite shape (scale) matrix; the covariance is shape * df / (df - 2) for df > 2.
            lower: (d,) lower bounds or a scalar; -inf for unbounded coordinates.
            upper: (d,) upper bounds or a scalar; inf for unbounded coordinates. Requires lower < upper.
            df: degrees of freedom, a scalar >= 1 (keyword-only). For df = inf use `TruncatedMVN`.
            tol: as in `TruncatedMVN.create`.
            max_iter: as in `TruncatedMVN.create`.
            pilot: as in `TruncatedMVN.create`.
            ordering: as in `TruncatedMVN.create`.

        Returns:
            The prepared `TruncatedMVT`.

        Raises:
            ValueError: as in `TruncatedMVN.create`, and for a df that is not a scalar, below 1 or infinite.
        """
        dtype, loc, shape, lower, upper = standardize("TruncatedMVT", ("loc", "shape"), loc, shape, lower, upper)
        _check_pilot(pilot)
        df = jnp.asarray(df, dtype)
        if df.ndim != 0:
            raise ValueError(f"df must be a scalar; got shape {df.shape}.")
        if _is_concrete(df):
            if not np.isfinite(df):
                raise ValueError("df must be finite; for df = inf, use TruncatedMVN.")
            if df < 1:
                raise ValueError("df must be at least 1: for df < 1 the likelihood ratio of R is unbounded.")
        if tol is None:
            tol = _tilting.default_tol(dtype)
        parts = run_setup(_tilting.prepare_t_jit, _tilting.prepare_t_searched, ordering, (loc, shape, lower, upper, df),
                          tol, max_iter)
        parts = check_setup(parts, dtype, ("loc", "shape"), max_iter)
        t = cls(loc=loc, lower=lower, upper=upper, df=df, acceptance_rate=jnp.full((), jnp.nan, dtype), **parts)
        return t._with_pilot(pilot)

    # Interface of the shared engine (tiltax._engine): the first uniform of a proposal draws R, the others the walk.
    @property
    def _rows(self):
        return self.dim + 1

    @property
    def _weight_rows(self):
        return self.dim

    def _log_density(self, x):
        return student_t_log_density(x, self.loc, self.chol, self.perm, self.df)

    def _walk(self, v, backend="jax"):
        eta = self.radial_tilt
        x, _ = truncated_normal_icdf(-eta, jnp.inf, v[0])
        # Far in the tails eta is very negative and eta + x cancels; draw the offset from -eta directly there.
        far = eta < -MILLS_CUTOFF
        R = jnp.where(far, upper_tail_offset(jnp.where(far, -eta, MILLS_CUTOFF), v[0]), eta + x)
        R = jnp.maximum(R, float(jnp.finfo(v.dtype).tiny))
        sq = jnp.sqrt(self.df)
        Z, logw = tilted_walk(self.factor, self.scaled_lower, self.scaled_upper, self.tilt, v[1:], scale=R / sq,
                              logw=_tilting.radial_log_weight(R, eta, self.df))
        return Z * (sq / R), logw


def _log_gamma_ratio(a, h):
    """log Gamma(a + h) - log Gamma(a) - h log a for a > 0 and a small h > 0. For large a the direct difference cancels
    (its terms are O(a log a)); there it comes from Stirling's series, as (a + h - 1/2) log1p(h / a) - h plus the
    difference of the series terms."""
    big = a >= 10.0
    ab = jnp.where(big, a, 10.0)  # stand-ins, so that the unused branch has finite gradients
    ad = jnp.where(big, 1.0, a)
    series = lambda z: 1.0 / (12.0 * z) - 1.0 / (360.0 * z**3) + 1.0 / (1260.0 * z**5)
    stirling = (ab + h - 0.5) * jnp.log1p(h / ab) - h + series(ab + h) - series(ab)
    direct = gammaln(ad + h) - gammaln(ad) - h * jnp.log(ad)
    return jnp.where(big, stirling, direct)


def student_t_log_density(x, loc, chol, perm, df):
    """The log density of t_df(loc, shape) at x (..., d), with chol the Cholesky factor of shape[perm][:, perm].
    Accurate also for large df, where it tends to the normal density."""
    d = x.shape[-1]
    q, logdet = whitened_norm(chol, perm, loc, x)
    return (_log_gamma_ratio(0.5 * df, 0.5 * d) - 0.5 * d * math.log(2.0 * math.pi) - 0.5 * logdet
            - 0.5 * (df + d) * jnp.log1p(q / df))


def mvt_box_log_prob(key: jax.Array, loc: ArrayLike, shape: ArrayLike, lower: ArrayLike, upper: ArrayLike,
                     n: int = 10_000, *, df: ArrayLike, qmc: bool = True, num_shifts: int = 12,
                     ordering: str | ArrayLike = "greedy", tol: float | None = None,
                     max_iter: int = 100) -> tuple[jax.Array, jax.Array]:
    """Estimates log P(lower <= X <= upper) for X ~ t_df(loc, shape), with its relative standard error.

    Equivalent to `TruncatedMVT.create(loc, shape, lower, upper, df=df, pilot=0, ...).log_normalizer(key, n, ...)`;
    arguments and gradients as in `mvn_box_log_prob` (also with respect to `df`).

    Returns:
        `(log_p, rel_err)`: the estimate of log P and the relative standard error of P.
    """
    t = TruncatedMVT.create(loc, shape, lower, upper, df=df, tol=tol, max_iter=max_iter, pilot=0, ordering=ordering)
    return t.log_normalizer(key, n, qmc=qmc, num_shifts=num_shifts)
