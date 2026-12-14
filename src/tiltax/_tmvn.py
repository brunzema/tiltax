# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""Truncated multivariate normal distribution sampled with minimax tilting (Botev, 2017)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from tiltax import _tilting
from tiltax._engine import Tilted, _check_pilot, _is_concrete, check_setup, run_setup, standardize, whitened_norm
from tiltax._univariate import NARROW
from tiltax._walk import tilted_walk


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["loc", "lower", "upper", "chol", "perm", "factor", "scaled_lower", "scaled_upper", "tilt",
                 "log_bound", "acceptance_rate", "converged"],
    meta_fields=["narrow"],
)
@dataclass(frozen=True, repr=False, init=False)
class TruncatedMVN(Tilted):
    """N(loc, cov) truncated to the box lower <= X <= upper, prepared for exact sampling by minimax tilting.

    Build it with `TruncatedMVN.create`, which runs the one-off setup (variable order, Cholesky factor, tilting
    parameter); then `sample` draws exact iid samples, `log_normalizer` estimates log P(lower <= X <= upper) with an
    error bar, and `expectation` and `weighted_sample` estimate expectations without accept-reject. It is a JAX pytree:
    it can be passed through `jit`, and `jax.vmap(TruncatedMVN.create)` prepares a batch of problems (with a leading
    batch axis on every field) whose methods are then called under `vmap` as well.

    Attributes:
        loc: the mean of the untruncated normal (shape (d,)).
        lower: the lower bounds (shape (d,)).
        upper: the upper bounds (shape (d,)).
        chol: the lower Cholesky factor of `cov[perm][:, perm]`.
        perm: the variable order.
        log_bound: `psi*`, the log of the accept-reject bound: exp(log_bound) >= P(lower <= X <= upper), and the
            acceptance rate of `sample` is P / exp(log_bound).
        acceptance_rate: that acceptance rate, roughly estimated from `pilot` proposals in `create` (NaN if
            `pilot=0`); it only sizes the rounds of `sample`.
        converged: whether the setup succeeded. Outside of `jit`/`vmap`, `create` raises if `cov` is not positive
            definite and warns if the tilting problem did not converge; under tracing, check this flag. If the
            tilting problem did not converge, `sample` returns NaN, while probabilities and expectations remain valid
            estimates (the estimator is unbiased for any tilt); if `cov` was not positive definite (only possible
            under tracing), every result is NaN, `log_bound` included.
        factor: the proposal's scaled Cholesky factor (an implementation detail, as are the next three).
        scaled_lower: the lower bounds in whitened, reordered coordinates.
        scaled_upper: the upper bounds in whitened, reordered coordinates.
        tilt: the tilting parameter mu*.
        narrow: whether some interval of the walk may be narrower than `tiltax._univariate.NARROW`, which needs the
            inverse CDF's narrow-interval branches (static; True if unknown, e.g. when `create` is traced).

    Reference:
        Botev, Z. I. (2017). The normal law under linear restrictions: simulation and estimation via minimax
        tilting. Journal of the Royal Statistical Society Series B, 79(1), 125-148.
    """

    loc: jax.Array
    lower: jax.Array
    upper: jax.Array
    chol: jax.Array
    perm: jax.Array
    factor: jax.Array
    scaled_lower: jax.Array
    scaled_upper: jax.Array
    tilt: jax.Array
    log_bound: jax.Array
    acceptance_rate: jax.Array
    converged: jax.Array
    narrow: bool = True

    _backends = ("jax", "warp")

    @classmethod
    def create(cls, loc: ArrayLike, cov: ArrayLike, lower: ArrayLike, upper: ArrayLike, *, tol: float | None = None,
               max_iter: int = 100, pilot: int = 256, ordering: str | ArrayLike = "greedy") -> TruncatedMVN:
        """Prepares N(loc, cov) truncated to [lower, upper] for sampling and probability estimation.

        Args:
            loc: (d,) mean of the untruncated normal.
            cov: (d, d) positive definite covariance (symmetrized as (cov + cov.T) / 2, with a warning if it is not
                symmetric). Singular covariances, also with zero variances, are accepted if their pivots are zero
                within rounding: those coordinates are then nearly deterministic given the others.
            lower: (d,) lower bounds or a scalar; -inf for unbounded coordinates.
            upper: (d,) upper bounds or a scalar; inf for unbounded coordinates. Requires lower < upper.
            tol: tolerance on the gradient of the tilting problem, beyond its rounding error (default 1e-10 in
                float64, 1e-4 in float32).
            max_iter: maximum number of Newton steps for the tilting problem.
            pilot: proposals used to estimate the acceptance rate, which only sizes the rounds of `sample`. Pass 0 when
                the problem is only used for probabilities or expectations (the pilot is about a third of the setup
                time on GPUs for d ~ 100).
            ordering: the variable order of the sequential proposal. "greedy" (default): the heuristic of Gibson,
                Glasbey and Elston (1994), as in Botev's code. "search": a local search from there that minimizes
                the bound `psi*`, which raises the acceptance rate `P / exp(psi*)` by the same factor (16 rounds of 64
                transpositions, i.e. 1024 extra setups; worth it for problems with low acceptance rates). Or an
                integer permutation of range(d). Samples and probabilities are exact for every order.

        Returns:
            The prepared `TruncatedMVN`, in the floating dtype of the inputs (float64 needs `jax_enable_x64`).

        Raises:
            ValueError: for inconsistent shapes, NaN or infinite parameters, or lower >= upper; and, as
                `tiltax.NotPositiveDefiniteError` (a ValueError), outside of `jit`/`vmap`, for a covariance that is
                not positive definite at the working precision. Under tracing, such problems give NaN results.
        """
        dtype, loc, cov, lower, upper = standardize("TruncatedMVN", ("loc", "cov"), loc, cov, lower, upper)
        _check_pilot(pilot)
        if tol is None:
            tol = _tilting.default_tol(dtype)
        parts = run_setup(_tilting.prepare_jit, _tilting.prepare_searched, ordering, (loc, cov, lower, upper), tol,
                          max_iter)
        # The intervals of the walk have the widths of the scaled bounds, whatever the proposal, so whether the inverse
        # CDF needs its narrow-interval branches is known here (with the float32 threshold, so that it holds after
        # astype). Under tracing it is unknown, and the branches stay in.
        narrow = True
        if _is_concrete(parts["scaled_lower"], parts["scaled_upper"]):
            narrow = _any_narrow(parts["scaled_lower"], parts["scaled_upper"])
            for flag in (narrow, parts["positive_definite"], parts["converged"]):  # one round trip for the checks
                flag.copy_to_host_async()
        parts = check_setup(parts, dtype, ("loc", "cov"), max_iter)
        narrow = bool(narrow)
        t = cls(loc=loc, lower=lower, upper=upper, acceptance_rate=jnp.full((), jnp.nan, dtype), narrow=narrow,
                **parts)
        return t._with_pilot(pilot)

    # Interface of the shared engine (tiltax._engine): uniforms per proposal, rows that affect the weight, the walk.
    @property
    def _rows(self):
        return self.dim

    @property
    def _weight_rows(self):
        return self.dim - 1

    def _log_density(self, x):
        q, logdet = whitened_norm(self.chol, self.perm, self.loc, x)
        return -0.5 * (q + logdet + self.dim * math.log(2 * math.pi))

    def _walk(self, v, backend="jax"):
        return tilted_walk(self.factor, self.scaled_lower, self.scaled_upper, self.tilt, v, backend=backend,
                           narrow=self.narrow)

    def _walk_from_key(self, key, n, backend):
        # The kernel reproduces the Threefry stream of jax.random.uniform in its default (partitionable) layout only;
        # otherwise its uniforms would differ from those that the backward pass recomputes.
        if (backend != "warp" or not jax.config.jax_threefry_partitionable
                or str(jax.random.key_impl(key)) != "threefry2x32"):
            return super()._walk_from_key(key, n, backend)
        from tiltax import _warp

        # the uniforms of open_uniforms(key, (d, n)), drawn in the kernel
        return _warp.tilted_walk_from_key(self.factor, self.scaled_lower, self.scaled_upper, self.tilt, key, n,
                                          narrow=self.narrow)


@jax.jit
def _any_narrow(lower, upper):
    return jnp.any(upper - lower < NARROW)


def mvn_box_log_prob(key: jax.Array, loc: ArrayLike, cov: ArrayLike, lower: ArrayLike, upper: ArrayLike,
                     n: int = 10_000, *, qmc: bool = True, num_shifts: int = 12, ordering: str | ArrayLike = "greedy",
                     tol: float | None = None, max_iter: int = 100) -> tuple[jax.Array, jax.Array]:
    """Estimates log P(lower <= X <= upper) for X ~ N(loc, cov), with its relative standard error.

    Equivalent to `TruncatedMVN.create(loc, cov, lower, upper, pilot=0, ...).log_normalizer(key, n, ...)`. Accurate
    even for very small probabilities (where plain Monte Carlo or Genz's method return 0), because the tilted proposal
    concentrates on the box. Differentiable with respect to `loc`, `cov` and finite bounds; see
    `TruncatedMVN.log_normalizer` for what the gradient estimates.

    Args:
        key: a JAX random key.
        loc: (d,) mean, as in `TruncatedMVN.create`.
        cov: (d, d) covariance.
        lower: (d,) lower bounds or a scalar.
        upper: (d,) upper bounds or a scalar.
        n: number of points (a Python int), split over `num_shifts` randomly shifted lattices (or iid if `qmc=False`).
        qmc: lattice points (default) or iid points.
        num_shifts: number of independent lattice shifts, at least 2.
        ordering: the variable order, as in `TruncatedMVN.create`.
        tol: the tolerance of the tilting problem.
        max_iter: the maximum number of Newton steps.

    Returns:
        `(log_p, rel_err)`: the estimate of log P and the relative standard error of P.
    """
    t = TruncatedMVN.create(loc, cov, lower, upper, tol=tol, max_iter=max_iter, pilot=0, ordering=ordering)
    return t.log_normalizer(key, n, qmc=qmc, num_shifts=num_shifts)
