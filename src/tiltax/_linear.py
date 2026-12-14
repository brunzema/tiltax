# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""Normal and Student-t distributions under general linear inequality constraints lower <= A x <= upper."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, Self

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from tiltax._engine import (
    _MAX_BATCH_ELEMENTS,
    NotPositiveDefiniteError,
    Prepared,
    StaticFunction,
    _check_count,
    _check_log_normalizer,
    _check_points,
    _check_shifts,
    _expectation,
    _is_concrete,
    check_backend,
    check_bounds,
    precision_hint,
    standardize_matrix,
    warn_if_incomplete,
    warn_user,
    whitened_norm,
)
from tiltax._tmvn import TruncatedMVN
from tiltax._tmvt import TruncatedMVT, student_t_log_density
from tiltax._univariate import normal_box_log_prob


class _LinearTruncated(Prepared):
    """Sampling, probabilities and expectations under linear constraints, shared by `LinearTruncatedMVN` and
    `LinearTruncatedMVT`. A subclass provides `_lift(y, noise)`, which maps draws y of Y = A X (..., m) and random
    noise (..., k) to X, `_noise(key, n, dtype, t)` (a static method: n rows of that noise), and `_log_density(x)`,
    the untruncated log density."""

    @staticmethod
    def _prepare(loc, cov, A, lower, upper, rows, project, names):
        # The fields shared by both subclasses; project(loc_y, cov_y, lower, upper) prepares the problem of Y.
        dtype = jnp.result_type(*(jnp.asarray(a) for a in (loc, cov, A, lower, upper)), float)
        loc, cov = standardize_matrix(names[0], ("loc", names[1]), loc, cov, dtype)
        A, lower, upper = (jnp.asarray(a, dtype) for a in (A, lower, upper))
        d = loc.shape[0]
        if A.ndim != 2 or A.shape[1] != d:
            raise ValueError(f"A must have shape (m, d) with d = {d}; got {A.shape}.")
        m = A.shape[0]
        try:
            lower, upper = jnp.broadcast_to(lower, (m,)), jnp.broadcast_to(upper, (m,))
        except ValueError:
            raise ValueError(f"lower and upper must be scalars or have shape (m,) = ({m},), one bound per row of A; "
                             f"got {lower.shape} and {upper.shape}.") from None
        check_bounds(lower, upper, "row")
        concrete = _is_concrete(loc, cov, A, lower, upper)
        if _is_concrete(A):
            if not np.isfinite(np.asarray(A)).all():
                raise ValueError("A must be finite.")
            if not np.any(np.asarray(A)):
                raise ValueError("A has no nonzero row: there is nothing to constrain.")
        # The covariance must be positive semi-definite: the projected problem only sees A cov A^T, and the noise of X
        # given Y would silently drop negative directions. Outside of tracing this raises; under tracing the results
        # are NaN (and `converged` is False).
        evals = jnp.linalg.eigvalsh(cov)
        psd = evals[0] >= -math.sqrt(float(jnp.finfo(dtype).eps)) * jnp.max(jnp.abs(evals))
        if _is_concrete(psd):
            if not bool(psd):
                raise NotPositiveDefiniteError(f"{names[1]} is not positive definite in {jnp.dtype(dtype)}: it has a "
                                               f"negative eigenvalue beyond rounding.{precision_hint(dtype)}")
        else:
            cov = jnp.where(psd, cov, jnp.nan)
        if rows is None and m > d:
            rows = _select_rows(loc, cov, A, lower, upper)[0]
        elif rows is None and concrete:  # rows linearly dependent under cov, to rounding, are checked by rejection
            sub = _select_rows(loc, cov, A, lower, upper)[0]
            rows = sub if len(sub) < m else None
        if rows is not None:
            sub = np.asarray(rows)  # the indices are static (they fix shapes)
            if (sub.ndim != 1 or not np.issubdtype(sub.dtype, np.integer) or sub.size == 0 or sub.size > d
                    or len(np.unique(sub)) != sub.size or sub.min() < 0 or sub.max() >= m):
                raise ValueError(f"rows must be distinct integer indices of rows of A (at most d = {d} of range({m})); "
                                 f"got {np.asarray(rows).tolist()}.")
            rest = np.setdiff1d(np.arange(m), sub)
            extra = (A[rest], lower[rest], upper[rest])
            A, lower, upper = A[sub], lower[sub], upper[sub]
        else:
            extra = (jnp.zeros((0, d), dtype), jnp.zeros((0,), dtype), jnp.zeros((0,), dtype))
        cov_ax = cov @ A.T
        cov_y = A @ cov_ax
        cov_y = 0.5 * (cov_y + cov_y.T)
        gain = jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(cov_y, lower=True), cov_ax.T).T
        cond = cov - gain @ cov_ax.T
        evals, evecs = jnp.linalg.eigh(0.5 * (cond + cond.T))
        noise_factor = evecs * jnp.sqrt(jnp.clip(evals, 0.0))
        try:
            projected = project(A @ loc, cov_y, lower, upper)
        except NotPositiveDefiniteError as e:
            raise NotPositiveDefiniteError(f"A {names[1]} A^T is not positive definite: some constraint lies (nearly) "
                                           f"in the null space of {names[1]}, or rows of A are nearly linearly "
                                           "dependent.") from e
        # Under tracing, linearly dependent rows cannot be selected out; they make the gain NaN, and the setup fails.
        projected = dataclasses.replace(projected, converged=projected.converged & jnp.all(jnp.isfinite(gain)))
        return dict(projected=projected, loc=loc, A=A, gain=gain, noise_factor=noise_factor, extra_A=extra[0],
                    extra_lower=extra[1], extra_upper=extra[2], chol=jnp.linalg.cholesky(cov))

    @staticmethod
    def select_rows(loc: ArrayLike, cov: ArrayLike, A: ArrayLike, lower: ArrayLike, upper: ArrayLike) -> np.ndarray:
        """Indices of a maximal set of rows of A linearly independent under cov, least likely to hold first (on the
        host). Rows whose variance given the earlier ones is within the square root of the precision of 0, relative to
        their own, count as dependent.

        The rows that `create` tilts on when A has more rows than dimensions or dependent rows; pass them as `rows=`
        to `create` under `jit`, `vmap` or `grad`. The likelihood of a row is that of the normal N(loc, cov) (for the
        Student-t, pass its shape matrix as cov); it only orders the rows.
        """
        loc, cov, A, lower, upper = (jnp.asarray(a, float) for a in (loc, cov, A, lower, upper))
        lower, upper = jnp.broadcast_to(lower, A.shape[:1]), jnp.broadcast_to(upper, A.shape[:1])
        return _select_rows(loc, cov, A, lower, upper)[0]

    @property
    def dim(self) -> int:
        """The dimension d."""
        return self.loc.shape[-1]

    @property
    def log_bound(self):
        """`psi*` of the tilted rows' problem; see `TruncatedMVN`."""
        return self.projected.log_bound

    @property
    def converged(self):
        """Whether the setup succeeded; see `TruncatedMVN`."""
        return self.projected.converged

    @property
    def acceptance_rate(self):
        """The pilot estimate of the tilted rows' acceptance rate (rows checked by rejection lower it further)."""
        return self.projected.acceptance_rate

    def __repr__(self):
        return self._describe(self.loc.shape[:-1], self.loc.dtype, tilted_rows=self.A.shape[-2],
                              rejected_rows=self.extra_A.shape[-2])

    def sample(self, key: jax.Array, n: int, *, batch_size: int | None = None, max_rounds: int | None = None,
               return_info: bool = False, backend: str = "jax") -> jax.Array | tuple[jax.Array, dict]:
        """Draws `n` exact iid samples (n, d); see `TruncatedMVN.sample`.

        With rows checked by rejection, proposals are drawn on the host in rounds until `n` pass, and `info` also holds
        `extra_acceptance`, the fraction of exact draws of the tilted rows that passed. `max_rounds` limits the rounds
        of `TruncatedMVN.sample` (default 1000) or, with rows checked by rejection, the rounds of that loop (default
        100). Rows that could not be filled are NaN.
        """
        self._check_unbatched("sample")
        _check_count(n)
        check_backend(self.projected, backend)
        if self.extra_A.shape[0] == 0:
            x, info = _sample(key, self, n, batch_size, 1000 if max_rounds is None else max_rounds, backend)
        else:
            if not _is_concrete(self.loc, self.gain):
                raise ValueError("Sampling with rows checked by rejection runs on the host; call `sample` outside of "
                                 "jit/vmap (or use `expectation`/`weighted_sample`, which trace).")
            x, info = _sample_with_extra(key, self, n, 100 if max_rounds is None else max_rounds, batch_size, backend)
            if float(info["extra_acceptance"]) < 0.01:
                warn_user(f"Only {float(info['extra_acceptance']):.2%} of the draws passed the rows checked by "
                          "rejection; tiltax.reduce_constraints may remove rows that the others imply.")
        if return_info:
            return x, info
        warn_if_incomplete(info, n)
        return x

    def log_normalizer(self, key: jax.Array, n: int = 10_000, *, qmc: bool = True, num_shifts: int = 12,
                       backend: str = "jax") -> tuple[jax.Array, jax.Array]:
        """Estimates log P(lower <= A X <= upper); see `TruncatedMVN.log_normalizer`.

        With rows checked by rejection, this is log P(subset) + log P(remaining rows | subset), the second factor
        estimated by importance sampling with the same number of points; the relative errors combine. If no point
        satisfies the remaining rows, the estimate is -inf.
        """
        self._check_unbatched("log_normalizer")
        check_backend(self.projected, backend)
        log_p, rel_err = self.projected.log_normalizer(key, n, qmc=qmc, num_shifts=num_shifts, backend=backend)
        if self.extra_A.shape[0] == 0:
            return log_p, rel_err
        (p_rest, _), (se_rest, _), _ = self._masked_expectation(jax.random.fold_in(key, 1), _one, n, qmc, num_shifts,
                                                                backend)
        if _is_concrete(p_rest) and float(p_rest) == 0.0:
            warn_user(f"None of {n} points satisfied the rows checked by rejection, so the estimate of log P is -inf; "
                      "P is below about 1/n times P(tilted rows). Use more points, or reduce_constraints.")
        return log_p + jnp.log(p_rest), jnp.sqrt(rel_err**2 + (se_rest / p_rest) ** 2)

    @jax.default_matmul_precision("highest")
    def log_prob(self, x: ArrayLike, log_normalizer: ArrayLike) -> jax.Array:
        """The log density at points x (..., d) given the log normalizer, -inf where a constraint fails; see
        `TruncatedMVN.log_prob`."""
        self._check_unbatched("log_prob")
        x = _check_points(x, self.dim, self.loc.dtype)
        _check_log_normalizer(log_normalizer)
        slack = 64 * float(jnp.finfo(x.dtype).eps)  # against the rounding of A x for samples on a bound

        def holds(A, lo, up):
            ax = x @ A.T
            tol = slack * (1.0 + jnp.abs(x) @ jnp.abs(A).T)  # the rounding error of A x grows with |A| |x|
            return jnp.all((ax >= lo - tol) & (ax <= up + tol), axis=-1)

        inside = holds(self.A, self.projected.lower, self.projected.upper)
        if self.extra_A.shape[0]:
            inside &= holds(self.extra_A, self.extra_lower, self.extra_upper)
        return jnp.where(inside, self._log_density(x) - log_normalizer, -jnp.inf)

    def expectation(self, key: jax.Array, f: Callable[[jax.Array], Any], n: int = 10_000, *, qmc: bool = True,
                    num_shifts: int = 12, return_info: bool = False, backend: str = "jax") -> tuple:
        """Estimates E[f(X)] without accept-reject; see `TruncatedMVN.expectation`.

        With rows checked by rejection, it is the ratio E[f(X) 1{rows hold}] / E[1{rows hold}] under the subset,
        with the error bar from the spread of the per-group ratios, and `info` also holds `extra_acceptance`.
        """
        self._check_unbatched("expectation")
        _check_count(n)
        _check_shifts(num_shifts)
        check_backend(self.projected, backend)
        if self.extra_A.shape[0] == 0:
            out = _expectation(key, self.projected, _OfY(f), n, qmc, num_shifts, backend, noise=type(self)._noise,
                               aux=self)
            return out if return_info else out[:2]
        (num, den), _, info = self._masked_expectation(key, f, n, qmc, num_shifts, backend)
        g_num, g_den = info["group_estimates"]
        ratio = jax.tree.map(lambda a: a / den, num)
        g_ratio = jax.tree.map(lambda a: a / g_den.reshape((-1,) + (1,) * (a.ndim - 1)), g_num)
        stderr = jax.tree.map(lambda a: jnp.std(a, axis=0, ddof=1) / jnp.sqrt(a.shape[0]), g_ratio)
        if return_info:
            return ratio, stderr, dict(info, extra_acceptance=den, group_estimates=g_ratio)
        return ratio, stderr

    @jax.default_matmul_precision("highest")
    def weighted_sample(self, key: jax.Array, n: int, *, backend: str = "jax") -> tuple[jax.Array, jax.Array]:
        """Draws `n` iid proposals (n, d) and their log importance weights (n,); see `TruncatedMVN.weighted_sample`.

        Proposals that violate a row checked by rejection have weight 0 (log weight -inf); with such rows the weights
        are not differentiable (differentiating raises, as for `log_normalizer`).
        """
        self._check_unbatched("weighted_sample")
        _check_count(n)
        check_backend(self.projected, backend)
        t = self
        if self.extra_A.shape[0]:  # the weights include an indicator, whose derivative autodiff would miss
            t = jax.tree.map(lambda a: _rejection_not_differentiable(a) if jnp.issubdtype(a.dtype, jnp.floating)
                             else a, self)
        ky, ke = jax.random.split(key)
        y, logw = t.projected.weighted_sample(ky, n, backend=backend)
        x = t._lift(y, t._noise(ke, n, y.dtype, t))
        if t.extra_A.shape[0]:
            logw = jnp.where(_satisfies(t, x), logw, -jnp.inf)
        return x, logw

    def astype(self, dtype) -> Self:
        """Casts all floating-point fields; see `TruncatedMVN.astype`."""
        return jax.tree.map(lambda a: a.astype(dtype) if jnp.issubdtype(a.dtype, jnp.floating) else a, self)

    def _check_unbatched(self, method):
        if self.loc.ndim != 1:
            raise ValueError(
                f"This {type(self).__name__} holds a batch of problems (batch shape {self.loc.shape[:-1]}); call "
                f"`{method}` under jax.vmap, e.g. jax.vmap(lambda t, k: t.{method}(k, n))(batch, keys).")

    def _mean_given(self, y):
        # E[X | Y = y] (..., d), the part of the lift shared by both subclasses
        return self.loc + (y - self.A @ self.loc) @ self.gain.T

    def _refine(self, x, y):
        # One refinement step so that A X = Y to rounding (A gain = I), which keeps the constraints satisfied also in
        # float32.
        return x + (y - x @ self.A.T) @ self.gain.T

    def _masked_expectation(self, key, f, n, qmc, num_shifts, backend):
        # (E[f(X) 1{extra rows hold}], E[1{extra rows hold}]) under the tilted rows' distribution, with errors and info.
        # Autodiff would differentiate the indicator as 0 and miss the boundary term, so differentiating raises.
        _check_count(n)
        t = jax.tree.map(lambda a: _rejection_not_differentiable(a) if jnp.issubdtype(a.dtype, jnp.floating) else a,
                         self)
        return _expectation(key, t.projected, _OfYMasked(f), n, qmc, num_shifts, backend, noise=type(self)._noise,
                            aux=t)


_FIELDS = ["projected", "loc", "A", "gain", "noise_factor", "extra_A", "extra_lower", "extra_upper", "chol"]


@partial(jax.tree_util.register_dataclass, data_fields=_FIELDS, meta_fields=[])
@dataclass(frozen=True, repr=False, init=False)
class LinearTruncatedMVN(_LinearTruncated):
    """N(loc, cov) conditioned on lower <= A X <= upper, for a constraint matrix A of shape (m, d).

    Build it with `LinearTruncatedMVN.create`. For A with full row rank m <= d, Y = A X is a box-truncated normal in m
    dimensions, sampled exactly with minimax tilting, and X given Y is Gaussian without constraints; so sampling stays
    exact, and P(lower <= A X <= upper) is the normalizer of Y. The methods are those of `TruncatedMVN`.

    For m > d (e.g. bounds and monotonicity on a grid), or rows that are linearly dependent, `create` tilts on a
    linearly independent subset of rows, those least likely to hold, and the remaining rows are checked by rejection:
    still exact, at an extra acceptance rate of P(remaining rows | subset). Remove implied rows with
    `tiltax.reduce_constraints` first, which often leaves only a few to reject on. Choosing the rows needs concrete
    arrays; pass `rows=` (from `select_rows`) to `create` under `jit`/`vmap`. `sample` loops on the host in this case,
    and results that involve the rows checked by rejection are not differentiable.

    Attributes:
        projected: the `TruncatedMVN` of Y = A X for the tilted rows.
        loc: mean of X before conditioning.
        A: the tilted rows of the constraint matrix.
        gain: cov A^T (A cov A^T)^-1, mapping Y - A loc to E[X | Y] - loc.
        noise_factor: a square root of the conditional covariance cov - gain A cov (rank d - m).
        extra_A: the rows checked by rejection (none if A has full row rank m <= d).
        extra_lower: their lower bounds.
        extra_upper: their upper bounds.
        chol: the lower Cholesky factor of the covariance (for `log_prob`; NaN if the covariance is singular, which has
            no density).
        log_bound: that of `projected`.
        converged: that of `projected`.
        acceptance_rate: that of `projected`.
    """

    projected: TruncatedMVN
    loc: jax.Array
    A: jax.Array
    gain: jax.Array
    noise_factor: jax.Array
    extra_A: jax.Array
    extra_lower: jax.Array
    extra_upper: jax.Array
    chol: jax.Array

    @classmethod
    @jax.default_matmul_precision("highest")
    def create(cls, loc: ArrayLike, cov: ArrayLike, A: ArrayLike, lower: ArrayLike, upper: ArrayLike, *,
               rows: ArrayLike | None = None, tol: float | None = None, max_iter: int = 100, pilot: int = 256,
               ordering: str | ArrayLike = "greedy") -> LinearTruncatedMVN:
        """Prepares N(loc, cov) conditioned on lower <= A x <= upper.

        Args:
            loc: (d,) mean of the unconstrained normal.
            cov: (d, d) positive definite covariance (symmetrized).
            A: (m, d) constraint matrix.
            lower: (m,) lower bounds or a scalar; -inf for rows bounded above only.
            upper: (m,) upper bounds or a scalar; inf for rows bounded below only. Requires lower < upper.
            rows: indices of the linearly independent rows to tilt on, the others being checked by rejection. By
                default all rows if A has full row rank m <= d, else those chosen by `select_rows`, which needs
                concrete arrays. Passing indices computed beforehand (`LinearTruncatedMVN.select_rows`, outside of
                `jit`) makes `create` traceable for any A, e.g. under `vmap` over problems with the same rows. Results
                with rows checked by rejection are not differentiable (they average an indicator).
            tol: as in `TruncatedMVN.create`, for the problem of the tilted rows.
            max_iter: as in `TruncatedMVN.create`.
            pilot: as in `TruncatedMVN.create`.
            ordering: as in `TruncatedMVN.create`.

        Returns:
            The prepared `LinearTruncatedMVN`.
        """
        project = lambda loc_y, cov_y, lo, up: TruncatedMVN.create(loc_y, cov_y, lo, up, tol=tol, max_iter=max_iter,
                                                                   pilot=pilot, ordering=ordering)
        return cls(**cls._prepare(loc, cov, A, lower, upper, rows, project, ("LinearTruncatedMVN", "cov")))

    @staticmethod
    def _noise(key, n, dtype, t):
        return jax.random.normal(key, (n, t.dim), dtype)

    def _lift(self, y, noise):
        # X = E[X | Y] + a draw of the conditional Gaussian noise
        return self._refine(self._mean_given(y) + noise @ self.noise_factor.T, y)

    def _log_density(self, x):
        q, logdet = whitened_norm(self.chol, jnp.arange(self.dim), self.loc, x)
        return -0.5 * (q + logdet + self.dim * math.log(2 * math.pi))


@partial(jax.tree_util.register_dataclass, data_fields=_FIELDS, meta_fields=[])
@dataclass(frozen=True, repr=False, init=False)
class LinearTruncatedMVT(_LinearTruncated):
    """The multivariate Student-t t_df(loc, shape) conditioned on lower <= A X <= upper, for A of shape (m, d).

    Build it with `LinearTruncatedMVT.create`. The reduction is that of `LinearTruncatedMVN`: for A with full row rank
    m <= d, Y = A X is again a t with df degrees of freedom, t_df(A loc, A shape A^T), truncated to a box and sampled
    exactly with minimax tilting, and P(lower <= A X <= upper) is its normalizer (with gradients also with respect to
    df). Given Y = y, X is a t without constraints, with df + m degrees of freedom, location E[X | y] = loc + gain (y -
    A loc) and the conditional shape scaled by (df + delta(y)) / (df + m), where delta(y) is the squared Mahalanobis
    distance of y under A shape A^T: so X = E[X | y] + sqrt((df + delta) / W) noise_factor eps with W ~ chi^2_(df + m)
    and eps standard normal. Rows beyond a linearly independent subset are checked by rejection, as for the normal.

    Attributes:
        projected: the `TruncatedMVT` of Y = A X for the tilted rows (`projected.df` is df).
        loc: location of X before conditioning.
        A, gain, noise_factor, extra_A, extra_lower, extra_upper, chol: as in `LinearTruncatedMVN`, with the shape
            matrix in place of the covariance.
        df: the degrees of freedom (that of `projected`).
    """

    projected: TruncatedMVT
    loc: jax.Array
    A: jax.Array
    gain: jax.Array
    noise_factor: jax.Array
    extra_A: jax.Array
    extra_lower: jax.Array
    extra_upper: jax.Array
    chol: jax.Array

    @classmethod
    @jax.default_matmul_precision("highest")
    def create(cls, loc: ArrayLike, shape: ArrayLike, A: ArrayLike, lower: ArrayLike, upper: ArrayLike, *,
               df: ArrayLike, rows: ArrayLike | None = None, tol: float | None = None, max_iter: int = 100,
               pilot: int = 256, ordering: str | ArrayLike = "greedy") -> LinearTruncatedMVT:
        """Prepares t_df(loc, shape) conditioned on lower <= A x <= upper.

        Args:
            loc: (d,) location of the unconstrained t.
            shape: (d, d) positive definite shape matrix (symmetrized).
            A: (m, d) constraint matrix.
            lower: (m,) lower bounds or a scalar.
            upper: (m,) upper bounds or a scalar. Requires lower < upper.
            df: degrees of freedom, a scalar >= 1 (keyword-only), as in `TruncatedMVT.create`.
            rows: as in `LinearTruncatedMVN.create`.
            tol: as in `TruncatedMVT.create`, for the problem of the tilted rows.
            max_iter: as in `TruncatedMVT.create`.
            pilot: as in `TruncatedMVT.create`.
            ordering: as in `TruncatedMVT.create`.

        Returns:
            The prepared `LinearTruncatedMVT`.
        """
        project = lambda loc_y, shape_y, lo, up: TruncatedMVT.create(loc_y, shape_y, lo, up, df=df, tol=tol,
                                                                     max_iter=max_iter, pilot=pilot, ordering=ordering)
        return cls(**cls._prepare(loc, shape, A, lower, upper, rows, project, ("LinearTruncatedMVT", "shape")))

    @property
    def df(self):
        """The degrees of freedom."""
        return self.projected.df

    @staticmethod
    def _noise(key, n, dtype, t):
        # standard normals for the conditional shape, and in the last column W ~ chi^2_(df + m)
        kz, kw = jax.random.split(key)
        w = jax.random.chisquare(kw, t.projected.df + t.A.shape[-2], (n, 1), dtype)
        return jnp.concatenate([jax.random.normal(kz, (n, t.dim), dtype), w], axis=-1)

    def _lift(self, y, noise):
        p = self.projected
        delta, _ = whitened_norm(p.chol, p.perm, self.A @ self.loc, y)
        scale = jnp.sqrt((p.df + delta) / noise[..., -1])
        return self._refine(self._mean_given(y) + scale[..., None] * (noise[..., :-1] @ self.noise_factor.T), y)

    def _log_density(self, x):
        return student_t_log_density(x, self.loc, self.chol, jnp.arange(self.dim), self.df)


def _one(x):
    return jnp.ones((), x.dtype)


@jax.custom_jvp
def _rejection_not_differentiable(x):
    return x


@_rejection_not_differentiable.defjvp
def _rejection_not_differentiable_jvp(primals, tangents):
    raise TypeError("With rows checked by rejection, probabilities and expectations include an average of an "
                    "indicator, whose derivative autodiff would miss; they are not differentiable. Tilt on all rows "
                    "(full row rank, m <= d) to differentiate.")


def _select_rows(loc, cov, A, lower, upper, priority=None):
    """Indices of a maximal set of rows to tilt on that are linearly independent under cov, least likely to hold first
    (or in the order `priority`), and the rest. A row joins if its variance given the rows before it is above the square
    root of the precision, relative to its own (a pivoted Cholesky factorization of A cov A^T in that order): nearly
    dependent rows would make the factorization of their covariance, which squares their condition, lose more than half
    of the digits."""
    if not _is_concrete(loc, cov, A, lower, upper):
        raise ValueError("More constraints than dimensions (m > d), or linearly dependent rows: choosing the rows to "
                         "tilt on needs concrete arrays. Under jit or vmap, pass rows=LinearTruncatedMVN.select_rows("
                         "...) computed beforehand.")
    mu = A @ loc
    sd = jnp.sqrt(jnp.einsum("ij,jk,ik->i", A, cov, A))
    safe = jnp.where(sd > 0, sd, 1.0)
    log_p = np.asarray(jnp.where(sd > 0, normal_box_log_prob((lower - mu) / safe, (upper - mu) / safe), jnp.inf))
    A_np, cov_np = np.asarray(A, float), np.asarray(cov, float)
    C = A_np @ cov_np @ A_np.T
    var = np.diag(C).copy()
    resid, F = var.copy(), np.zeros((len(A_np), 0))
    tol = math.sqrt(float(jnp.finfo(A.dtype).eps))
    sub = []
    for i in np.argsort(log_p, kind="stable") if priority is None else priority:
        if len(sub) == A_np.shape[1]:
            break
        if not resid[i] > tol * var[i]:
            continue
        col = (C[:, i] - F @ F[i]) / math.sqrt(resid[i])
        F, resid = np.c_[F, col], resid - col**2
        sub.append(int(i))
    rest = sorted(set(range(len(A_np))) - set(sub))
    return np.array(sub, dtype=int), np.array(rest, dtype=int)


@jax.default_matmul_precision("highest")
def _satisfies(t, x):
    # in full precision: with TF32 products on GPUs, float32 draws violated rows checked by rejection
    ax = x @ t.extra_A.T
    return jnp.all((ax >= t.extra_lower) & (ax <= t.extra_upper), axis=-1)


@jax.default_matmul_precision("highest")
def _sample(key, t, n, batch_size, max_rounds, backend):
    ky, kx = jax.random.split(key)
    y, info = t.projected.sample(ky, n, batch_size=batch_size, max_rounds=max_rounds, return_info=True,
                                 backend=backend)
    return t._lift(y, t._noise(kx, n, t.loc.dtype, t)), info


def _sample_with_extra(key, t, n, max_rounds, batch_size, backend):
    # Exact draws for the tilted rows, kept if the other rows hold; rounds sized by the observed pass rate, in powers of
    # two so that few sizes are compiled.
    def pow2(k):
        return min(1 << max(0, math.ceil(math.log2(max(k, 1)))), max(1, _MAX_BATCH_ELEMENTS // t.dim))

    kept, count, drawn, proposed, violations, size = [], 0, 0, 0, 0, pow2(n)
    for rounds in range(1, max_rounds + 1):
        key, k = jax.random.split(key)
        x, info = _sample(k, t, size, batch_size, 1000, backend)
        x = np.asarray(x)
        ok = np.isfinite(x).all(axis=1) & np.asarray(_satisfies(t, x))  # NaN rows: not accepted by the inner sampler
        kept.append(x[ok])
        count, drawn = count + int(ok.sum()), drawn + int(info["num_accepted"])
        proposed += int(info["num_accepted"]) / max(float(info["acceptance_rate"]), 1e-300)
        violations += int(info["bound_violations"])
        if count >= n or (count == 0 and rounds >= 5):  # nothing passed in 5 rounds: give up, rather than loop for long
            break
        # Grow the rounds by the observed pass rate, but at most 8 times while nothing has passed (rows that can never
        # hold would otherwise grow them to the memory cap within two rounds).
        need = 1.2 * (n - count) * max(drawn, 1) / max(count, 1)
        size = pow2(math.ceil(need if count else 8 * size))
    out = np.full((n, t.dim), np.nan, np.asarray(t.loc).dtype)
    rows = np.concatenate(kept)[:n]
    out[: len(rows)] = rows
    info = dict(num_accepted=jnp.asarray(min(count, n)), rounds=jnp.asarray(rounds),
                acceptance_rate=jnp.asarray(count / max(proposed, 1.0)),
                extra_acceptance=jnp.asarray(count / max(drawn, 1)), bound_violations=jnp.asarray(violations))
    return jnp.asarray(out), info


class _OfY(StaticFunction):
    # f of X = lift(Y, noise), as a static function of the proposal Y, the noise and the traced problem `aux`.
    def __call__(self, y, eps, aux):
        return self.f(aux._lift(y, eps))


class _OfYMasked(StaticFunction):
    # (f(X) 1{extra rows hold}, 1{extra rows hold}), for the ratio estimate under rows checked by rejection.
    def __call__(self, y, eps, aux):
        x = aux._lift(y, eps)
        ind = _satisfies(aux, x).astype(x.dtype)
        return jax.tree.map(lambda a: a * ind, self.f(x)), ind
