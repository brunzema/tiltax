# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Paul Brunzema
"""The multivariate normal on a general polytope {lower <= A x <= upper}, sampled by minimax tilting with exact
projections instead of rows checked by rejection.

The walk runs in coordinates W = B X (the rows of `basis` B in walk order) and draws W_k given the earlier ones from the
section of the projection P_k of the polytope onto (w_1, ..., w_k). That section is an interval whose lower endpoint is
a maximum, and whose upper endpoint a minimum, of affine functions of the earlier coordinates (the rows of P_k that
involve w_k), and it is never empty when the earlier coordinates are in P_{k-1}: every proposal lies in the polytope,
and none is wasted on a row checked afterwards. The log likelihood ratio psi is concave in the proposal (Prekopa), and
the bound psi* is the saddle point of psi with the endpoints smoothed by log-sum-exp, as for `OrderTruncatedMVN`.

The projections come from Fourier-Motzkin elimination on the host (in reverse walk order, with Chernikov's rule and
redundant rows removed by linear programming), which can grow exponentially with the dimension. Above a cap on the
number of rows the elimination stops, and the coordinates not yet projected take their intervals from the rows of the
last projection computed, each row bounding its last coordinate: a proposal can then meet an empty interval, which gives
it weight 0, and sampling stays exact.
"""

from __future__ import annotations

import dataclasses
import math
import warnings
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.typing import ArrayLike

from tiltax import _tilting
from tiltax._engine import (
    Tilted,
    _check_log_normalizer,
    _check_pilot,
    _check_points,
    _is_concrete,
    check_bounds,
    check_setup,
    precision_hint,
    standardize_matrix,
    warn_user,
    whitened_norm,
)
from tiltax._linear import _select_rows
from tiltax._tilting import default_tol, solve_saddle
from tiltax._univariate import normal_box_log_prob, shift_bound, truncated_normal_icdf

_ZERO = 1e-11  # coefficients below this, in rows scaled to a largest coefficient of 1, are zero
_IMPLIED = 1e-10  # a row is redundant if the others bound it to within this (relative to 1 + |h|)
_SMOOTHING_START = 0.05  # the first temperature of the continuation of the smoothed bound
_MIN_PIECES = 8  # the smallest padded number of pieces (see `_bucket`)


class _EmptyPolytope(ValueError):
    """The polytope is empty or has an empty interior (probability 0)."""


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["loc", "A", "row_lower", "row_upper", "lower", "upper", "chol", "perm", "scale_tril", "basis",
                 "lower_coef", "lower_offset", "upper_coef", "upper_offset", "tilt", "log_bound", "acceptance_rate",
                 "converged", "projected", "num_folded"],
    meta_fields=[],
)
@dataclass(frozen=True, repr=False, init=False)
class PolytopeTruncatedMVN(Tilted):
    """N(loc, cov) conditioned on lower <= A X <= upper for any number of rows m, sampled exactly without rejection.

    Build it with `PolytopeTruncatedMVN.create`. It has the methods of `TruncatedMVN`: `sample` draws exact iid samples,
    `log_normalizer` estimates log P(lower <= A X <= upper) with an error bar, `expectation` and `weighted_sample`
    estimate expectations, and `log_prob` is the density. It is a JAX pytree; `create` can be traced in `loc` and `cov`
    (`jit`, `vmap`, `grad`) when `basis` is given as an array, while A, lower, upper and basis are concrete (they fix
    the structure).

    The walk visits the coordinates W = basis X in order and draws each from the section of the projection of the
    polytope onto the coordinates so far: an interval [max of affine pieces, min of affine pieces] of the earlier ones.
    Unlike `LinearTruncatedMVN`, which tilts on a basis of rows and checks the others by rejection, every proposal
    satisfies all rows when the projection is complete (`projected`). The pieces are stored in the whitened coordinates
    z of the walk (W = basis loc + L z with L L^T = basis cov basis^T): coordinate k is drawn from
    [max_i(lower_coef[k, i] @ z + lower_offset[k, i]), min_j(upper_coef[k, j] @ z + upper_offset[k, j])], where only
    the earlier coordinates of z enter (the coefficients of the others are 0) and padding pieces have offsets -inf and
    inf. The numbers n_lower = n_upper are the largest number of pieces of an endpoint rounded up to one of 8, 12, 16,
    24, 32, 48, ..., so that refits with new loc and cov, whose numbers of pieces vary with the data through the default
    basis, mostly reuse the compiled code.

    Attributes:
        loc: the mean of the untruncated normal (shape (d,)).
        A: the constraint matrix, as given (m, d).
        row_lower: the lower bounds of the rows (m,).
        row_upper: their upper bounds (m,).
        lower: -inf (shape (d,)); the engine's box, which the polytope lies in.
        upper: inf (shape (d,)).
        chol: the map basis^-1 L from the walk's whitened coordinates to X - loc; not triangular.
        perm: the identity (the walk's coordinates are the rows of `basis`, in order).
        scale_tril: the lower Cholesky factor of cov.
        basis: the (d, d) basis B of the walk's coordinates W = B X, rows in walk order.
        lower_coef: (d, n_lower, d) coefficients of the lower pieces of each coordinate in whitened units.
        lower_offset: (d, n_lower) their offsets (-inf for padding).
        upper_coef: (d, n_upper, d) coefficients of the upper pieces.
        upper_offset: (d, n_upper) their offsets (inf for padding).
        tilt: the tilting parameter mu* of the walk's coordinates.
        log_bound: `psi*`: exp(log_bound) >= P, and the acceptance rate of `sample` is P / exp(log_bound).
        acceptance_rate: that acceptance rate, roughly estimated from `pilot` proposals in `create` (NaN if `pilot=0`).
        converged: whether the setup succeeded; see `TruncatedMVN`.
        projected: whether the projection is complete (a boolean array, so that problems of the same dimension stack),
            so that every interval is nonempty; if not (the elimination exceeded `max_rows`), the first `num_folded`
            coordinates take their intervals from the rows of the last projection computed, and a proposal that meets
            an empty interval has weight 0.
        num_folded: the number of leading coordinates of the walk without an exact projection (an int array; 0 if
            `projected`).
    """

    loc: jax.Array
    A: jax.Array
    row_lower: jax.Array
    row_upper: jax.Array
    lower: jax.Array
    upper: jax.Array
    chol: jax.Array
    perm: jax.Array
    scale_tril: jax.Array
    basis: jax.Array
    lower_coef: jax.Array
    lower_offset: jax.Array
    upper_coef: jax.Array
    upper_offset: jax.Array
    tilt: jax.Array
    log_bound: jax.Array
    acceptance_rate: jax.Array
    converged: jax.Array
    projected: jax.Array
    num_folded: jax.Array

    @classmethod
    def create(cls, loc: ArrayLike, cov: ArrayLike, A: ArrayLike, lower: ArrayLike, upper: ArrayLike, *,
               basis: ArrayLike | str | None = None, smoothing: float = 0.01, max_rows: int = 4000,
               tol: float | None = None, max_iter: int = 100, pilot: int = 256) -> PolytopeTruncatedMVN:
        """Prepares N(loc, cov) conditioned on lower <= A x <= upper.

        Args:
            loc: (d,) mean of the untruncated normal (may be traced).
            cov: (d, d) positive definite covariance (symmetrized; may be traced).
            A: (m, d) constraint matrix, any m. Concrete.
            lower: (m,) lower bounds or a scalar; -inf for rows bounded above only. Concrete.
            upper: (m,) upper bounds or a scalar; inf for rows bounded below only. Concrete. Requires lower < upper.
            basis: (d, d) invertible matrix B whose rows, in order, are the coordinates W = B X of the walk, or "auto";
                any basis is exact, but the acceptance rate depends strongly on it (see the guide). Default: the basis
                of `LinearTruncatedMVN`, its rows that `create` would tilt on, in the greedy order of their box problem,
                completed by directions uncorrelated with them. "auto" runs the setup also in a second basis, the rows
                along which the normal is most concentrated (smallest standard deviation per unit norm, such as the
                curvatures of a smooth Gaussian process) in the same greedy order and completed likewise, and keeps
                the one with the smaller bound psi*, i.e. the larger acceptance rate P / exp(psi*) (P is the same in
                every basis); this costs one more elimination and solve.
                Both need concrete loc and cov; under `jit`, `vmap` or `grad`, pass
                `basis=PolytopeTruncatedMVN.default_basis(...)` or `auto_basis(...)` computed beforehand. With
                concrete cov, the rows are rescaled to unit variance under it (exact), so that only their directions
                matter.
            smoothing: temperature of the log-sum-exp smoothing of the interval endpoints in the bound, in conditional
                standard deviations; the bound is looser by at most smoothing * log(number of pieces) per endpoint and
                exact where an endpoint has a single piece. Below 0.05, the saddle point is found by continuation from
                0.05 in steps of at most 2.5x (if a smaller temperature fails to converge, the last converged bound,
                which is valid but looser, is kept). The default 0.01 costs two more solves than 0.05 and raised the
                acceptance rate by 1.4x to 13x on convexity constraints with d = 20 to 100.
            max_rows: cap on the rows of an intermediate system of the Fourier-Motzkin elimination; above it the
                elimination stops and the remaining coordinates take their intervals from the rows computed so far
                (with a warning; still exact, see `projected`).
            tol: tolerance of the saddle-point solve (default 1e-10 in float64, 1e-4 in float32).
            max_iter: maximum number of Newton steps per solve.
            pilot: proposals for the pilot estimate of the acceptance rate (0 to skip), as in `TruncatedMVN.create`.

        Returns:
            The prepared `PolytopeTruncatedMVN`.

        Raises:
            ValueError: for inconsistent shapes, traced A, bounds or basis, a singular basis, NaN or non-finite
                parameters, lower >= upper, infeasible constraints, a polytope with empty interior (probability 0),
                or basis="auto" when the setup fails in every candidate basis; and, as
                `tiltax.NotPositiveDefiniteError`, for a covariance that is not positive definite. Under `jit`/`vmap`
                the covariance is not checked, and the results are NaN instead.
        """
        for name, a in (("A", A), ("lower", lower), ("upper", upper), ("basis", basis)):
            if isinstance(a, jax.core.Tracer):
                raise ValueError(f"{name} must be concrete: it fixes the structure of the projections, which are "
                                 "computed on the host. Only loc and cov may be traced.")
        dtype = jnp.result_type(jnp.asarray(loc), jnp.asarray(cov), np.asarray(A), float)
        loc, cov = standardize_matrix("PolytopeTruncatedMVN", ("loc", "cov"), loc, cov, dtype)
        _check_pilot(pilot)
        d = loc.shape[0]
        A_np = np.asarray(A, dtype=float)
        if A_np.ndim != 2 or A_np.shape[1] != d:
            raise ValueError(f"A must have shape (m, {d}); got {A_np.shape}.")
        m = A_np.shape[0]
        try:
            lo_np = np.broadcast_to(np.asarray(lower, dtype=float), (m,)).copy()
            up_np = np.broadcast_to(np.asarray(upper, dtype=float), (m,)).copy()
        except ValueError:
            raise ValueError(f"lower and upper must be scalars or have shape ({m},); got {np.shape(lower)} and "
                             f"{np.shape(upper)}.") from None
        if not np.isfinite(A_np).all():
            raise ValueError("A must be finite.")
        check_bounds(lo_np, up_np, "row")
        if not (isinstance(smoothing, (int, float)) and math.isfinite(smoothing) and smoothing > 0):
            raise ValueError(f"smoothing must be a positive number (a log-sum-exp temperature); got {smoothing!r}.")
        if not isinstance(max_rows, (int, np.integer)) or max_rows < 1:
            raise ValueError(f"max_rows must be a positive int; got {max_rows!r}.")
        if tol is None:
            tol = default_tol(dtype)

        if isinstance(basis, str) and basis != "auto":
            raise ValueError(f"basis must be a (d, d) array, None or 'auto'; got {basis!r}.")
        if basis is None and not _is_concrete(loc, cov):
            raise ValueError("The default basis depends on loc and cov, which are traced here. Pass basis="
                             "PolytopeTruncatedMVN.default_basis(loc, cov, A, lower, upper), computed beforehand "
                             "with concrete arrays (any invertible basis is exact).")
        if isinstance(basis, str) and not _is_concrete(loc, cov):
            raise ValueError("basis='auto' compares the setups in several bases on the host, which needs concrete loc "
                             "and cov; they are traced here. Pass basis=PolytopeTruncatedMVN.auto_basis(loc, cov, A, "
                             "lower, upper), computed beforehand with concrete arrays (any invertible basis is exact).")

        # The host part: the irredundant rows, a strictly feasible point, the basis and the projections.
        A_red, lo_red, up_red, center, scale = _irredundant_rows(A_np, lo_np, up_np)
        taus = jnp.asarray(_temperatures(float(smoothing)), dtype)
        if isinstance(basis, str):
            B, k0, parts = _auto_setup(loc, cov, A_red, lo_red, up_red, center, scale, taus, max_rows, tol, max_iter,
                                       dtype)
        else:
            if basis is None:
                B = _default_basis(np.asarray(loc, float), np.asarray(cov, float), A_red, lo_red, up_red)
            else:
                B = np.asarray(basis, dtype=float)
                if B.shape != (d, d):
                    raise ValueError(f"basis must have shape ({d}, {d}); got {B.shape}.")
                if not np.isfinite(B).all():
                    raise ValueError("basis must be finite.")
                if np.linalg.matrix_rank(B) < d:
                    raise ValueError("basis must be invertible: its rows are the coordinates of the walk.")
            if _is_concrete(cov):
                B = _unit_variance(B, np.asarray(cov, float))
                _check_basis(B, np.asarray(cov, float), dtype)
            pieces, k0 = _walk_pieces(B, *_halfspaces(A_red, lo_red, up_red), center, scale, max_rows)
            parts = _prepare_jit(loc, cov, jnp.asarray(B, dtype), *(jnp.asarray(p, dtype) for p in pieces),
                                 jnp.asarray(center, dtype), taus, tol, max_iter)
        if k0 > 0:
            warn_user(f"The Fourier-Motzkin elimination exceeded max_rows={max_rows} rows; the first {k0} of {d} "
                      "coordinates of the walk take their intervals from the rows computed so far, so that a proposal "
                      "can meet an empty interval (weight 0). Sampling stays exact, but the acceptance rate may be "
                      "lower; raise max_rows, or choose a basis with fewer pieces.")
        parts = check_setup(parts, dtype, ("loc", "cov"), max_iter)
        t = cls(loc=loc, A=jnp.asarray(A_np, dtype), row_lower=jnp.asarray(lo_np, dtype),
                row_upper=jnp.asarray(up_np, dtype), lower=jnp.full((d,), -jnp.inf, dtype),
                upper=jnp.full((d,), jnp.inf, dtype), perm=jnp.arange(d), basis=jnp.asarray(B, dtype),
                acceptance_rate=jnp.full((), jnp.nan, dtype), projected=jnp.asarray(k0 == 0),
                num_folded=jnp.asarray(k0, jnp.int32), **parts)
        return t._with_pilot(pilot)

    @staticmethod
    def default_basis(loc: ArrayLike, cov: ArrayLike, A: ArrayLike, lower: ArrayLike, upper: ArrayLike) -> np.ndarray:
        """The default basis of `create` (on the host, with concrete arrays): pass it as `basis=` under `jit`, `vmap`
        or `grad`.

        The irredundant rows of A that `LinearTruncatedMVN` would tilt on (a maximal linearly independent set, least
        likely to hold first), in the greedy order of the box problem of Y = A_S X, then, if they are fewer than d,
        directions uncorrelated with them under cov; every row scaled to unit variance under cov.
        """
        loc, cov = (np.asarray(a, dtype=float) for a in (loc, cov))
        A = np.asarray(A, dtype=float)
        m = A.shape[0]
        lo, up = (np.broadcast_to(np.asarray(b, dtype=float), (m,)).copy() for b in (lower, upper))
        return _default_basis(loc, 0.5 * (cov + cov.T), *_irredundant_rows(A, lo, up)[:3])

    @staticmethod
    def auto_basis(loc: ArrayLike, cov: ArrayLike, A: ArrayLike, lower: ArrayLike, upper: ArrayLike, *,
                   smoothing: float = 0.01, max_rows: int = 4000, tol: float | None = None,
                   max_iter: int = 100) -> np.ndarray:
        """The basis that `create(basis="auto")` chooses (on the host, with concrete arrays, and the same keyword
        arguments, on which the bounds depend): pass it as `basis=` under `jit`, `vmap` or `grad`.

        It runs the setup of `create` in each candidate basis, so it costs as much as `create(basis="auto")`; the
        rows are scaled to unit variance under cov.
        """
        t = PolytopeTruncatedMVN.create(loc, cov, A, lower, upper, basis="auto", smoothing=smoothing,
                                        max_rows=max_rows, tol=tol, max_iter=max_iter, pilot=0)
        return np.asarray(t.basis, dtype=float)

    def __repr__(self):
        offsets = (self.lower_offset, self.upper_offset)
        if _is_concrete(*offsets):  # the pieces, not the padding
            n = max(int(np.max(np.sum(np.isfinite(np.asarray(o)), axis=-1), initial=0)) for o in offsets)
        else:
            n = max(o.shape[-1] for o in offsets)
        projected = bool(np.all(np.asarray(self.projected))) if _is_concrete(self.projected) else "traced"
        return self._describe(self.chol.shape[:-2], self.chol.dtype, num_rows=self.A.shape[-2], projected=projected,
                              max_pieces=n)

    @jax.default_matmul_precision("highest")
    def log_prob(self, x: ArrayLike, log_normalizer: ArrayLike) -> jax.Array:
        """The log density at points x (..., d) given the log normalizer, -inf where a row fails; see
        `TruncatedMVN.log_prob`. A row may be exceeded by the rounding error of A x (64 eps (1 + |x| |A|^T)), as for
        samples on the boundary."""
        self._check_unbatched("log_prob")
        x = _check_points(x, self.dim, self.chol.dtype)
        _check_log_normalizer(log_normalizer)
        ax = x @ self.A.T
        slack = 64 * float(jnp.finfo(x.dtype).eps) * (1.0 + jnp.abs(x) @ jnp.abs(self.A).T)
        inside = jnp.all((ax >= self.row_lower - slack) & (ax <= self.row_upper + slack), axis=-1)
        return jnp.where(inside, self._log_density(x) - log_normalizer, -jnp.inf)

    # Interface of the shared engine (tiltax._engine).
    @property
    def _rows(self):
        return self.dim

    @property
    def _weight_rows(self):
        return self.dim - 1

    def _log_density(self, x):
        q, logdet = whitened_norm(self.scale_tril, jnp.arange(self.dim), self.loc, x)
        return -0.5 * (q + logdet + self.dim * math.log(2 * math.pi))

    def _walk(self, v, backend="jax"):
        return polytope_walk(self.lower_coef, self.lower_offset, self.upper_coef, self.upper_offset, self.tilt, v)


def pad_pieces(problems: list[PolytopeTruncatedMVN]) -> list[PolytopeTruncatedMVN]:
    """Pads problems of the same dimension to common numbers of pieces and of rows, so that they stack into one batch
    with `jax.tree.map(lambda *a: jnp.stack(a), *problems)` and can be walked under `vmap`.

    Padding pieces have zero coefficients and offsets -inf (lower) or inf (upper), which leaves every interval, the
    walk, the weights and the bound unchanged; padding rows of A are zero with bounds -inf and inf, which leaves
    `log_prob` unchanged.
    """
    problems = list(problems)
    if not problems:
        return problems
    dims = {p.dim for p in problems}
    if len(dims) != 1:
        raise ValueError(f"The problems must have the same dimension to stack; got dimensions {sorted(dims)}.")
    n_lo = max(p.lower_offset.shape[-1] for p in problems)
    n_up = max(p.upper_offset.shape[-1] for p in problems)
    rows = max(p.A.shape[-2] for p in problems)

    def grow(a, axis, size, fill):
        width = [(0, 0)] * a.ndim
        width[axis] = (0, size - a.shape[axis])
        return jnp.pad(a, width, constant_values=fill)

    out = []
    for p in problems:
        out.append(dataclasses.replace(
            p, lower_coef=grow(p.lower_coef, -2, n_lo, 0.0), lower_offset=grow(p.lower_offset, -1, n_lo, -jnp.inf),
            upper_coef=grow(p.upper_coef, -2, n_up, 0.0), upper_offset=grow(p.upper_offset, -1, n_up, jnp.inf),
            A=grow(p.A, -2, rows, 0.0), row_lower=grow(p.row_lower, -1, rows, -jnp.inf),
            row_upper=grow(p.row_upper, -1, rows, jnp.inf)))
    return out


# ---------------------------------------------------------------------------------------------------------- host part
def _halfspaces(A, lower, upper):
    """The finite sides of lower <= A x <= upper as rows g x <= h."""
    fu, fl = np.isfinite(upper), np.isfinite(lower)
    return np.vstack([A[fu], -A[fl]]), np.concatenate([upper[fu], -lower[fl]])


def _scaled(G, h):
    """Rows scaled to a largest coefficient of 1 (all-zero rows are left as they are)."""
    s = np.max(np.abs(G), axis=1)
    s = np.where(s > 0, s, 1.0)
    return G / s[:, None], h / s


def _implied(g, h, G, H):
    """Whether g x <= h follows from G x <= H: the maximum of g x subject to G x <= H (and g x <= h + 1, which bounds
    it) is at most h. Undecided LPs count as not implied, which keeps the row (harmless)."""
    from scipy.optimize import linprog  # a dependency of JAX

    res = linprog(-g, A_ub=np.vstack([G, g]), b_ub=np.r_[H, h + 1.0], bounds=[(None, None)] * g.shape[0],
                  method="highs")
    return res.status == 0 and -res.fun <= h + _IMPLIED * (1.0 + abs(h))


def _irredundant_rows(A, lower, upper):
    """The rows of lower <= A x <= upper with the sides that the others imply set to -inf / inf and rows with neither
    side left removed, a strictly interior point, and the length scale of the polytope there (see `_chebyshev_center`).
    The linear programs run in coordinates centered at that point and scaled by that length, so that their tolerances
    are relative to the polytope rather than to the offsets of the bounds. Raises if the constraints are infeasible or
    the polytope has an empty interior."""
    A, lower, upper = A.copy(), lower.copy(), upper.copy()
    zero = ~np.any(A != 0, axis=1)
    if np.any(zero & ((lower > 0) | (upper < 0))):
        raise _EmptyPolytope("The constraints are infeasible: a zero row of A has bounds that exclude 0.")
    lower[zero], upper[zero] = -np.inf, np.inf
    keep_lo, keep_up = np.isfinite(lower), np.isfinite(upper)
    if not (keep_lo | keep_up).any():
        raise ValueError("No row of A has a finite bound: there is nothing to constrain.")
    center, scale = _chebyshev_center(*_halfspaces(A, lower, upper))
    shift = A @ center
    lo_c, up_c = (lower - shift) / scale, (upper - shift) / scale
    for i in range(len(A)):
        for side in ("lower", "upper"):
            keep = keep_lo if side == "lower" else keep_up
            if not keep[i]:
                continue
            keep[i] = False
            G = np.vstack([-A[keep_lo], A[keep_up]])
            H = np.concatenate([-lo_c[keep_lo], up_c[keep_up]])
            g, b = (-A[i], -lo_c[i]) if side == "lower" else (A[i], up_c[i])
            scale_i = max(np.max(np.abs(g)), 1e-300)
            keep[i] = not (len(G) and _implied(g / scale_i, b / scale_i, *_scaled(G, H)))
    rows = keep_lo | keep_up
    return A[rows], np.where(keep_lo, lower, -np.inf)[rows], np.where(keep_up, upper, np.inf)[rows], center, scale


def _chebyshev_center(G, h):
    """The center of a largest ball in {G x <= h} (radius capped where the polytope is unbounded) and the largest
    distance to a side from there (a length scale of the polytope); raises if the polytope is empty or has empty
    interior. Each pass solves in coordinates centered at the last center and scaled by that distance, so that the
    tolerances of the solver are relative to the polytope, not to its offset from the origin or its size."""
    from scipy.optimize import linprog

    d = G.shape[1]
    norms = np.linalg.norm(G, axis=1)
    G, h = G / norms[:, None], h / norms  # rows of norm 1: slacks are distances
    c = np.zeros(d + 1)
    c[-1] = -1.0
    x, radius = np.zeros(d), 0.0
    for _ in range(3):
        slack = h - G @ x
        scale = float(np.max(np.abs(slack)))
        scale = scale if scale > 0 else 1.0
        res = linprog(c, A_ub=np.c_[G, np.ones(len(G))], b_ub=slack / scale, bounds=[(None, None)] * d + [(0.0, 1.0)],
                      method="highs")
        if res.status == 2:
            raise _EmptyPolytope("The constraints lower <= A x <= upper are infeasible.")
        if res.status != 0:
            raise ValueError(f"Finding a point inside the polytope failed: {res.message}")
        x, radius = x + scale * res.x[:d], res.x[d]
        if radius > 1e-3:  # a ball comparable to the scale: the next pass would not change it
            break
    if not radius > 1e-9:
        raise _EmptyPolytope("The polytope lower <= A x <= upper has an empty interior (some rows force an equality), "
                             "so its probability is 0; eliminate the equalities by conditioning the normal first.")
    return x, float(np.max(h - G @ x))


# Compiled once per shape: called eagerly, its loop would compile again on every call (as in every refit).
_cholperm_jit = jax.jit(_tilting.cholperm, static_argnames=("reorder",))


def _default_basis(loc, cov, A, lower, upper, priority=None):
    """The rows of `_select_rows` (least likely to hold first, or in the order `priority`) in the greedy order of the
    box problem of Y = A_S X, completed by directions uncorrelated with them, at unit variance."""
    rows = np.asarray(_select_rows(*(jnp.asarray(a) for a in (loc, cov, A, lower, upper)), priority=priority)[0], int)
    AS = A[rows]
    loc_y, cov_y = AS @ loc, AS @ cov @ AS.T
    cov_y = 0.5 * (cov_y + cov_y.T)
    perm = np.asarray(_cholperm_jit(jnp.asarray(cov_y), jnp.asarray(lower[rows] - loc_y),
                                    jnp.asarray(upper[rows] - loc_y))[3])
    top = AS[perm]
    if top.shape[0] < A.shape[1]:
        # Completed by directions v with top cov v^T = 0 (the last right singular vectors of top cov), as
        # `_composite._completion` does (not imported, so that the composite distributions can build on this module).
        top = np.concatenate([top, np.linalg.svd(top @ cov)[2][top.shape[0]:]], axis=0)
    return _unit_variance(top, cov)


def _unit_variance(B, cov):
    """The rows of B rescaled to unit variance under cov (exact: the walk is the same), so that the coefficients of a
    row in the walk's coordinates are comparable, as the elimination's zero threshold assumes; B itself if a variance is
    not positive (reported by the setup)."""
    var = np.einsum("ij,jk,ik->i", B, cov, B)
    return B / np.sqrt(var)[:, None] if np.all(var > 0) and np.all(np.isfinite(var)) else B


def _check_basis(B, cov, dtype):
    """Raises if basis cov basis^T is singular to rounding while cov is not, and warns if a Cholesky pivot of its
    correlation is below the square root of the precision: the walk's coordinates are nearly linearly dependent under
    cov, and the factorization (which squares their condition) loses more than half of the digits."""
    try:
        np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        return  # reported by the setup
    C = B @ cov @ B.T
    sd = np.sqrt(np.diag(C))
    try:
        pivot = float(np.min(np.diag(np.linalg.cholesky(C / np.outer(sd, sd))))) ** 2
    except np.linalg.LinAlgError:
        pivot = 0.0
    if not pivot > np.finfo(dtype).eps:
        raise ValueError("The rows of basis are linearly dependent under cov to rounding (basis cov basis^T is "
                         f"singular in {jnp.dtype(dtype)}), although basis and cov are invertible: pass a basis whose "
                         "rows are not nearly parallel.")
    if pivot < math.sqrt(float(np.finfo(dtype).eps)):
        warn_user(f"The coordinates of the walk (the rows of basis) are nearly linearly dependent under cov: a "
                  f"Cholesky pivot of their correlation is {pivot:.1e}, so rounding in {jnp.dtype(dtype)} can bias the "
                  f"walk and its probabilities. Pass a basis whose rows are less correlated under cov."
                  f"{precision_hint(dtype)}")


def _candidate_bases(loc, cov, A, lower, upper):
    """The candidates of basis="auto", one per flag: the default basis (the rows least likely to hold) and the rows
    along which the normal is most concentrated (smallest standard deviation per unit norm of the row, e.g. the
    curvatures of a smooth Gaussian process), in the greedy order of their box problem, each completed by directions
    uncorrelated with them. The second leaves the directions of largest variance, which the rows constrain jointly, to
    the end of the walk, where the exact sections absorb their geometry."""
    sd = np.sqrt(np.einsum("ij,jk,ik->i", A, cov, A))
    concentrated = np.argsort(sd / np.linalg.norm(A, axis=1), kind="stable")
    out = []
    for B in (_default_basis(loc, cov, A, lower, upper), _default_basis(loc, cov, A, lower, upper, concentrated)):
        if not any(_same_flag(C, B) for C in out):
            out.append(B)
    return out


def _same_flag(B1, B2):
    """Whether B2 = T B1 with T lower triangular (to rounding): the leading rows span the same nested subspaces, so
    that the walks, their bounds and their acceptance rates are the same."""
    T = np.linalg.solve(B1.T, B2.T).T
    return bool(np.max(np.abs(np.triu(T, 1))) <= 1e-8 * np.max(np.abs(T)))


class _BlowUp(Exception):
    pass


def _remove_implied(G, h, hist, check):
    """Removes the rows i with check[i] that the remaining rows imply, one after another."""
    keep = np.ones(len(G), bool)
    for i in np.flatnonzero(check):
        keep[i] = False
        keep[i] = not _implied(G[i], h[i], G[keep], h[keep])
    return G[keep], h[keep], hist[keep]


def _deduplicated(G, h, hist, new):
    """Rows with the same direction (to rounding) reduced to the tightest; `new` marks rows still to be checked."""
    key = np.round(G, 9) + 0.0
    order = np.lexsort(np.c_[h, key].T[::-1])  # by direction, then by h
    _, first = np.unique(key[order], axis=0, return_index=True)
    sel = np.sort(order[first])
    return G[sel], h[sel], hist[sel], new[sel]


def _eliminate(G, h, hist, j, eliminated, max_rows):
    """Fourier-Motzkin elimination of coordinate j from G x <= h. Rows that combine more original rows than
    `eliminated` + 1 are redundant (Chernikov's rule) and skipped; the rows that do not involve x_j stay irredundant, so
    only the new combinations are checked by linear programming."""
    c = G[:, j]
    pos, neg = np.flatnonzero(c > _ZERO), np.flatnonzero(c < -_ZERO)
    zero = np.flatnonzero(np.abs(c) <= _ZERO)
    rows, rhs, hists = [G[zero]], [h[zero]], [hist[zero]]
    count = len(zero)
    if len(pos) and len(neg):
        P, N = G[pos] / c[pos, None], G[neg] / -c[neg, None]
        hp, hn = h[pos] / c[pos], h[neg] / -c[neg]
        for a in range(len(pos)):  # one positive row at a time, so that memory stays small
            union = hist[pos[a]][None, :] | hist[neg]
            ok = np.sum(union, axis=1) <= eliminated + 1
            if not ok.any():
                continue
            rows.append(P[a][None, :] + N[ok])
            rhs.append(hp[a] + hn[ok])
            hists.append(union[ok])
            count += int(ok.sum())
            if count > max_rows:
                raise _BlowUp
    G2, h2, hist2 = np.vstack(rows), np.concatenate(rhs), np.vstack(hists)
    new = np.arange(len(G2)) >= len(zero)
    G2[:, j] = 0.0
    nonzero = np.max(np.abs(G2), axis=1) > _ZERO  # rows without variables left (to rounding)
    if np.any(h2[~nonzero] < -_IMPLIED * (1.0 + np.abs(h2[~nonzero]))):
        raise _EmptyPolytope("The constraints lower <= A x <= upper are infeasible.")
    G2, h2 = _scaled(G2[nonzero], h2[nonzero])
    G2[np.abs(G2) <= _ZERO] = 0.0  # cancellation leaves rounding where an eliminated coefficient was
    hist2, new = hist2[nonzero], new[nonzero]
    G2, h2, hist2, new = _deduplicated(G2, h2, hist2, new)
    return _remove_implied(G2, h2, hist2, new)


def _projections(G, h, max_rows):
    """The projections of {G w <= h} onto (w_0..w_k) for k = d-1 down to k0 (levels[k] = (G_k, h_k), coefficients of
    w_{>k} zero), by Fourier-Motzkin elimination of w_{d-1}, w_{d-2}, ...; k0 = 0 if complete, else the lowest level
    computed before the rows of an elimination exceeded max_rows."""
    d = G.shape[1]
    G, h = _scaled(G, h)
    G[np.abs(G) <= _ZERO] = 0.0  # rounding of the change of basis (G B^-1), which would give spurious tiny pieces
    hist = np.eye(len(G), dtype=bool)  # the original rows each row combines
    levels = [None] * d
    levels[d - 1] = (G, h)
    for k in range(d - 1, 0, -1):
        try:
            G, h, hist = _eliminate(G, h, hist, k, d - k, max_rows)
        except _BlowUp:
            return levels, k
        levels[k - 1] = (G, h)
    return levels, 0


def _pieces(levels, k0, d):
    """The pieces of each coordinate's interval in the coordinates w, padded to n pieces (see `_bucket`): rows g
    (d, n, d), right-hand sides h, validity masks and the coefficient of the coordinate itself, for the lower and the
    upper endpoint. Coordinate k takes the rows of level max(k, k0) whose last nonzero coefficient is that of w_k:
    w_k >= ... where it is negative, w_k <= ... where it is positive."""
    lower, upper = [], []
    for k in range(d):
        G, h = levels[max(k, k0)]
        nz = G != 0
        last = np.where(nz.any(axis=1), d - 1 - np.argmax(nz[:, ::-1], axis=1), -1)
        sel = last == k
        g, b = G[sel], h[sel]
        lower.append((g[g[:, k] < 0], b[g[:, k] < 0]))
        upper.append((g[g[:, k] > 0], b[g[:, k] > 0]))

    n = _bucket(max(len(b) for _, b in lower + upper))  # one number for both, which leaves fewer shapes to compile

    def pad(ps):
        g = np.zeros((d, n, d))
        b = np.zeros((d, n))
        valid = np.zeros((d, n))
        for k, (gk, bk) in enumerate(ps):
            g[k, : len(bk)], b[k, : len(bk)], valid[k, : len(bk)] = gk, bk, 1.0
        diag = g[np.arange(d), :, np.arange(d)]  # (d, n): the coefficient of w_k in its own pieces
        return g, b, valid, diag

    return (*pad(lower), *pad(upper))


def _bucket(n):
    """The padded number of pieces for at most n per coordinate: the smallest of 8, 12, 16, 24, 32, 48, ... (steps of
    1.5x and 1.33x) that is at least n. The number of pieces is a static shape, and in a refit loop (the same A and
    bounds, new loc and cov) it varies with the data through the default basis; rounding it up lets refits with similar
    numbers reuse the compiled setup and methods. Padding pieces change nothing (see `pad_pieces`); at most 1.5x of
    them cost about 10% more time in the walk at d = 60, and less at smaller d."""
    if n <= _MIN_PIECES:
        return _MIN_PIECES
    p = 1 << (n - 1).bit_length()  # the next power of two
    return 3 * p // 4 if 3 * p // 4 >= n else p


def _walk_pieces(B, G, h, center, scale, max_rows):
    """The pieces of the walk in the basis B (see `_pieces`) for the rows G x <= h, relative to the interior point, and
    the number of coordinates without an exact projection."""
    G_w = np.linalg.solve(B.T, G.T).T  # the rows in the walk's coordinates W = B X
    # The projections in coordinates centered at the interior point and scaled by the polytope's length scale
    levels, k0 = _projections(G_w, (h - G @ center) / scale, max_rows)
    pieces = list(_pieces(levels, k0, B.shape[0]))
    pieces[1], pieces[5] = scale * pieces[1], scale * pieces[5]  # g (w - B center) <= b
    return pieces, k0


def _padded(pieces, n_lo, n_up):
    """The pieces padded to n_lo lower and n_up upper pieces per coordinate (invalid padding, which changes nothing)."""
    return [np.pad(p, [(0, 0), (0, (n_lo if i < 4 else n_up) - p.shape[1])] + [(0, 0)] * (p.ndim - 2))
            for i, p in enumerate(pieces)]


def _temperatures(smoothing):
    """The continuation of the smoothing temperature: from 0.05 down to `smoothing` in steps of at most 2.5x."""
    if smoothing >= _SMOOTHING_START:
        return (smoothing,)
    steps = math.ceil(math.log(_SMOOTHING_START / smoothing) / math.log(2.5))
    return tuple(_SMOOTHING_START * (smoothing / _SMOOTHING_START) ** (i / steps) for i in range(steps + 1))


# ----------------------------------------------------------------------------------------------------------- JAX part
def _whitened_pieces(g, b, valid, diag, m, L, fill):
    """The pieces in the whitened coordinates: g w <= b with w = m + L z bounds z_k by
    (b - g m - (g L)_{<k} z_{<k}) / (g_k L_kk), from below if g_k < 0 and from above if g_k > 0."""
    d = m.shape[0]
    gl = jnp.einsum("kij,jl->kil", g, L)
    ok = valid > 0
    denom = jnp.where(ok, diag * jnp.diagonal(L)[:, None], 1.0)
    below = jnp.arange(d)[None, :] < jnp.arange(d)[:, None]  # below[k, j]: j < k
    coef = jnp.where(ok[..., None] & below[:, None, :], -gl / denom[..., None], 0.0)
    offset = jnp.where(ok, (b - jnp.einsum("kij,j->ki", g, m)) / denom, fill)
    return coef, offset


def _soft_max(pieces, tau):
    """tau logsumexp(pieces / tau) - tau log(number of finite pieces) <= max(pieces), as in `OrderTruncatedMVN` (with
    the count in the dtype of the pieces); -inf without finite pieces, and finite stand-ins for infinite pieces so that
    derivatives stay finite."""
    finite = jnp.isfinite(pieces)
    count = jnp.sum(finite).astype(pieces.dtype)
    safe = jnp.where(finite, pieces, 0.0)
    top = lax.stop_gradient(jnp.max(jnp.where(finite, safe, -jnp.inf), initial=-jnp.inf))
    top = jnp.where(count > 0, top, 0.0)
    total = jnp.sum(jnp.where(finite, jnp.exp((safe - top) / tau), 0.0))
    lse = top + tau * jnp.log(jnp.where(count > 0, total, 1.0))
    return jnp.where(count > 0, lse - tau * jnp.log(jnp.maximum(count, 1.0)), -jnp.inf)


def _endpoints(coef_lo, off_lo, coef_up, off_up, z, tau=None):
    """The endpoints of every coordinate's interval at one point z (d,): exact, or smoothed with temperature tau."""
    plo = jnp.einsum("kij,j->ki", coef_lo, z) + off_lo
    pup = jnp.einsum("kij,j->ki", coef_up, z) + off_up
    if tau is None:
        return jnp.max(plo, axis=1), jnp.min(pup, axis=1)
    return jax.vmap(_soft_max, (0, None))(plo, tau), -jax.vmap(_soft_max, (0, None))(-pup, tau)


def _psi(y, coef_lo, off_lo, coef_up, off_up, tau=None):
    """psi at y = (z[:-1], mu[:-1]), with the exact endpoints or those smoothed with temperature tau."""
    d = off_lo.shape[0]
    z = jnp.concatenate([y[: d - 1], jnp.zeros(1, y.dtype)])
    mu = jnp.concatenate([y[d - 1 :], jnp.zeros(1, y.dtype)])
    lo, up = _endpoints(coef_lo, off_lo, coef_up, off_up, z, tau)
    a, b = shift_bound(lo, mu), shift_bound(up, mu)
    return jnp.sum(normal_box_log_prob(a, b) + 0.5 * mu**2 - mu * z)


@jax.default_matmul_precision("highest")
def polytope_walk(coef_lo, off_lo, coef_up, off_up, tilt, v):
    """Maps uniforms v (d, n) to proposals Z (d, n) in the walk's whitened coordinates and their log likelihood ratios
    psi (n,): z_k = tilt_k + T, T ~ N(0, 1) truncated to [a_k - tilt_k, b_k - tilt_k], with a_k (b_k) the maximum
    (minimum) of the pieces at the earlier coordinates. An empty interval (possible only without a complete projection)
    gives weight 0; an interval within rounding of empty is treated as in `OrderTruncatedMVN` (no derivative)."""
    d, n = v.shape
    dtype = v.dtype

    def step(carry, k):
        Z, logw = carry
        lo = jnp.max(coef_lo[k] @ Z + off_lo[k][:, None], axis=0)  # rows >= k of Z are still zero
        up = jnp.min(coef_up[k] @ Z + off_up[k][:, None], axis=0)
        mu = tilt[k]
        a, b = shift_bound(lo, mu), shift_bound(up, mu)
        finite = jnp.isfinite(a) & jnp.isfinite(b)
        width = 64.0 * jnp.finfo(dtype).eps * (1.0 + jnp.abs(jnp.where(finite, a, 0.0))
                                               + jnp.abs(jnp.where(finite, b, 0.0)))
        empty = finite & (b < a - width)
        tie = finite & (b - a <= width) & ~empty
        bad = tie | empty
        x, logm = truncated_normal_icdf(jnp.where(bad, 0.0, a), jnp.where(bad, 1.0, b), v[k])
        a_, b_ = lax.stop_gradient((a, b))
        x = jnp.where(tie, a_ + v[k] * (b_ - a_), x)
        x = jnp.where(empty, a_, x)
        logm = jnp.where(tie, normal_box_log_prob(a_, jnp.maximum(b_, a_)), logm)
        logm = jnp.where(empty, -jnp.inf, logm)
        # The draw can leave its interval by a rounding error, which could leave a later interval empty; keep it in.
        z = jnp.clip(mu + x, lo, jnp.maximum(lo, up))
        return (Z.at[k].set(z), logw + logm + 0.5 * mu**2 - mu * z), None

    init = (jnp.zeros_like(v), jnp.zeros((n,), dtype))
    (Z, logw), _ = lax.scan(step, init, jnp.arange(d))
    return Z, logw


def _mean_path(coef_lo, off_lo, coef_up, off_up):
    """The path of conditional means of the untilted walk (mu = 0): a start of the saddle-point solve."""
    d = off_lo.shape[0]

    def step(z, k):
        lo = jnp.max(coef_lo[k] @ z + off_lo[k])
        up = jnp.min(coef_up[k] @ z + off_up[k])
        pl, pu = _tilting._density_terms(lo, up)
        zk = jnp.clip(jnp.where(jnp.isfinite(pl - pu), pl - pu, 0.0), lo, up)
        return z.at[k].set(zk), None

    return lax.scan(step, jnp.zeros(d, off_lo.dtype), jnp.arange(d))[0]


def _prepare(loc, cov, basis, g_lo, b_lo, valid_lo, diag_lo, g_up, b_up, valid_up, diag_up, center, taus, tol,
             max_iter):
    d = loc.shape[0]
    R = jnp.linalg.cholesky(cov)
    m = basis @ loc
    cov_w = basis @ cov @ basis.T
    L = jnp.linalg.cholesky(0.5 * (cov_w + cov_w.T))
    positive = jnp.all(jnp.isfinite(R)) & jnp.all(jnp.isfinite(L))
    R, L = jnp.where(positive, R, jnp.nan), jnp.where(positive, L, jnp.nan)
    chol = jnp.linalg.solve(basis, L)
    m_c = m - basis @ center  # the pieces are relative to the interior point (offsets of the bounds cancel there)
    coef_lo, off_lo = _whitened_pieces(g_lo, b_lo, valid_lo, diag_lo, m_c, L, -jnp.inf)
    coef_up, off_up = _whitened_pieces(g_up, b_up, valid_up, diag_up, m_c, L, jnp.inf)
    pieces = (coef_lo, off_lo, coef_up, off_up)
    if d == 1:  # the interval is constant, and the walk is the exact conditional
        y, tau, converged = jnp.zeros((0,), loc.dtype), None, jnp.asarray(True)
    else:
        frozen = lax.stop_gradient(pieces)

        def solve(y0, tau):
            psi = lambda y: _psi(y, *frozen, tau)
            # psi is NaN where an interval is empty while its gradient may stay finite; such steps are rejected, so
            # that the iteration cannot settle there.
            return solve_saddle(psi, y0, tol, max_iter, admissible=lambda y: jnp.isfinite(psi(y)), split=d - 1)[:2]

        # Start at the path of conditional means; where it fails (e.g. at an empty interval without a complete
        # projection), at the center of a largest ball in the polytope. The saddle point is held fixed under
        # differentiation (the estimator is unbiased for every tilt); log_bound gets the derivative of the bound by the
        # envelope theorem.
        z0 = _mean_path(*frozen)
        z1 = jax.scipy.linalg.solve_triangular(lax.stop_gradient(L), lax.stop_gradient(basis @ center - m), lower=True)
        start = lambda z: jnp.concatenate([z[: d - 1], jnp.zeros(d - 1, z.dtype)])
        y, converged = solve(start(z0), taus[0])
        y, converged = lax.cond(converged, lambda: (y, converged), lambda: solve(start(z1), taus[0]))
        tau = taus[0]
        for i in range(1, taus.shape[0]):  # continuation to smaller temperatures, keeping the last converged bound
            y_i, ok = solve(y, taus[i])
            ok = ok & converged
            y, tau = jnp.where(ok, y_i, y), jnp.where(ok, taus[i], tau)
        y = lax.stop_gradient(y)
    tilt = jnp.concatenate([y[d - 1 :], jnp.zeros(1, loc.dtype)])
    log_bound = _psi(y, *pieces, tau)
    converged = converged & positive & jnp.isfinite(log_bound)
    return dict(chol=chol, scale_tril=R, lower_coef=coef_lo, lower_offset=off_lo, upper_coef=coef_up,
                upper_offset=off_up, tilt=tilt, log_bound=log_bound, converged=converged, positive_definite=positive)


_prepare_jit = jax.jit(jax.default_matmul_precision("highest")(_prepare), static_argnames=("tol", "max_iter"))


def _auto_setup(loc, cov, A, lower, upper, center, scale, taus, max_rows, tol, max_iter, dtype):
    """basis="auto": the setup in each candidate basis (`_candidate_bases`), keeping the smallest bound psi*, i.e. the
    largest acceptance rate P / exp(psi*) (P is the same in every basis, also without a complete projection).
    Candidates whose rows are dependent to rounding or whose setup does not converge are skipped. The pieces are padded
    to common numbers, so that the setup compiles once, and the winner's are cut back. Returns the basis, its number of
    folded coordinates and the prepared parts."""
    cov_np = np.asarray(cov, float)
    G, h = _halfspaces(A, lower, upper)
    tried = []
    for B in _candidate_bases(np.asarray(loc, float), cov_np, A, lower, upper):
        B = _unit_variance(B, cov_np)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # nearly dependent rows: the winner's warning is repeated below
                _check_basis(B, cov_np, dtype)
        except ValueError:
            continue
        tried.append((B, *_walk_pieces(B, G, h, center, scale, max_rows)))
    n_lo = max([c[1][1].shape[1] for c in tried], default=1)
    n_up = max([c[1][5].shape[1] for c in tried], default=1)
    best = None
    for B, pieces, k0 in tried:
        padded = (jnp.asarray(p, dtype) for p in _padded(pieces, n_lo, n_up))
        parts = _prepare_jit(loc, cov, jnp.asarray(B, dtype), *padded, jnp.asarray(center, dtype), taus, tol, max_iter)
        if not bool(parts["positive_definite"]):
            return B, k0, parts  # raised by check_setup
        if bool(parts["converged"]) and (best is None or float(parts["log_bound"]) < float(best[2]["log_bound"])):
            best = B, k0, parts, pieces[1].shape[1], pieces[5].shape[1]
    if best is None:
        raise ValueError(f"The setup failed in every candidate basis of basis='auto' (the tilting problem did not "
                         f"converge within max_iter={max_iter} Newton steps, or the rows were dependent to rounding). "
                         f"Pass a basis, or a larger max_iter.{precision_hint(dtype)}")
    B, k0, parts, n_lo, n_up = best
    _check_basis(B, cov_np, dtype)
    parts = dict(parts, lower_coef=parts["lower_coef"][:, :n_lo], lower_offset=parts["lower_offset"][:, :n_lo],
                 upper_coef=parts["upper_coef"][:, :n_up], upper_offset=parts["upper_offset"][:, :n_up])
    return B, k0, parts
