# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""Composition-rejection over several box-truncated pieces: truncated mixtures, and normal or Student-t distributions
truncated to a union of boxes, such as the complement of a box."""

from __future__ import annotations

import dataclasses
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, Self

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.scipy.special import logsumexp
from jax.typing import ArrayLike

from tiltax._engine import (
    _MAX_BATCH_ELEMENTS,
    Prepared,
    StaticFunction,
    _check_count,
    _check_log_normalizer,
    _check_points,
    _check_shifts,
    _expectation,
    _is_concrete,
    _not_differentiable,
    _to_original,
    check_backend,
    check_bounds,
    default_batch_size,
    warn_if_incomplete,
    warn_user,
)
from tiltax._polytope import PolytopeTruncatedMVN, _EmptyPolytope, pad_pieces
from tiltax._tmvn import TruncatedMVN
from tiltax._tmvt import TruncatedMVT
from tiltax._univariate import open_uniforms


class _Composite(Prepared):
    """Sampling, probabilities, expectations and densities for targets proportional to

        sum_k w_k f_k(x) 1{x in B_k} c(x),

    with K prepared box-truncated pieces (`components`, a `TruncatedMVN` or `TruncatedMVT` with a leading axis of
    length K, whose boxes are the B_k), log weights log w_k, and c(x) = 1, or c(x) = 1 / N(x) with N(x) the number of
    boxes that contain x if the boxes may overlap (`overlapping`, static). A proposal picks piece k with probability
    q_k proportional to w_k exp(psi*_k), draws from that piece's tilted proposal and is accepted with probability
    c(x) exp(psi_k - psi*_k); accepted draws follow the target exactly, at the acceptance rate P / sum_k w_k
    exp(psi*_k), P = sum_k w_k E_k[c] P_k.

    A piece can also live in a linear frame of its own (`TruncatedUnion` with constraint matrices): it is then the
    box-truncated normal of Y_k = maps[k] X, mapped back by frames[k] = maps[k]^-1, and membership is checked on the
    rows A_k x of its constraints (`rows`, `row_lower`, `row_upper`)."""

    frames = None  # (K, d, d) or None: X = frames[k] Y for the pieces' coordinates Y
    maps = None  # (K, d, d) or None: Y = maps[k] X
    rows = None  # (K, m, d) or None: the constraint rows of the pieces (None: the pieces are boxes in X)
    row_lower = None
    row_upper = None
    _backends = ("jax",)

    def _membership(self):
        # the data that `_inside` tests a point against: the pieces' boxes, or their constraint rows and bounds
        if self.rows is None:
            return self.components.lower, self.components.upper
        return self.rows, self.row_lower, self.row_upper

    @property
    def dim(self) -> int:
        """The dimension d."""
        return self.components.lower.shape[-1]

    @property
    def num_components(self) -> int:
        """The number K of pieces."""
        return self.log_weights.shape[-1]

    @property
    def lower(self):
        """The lower bounds of the pieces' boxes (shape (K, d)). For polytope pieces, these are in the coordinates
        Y_k = maps[k] X of each piece: the bounds of its rows, then -inf; `row_lower` holds them in terms of X."""
        return self.components.lower

    @property
    def upper(self):
        """The upper bounds of the pieces' boxes (shape (K, d)); see `lower`."""
        return self.components.upper

    @property
    def log_bound(self):
        """log sum_k w_k exp(psi*_k), an upper bound of log P; the acceptance rate of `sample` is P / exp(log_bound)."""
        return logsumexp(self.log_weights + self.components.log_bound, axis=-1)

    @property
    def converged(self):
        """Whether the setup of every piece succeeded and some piece has positive weight; see `TruncatedMVN`."""
        return jnp.all(self.components.converged, axis=-1) & jnp.any(jnp.isfinite(self.log_weights), axis=-1)

    @property
    def acceptance_rate(self):
        """The pilot estimate of the acceptance rate of `sample`, sum_k q_k alpha_k with q_k the proposal's piece
        probabilities and alpha_k the pieces' pilot estimates (NaN with `pilot=0`; without the factor c(x) of
        overlapping boxes)."""
        return jnp.sum(self.proposal_probs * self.components.acceptance_rate, axis=-1)

    @property
    def proposal_probs(self):
        """q_k, the probability that a proposal comes from piece k, proportional to w_k exp(psi*_k) (shape (K,)).
        It differs from the target's share pi_k of piece k (`expectation(..., return_info=True)` estimates it) by the
        piece's acceptance rate."""
        return jax.nn.softmax(self.log_weights + self.components.log_bound, axis=-1)

    def __repr__(self):
        return self._describe(self.log_weights.shape[:-1], self.log_weights.dtype, num_components=self.num_components,
                              components=type(self.components).__name__)

    def sample(self, key: jax.Array, n: int, *, batch_size: int | None = None, max_rounds: int = 1000,
               return_info: bool = False, backend: str = "jax") -> jax.Array | tuple[jax.Array, dict]:
        """Draws `n` exact iid samples (n, d) by composition-rejection; see `TruncatedMVN.sample`.

        A round has `batch_size` proposal slots, sized from the pilot acceptance rate as in `TruncatedMVN.sample` (and
        at most 2^27 proposal coordinates in all pieces together). Each piece draws enough proposals per round for its
        expected share of the slots with a margin, rounded up to a power of 4 (pieces of the same size share one
        batched walk); under `jit`, where the shares are unknown, every piece draws `batch_size`. A round ends early,
        before the first slot whose piece has run out, and that slot moves to the next round, so the pieces of the
        slots are iid. `info["acceptance_rate"]` is per slot used, not per proposal drawn. Only `backend="jax"`.
        """
        self._check_unbatched("sample")
        _check_count(n)
        check_backend(self, backend)
        if batch_size is None:
            batch_size = default_batch_size(self.acceptance_rate, n, self.dim)
        _check_count(batch_size, "batch_size")
        q = self.proposal_probs
        known = _is_concrete(q) and bool(np.all(np.isfinite(np.asarray(q))))
        q = np.asarray(q, float) if known else None

        def capacities(b):
            # proposals per piece and round: a few standard deviations above the expected count of its slots, rounded
            # up to a power of 4 so that few sizes are compiled; 0 for pieces that are never proposed
            if q is None:
                return (b,) * self.num_components
            share = b * q
            need = np.ceil(1.1 * share + 4 * np.sqrt(share) + 16)
            size = np.minimum(4 ** np.ceil(np.log(need) / np.log(4)), b).astype(int)
            return tuple(int(c) if p > 0 else 0 for c, p in zip(size, q))

        # Every round draws sum(capacities) proposals of `_rows` coordinates; keep them below the cap.
        rows = self.components._rows
        while batch_size > 1 and rows * sum(capacities(batch_size)) > _MAX_BATCH_ELEMENTS:
            batch_size //= 2
        x, info = _sample(key, self, n, batch_size, capacities(batch_size), max_rounds)
        if return_info:
            return x, info
        warn_if_incomplete(info, n, self.converged)
        return x

    def log_normalizer(self, key: jax.Array, n: int = 10_000, *, qmc: bool = True, num_shifts: int = 12,
                       backend: str = "jax") -> tuple[jax.Array, jax.Array]:
        """Estimates log P = log sum_k w_k E_k[c] P_k with its relative standard error, from `n` points per piece.

        Without overlapping boxes (c = 1), each P_k is estimated by `TruncatedMVN.log_normalizer` independently, so the
        estimate of P is unbiased and the errors combine in quadrature; it is differentiable as in
        `TruncatedMVN.log_normalizer`. With overlapping boxes, each piece's points are weighted by 1 / N(x) (the
        Karp-Luby estimator, also unbiased), and the estimate is not differentiable (N(x) is piecewise constant, so
        autodiff would miss the boundary terms; differentiating raises). The cost is that of K problems with n points,
        e.g. 2d n for the complement of a box in d dimensions. Only `backend="jax"`.
        """
        self._check_unbatched("log_normalizer")
        _check_count(n)
        check_backend(self, backend)
        if not self.overlapping:
            keys = jax.random.split(key, self.num_components)
            log_pk, rel_k = jax.vmap(lambda c, k: c.log_normalizer(k, n, qmc=qmc, num_shifts=num_shifts))(
                self.components, keys)
            terms = self.log_weights + log_pk
            log_p = logsumexp(terms)
            return log_p, jnp.sqrt(jnp.sum((jnp.exp(terms - log_p) * rel_k) ** 2))
        _check_shifts(num_shifts)
        _, _, info = self._estimates(key, _one, n, qmc, num_shifts)
        group_p = jnp.exp(info["group_log_c"] - jnp.max(info["group_log_c"]))  # (G,)
        log_p = info["log_c"]
        return log_p, jnp.std(group_p, ddof=1) / jnp.sqrt(group_p.shape[0]) / jnp.mean(group_p)

    def expectation(self, key: jax.Array, f: Callable[[jax.Array], Any], n: int = 10_000, *, qmc: bool = True,
                    num_shifts: int = 12, return_info: bool = False, backend: str = "jax") -> tuple:
        """Estimates E[f(X)] without accept-reject, with `n` points per piece; see `TruncatedMVN.expectation`.

        Each piece gives self-normalized importance-sampling estimates of E_k[c f] and E_k[c] and an estimate of P_k
        from the same points, and E[f(X)] = sum_k w_k P_k E_k[c f] / sum_k w_k P_k E_k[c]. The error bar comes from
        the spread of this combination over the lattice groups. `info` holds `log_normalizer`, `component_weights`
        (the estimates of pi_k = w_k P_k E_k[c] / P, each piece's share of the target) and `group_estimates`. Only
        `backend="jax"`.
        """
        self._check_unbatched("expectation")
        _check_count(n)
        _check_shifts(num_shifts)
        check_backend(self, backend)
        estimate, groups, info = self._estimates(key, f, n, qmc, num_shifts)
        stderr = jax.tree.map(lambda a: jnp.std(a, axis=0, ddof=1) / jnp.sqrt(a.shape[0]), groups)
        if return_info:
            info = dict(log_normalizer=info["log_c"], component_weights=info["pi"], group_estimates=groups)
            return estimate, stderr, info
        return estimate, stderr

    def weighted_sample(self, key: jax.Array, n: int, *, backend: str = "jax") -> tuple[jax.Array, jax.Array]:
        """Draws `n` proposals (n, d) and their log importance weights (n,); see `TruncatedMVN.weighted_sample`.

        The proposals are stratified over the pieces: n_k of them from piece k, in the order of the pieces, with n_k
        about n q_k (`proposal_probs`; at least one for every piece with q_k > 0), or n / K each under tracing (`jit`,
        `vmap`, `grad`), where q is unknown. So they are not iid, but the weights (n q_k / n_k) exp(psi_k - psi*_k) c(x)
        keep the estimates of `TruncatedMVN.weighted_sample`: sum(w f(x)) / sum(w) estimates E[f(X)], and
        mean(w) * exp(log_bound) estimates P. They are differentiable, except with overlapping pieces, where
        differentiating raises (as for `log_normalizer`). Only `backend="jax"`.

        Args:
            key: a JAX random key.
            n: number of proposals, a Python int, at least the number of pieces that are proposed.
            backend: "jax".

        Returns:
            `(x, log_w)`: proposals of shape (n, d) and their log weights (n,).
        """
        self._check_unbatched("weighted_sample")
        _check_count(n)
        check_backend(self, backend)
        counts = _allocation(self.proposal_probs, n)
        capacities = tuple(0 if c == 0 else int(4 ** math.ceil(math.log(c, 4) - 1e-9)) for c in counts)
        return _weighted_sample(key, self, n, jnp.asarray(counts), capacities)

    @jax.default_matmul_precision("highest")
    def log_prob(self, x: ArrayLike, log_normalizer: ArrayLike) -> jax.Array:
        """The log density at points x (..., d) given the log normalizer, log sum_k w_k f_k(x) 1{x in B_k} c(x) - log P,
        -inf outside every box; see `TruncatedMVN.log_prob`."""
        self._check_unbatched("log_prob")
        x = _check_points(x, self.dim, self.log_weights.dtype)
        _check_log_normalizer(log_normalizer)
        inside = _inside(x, self._membership())  # (K, ...)
        if self.maps is None:
            log_f = jax.vmap(lambda c: c._log_density(x))(self.components)  # (K, ...)
        else:  # the density of X = frames[k] Y_k: f_Y(maps[k] x) |det maps[k]|
            log_f = jax.vmap(lambda c, M: c._log_density(x @ M.T) + jnp.linalg.slogdet(M)[1])(self.components,
                                                                                               self.maps)
        log_w = self.log_weights.reshape((-1,) + (1,) * (log_f.ndim - 1))
        terms = jnp.where(inside, log_w + log_f, -jnp.inf)
        log_f = logsumexp(terms, axis=0)
        if self.overlapping:
            log_f = log_f - jnp.log(jnp.maximum(jnp.sum(inside, axis=0), 1))
        return jnp.where(jnp.any(inside, axis=0), log_f - log_normalizer, -jnp.inf)

    def astype(self, dtype) -> Self:
        """Casts all floating-point fields; see `TruncatedMVN.astype`."""
        return jax.tree.map(lambda a: a.astype(dtype) if jnp.issubdtype(a.dtype, jnp.floating) else a, self)

    def _check_unbatched(self, method):
        if self.log_weights.ndim != 1:
            raise ValueError(
                f"This {type(self).__name__} holds a batch of problems (batch shape {self.log_weights.shape[:-1]}); "
                f"call `{method}` under jax.vmap, e.g. jax.vmap(lambda t, k: t.{method}(k, n))(batch, keys).")

    def _estimates(self, key, f, n, qmc, num_shifts):
        # Per piece, self-normalized estimates of (E_k[c f], E_k[c]) and the estimates of P_k (in total and per lattice
        # group), combined into E[f] = sum_k w_k P_k E_k[c f] / sum_k w_k P_k E_k[c] and P = sum_k w_k P_k E_k[c].
        comps, membership = self.components, self._membership()
        if self.overlapping:
            comps, membership = jax.tree.map(lambda a: _union_not_differentiable(a)
                                             if jnp.issubdtype(a.dtype, jnp.floating) else a, (comps, membership))
        g = _Weighted(f, self.overlapping, self.frames is not None)
        keys = jax.random.split(key, self.num_components)
        frames = jnp.zeros((self.num_components, 0, 0)) if self.frames is None else self.frames
        (num_k, den_k), _, info_k = jax.vmap(
            lambda c, k, F: _expectation(k, c, g, n, qmc, num_shifts, aux=(F, membership)))(comps, keys, frames)
        g_num, g_den = info_k["group_estimates"]  # (K, G, ...), (K, G)
        log_c = self.log_weights + info_k["log_normalizer"] + jnp.log(den_k)  # log w_k P_k E_k[c], (K,)
        group_log_c = self.log_weights[:, None] + info_k["group_log_normalizers"] + jnp.log(g_den)  # (K, G)
        pi = jax.nn.softmax(log_c)
        group_pi = jax.nn.softmax(group_log_c, axis=0)
        # E[f] = sum_k pi_k E_k[c f] / E_k[c]
        estimate = jax.tree.map(lambda a: jnp.tensordot(pi / den_k, a, axes=([0], [0])), num_k)
        groups = jax.tree.map(lambda a: jnp.einsum("kg,kg...->g...", group_pi / g_den, a), g_num)
        info = dict(log_c=logsumexp(log_c), group_log_c=logsumexp(group_log_c, axis=0), pi=pi)
        return estimate, groups, info


def _expand(bounds, x):
    # bounds (K, d) broadcast against points x (..., d) with a leading axis of length K
    return bounds.reshape((bounds.shape[0],) + (1,) * (x.ndim - 1) + (bounds.shape[-1],))


def _one(x):
    return jnp.ones((), x.dtype)


def _inside(x, membership):
    """Whether the points x (..., d) lie in each piece (K, ...): `membership` holds the pieces' boxes (lower, upper)
    (K, d), or their constraint rows (K, m, d) and bounds (K, m), checked with a tolerance for the rounding of A x
    (draws on a facet, mapped back from the coordinates of their piece)."""
    if len(membership) == 2:
        lower, upper = membership
        return jnp.all((x[None] >= _expand(lower, x)) & (x[None] <= _expand(upper, x)), axis=-1)
    A, lower, upper = membership
    ax = jnp.einsum("kmd,...d->k...m", A, x)
    tol = 64 * float(jnp.finfo(x.dtype).eps) * (1.0 + jnp.einsum("kmd,...d->k...m", jnp.abs(A), jnp.abs(x)))
    return jnp.all((ax >= _expand(lower, x) - tol) & (ax <= _expand(upper, x) + tol), axis=-1)


def _count(x, membership):
    """The number of pieces that contain the point x (d,), at least 1 (the piece that proposed it contains it, up to
    rounding)."""
    return jnp.maximum(jnp.sum(_inside(x, membership)), 1)


class _Weighted(StaticFunction):
    # (c(x) f(x), c(x)) for points y of a piece's coordinates, x = F y (`framed`; else x = y), with c(x) = 1 / N(x)
    # for overlapping pieces, else c = 1; aux = (F, the membership data).
    def __init__(self, f, overlapping, framed=False):
        super().__init__(f)
        self.overlapping, self.framed = overlapping, framed

    def __hash__(self):
        return hash((self.f, self.overlapping, self.framed))

    def __eq__(self, other):
        return (super().__eq__(other) and other.overlapping == self.overlapping and other.framed == self.framed)

    def __call__(self, y, eps, aux):
        frame, membership = aux
        x = frame @ y if self.framed else y
        c = 1.0 / _count(x, membership) if self.overlapping else jnp.ones((), x.dtype)
        c = c.astype(x.dtype)
        return jax.tree.map(lambda a: a * c, self.f(x)), c


@jax.custom_jvp
def _union_not_differentiable(x):
    return x


@_union_not_differentiable.defjvp
def _union_not_differentiable_jvp(primals, tangents):
    raise TypeError("With overlapping boxes, probabilities and expectations weight each point by 1 / N(x), which is "
                    "piecewise constant, and autodiff would miss the boundary terms of its derivative; they are not "
                    "differentiable. Split the union into disjoint boxes (TruncatedUnion with disjoint=True) to "
                    "differentiate.")


def _prepare_each(make, args, K, what):
    """`make(*args_k)` for k < K, one at a time: errors name the piece (`what` k), and each distinct warning is given
    once."""
    parts = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for k in range(K):
            try:
                parts.append(make(*(a[k] for a in args)))
            except ValueError as e:
                raise type(e)(f"{what} {k}: {e}") from e
    for message in dict.fromkeys(str(w.message) for w in caught):
        warn_user(message)
    return parts


def _stack(make, args, K, normal, what="component"):
    """The pieces `make(*args_k)` for k < K, prepared one at a time and stacked when the arguments are concrete (see
    `_prepare_each`), else by `vmap`."""
    if _is_concrete(*args):
        parts = _prepare_each(make, args, K, what)
        if normal:
            narrow = any(p.narrow for p in parts)
            parts = [dataclasses.replace(p, narrow=narrow) for p in parts]
        return jax.tree.map(lambda *a: jnp.stack(a), *parts)
    return jax.vmap(make)(*args)


@partial(jax.tree_util.register_dataclass, data_fields=["components", "log_weights"], meta_fields=["overlapping"])
@dataclass(frozen=True, repr=False, init=False)
class TruncatedMixture(_Composite):
    """The mixture sum_k w_k N(loc_k, cov_k) (or of Student-t components), each component truncated to a box: the
    density is sum_k w_k f_k(x) 1{lower_k <= x <= upper_k} / P with P = sum_k w_k P_k, P_k the probability of its box
    under component k.

    With one box for all components, this is the mixture truncated to the box; in general, it is the mixture of the
    truncated components with the weights pi_k = w_k P_k / P, which are unknown. Sampling needs no estimate of them: a
    proposal picks component k with probability proportional to w_k exp(psi*_k), the minimax-tilting bound of P_k,
    draws from that component's tilted proposal and is accepted with probability exp(psi_k(Z) - psi*_k). An accepted
    draw has density proportional to w_k f_k(x) on its box (the bounds cancel), so the draws are exact and iid, at the
    acceptance rate P / sum_k w_k exp(psi*_k).

    Build it with `TruncatedMixture.create`. The components are prepared once, as a batch (`components` has a leading
    axis of length K), and `log_normalizer`, `expectation` and `log_prob` combine their estimates.

    Attributes:
        components: the K components, a `TruncatedMVN` or `TruncatedMVT` with a leading batch axis.
        log_weights: the normalized log mixture weights log w_k (shape (K,)).
        overlapping: False (static): the components' densities add up, without the 1 / N(x) of `TruncatedUnion`.
    """

    components: TruncatedMVN | TruncatedMVT
    log_weights: jax.Array
    overlapping: bool = False

    @classmethod
    def create(cls, weights: ArrayLike, locs: ArrayLike, covs: ArrayLike, lower: ArrayLike, upper: ArrayLike, *,
               df: ArrayLike | None = None, tol: float | None = None, max_iter: int = 100, pilot: int = 256,
               ordering: str | ArrayLike = "greedy") -> TruncatedMixture:
        """Prepares the mixture of K components, truncated to [lower, upper] (one box, or one per component).

        Args:
            weights: (K,) positive mixture weights (normalized here).
            locs: (K, d) component means (locations for the Student-t).
            covs: (K, d, d) component covariances (shape matrices for the Student-t).
            lower: (d,) lower bounds or a scalar, shared by all components, or (K, d), one box per component.
            upper: (d,), a scalar or (K, d) upper bounds.
            df: None for normal components, or the degrees of freedom of Student-t components, a scalar or (K,).
            tol: as in `TruncatedMVN.create`, for every component.
            max_iter: as in `TruncatedMVN.create`.
            pilot: as in `TruncatedMVN.create`; the components' pilot estimates size the rounds of `sample`.
            ordering: "greedy", "search" or a permutation, as in `TruncatedMVN.create`, for every component.

        Returns:
            The prepared `TruncatedMixture`.
        """
        # one floating dtype for all inputs (integer inputs would truncate the bounds); lists are array-like too
        dtype = jnp.result_type(*(jnp.asarray(a) for a in (weights, locs, covs, lower, upper)), float)
        weights, locs, covs = (jnp.asarray(a, dtype) for a in (weights, locs, covs))
        if weights.ndim != 1 or locs.ndim != 2 or covs.ndim != 3 or not (
                weights.shape[0] == locs.shape[0] == covs.shape[0]):
            raise ValueError(f"weights, locs and covs must have shapes (K,), (K, d) and (K, d, d); got "
                             f"{weights.shape}, {locs.shape} and {covs.shape}.")
        K, d = locs.shape
        if _is_concrete(weights) and not (np.all(np.asarray(weights) > 0) and np.all(np.isfinite(weights))):
            raise ValueError("The mixture weights must be positive and finite.")
        log_w = jnp.log(weights) - logsumexp(jnp.log(weights))
        try:
            lowers, uppers = (jnp.broadcast_to(jnp.asarray(b, dtype), (K, d)) for b in (lower, upper))
        except ValueError:
            raise ValueError(f"lower and upper must be scalars, of shape (d,) = ({d},) (one box) or of shape (K, d) = "
                             f"({K}, {d}) (one box per component); got {np.shape(lower)} and "
                             f"{np.shape(upper)}.") from None
        opts = dict(tol=tol, max_iter=max_iter, pilot=pilot, ordering=ordering)
        if df is None:
            make = lambda loc, cov, lo, up, _: TruncatedMVN.create(loc, cov, lo, up, **opts)
            dfs = jnp.zeros(K)
        else:
            make = lambda loc, cov, lo, up, nu: TruncatedMVT.create(loc, cov, lo, up, df=nu, **opts)
            dfs = jnp.broadcast_to(jnp.asarray(df), (K,))
        components = _stack(make, (locs, covs, lowers, uppers, dfs), K, df is None)
        return cls(components=components, log_weights=log_w.astype(components.chol.dtype))


@partial(jax.tree_util.register_dataclass,
         data_fields=["components", "log_weights", "frames", "maps", "rows", "row_lower", "row_upper"],
         meta_fields=["overlapping"])
@dataclass(frozen=True, repr=False, init=False)
class TruncatedUnion(_Composite):
    """N(loc, cov) (or a Student-t) truncated to a union of boxes or polytopes B_1 u ... u B_K, for example the
    complement of a box or of a polytope.

    The density is f(x) 1{x in U} / P(X in U). Each piece is prepared as a box-truncated problem with the bound
    exp(psi*_k) >= P(X in B_k): a box directly, a polytope {lower_k <= A_k x <= upper_k} with m <= d linearly
    independent rows as the box-truncated normal of Y_k = M_k X, where M_k completes A_k by a basis of the directions
    with Cov(A_k X, .) = 0 (unconstrained, independent coordinates of Y_k), mapped back by M_k^-1. A proposal picks
    piece k with probability proportional to exp(psi*_k), draws from its tilted proposal and is accepted with
    probability exp(psi_k - psi*_k) / N(x), where N(x) is the number of pieces that contain x (the Karp-Luby-Madras
    weight; N = 1 for disjoint pieces). Accepted draws have density proportional to sum_k f(x) 1{x in B_k} / N(x) = f(x)
    1{x in U}: exact and iid. The probability P(X in U) = sum_k E[1{X in B_k} / N(X)] is estimated piece by piece, so it
    keeps the relative accuracy of the pieces: the complement of a box or polytope, split into disjoint pieces by
    `outside`, gives the probability of leaving it with relative accuracy even when it is 1e-12, where 1 - P-hat(box)
    has none.

    Build it with `TruncatedUnion.create` (any boxes or polytopes) or `TruncatedUnion.outside` (the complement of a box
    or polytope). Polytopes with more rows than dimensions are `PolytopeTruncatedMVN` pieces, walked on the exact
    projections of their polytope (normal only, with concrete arguments).

    Attributes:
        components: the K pieces, a `TruncatedMVN`, `TruncatedMVT` or `PolytopeTruncatedMVN` with a leading batch
            axis, in the coordinates of each piece (X itself for boxes and `PolytopeTruncatedMVN`).
        log_weights: log 1 = 0 for every piece (-inf for the empty pieces of `outside`).
        frames: (K, d, d) maps from the pieces' coordinates to X (None for boxes).
        maps: (K, d, d) their inverses (None for boxes).
        rows: (K, m, d) the pieces' constraint rows (None for boxes).
        row_lower: (K, m) their lower bounds.
        row_upper: (K, m) their upper bounds.
        overlapping: whether pieces may overlap (static): then the weight 1 / N(x) applies, and probabilities and
            expectations are not differentiable.
    """

    components: TruncatedMVN | TruncatedMVT
    log_weights: jax.Array
    frames: jax.Array | None = None
    maps: jax.Array | None = None
    rows: jax.Array | None = None
    row_lower: jax.Array | None = None
    row_upper: jax.Array | None = None
    overlapping: bool = True

    @classmethod
    def create(cls, loc: ArrayLike, cov: ArrayLike, lower: ArrayLike, upper: ArrayLike, *, A: ArrayLike | None = None,
               df: ArrayLike | None = None, disjoint: bool | None = None, tol: float | None = None,
               max_iter: int = 100, pilot: int = 256, ordering: str | ArrayLike = "greedy") -> TruncatedUnion:
        """Prepares N(loc, cov) (or the Student-t with `df`) truncated to the union of K boxes or polytopes.

        Args:
            loc: (d,) mean (location for the Student-t).
            cov: (d, d) covariance (shape matrix for the Student-t).
            lower: (K, d) lower bounds of the boxes, one row per piece, or (K, m) of the polytopes' rows if `A` is
                given.
            upper: (K, d) or (K, m) upper bounds.
            A: None for boxes, or the constraint rows of the polytopes {lower[k] <= A x <= upper[k]}: (m, d), shared by
                all pieces, or (K, m, d), one per piece (a row with both bounds infinite constrains nothing). With
                m <= d linearly independent rows, a piece is a box in a frame of its own; otherwise (more rows than
                dimensions) a `PolytopeTruncatedMVN`, which needs the normal (no `df`), concrete arguments (so no
                gradients) and Fourier-Motzkin projections on the host for each piece; `ordering` does not apply to
                such pieces (their walk order is the default basis of `PolytopeTruncatedMVN`).
            df: None for the normal, or the degrees of freedom of the Student-t.
            disjoint: whether the pieces are disjoint (up to their boundaries). None: checked if the pieces are boxes
                or share their rows (in the coordinates of those rows), else (one A per piece) assumed False. The check
                needs concrete bounds: under `jit`/`vmap` with traced bounds, pass True or False. True is checked as
                well where the bounds are concrete, and raises if two pieces overlap. Disjoint pieces need no 1 / N(x)
                weight and keep probabilities differentiable.
            tol: as in `TruncatedMVN.create`, for every piece.
            max_iter: as in `TruncatedMVN.create`.
            pilot: as in `TruncatedMVN.create`.
            ordering: as in `TruncatedMVN.create`, for every piece.

        Returns:
            The prepared `TruncatedUnion`.
        """
        shared = A is None or np.ndim(A) == 2
        # Overlap is decided on the inputs (under `jit`, even constants become tracers once converted), in the
        # coordinates of the shared rows; a zero row constrains nothing (0 lies in every interval that admits it).
        checkable = shared and _is_concrete(lower, upper) and (A is None or _is_concrete(A))
        if checkable:
            lo_np, up_np = np.asarray(lower, float), np.asarray(upper, float)
            if A is not None:
                zero = ~np.any(np.asarray(A) != 0, axis=-1)
                lo_np, up_np = np.where(zero, -np.inf, lo_np), np.where(zero, np.inf, up_np)
            overlap = lo_np.ndim == 2 and lo_np.shape == up_np.shape and _overlap(lo_np, up_np)
        if disjoint is None:
            if shared and not checkable:
                raise ValueError("Whether the pieces overlap is checked on concrete bounds; with traced bounds (under "
                                 "jit or vmap), pass disjoint=True or disjoint=False.")
            disjoint = shared and not overlap
        elif disjoint and checkable and overlap:
            raise ValueError("disjoint=True, but two pieces overlap (with positive volume); the union of overlapping "
                             "pieces needs the weight 1 / N(x), so leave disjoint=None or pass False.")
        dtype = jnp.result_type(*(jnp.asarray(a) for a in (loc, cov, lower, upper) + (() if A is None else (A,))),
                                float)  # integer inputs would truncate the rows and the bounds
        loc, cov, lowers, uppers = (jnp.asarray(a, dtype) for a in (loc, cov, lower, upper))
        if loc.ndim != 1:
            raise ValueError(f"loc must have shape (d,); got {loc.shape}.")
        d = loc.shape[-1]
        m = d if A is None else np.shape(A)[-2]
        if lowers.ndim != 2 or lowers.shape != uppers.shape or lowers.shape[1] != m:
            raise ValueError(f"lower and upper must have shape (K, {m}), one row per piece "
                             f"({'d' if A is None else 'm'} = {m}); got {lowers.shape} and {uppers.shape}.")
        opts = dict(tol=tol, max_iter=max_iter, pilot=pilot, ordering=ordering)
        if A is None:
            return cls._build(loc, cov, lowers, uppers, jnp.zeros(lowers.shape[0]), df, not disjoint, opts)
        A = jnp.broadcast_to(jnp.asarray(A, dtype), (lowers.shape[0], m, d))
        return cls._build(loc, cov, lowers, uppers, jnp.zeros(lowers.shape[0]), df, not disjoint, opts, A=A)

    @classmethod
    def outside(cls, loc: ArrayLike, cov: ArrayLike, lower: ArrayLike, upper: ArrayLike, *, A: ArrayLike | None = None,
                df: ArrayLike | None = None, tol: float | None = None, max_iter: int = 100, pilot: int = 256,
                ordering: str | ArrayLike = "greedy") -> TruncatedUnion:
        """Prepares N(loc, cov) (or the Student-t) conditioned on X outside the box [lower, upper], or outside the
        polytope {lower <= A x <= upper}.

        The complement is the disjoint union of the pieces {lower_j <= a_j x <= upper_j for j < k, a_k x < lower_k} and
        {..., a_k x > upper_k}: the first row violated is the k-th, below or above (a_j = e_j for a box). Pieces whose
        bound is infinite are empty: they are left out when the bounds are concrete, and keep weight 0 (log weight -inf)
        when they are traced, so that `create` stays traceable; `log_normalizer`
        then estimates the probability of leaving the set as a sum of probabilities of the pieces, with relative
        accuracy and gradients.

        Args:
            loc: (d,) mean (location for the Student-t).
            cov: (d, d) covariance (shape matrix for the Student-t).
            lower: (d,) lower bounds of the box, or (m,) of the rows of A; or a scalar.
            upper: (d,) or (m,) upper bounds, or a scalar.
            A: None for a box, or (m, d) rows of a polytope (any m; for m > d or dependent rows, as for `create`, the
                pieces are `PolytopeTruncatedMVN`, and pieces that the earlier rows make empty are dropped).
            df: None for the normal, or the degrees of freedom of the Student-t.
            tol: as in `TruncatedMVN.create`.
            max_iter: as in `TruncatedMVN.create`.
            pilot: as in `TruncatedMVN.create`.
            ordering: as in `TruncatedMVN.create`, for every piece.

        Returns:
            The prepared `TruncatedUnion` with up to 2d (box) or 2m (polytope) pieces, fewer when some are empty.
        """
        loc = jnp.asarray(loc)
        if loc.ndim != 1:
            raise ValueError(f"loc must have shape (d,); got {loc.shape}.")
        d = loc.shape[0]
        m = d if A is None else np.shape(A)[0]
        dtype = jnp.result_type(*(jnp.asarray(a) for a in (loc, cov, lower, upper)), float)
        lower, upper = (jnp.broadcast_to(jnp.asarray(b, dtype), (m,)) for b in (lower, upper))
        check_bounds(lower, upper, "row")
        if _is_concrete(lower, upper) and not (np.any(np.isfinite(np.asarray(lower)))
                                               or np.any(np.isfinite(np.asarray(upper)))):
            raise ValueError("The set is all of R^d (every bound is infinite), so its complement is empty.")
        inf = jnp.full((m,), jnp.inf, dtype)
        lowers, uppers, log_w = [], [], []
        for k in range(m):
            before = jnp.arange(m) < k
            lo = jnp.where(before, lower, -inf)
            up = jnp.where(before, upper, inf)
            # below: row k < lower_k (empty if lower_k = -inf; then any finite stand-in, with weight 0)
            low_ok = jnp.isfinite(lower[k])
            lowers.append(lo)
            uppers.append(up.at[k].set(jnp.where(low_ok, lower[k], 0.0)))
            log_w.append(jnp.where(low_ok, 0.0, -jnp.inf))
            # above: row k > upper_k
            up_ok = jnp.isfinite(upper[k])
            lowers.append(lo.at[k].set(jnp.where(up_ok, upper[k], 0.0)))
            uppers.append(up)
            log_w.append(jnp.where(up_ok, 0.0, -jnp.inf))
        opts = dict(tol=tol, max_iter=max_iter, pilot=pilot, ordering=ordering)
        lowers, uppers, log_w = jnp.stack(lowers), jnp.stack(uppers), jnp.stack(log_w)
        if _is_concrete(lower, upper):  # the empty pieces (infinite bounds) are left out; traced, they keep weight 0
            keep = np.flatnonzero(np.isfinite(np.asarray(log_w)))
            lowers, uppers, log_w = lowers[keep], uppers[keep], log_w[keep]
        if A is None:
            return cls._build(loc, cov, lowers, uppers, log_w, df, False, opts)
        A = jnp.broadcast_to(jnp.asarray(A, dtype), (lowers.shape[0], m, d))
        return cls._build(loc, cov, lowers, uppers, log_w, df, False, opts, A=A, drop_empty=True)

    @classmethod
    def _build(cls, loc, cov, lowers, uppers, log_w, df, overlapping, opts, A=None, drop_empty=False):
        K, d = lowers.shape[0], loc.shape[0]
        if df is None:
            make = lambda m, c, lo, up: TruncatedMVN.create(m, c, lo, up, **opts)
        else:
            make = lambda m, c, lo, up: TruncatedMVT.create(m, c, lo, up, df=df, **opts)
        if A is None:
            components = _stack(lambda lo, up: make(loc, cov, lo, up), (lowers, uppers), K, df is None, "piece")
            return cls(components=components, log_weights=jnp.asarray(log_w, components.chol.dtype),
                       overlapping=bool(overlapping))
        if A.shape[1] > d or (_is_concrete(A) and any(np.linalg.matrix_rank(a) < A.shape[1] for a in np.asarray(A))):
            return _polytope_pieces(cls, loc, cov, lowers, uppers, log_w, df, overlapping, opts, A, drop_empty)
        maps = jax.vmap(lambda a: _completion(a, cov))(A)  # (K, d, d), Y = M X
        frames = jnp.linalg.inv(maps)
        m = A.shape[1]
        free = jnp.full((K, d - m), jnp.inf, lowers.dtype)
        y_lower, y_upper = jnp.concatenate([lowers, -free], axis=1), jnp.concatenate([uppers, free], axis=1)
        y_loc = maps @ loc
        y_cov = maps @ cov @ jnp.swapaxes(maps, 1, 2)
        y_cov = 0.5 * (y_cov + jnp.swapaxes(y_cov, 1, 2))
        components = _stack(make, (y_loc, y_cov, y_lower, y_upper), K, df is None, "piece")
        return cls(components=components, log_weights=jnp.asarray(log_w, components.chol.dtype), frames=frames,
                   maps=maps, rows=A, row_lower=lowers, row_upper=uppers, overlapping=bool(overlapping))


def _polytope_pieces(cls, loc, cov, lowers, uppers, log_w, df, overlapping, opts, A, drop_empty):
    # Pieces with more rows than dimensions (or dependent rows) as `PolytopeTruncatedMVN`, padded to common numbers of
    # pieces so that they stack; with `drop_empty` (the pieces of `outside`), pieces of weight 0 or with an empty
    # polytope are left out.
    if df is not None:
        raise NotImplementedError("Pieces with more rows than dimensions are walked by PolytopeTruncatedMVN, which has "
                                  "no Student-t version yet; use the normal, or pieces with at most d rows.")
    if not _is_concrete(loc, cov, lowers, uppers, A, log_w):
        raise ValueError("Pieces with more rows than dimensions need concrete loc, cov, A and bounds: their "
                         "projections are computed on the host (PolytopeTruncatedMVN).")
    A, lowers, uppers, log_w = (np.asarray(a) for a in (A, lowers, uppers, log_w))
    options = dict(tol=opts["tol"], max_iter=opts["max_iter"], pilot=opts["pilot"])

    def make(a, lo, up, lw):
        if drop_empty and not np.isfinite(lw):
            return None
        try:
            return PolytopeTruncatedMVN.create(loc, cov, a, lo, up, **options)
        except _EmptyPolytope:
            if drop_empty:
                return None
            raise

    parts = _prepare_each(make, (A, lowers, uppers, log_w), len(A), "piece")
    keep = [k for k, p in enumerate(parts) if p is not None]
    if not keep:
        raise ValueError("Every piece is empty: the union has probability 0.")
    components = jax.tree.map(lambda *a: jnp.stack(a), *pad_pieces([parts[k] for k in keep]))
    dtype = components.chol.dtype
    return cls(components=components, log_weights=jnp.asarray(log_w[keep], dtype), rows=jnp.asarray(A[keep], dtype),
               row_lower=jnp.asarray(lowers[keep], dtype), row_upper=jnp.asarray(uppers[keep], dtype),
               overlapping=bool(overlapping))


def _completion(A, cov):
    """M = [A; N] (d, d) for m <= d linearly independent rows A (m, d): N spans the directions v with A cov v^T = 0, so
    that Y = M X has the rows of A as its first m coordinates and d - m unconstrained ones independent of them."""
    m = A.shape[0]
    # The last d - m right singular vectors span the null space of A cov. The completion needs no derivative (and the
    # SVD of full matrices has none in JAX): for any fixed N with M invertible, the sampler is exact and the estimator
    # of P unbiased, so the gradient with respect to A, cov and the bounds holds N fixed.
    _, _, vt = jnp.linalg.svd(lax.stop_gradient(A @ cov))
    return jnp.concatenate([A, vt[m:]], axis=0)


def _overlap(lowers, uppers):
    """Whether two of the boxes [lowers_k, uppers_k] (K, d) intersect with positive volume (on the host)."""
    lo = np.maximum(lowers[:, None], lowers[None])
    up = np.minimum(uppers[:, None], uppers[None])
    hit = np.all(lo < up, axis=-1)
    np.fill_diagonal(hit, False)
    return bool(hit.any())


@partial(jax.jit, static_argnames=("n", "batch_size", "capacities", "max_rounds"))
@jax.default_matmul_precision("highest")
def _sample(key, comp, n, batch_size, capacities, max_rounds):
    # `capacities` (static, one per piece): the proposals each piece draws per round. Pieces of equal capacity are
    # walked together (vmap); all proposals are laid out in one flat array, piece k's at offset[k] + 0, 1, ...
    comp = jax.tree.map(lambda a: _not_differentiable(a) if jnp.issubdtype(a.dtype, jnp.floating) else a, comp)
    pieces = comp.components
    K, d, dtype = comp.num_components, comp.dim, comp.log_weights.dtype
    log_q = comp.log_weights + pieces.log_bound
    slack = math.sqrt(jnp.finfo(dtype).eps) * (1.0 + jnp.abs(pieces.log_bound))
    converged = comp.converged
    groups, offsets = _layout(capacities)
    capacity, offset = jnp.asarray(capacities), jnp.asarray(offsets)

    def cond(c):
        return (c["count"] < n) & (c["rounds"] < max_rounds) & converged

    def body(c):
        key, kl, kp, ka = jax.random.split(c["key"], 4)
        # The pieces of the slots, iid with probabilities q; the slot left over from the last round comes first.
        labels = jax.random.categorical(kl, log_q, shape=(batch_size,)).astype(jnp.int32)
        labels = labels.at[0].set(jnp.where(c["pending"] >= 0, c["pending"], labels[0]))
        rank = jnp.take_along_axis(jnp.cumsum(labels[:, None] == jnp.arange(K), axis=0), labels[:, None], 1)[:, 0] - 1
        over = rank >= capacity[labels]  # the piece of this slot has no proposal left in this round
        cut = jnp.any(over)
        end = jnp.where(cut, jnp.argmax(over), batch_size)
        pending = jnp.where(cut, labels[jnp.minimum(end, batch_size - 1)], jnp.int32(-1))
        # fresh proposals of every piece; slot i takes the next unused one of its piece
        X, W = _propose(comp, kp, groups)
        index = offset[labels] + jnp.minimum(rank, jnp.maximum(capacity[labels] - 1, 0))
        x = X[index]
        excess = W[index]
        valid = jnp.arange(batch_size) < end
        test = excess
        if comp.overlapping:  # Karp-Luby: accept with probability exp(psi - psi*) / N(x)
            membership = comp._membership()
            test = excess - jnp.log(jax.vmap(lambda p: _count(p, membership))(x).astype(dtype))
        accept = valid & (jnp.log(open_uniforms(ka, (batch_size,), dtype)) < test)
        pos = jnp.where(accept, c["count"] + jnp.cumsum(accept) - 1, n)
        n_acc = jnp.sum(accept)
        return dict(key=key, buf=c["buf"].at[pos].set(x, mode="drop"),
                    count=jnp.minimum(c["count"] + n_acc, n), total=c["total"] + n_acc,
                    slots_used=c["slots_used"] + end, rounds=c["rounds"] + 1, pending=pending,
                    violations=c["violations"] + jnp.sum(valid & (excess > slack[labels])))

    zero = jnp.asarray(0)
    init = dict(key=key, buf=jnp.full((n, d), jnp.nan, dtype), count=zero, total=zero, slots_used=zero, rounds=zero,
                pending=jnp.int32(-1), violations=zero)
    c = lax.while_loop(cond, body, init)
    x = jnp.where(converged, c["buf"], jnp.nan)
    info = dict(num_accepted=jnp.where(converged, c["count"], 0), rounds=c["rounds"],
                acceptance_rate=c["total"].astype(dtype) / jnp.maximum(c["slots_used"], 1).astype(dtype),
                bound_violations=c["violations"])
    return x, info


def _layout(capacities):
    """The pieces of equal capacity (proposals per piece), walked together, and each piece's offset in the flat layout
    of all proposals: piece k's at offsets[k] + 0, 1, ... (pieces of capacity 0 have none)."""
    groups, offsets, start = {}, [0] * len(capacities), 0
    for k, c in enumerate(capacities):
        if c > 0:
            groups.setdefault(c, []).append(k)
    for c, members in groups.items():
        for j, k in enumerate(members):
            offsets[k] = start + j * c
        start += len(members) * c
    return groups, offsets


def _propose(comp, key, groups):
    """Proposals (flat, d) in X of all pieces in the layout of `groups`, and their log weights psi_k - psi*_k."""
    pieces, d, dtype = comp.components, comp.dim, comp.log_weights.dtype
    xs, ws = [], []
    for i, (c, members) in enumerate(groups.items()):
        index = np.asarray(members)
        group = jax.tree.map(lambda a, index=index: a[index], pieces)
        v = open_uniforms(jax.random.fold_in(key, i), (len(members), pieces._rows, c), dtype)
        Z, logw = jax.vmap(lambda t, v: t._walk(v))(group, v)
        Y = jax.vmap(_to_original)(group, jnp.swapaxes(Z, 1, 2))  # (members, c, d), in the pieces' coordinates
        if comp.frames is not None:
            Y = jnp.einsum("kij,kcj->kci", comp.frames[index], Y)
        xs.append(Y.reshape(-1, d))
        ws.append((logw - group.log_bound[:, None]).reshape(-1))
    return jnp.concatenate(xs), jnp.concatenate(ws)


def _allocation(q, n):
    """The number of proposals n_k of each piece for `weighted_sample`, n in all: about n q_k (by largest remainders,
    and at least 1 for every piece with q_k > 0), or equal shares if q is not concrete."""
    K = q.shape[-1]
    if not (_is_concrete(q) and np.all(np.isfinite(np.asarray(q)))):
        if n < K:
            raise ValueError(f"n must be at least the number of pieces, {K}, so that every piece gets a proposal.")
        return tuple(n // K + int(k < n % K) for k in range(K))
    q = np.asarray(q, float)
    positive = q > 0
    if n < positive.sum():
        raise ValueError(f"n must be at least the number of pieces with positive probability, {positive.sum()}, so "
                         "that every one gets a proposal.")
    share = n * q
    counts = np.where(positive, np.maximum(np.floor(share), 1), 0).astype(int)
    while counts.sum() < n:  # the largest remainders first
        counts[np.argmax(np.where(positive, share - counts, -np.inf))] += 1
    while counts.sum() > n:  # pieces raised to 1 took a proposal from the others
        counts[np.argmax(np.where(counts > 1, counts - share, -np.inf))] -= 1
    return tuple(int(c) for c in counts)


@partial(jax.jit, static_argnames=("n", "capacities"))
@jax.default_matmul_precision("highest")
def _weighted_sample(key, comp, n, counts, capacities):
    # n proposals, counts[k] of them from piece k (traced; capacities[k] >= counts[k] are drawn, static), with the log
    # weights log(n q_k / n_k) + psi_k - psi*_k + log c(x).
    if comp.overlapping:
        comp = jax.tree.map(lambda a: _union_not_differentiable(a) if jnp.issubdtype(a.dtype, jnp.floating) else a,
                            comp)
    groups, offsets = _layout(capacities)
    X, W = _propose(comp, key, groups)
    ends = jnp.cumsum(counts)
    j = jnp.arange(n)
    labels = jnp.searchsorted(ends, j, side="right")
    index = jnp.asarray(offsets)[labels] + j - (ends - counts)[labels]
    x = X[index]
    log_q = jax.nn.log_softmax(comp.log_weights + comp.components.log_bound)
    logw = W[index] + log_q[labels] + jnp.log(n / counts[labels].astype(x.dtype))
    if comp.overlapping:
        membership = comp._membership()
        logw = logw - jnp.log(jax.vmap(lambda p: _count(p, membership))(x).astype(x.dtype))
    return x, logw
