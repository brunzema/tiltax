# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""Normal distributions under order constraints x_a <= x_b and bounds, sampled by minimax tilting without rejection.

In a walk over the coordinates, the constraints of coordinate v given the earlier ones are an interval whose endpoints
are the maximum of its (propagated) lower bound and its earlier predecessors' values, and the minimum of its upper bound
and its earlier successors' values: a convex lower and a concave upper endpoint in the earlier coordinates. The tilted
proposal walks through these intervals with exact inverse CDFs, so its support is exactly the constrained set (no
rows checked by rejection, unlike `LinearTruncatedMVN`), and its log likelihood ratio psi is concave in the proposal
(Prekopa), so a stationary point bounds it. The maxima and minima make psi kinked; the bound is computed for psi with
the endpoints smoothed by log-sum-exp, which moves them outward and so only raises psi.
"""

from __future__ import annotations

import math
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
    check_setup,
    standardize,
    whitened_norm,
)
from tiltax._tilting import default_tol, solve_saddle
from tiltax._univariate import normal_box_log_prob, scale_bound, shift_bound, truncated_normal_icdf


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["loc", "lower", "upper", "relations", "chol", "perm", "walk_lower", "walk_upper", "pred", "succ",
                 "pred_index", "succ_index", "tilt", "log_bound", "acceptance_rate", "converged"],
    meta_fields=[],
)
@dataclass(frozen=True, repr=False, init=False)
class OrderTruncatedMVN(Tilted):
    """N(loc, cov) conditioned on lower <= X <= upper and on order relations X_a <= X_b, sampled exactly.

    The constrained set is an order polytope with bounds: monotone vectors (x_1 <= ... <= x_d), monotonicity in several
    inputs on a grid, isotonic regression on any partial order. With the bounds propagated along the order (lower_v
    raised to the largest lower bound of its predecessors, upper_v lowered to the smallest upper bound of its
    successors), the constraints of each coordinate given the earlier ones in any walk order form an interval
    [max(lower_v, x_a for earlier predecessors a), min(upper_v, x_b for earlier successors b)], which is never empty.
    The tilted proposal draws every coordinate from its interval by an exact inverse CDF, so every proposal satisfies
    all constraints, and accept-reject with the minimax bound gives exact iid draws; `LinearTruncatedMVN` would tilt on
    a subset of the rows and check the others by rejection. The bound is the saddle point of psi with the maxima and
    minima smoothed by log-sum-exp (temperature `smoothing` in standard deviations), which is an upper bound of psi.

    Build it with `OrderTruncatedMVN.create`. The methods are those of `TruncatedMVN`.

    Attributes:
        loc: the mean (shape (d,)).
        lower: the lower bounds, as given (shape (d,)).
        upper: the upper bounds, as given.
        relations: the order relations (r, 2): x[relations[i, 0]] <= x[relations[i, 1]].
        chol: the lower Cholesky factor of `cov[perm][:, perm]`.
        perm: the walk order.
        walk_lower: the propagated lower bounds, in walk order.
        walk_upper: the propagated upper bounds, in walk order.
        pred: pred[k, j] for j < k: the j-th coordinate of the walk is a maximal earlier predecessor of the k-th.
        succ: succ[k, j] for j < k: the j-th coordinate is a minimal earlier successor of the k-th.
        pred_index: the positions of the True entries of each row of `pred` (padded with d), so that the walk gathers
            the few values it needs instead of taking a maximum over all coordinates (which autodiff would keep for
            every step: memory of order d^2 n instead of d P n, with P the largest number of entries in a row).
        succ_index: the same for `succ`.
        tilt: the tilting parameter mu*.
        log_bound: psi*, an upper bound of log P (see `TruncatedMVN`).
        acceptance_rate: the pilot estimate of P / exp(psi*).
        converged: whether the setup succeeded.
    """

    loc: jax.Array
    lower: jax.Array
    upper: jax.Array
    relations: jax.Array
    chol: jax.Array
    perm: jax.Array
    walk_lower: jax.Array
    walk_upper: jax.Array
    pred: jax.Array
    succ: jax.Array
    pred_index: jax.Array
    succ_index: jax.Array
    tilt: jax.Array
    log_bound: jax.Array
    acceptance_rate: jax.Array
    converged: jax.Array

    @classmethod
    def create(cls, loc: ArrayLike, cov: ArrayLike, relations: ArrayLike, lower: ArrayLike = -np.inf,
               upper: ArrayLike = np.inf, *, smoothing: float = 0.05, tol: float | None = None, max_iter: int = 100,
               pilot: int = 256, ordering: str | ArrayLike = "greedy") -> OrderTruncatedMVN:
        """Prepares N(loc, cov) conditioned on x[a] <= x[b] for every relation (a, b), and on lower <= x <= upper.

        Args:
            loc: (d,) mean.
            cov: (d, d) positive definite covariance (symmetrized).
            relations: (r, 2) integer pairs (a, b), each meaning x[a] <= x[b]; they must not form a cycle. Concrete
                (they fix the structure); the other arguments may be traced.
            lower: (d,) lower bounds or a scalar (default: none); -inf for none.
            upper: (d,) upper bounds or a scalar (default: none); inf for none.
            smoothing: temperature of the log-sum-exp smoothing of the interval endpoints in the computation of the
                bound, in conditional standard deviations; the bound is looser by at most smoothing * log(number of
                pieces) per endpoint, and exact where an endpoint has a single piece (e.g. monotone vectors in the
                natural order).
            tol: tolerance of the saddle-point solve (default 1e-10 in float64, 1e-4 in float32).
            max_iter: maximum number of Newton steps.
            pilot: proposals for the pilot estimate of the acceptance rate (0 to skip), as in `TruncatedMVN.create`.
            ordering: the walk order (any order is valid). "greedy" (default): at each step the coordinate whose
                interval, along the path of conditional means, is the least likely, as the ordering of Gibson, Glasbey
                and Elston for boxes; "search": a local search from there over transpositions that minimizes the bound
                psi*, as in `TruncatedMVN.create`; "topological": the natural order if it is consistent with the
                relations, else a topological sort; or an integer permutation.

        Returns:
            The prepared `OrderTruncatedMVN`.
        """
        dtype, loc, cov, lower, upper = standardize("OrderTruncatedMVN", ("loc", "cov"), loc, cov, lower, upper)
        _check_pilot(pilot)
        d = loc.shape[0]
        if isinstance(relations, jax.core.Tracer):
            raise ValueError("relations must be concrete (they fix the structure of the problem).")
        rel = np.asarray(relations)
        if rel.size == 0:
            rel = np.zeros((0, 2), int)
        if rel.ndim != 2 or rel.shape[1] != 2 or not np.issubdtype(rel.dtype, np.integer):
            raise ValueError(f"relations must be an integer array of shape (r, 2), pairs (a, b) meaning x[a] <= x[b]; "
                             f"got shape {rel.shape} and dtype {rel.dtype}.")
        if rel.size and (rel.min() < 0 or rel.max() >= d or np.any(rel[:, 0] == rel[:, 1])):
            raise ValueError(f"relations must be pairs (a, b) of distinct indices in range({d}).")
        if not (isinstance(smoothing, (int, float)) and math.isfinite(smoothing) and smoothing > 0):
            raise ValueError(f"smoothing must be a positive number (a log-sum-exp temperature); got {smoothing!r}.")
        closure = _closure(rel, d)  # closure[a, b]: a strictly precedes b
        if np.any(np.diagonal(closure)):
            raise ValueError("The order relations contain a cycle.")
        heights = _heights(closure)
        if tol is None:
            tol = default_tol(dtype)
        args = (loc, cov, lower, upper, jnp.asarray(closure), jnp.asarray(heights, dtype),
                jnp.asarray(smoothing, dtype))
        if isinstance(ordering, str):
            if ordering == "topological":
                parts = _prepare_jit(*args, tol, max_iter, jnp.asarray(_topological(rel, d)))
            elif ordering in ("greedy", "search"):
                greedy = _greedy_order_jit(loc, cov, lower, upper, jnp.asarray(closure))
                if ordering == "greedy":
                    parts = _prepare_jit(*args, tol, max_iter, greedy)
                else:
                    # The autodiff Hessian of psi keeps O(d) residuals per term and tangent: O(d^3) memory per setup.
                    parts = _tilting.search_order(
                        lambda p: _prepare_jit(*args, tol, max_iter, greedy if p is None else p), d, jax.random.key(0),
                        16, 64, group=max(1, min(64, 2**28 // (8 * d**3))))
            else:
                raise ValueError(f"Unknown ordering {ordering!r}; use 'greedy', 'search', 'topological' or a "
                                 "permutation.")
        else:
            perm = jnp.asarray(ordering)
            if not jnp.issubdtype(perm.dtype, jnp.integer) or perm.shape != (d,) or (
                    _is_concrete(perm) and sorted(np.asarray(perm).tolist()) != list(range(d))):
                raise ValueError(f"ordering must be 'greedy', 'search', 'topological' or an integer permutation of "
                                 f"range({d}).")
            parts = _prepare_jit(*args, tol, max_iter, perm)
        if _is_concrete(parts["feasible"]) and not bool(parts["feasible"]):
            raise ValueError("The constraints are infeasible: after propagation along the order relations, some lower "
                             "bound is not below its upper bound.")
        parts.pop("feasible")
        parts = check_setup(parts, dtype, ("loc", "cov"), max_iter)
        parts["pred_index"], parts["succ_index"] = (_row_indices(parts[k]) for k in ("pred", "succ"))
        t = cls(loc=loc, lower=lower, upper=upper, relations=jnp.asarray(rel, jnp.int32),
                acceptance_rate=jnp.full((), jnp.nan, dtype), **parts)
        return t._with_pilot(pilot)

    def __repr__(self):
        return self._describe(self.chol.shape[:-2], self.chol.dtype, num_relations=self.relations.shape[-2])

    @property
    def _rows(self):
        return self.dim

    @property
    def _weight_rows(self):
        return self.dim - 1

    def _walk(self, v, backend="jax"):
        return _walk(self, v)

    def _log_density(self, x):
        q, logdet = whitened_norm(self.chol, self.perm, self.loc, x)
        return -0.5 * (q + logdet + self.dim * math.log(2 * math.pi))

    @jax.default_matmul_precision("highest")
    def log_prob(self, x: ArrayLike, log_normalizer: ArrayLike) -> jax.Array:
        """The log density at points x (..., d) given the log normalizer, -inf where a bound or an order relation
        fails; see `TruncatedMVN.log_prob`."""
        self._check_unbatched("log_prob")
        x = _check_points(x, self.dim, self.chol.dtype)
        _check_log_normalizer(log_normalizer)
        slack = 64 * float(jnp.finfo(x.dtype).eps) * (1.0 + jnp.abs(x))  # against rounding at ties
        inside = jnp.all((x >= self.lower) & (x <= self.upper), axis=-1)
        if self.relations.shape[0]:
            a, b = self.relations[:, 0], self.relations[:, 1]
            inside &= jnp.all(x[..., a] <= x[..., b] + slack[..., b], axis=-1)
        return jnp.where(inside, self._log_density(x) - log_normalizer, -jnp.inf)


def _closure(rel, d):
    """The strict transitive closure of the relations (d, d): closure[a, b] if a precedes b (on the host)."""
    c = np.zeros((d, d), bool)
    if rel.size:
        c[rel[:, 0], rel[:, 1]] = True
    for k in range(d):  # Warshall
        c |= c[:, k : k + 1] & c[k : k + 1, :]
    return c


def _heights(closure):
    """The height of each coordinate in the partial order: the length of its longest chain of predecessors."""
    d = closure.shape[0]
    h = np.zeros(d, int)
    for _ in range(d):  # longest paths in the DAG of the closure, by relaxation
        new = np.max(np.where(closure, h[:, None] + 1, 0), axis=0)
        if np.array_equal(new, h):
            break
        h = new
    return h


def _interior_path(loc, chol, walk_lower, walk_upper, heights, perm):
    """A strictly feasible point, in the coordinates z of the walk: x_v = l_v + (u_v - l_v) (h_v + 1) / (H + 2) with the
    propagated bounds (finite stand-ins below and above all finite ones for infinite ones) and the heights h_v in the
    order, which increase along it, as do the bounds; the start of the saddle-point solve where the path of
    conditional means reaches the boundary (long chains, where the means drift onto a bound by rounding)."""
    finite = jnp.concatenate([walk_lower, walk_upper])
    finite = jnp.where(jnp.isfinite(finite), finite, jnp.nan)
    low = jnp.nanmin(finite) - 1.0
    high = jnp.nanmax(finite) + 1.0
    low, high = jnp.where(jnp.isnan(low), -1.0, low), jnp.where(jnp.isnan(high), 1.0, high)
    lo = jnp.where(jnp.isfinite(walk_lower), walk_lower, low)
    up = jnp.where(jnp.isfinite(walk_upper), walk_upper, high)
    h = heights[perm]
    x = lo + (up - lo) * (h + 1.0) / (jnp.max(heights) + 2.0)
    return jax.scipy.linalg.solve_triangular(chol, x - loc, lower=True)


def _topological(rel, d):
    """The natural order if it is a linear extension of the relations, else a topological sort (Kahn's algorithm,
    smallest index first)."""
    if not rel.size or np.all(rel[:, 0] < rel[:, 1]):
        return np.arange(d)
    indeg = np.zeros(d, int)
    np.add.at(indeg, rel[:, 1], 1)
    order, ready = [], sorted(np.flatnonzero(indeg == 0).tolist())
    while ready:
        v = ready.pop(0)
        order.append(v)
        for b in rel[rel[:, 0] == v, 1]:
            indeg[b] -= 1
            if indeg[b] == 0:
                ready.append(int(b))
                ready.sort()
    return np.array(order)


def _propagate(closure, lower, upper):
    """The bounds tightened along the order: lower_v the largest lower bound of v and its predecessors, upper_v the
    smallest upper bound of v and its successors."""
    prec = closure | jnp.eye(closure.shape[0], dtype=bool)  # a precedes or equals b
    lo = jnp.max(jnp.where(prec, lower[:, None], -jnp.inf), axis=0)
    up = jnp.min(jnp.where(prec.T, upper[:, None], jnp.inf), axis=0)
    return lo, up


def _greedy_order(loc, cov, lower, upper, closure):
    """The walk order of the greedy heuristic: like Gibson, Glasbey and Elston's for boxes, at each step the remaining
    coordinate whose interval (its propagated bounds and the values of its placed predecessors and successors, along the
    path of conditional means) has the smallest conditional probability, while the covariance is factorized."""
    loc, cov, lower, upper = lax.stop_gradient((loc, cov, lower, upper))  # the order is piecewise constant
    d = loc.shape[0]
    lo, up = _propagate(closure, lower, upper)
    idx = jnp.arange(d)

    def body(j, carry):
        L, z, X, placed, perm = carry
        tiny = float(jnp.finfo(cov.dtype).tiny)
        s = jnp.sqrt(jnp.maximum(jnp.diag(cov) - jnp.sum(L * L, axis=1), tiny))
        mean = loc + L @ z
        # endpoints of every coordinate given the placed ones (closure[a, v]: a precedes v)
        a = jnp.maximum(lo, jnp.max(jnp.where(placed[:, None] & closure, X[:, None], -jnp.inf), axis=0))
        b = jnp.minimum(up, jnp.min(jnp.where(placed[:, None] & closure.T, X[:, None], jnp.inf), axis=0))
        lt, ut = scale_bound(shift_bound(a, mean), 1 / s), scale_bound(shift_bound(b, mean), 1 / s)
        score = jnp.where(placed, jnp.inf, normal_box_log_prob(lt, jnp.maximum(ut, lt + tiny)))
        v = jnp.argmin(score).astype(jnp.int32)
        col = (cov[:, v] - L @ L[v]) / s[v]
        L = L.at[:, j].set(jnp.where(placed | (idx == v), jnp.where(idx == v, s[v], 0.0), col))
        pl, pu = _tilting._density_terms(lt[v], ut[v])
        zj = jnp.where(jnp.isfinite(pl - pu), pl - pu, 0.0)
        z = z.at[j].set(zj)
        X = X.at[v].set(mean[v] + s[v] * zj)
        return L, z, X, placed.at[v].set(True), perm.at[j].set(v)

    init = (jnp.zeros_like(cov), jnp.zeros(d, loc.dtype), jnp.zeros(d, loc.dtype), jnp.zeros(d, bool),
            jnp.zeros(d, jnp.int32))
    return lax.fori_loop(0, d, body, init)[-1]


_greedy_order_jit = jax.jit(jax.default_matmul_precision("highest")(_greedy_order))


def _structure(closure, lower, upper, perm):
    """Propagated bounds and the masks of maximal earlier predecessors and minimal earlier successors, in walk order."""
    d = lower.shape[0]
    lo, up = _propagate(closure, lower, upper)
    c = closure[perm][:, perm]  # c[i, j]: the i-th coordinate of the walk precedes the j-th
    earlier = jnp.tril(jnp.ones((d, d), bool), -1)  # earlier[k, j]: j < k
    pred = c.T & earlier  # pred[k, j]: the j-th precedes the k-th and comes earlier in the walk
    succ = c & earlier
    # Only the maximal earlier predecessors matter (x_j <= x_i if j precedes i), and the minimal earlier successors:
    # j is dominated if some earlier predecessor i of k has j preceding i (a boolean matrix product).
    f = lambda a: a.astype(jnp.float32)
    pred_max = pred & ~(f(pred) @ f(c).T > 0)
    succ_min = succ & ~(f(succ) @ f(c) > 0)
    return lo[perm], up[perm], pred_max, succ_min, jnp.all(lo < up)


def _row_indices(mask):
    """The column indices of the True entries of each row of `mask` (d, d), padded with d to the largest row count
    (all d columns if the mask is traced, as under `vmap` of `create`)."""
    d = mask.shape[-1]
    width = d if not _is_concrete(mask) else max(1, int(np.max(np.sum(np.asarray(mask), axis=-1), initial=0)))
    order = jnp.argsort(~mask, axis=-1, stable=True)[..., :width]
    return jnp.where(jnp.take_along_axis(mask, order, axis=-1), order, d).astype(jnp.int32)


def _gathered_endpoints(k, X, t):
    """`_endpoints` for the walk: the k-th coordinate's interval from the values X (d, n) of its maximal earlier
    predecessors and minimal earlier successors, gathered by index."""
    d = X.shape[0]

    def extreme(index, fill, reduce):
        idx = index[k]
        values = X[jnp.minimum(idx, d - 1)]  # (width, n); the padding (d) is masked out
        return reduce(jnp.where((idx < d)[:, None], values, fill), axis=0)

    lo = extreme(t.pred_index, -jnp.inf, jnp.max)
    up = extreme(t.succ_index, jnp.inf, jnp.min)
    lo_implied = jnp.any(t.pred[k] & (t.walk_lower >= t.walk_lower[k]))
    up_implied = jnp.any(t.succ[k] & (t.walk_upper <= t.walk_upper[k]))
    lo = jnp.where(lo_implied, lo, jnp.maximum(lo, t.walk_lower[k]))
    up = jnp.where(up_implied, up, jnp.minimum(up, t.walk_upper[k]))
    return lo, up


def _endpoints(k, X, walk_lower, walk_upper, pred, succ):
    """The interval of the k-th coordinate in original units, from the earlier values X (d, n): max of its lower bound
    and its maximal earlier predecessors, min of its upper bound and its minimal earlier successors. A bound that one of
    those coordinates already implies (its own propagated bound is at least as tight) is left out."""
    p, s = pred[k][:, None], succ[k][:, None]
    lo = jnp.max(jnp.where(p, X, -jnp.inf), axis=0)
    up = jnp.min(jnp.where(s, X, jnp.inf), axis=0)
    lo_implied = jnp.any(pred[k] & (walk_lower >= walk_lower[k]))
    up_implied = jnp.any(succ[k] & (walk_upper <= walk_upper[k]))
    lo = jnp.where(lo_implied, lo, jnp.maximum(lo, walk_lower[k]))
    up = jnp.where(up_implied, up, jnp.minimum(up, walk_upper[k]))
    return lo, up


@jax.default_matmul_precision("highest")
def _walk(t, v):
    # v (d, n) uniforms -> Z (d, n) whitened proposals in walk order and their log likelihood ratios psi (n,).
    d, n = v.shape
    m = t.loc[t.perm]

    def step(carry, k):
        Z, X, logw = carry
        lo, up = _gathered_endpoints(k, X, t)
        c = m[k] + t.chol[k] @ Z  # rows >= k of Z are still zero
        diag = t.chol[k, k]
        mu = t.tilt[k]
        a = shift_bound(scale_bound(shift_bound(lo, c), 1 / diag), mu)
        b = shift_bound(scale_bound(shift_bound(up, c), 1 / diag), mu)
        # An interval within rounding of empty (a tie between a predecessor and a successor, after the clip below) has
        # a weight of ~0 but infinite partial derivatives, which would make every gradient NaN (0 times inf in the
        # backward pass); its draw and mass get no derivative, from stand-in inputs.
        width = 64.0 * jnp.finfo(v.dtype).eps * (1.0 + jnp.abs(a) + jnp.abs(b))
        tie = jnp.isfinite(a) & jnp.isfinite(b) & (b - a <= width)
        x, logm = truncated_normal_icdf(jnp.where(tie, 0.0, a), jnp.where(tie, 1.0, b), v[k])
        a_, b_ = lax.stop_gradient((a, b))
        x = jnp.where(tie, a_ + v[k] * (b_ - a_), x)
        logm = jnp.where(tie, normal_box_log_prob(a_, jnp.maximum(b_, a_)), logm)
        z = mu + x
        # In original units, the draw can leave its interval by a rounding error, which would leave a later interval
        # empty (e.g. x_k slightly above an upper bound that x_k is the lower end of later); keep it inside.
        X = X.at[k].set(jnp.clip(c + diag * z, lo, up))
        return (Z.at[k].set(z), X, logw + logm + 0.5 * mu**2 - mu * z), None

    init = (jnp.zeros_like(v), jnp.full_like(v, jnp.nan), jnp.zeros((n,), v.dtype))
    (Z, _, logw), _ = lax.scan(step, init, jnp.arange(d))
    return Z, logw


def _soft_endpoints(k, X, walk_lower, walk_upper, pred, succ, tau):
    """Log-sum-exp versions of `_endpoints` for one point X (d,): lower one at most, upper one at least the exact
    endpoint (by tau log of the number of pieces), convex and concave in X."""
    lo_implied = jnp.any(pred[k] & (walk_lower >= walk_lower[k]))
    up_implied = jnp.any(succ[k] & (walk_upper <= walk_upper[k]))
    lo_pieces = jnp.concatenate([jnp.where(pred[k], X, -jnp.inf),
                                 jnp.where(lo_implied, -jnp.inf, walk_lower[k])[None]])
    up_pieces = jnp.concatenate([jnp.where(succ[k], X, jnp.inf), jnp.where(up_implied, jnp.inf, walk_upper[k])[None]])
    return _soft_max(lo_pieces, tau), -_soft_max(-up_pieces, tau)


def _soft_max(pieces, tau):
    # tau logsumexp(pieces / tau) - tau log(number of finite pieces) <= max(pieces); -inf without finite pieces.
    # Infinite pieces get finite stand-ins, so that derivatives stay finite.
    finite = jnp.isfinite(pieces)
    count = jnp.sum(finite)
    safe = jnp.where(finite, pieces, 0.0)
    top = lax.stop_gradient(jnp.max(jnp.where(finite, safe, -jnp.inf), initial=-jnp.inf))
    top = jnp.where(count > 0, top, 0.0)
    total = jnp.sum(jnp.where(finite, jnp.exp((safe - top) / tau), 0.0))
    lse = top + tau * jnp.log(jnp.where(count > 0, total, 1.0))
    return jnp.where(count > 0, lse - tau * jnp.log(jnp.maximum(count, 1).astype(pieces.dtype)), -jnp.inf)


def _psi(y, loc, chol, walk_lower, walk_upper, pred, succ, tau, exact=False):
    # psi (smoothed, or with the exact endpoints) at the point y = (z[:-1], mu[:-1]) of the walk.
    d = loc.shape[0]
    z = jnp.concatenate([y[: d - 1], jnp.zeros(1, y.dtype)])
    mu = jnp.concatenate([y[d - 1 :], jnp.zeros(1, y.dtype)])
    X = loc + chol @ z
    idx = jnp.arange(d)

    def term(k):
        earlier = idx < k  # only earlier coordinates are known to the k-th
        if exact:
            lo, up = _endpoints(k, jnp.where(earlier, X, jnp.nan)[:, None], walk_lower, walk_upper, pred, succ)
            lo, up = lo[0], up[0]
        else:
            lo, up = _soft_endpoints(k, jnp.where(earlier, X, jnp.nan), walk_lower, walk_upper, pred, succ,
                                     tau * chol[k, k])
        c = loc[k] + chol[k] @ jnp.where(earlier, z, 0.0)
        a = shift_bound(scale_bound(shift_bound(lo, c), 1 / chol[k, k]), mu[k])
        b = shift_bound(scale_bound(shift_bound(up, c), 1 / chol[k, k]), mu[k])
        return normal_box_log_prob(a, b) + 0.5 * mu[k] ** 2 - mu[k] * z[k]

    return jnp.sum(lax.map(term, idx))


def _mean_path(loc, chol, walk_lower, walk_upper, pred, succ):
    """The path of conditional means of the untilted walk (mu = 0): the start of the saddle-point solve."""
    d = loc.shape[0]

    def step(carry, k):
        z, X = carry
        lo, up = _endpoints(k, X[:, None], walk_lower, walk_upper, pred, succ)
        c = loc[k] + chol[k] @ z  # entries >= k of z are still zero
        a, b = shift_bound(lo[0], c) / chol[k, k], shift_bound(up[0], c) / chol[k, k]
        pl, pu = _tilting._density_terms(a, b)
        zk = jnp.clip(jnp.where(jnp.isfinite(pl - pu), pl - pu, 0.0), a, b)  # inside the interval, also at ties
        return (z.at[k].set(zk), X.at[k].set(jnp.clip(c + chol[k, k] * zk, lo[0], up[0]))), None

    (z, _), _ = lax.scan(step, (jnp.zeros(d, loc.dtype), jnp.full(d, jnp.nan, loc.dtype)), jnp.arange(d))
    return z


def _prepare(loc, cov, lower, upper, closure, heights, smoothing, tol, max_iter, perm):
    d = loc.shape[0]
    walk_lower, walk_upper, pred, succ, feasible = _structure(closure, lower, upper, perm)
    chol, _, _, _, min_pivot, _ = _tilting.cholperm(cov[perm][:, perm], walk_lower - loc[perm],
                                                     walk_upper - loc[perm], reorder=False)
    positive = min_pivot >= -1.0
    chol = jnp.where(positive, chol, jnp.nan)
    m = loc[perm]
    structure = (m, chol, walk_lower, walk_upper, pred, succ)
    if d == 1:
        y, converged = jnp.zeros((0,), chol.dtype), jnp.asarray(True)
    else:
        frozen = lax.stop_gradient(structure + (smoothing,))
        psi = lambda y: _psi(y, *frozen)
        # psi is NaN where a step empties an interval while its gradient may stay finite; such steps are rejected, so
        # that the iteration cannot settle there.
        solve = lambda y0: solve_saddle(psi, y0, tol, max_iter, admissible=lambda y: jnp.isfinite(psi(y)),
                                        split=d - 1)[:2]
        # As in `prepare`: the saddle point is held fixed under differentiation (the estimator is unbiased for any
        # tilt); log_bound still gets the derivative of the bound by the envelope theorem. The path of conditional
        # means is the better start, but on long chains it drifts onto a bound by rounding (psi is not finite there),
        # and in float32 it can lead the iteration astray; then start again at a strictly feasible point.
        z0 = _mean_path(*lax.stop_gradient(structure))
        y, converged = solve(lax.stop_gradient(jnp.concatenate([z0[: d - 1], jnp.zeros(d - 1, z0.dtype)])))
        z1 = _interior_path(*lax.stop_gradient((m, chol, walk_lower, walk_upper, heights)), perm)
        y1 = lax.stop_gradient(jnp.concatenate([z1[: d - 1], jnp.zeros(d - 1, z1.dtype)]))
        y, converged = lax.cond(converged, lambda: (y, converged), lambda: solve(y1))
    tilt = jnp.concatenate([y[d - 1 :], jnp.zeros(1, y.dtype)])
    log_bound = _psi(y, *structure, smoothing)
    converged = converged & positive & feasible & jnp.isfinite(log_bound)
    return dict(chol=chol, perm=perm, walk_lower=walk_lower, walk_upper=walk_upper, pred=pred, succ=succ, tilt=tilt,
                log_bound=log_bound, converged=converged, positive_definite=positive, feasible=feasible)


_prepare_jit = jax.jit(jax.default_matmul_precision("highest")(_prepare), static_argnames=("max_iter",))
