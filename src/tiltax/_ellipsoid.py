# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Paul Brunzema
"""The multivariate normal truncated to an ellipsoid, sampled with minimax tilting.

X ~ N(loc, cov) given (X - center)^T A (X - center) <= radius^2, A positive semi-definite. With cov = R R^T and
R^T A R = V diag(lam) V^T, Y = V^T R^-1 (X - center) ~ N(delta, I) and the constraint is sum_i lam_i Y_i^2 <= r^2. In a
walk over the coordinates with lam_k > 0, Y_k is confined to |y_k| <= h_k = sqrt((r^2 - sum_{j<k} lam_j y_j^2) / lam_k),
which is concave in the earlier coordinates. Coordinates with lam_k = 0 are unconstrained and come last.

The proposal tilts each coordinate exponentially, as for a box, and in addition the whole walk by exp(-theta Q / 2) (the
radial tilt, theta >= 0), which shrinks coordinate k to variance 1 / (1 + theta lam_k). Its log likelihood ratio is psi
= theta Q / 2 + W(z), with W concave in the proposal, and Q <= r^2
on the ellipsoid, so theta r^2 / 2 + W at a stationary point is a valid accept-reject bound. Without the radial tilt the
walk is, for a small ellipsoid, rejection from its bounding box (acceptance V_d / 2^d in the whitened coordinates, 2e-14
for d = 30); with it the acceptance is about 1 / sqrt(pi d). A proposal costs O(d) for the walk (a running sum instead
of a triangular product) and one d x d product to map it back.

The plain exponential twist (Glasserman, Heidelberger & Shahabuddin 2000) is the other proposal: Y ~ N(delta / a, 1 / a)
coordinatewise, a = 1 + theta lam, without truncation, with likelihood ratio exp(theta Q / 2) m(theta) times
1{Q <= r^2}, at most the Chernoff bound B(theta) = exp(theta r^2 / 2) m(theta), m(theta) = E[exp(-theta Q / 2)]. A
proposal is d normal draws instead of d truncated inverse CDFs, and the acceptance rate P / B is that of the walk with
mu = 0. Its estimators are differentiated with the draws held fixed in u = sqrt(lam) y / r, where the ellipsoid is the
unit ball for every value of the parameters, so the indicator does not move and the gradient has no boundary term to
miss.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.scipy.special import ndtri
from jax.typing import ArrayLike

from tiltax import _tilting
from tiltax._engine import (
    NotPositiveDefiniteError,
    Tilted,
    _check_log_normalizer,
    _check_pilot,
    _check_points,
    _is_concrete,
    check_setup,
    precision_hint,
    standardize_matrix,
    warn_user,
    whitened_norm,
)
from tiltax._univariate import (
    centered_box_log_prob,
    centered_truncated_normal_icdf,
    normal_box_log_prob,
    scale_bound,
    shift_bound,
)

_ZERO_ULPS = 16  # eigenvalues of R^T A R below this many d eps times the largest are zero (free coordinates)
_TIE_ULPS = 64  # eigenvalues closer than this many d eps times the largest are equal (see `_reduce`)
_PROPOSALS = ("auto", "walk", "twist")


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["loc", "center", "A", "radius", "lower", "upper", "chol", "perm", "scale_tril", "eigenvalues",
                 "offset", "tilt", "radial_tilt", "use_twist", "log_bound", "acceptance_rate", "converged"],
    meta_fields=["num_constrained", "proposal"],
)
@dataclass(frozen=True, repr=False, init=False)
class EllipsoidTruncatedMVN(Tilted):
    """N(loc, cov) truncated to the ellipsoid (X - center)^T A (X - center) <= radius^2, prepared for exact sampling.

    Build it with `EllipsoidTruncatedMVN.create`. It has the methods of `TruncatedMVN`: `sample` draws exact iid
    samples, `log_normalizer` estimates log P((X - center)^T A (X - center) <= radius^2) with an error bar (with
    relative accuracy also for tiny probabilities, e.g. of small balls), `expectation` and `weighted_sample` estimate
    expectations, and `log_prob` is the density. It is a JAX pytree, `create` can be traced (`jit`, `vmap`, `grad`).

    The walk runs in the coordinates Y = V^T R^-1 (X - center) ~ N(offset, I) in which the ellipsoid is
    sum_k eigenvalues_k Y_k^2 <= radius^2, coordinate by coordinate: the k-th is drawn from a tilted normal truncated
    to |Y_k| <= h_k, where h_k is what the earlier coordinates leave of the radius. Besides the linear tilt of each
    coordinate, the proposal is tilted by exp(-radial_tilt Q / 2), Q = sum_k eigenvalues_k Y_k^2, which keeps the
    acceptance rate of small ellipsoids at about 1 / sqrt(pi d) instead of decaying exponentially in d. A proposal costs
    O(d) for the walk and a d x d product to map it to X.

    The other proposal is the plain exponential twist of Q (Glasserman, Heidelberger & Shahabuddin 2000): Y_k from
    N(offset_k / a_k, 1 / a_k), a_k = 1 + radial_tilt eigenvalues_k, without truncation, accepted inside the ellipsoid
    by its Chernoff bound. It is several times cheaper per proposal (normal draws instead of truncated inverse CDFs),
    and its acceptance rate is within a few percent of the walk's for small ellipsoids in d >= 10, but up to about 2
    times lower in low dimensions and where the ellipsoid holds much of the mass. `create(proposal="auto")` (default)
    takes the twist where its acceptance rate is within a factor 1 + `twist_slack` of the walk's. Both are exact. The
    twist's proposals are not confined to the ellipsoid: those outside have weight 0 (log weight -inf in
    `weighted_sample`). For probabilities its error at equal n is larger except for small ellipsoids in higher
    dimensions, and where the ellipsoid holds nearly all of the mass the twist is naive Monte Carlo (an error bar of 0
    when no point falls outside). The gradients of both are unbiased (consistent for `log_p` and `expectation`, as for
    `TruncatedMVN`): the twist's estimators are differentiated with its draws held fixed in u = sqrt(eigenvalues) Y /
    radius, where the ellipsoid is the unit ball whatever the parameters, so its indicator 1{Q <= radius^2} does not
    move with them. Its derivatives with respect to the location are noisier than the walk's, those with respect to the
    radius less noisy for small balls (see the guide on ellipsoids).

    Attributes:
        loc: the mean of the untruncated normal (shape (d,)).
        center: the center of the ellipsoid (shape (d,)).
        A: the positive semi-definite matrix of the ellipsoid (symmetrized; the identity for a ball).
        radius: the radius r (a scalar).
        lower: -inf (shape (d,)); the engine's box, which the ellipsoid lies in.
        upper: inf (shape (d,)).
        chol: the map R V from the walk's coordinates Y (columns in walk order) to X - center; not triangular.
        perm: the identity (the coordinates of X are not reordered; the walk visits the eigen-directions, in the
            order of the columns of chol, and of `eigenvalues`).
        scale_tril: the lower Cholesky factor R of cov.
        eigenvalues: the eigenvalues of R^T A R in walk order: the constrained ones first, then zeros.
        offset: delta = V^T R^-1 (loc - center), the mean of Y, in walk order.
        tilt: the linear tilt mu* of the walk, in walk order (0 for the free ones): coordinate k of Y is proposed from
            N((offset_k + mu_k) / a_k, 1 / a_k), a_k = 1 + radial_tilt eigenvalues_k, truncated to what the earlier
            ones leave of the radius; mu = 0 with the radial tilt of the Chernoff bound is the exponential twist of Q,
            which `create` falls back to where its bound is tighter or no saddle point is found.
        radial_tilt: theta* >= 0, the tilt of the proposal by exp(-theta Q / 2), Q = sum_k eigenvalues_k Y_k^2, which
            shrinks the variance of coordinate k to 1 / (1 + theta eigenvalues_k); 0 when the ellipsoid holds most of
            the mass. For the twist, the minimizer of its Chernoff bound.
        use_twist: whether the proposal is the plain twist (a boolean array; per problem in a batch).
        log_bound: `psi*`: exp(log_bound) >= P, a deterministic upper bound, and the acceptance rate of `sample` is
            P / exp(log_bound). For the twist, the log of its Chernoff bound.
        acceptance_rate: that acceptance rate, roughly estimated from `pilot` proposals in `create` (NaN if
            `pilot=0`).
        converged: whether the setup succeeded; see `TruncatedMVN`.
        num_constrained: the number p of coordinates with nonzero eigenvalue, the rank of A (static; d when `create`
            is traced, where the rank is unknown and zero eigenvalues are handled inside the walk).
        proposal: "walk" or "twist" (static), or "auto" where `create` was traced with proposal="auto": the choice is
            then `use_twist`, made per problem at run time (under `vmap` over a batch with both choices, both
            proposals are computed and the chosen one kept).
    """

    loc: jax.Array
    center: jax.Array
    A: jax.Array
    radius: jax.Array
    lower: jax.Array
    upper: jax.Array
    chol: jax.Array
    perm: jax.Array
    scale_tril: jax.Array
    eigenvalues: jax.Array
    offset: jax.Array
    tilt: jax.Array
    radial_tilt: jax.Array
    use_twist: jax.Array
    log_bound: jax.Array
    acceptance_rate: jax.Array
    converged: jax.Array
    num_constrained: int = 0
    proposal: str = "walk"

    @classmethod
    def create(cls, loc: ArrayLike, cov: ArrayLike, center: ArrayLike, radius: ArrayLike, *,
               A: ArrayLike | None = None, tol: float | None = None, max_iter: int = 100, pilot: int = 256,
               ordering: str | ArrayLike = "greedy", proposal: str = "auto",
               twist_slack: float = 0.1) -> EllipsoidTruncatedMVN:
        """Prepares N(loc, cov) truncated to (X - center)^T A (X - center) <= radius^2 (a ball without `A`).

        Args:
            loc: (d,) mean of the untruncated normal.
            cov: (d, d) positive definite covariance (symmetrized, with a warning if it is not symmetric).
            center: (d,) center of the ellipsoid, or a scalar.
            radius: the radius r > 0, a scalar.
            A: (d, d) positive semi-definite matrix (symmetrized), or None (default) for the identity, a Euclidean
                ball. For a singular A the ellipsoid is a cylinder: the directions in its null space are unconstrained.
            tol: tolerance on the gradient of the tilting problem, beyond its rounding error (default 1e-10 in
                float64, 1e-4 in float32).
            max_iter: maximum number of Newton steps for the tilting problem.
            pilot: proposals used to estimate the acceptance rate, which only sizes the rounds of `sample`; 0 to skip.
            ordering: the order in which the walk visits the eigen-directions of R^T A R. "greedy" (default): at each
                step the remaining direction with the largest conditional probability of satisfying its constraint
                given the expected squared radius of the earlier ones (loosely constrained directions first; see the
                guide on ellipsoids). "search": a local search from there that minimizes the bound `psi*`
                (16 rounds of 64 transpositions). Or an integer permutation of range(d) over the directions numbered
                by decreasing eigenvalue (directions with eigenvalue 0 are moved to the end). Samples and
                probabilities are exact for every order. Not used by the twist, whose coordinates are independent.
            proposal: "walk" (the walk inside the ellipsoid), "twist" (plain rejection from, and importance sampling
                with, the exponentially twisted normal; its setup is a one-dimensional root instead of the tilting
                problem) or "auto" (default): both bounds are computed, and the twist is used where its acceptance
                rate is at least the walk's / (1 + twist_slack). The walk is used for d = 1 (p = 1), where it is the
                exact conditional, and where the twist's tilt is 0 (the ellipsoid holds most of the mass), where the
                twist would be plain Monte Carlo. Outside of tracing the choice is static (`proposal` is then "walk"
                or "twist"); in
                a traced `create` it is made at run time.
            twist_slack: the slack of "auto" (default 0.1), a float >= 0. The twist's proposals cost 2.5 to 8 times
                less than the walk's, so a larger slack can still save time per exact draw; for probabilities and
                expectations the walk's error at equal n is smaller except for small ellipsoids in d >= 10.

        Returns:
            The prepared `EllipsoidTruncatedMVN`, in the floating dtype of the inputs.

        Raises:
            ValueError: for inconsistent shapes, NaN or infinite parameters, a radius that is not positive, or an A
                that is zero or not positive semi-definite; and, as `tiltax.NotPositiveDefiniteError`, for a
                covariance that is not positive definite. Under `jit`/`vmap` these are not checked, and the results
                are NaN instead.
        """
        arrays = [jnp.asarray(a) for a in (loc, cov, center, radius)]
        if A is not None:
            arrays.append(jnp.asarray(A))
        dtype = jnp.result_type(*arrays, float)
        loc, cov = standardize_matrix("EllipsoidTruncatedMVN", ("loc", "cov"), loc, cov, dtype)
        center, radius = (a.astype(dtype) for a in arrays[2:4])
        d = loc.shape[0]
        A = jnp.eye(d, dtype=dtype) if A is None else arrays[4].astype(dtype)
        if A.shape != (d, d):
            raise ValueError(f"A must have shape ({d}, {d}); got {A.shape}.")
        try:
            center = jnp.broadcast_to(center, (d,))
        except ValueError:
            raise ValueError(f"center must be a scalar or have shape ({d},); got {center.shape}.") from None
        if radius.ndim != 0:
            raise ValueError(f"radius must be a scalar; got shape {radius.shape}.")
        _check_pilot(pilot)
        if proposal not in _PROPOSALS:
            raise ValueError(f"Unknown proposal {proposal!r}; use 'auto', 'walk' or 'twist'.")
        if not isinstance(twist_slack, (int, float, np.integer, np.floating)) or not twist_slack >= 0 \
                or not math.isfinite(twist_slack):
            raise ValueError(f"twist_slack must be a finite float >= 0; got {twist_slack!r}.")
        if _is_concrete(A):
            a = np.asarray(A)
            if np.max(np.abs(a - a.T), initial=0.0) > math.sqrt(np.finfo(a.dtype).eps) * np.max(np.abs(a), initial=0.0):
                warn_user("A is not symmetric; its symmetric part (A + A.T) / 2 is used.")
        A = 0.5 * (A + A.T)
        if _is_concrete(center, A, radius):
            if not all(np.isfinite(np.asarray(a)).all() for a in (center, A, radius)):
                raise ValueError("center, A and radius must be finite.")
            if not float(radius) > 0:
                raise ValueError(f"radius must be positive; got {float(radius)}.")
        else:  # under tracing, a radius that is not positive makes the results NaN (not those of |radius|)
            radius = jnp.where(radius > 0, radius, jnp.nan)
        if tol is None:
            tol = _tilting.default_tol(dtype)

        red = _reduce(loc, cov, center, A, radius)
        valid = red.pop("valid")
        if _is_concrete(valid, red["eigenvalues"]):
            if not bool(red["positive_definite"]):
                raise NotPositiveDefiniteError(
                    f"cov is not positive definite in {jnp.dtype(dtype)}.{precision_hint(dtype)}")
            if not bool(valid):
                raise ValueError("A must be positive semi-definite and nonzero: R^T A R (cov = R R^T) has a negative "
                                 "eigenvalue beyond rounding, or none that is positive.")
            p = int(np.sum(np.asarray(red["eigenvalues"]) > 0))  # constrained coordinates come first
        else:
            p = d  # the rank is unknown; zero eigenvalues among the first p give unconstrained steps of the walk
        lam, delta = red["eigenvalues"], red["offset"]
        args = (lam[:p], delta[:p], radius)
        perm = None
        if isinstance(ordering, str):
            if ordering not in ("greedy", "search"):
                raise ValueError(f"Unknown ordering {ordering!r}; use 'greedy', 'search' or a permutation.")
        else:
            perm = jnp.asarray(ordering)
            if not jnp.issubdtype(perm.dtype, jnp.integer) or perm.shape != (d,):
                raise ValueError(f"ordering must be 'greedy', 'search' or an integer permutation of range({d}).")
            if _is_concrete(perm) and sorted(np.asarray(perm).tolist()) != list(range(d)):
                raise ValueError(f"ordering is not a permutation of range({d}).")
            # The directions with eigenvalue 0 (numbered last) move to the end, the others keep their order.
            perm = perm[jnp.argsort(perm >= p, stable=True)][:p]
        if proposal == "twist":  # no walk order or tilt to set up
            parts = _prepare_twist(*args)
        elif isinstance(ordering, str) and ordering == "search":
            parts = _prepare_searched(*args, tol=tol, max_iter=max_iter, key=jax.random.key(0))
        else:
            parts = _prepare_jit(*args, tol, max_iter, perm)

        # The twist where its acceptance rate P / B is within 1 + twist_slack of the walk's P / exp(psi*); never for
        # p = 1, where the walk is exact, nor where its tilt is 0 (the ellipsoid holds most of the mass): the twist is
        # then plain Monte Carlo, whose estimate has a zero error bar when no proposal falls outside. A NaN bound (a
        # failed setup) compares False: the walk, not converged.
        if proposal == "auto":
            use_twist = ((parts["twist_bound"] <= parts["log_bound"] + math.log1p(twist_slack)) & (p > 1)
                         & (parts["twist_tilt"] > 0))
            if _is_concrete(use_twist):
                use_twist = bool(use_twist)
                proposal = "twist" if use_twist else "walk"
            else:
                parts = dict(parts, tilt=jnp.where(use_twist, 0.0, parts["tilt"]),
                             radial_tilt=jnp.where(use_twist, parts["twist_tilt"], parts["radial_tilt"]),
                             log_bound=jnp.where(use_twist, parts["twist_bound"], parts["log_bound"]))
        if proposal != "auto":
            use_twist = proposal == "twist"
            if use_twist:
                parts = dict(parts, tilt=jnp.zeros_like(parts["tilt"]), radial_tilt=parts["twist_tilt"],
                             log_bound=parts["twist_bound"])

        order = jnp.concatenate([parts["perm"], jnp.arange(p, d)])
        tilt = jnp.concatenate([parts["tilt"], jnp.zeros(d - p, dtype)])
        # a walk order that is not a permutation would map proposals outside the ellipsoid
        permutation = jnp.all(jnp.sort(order) == jnp.arange(d))
        converged = parts["converged"] & valid & red["positive_definite"] & permutation
        checked = check_setup(dict(converged=converged, positive_definite=red["positive_definite"]), dtype,
                              ("loc", "cov"), max_iter)
        t = cls(loc=loc, center=center, A=A, radius=radius, lower=jnp.full((d,), -jnp.inf, dtype),
                upper=jnp.full((d,), jnp.inf, dtype), chol=red["chol"][:, order], perm=jnp.arange(d),
                scale_tril=red["scale_tril"], eigenvalues=lam[order], offset=delta[order], tilt=tilt,
                radial_tilt=parts["radial_tilt"], use_twist=jnp.asarray(use_twist), log_bound=parts["log_bound"],
                acceptance_rate=jnp.full((), jnp.nan, dtype), converged=checked["converged"], num_constrained=p,
                proposal=proposal)
        return t._with_pilot(pilot)

    def __repr__(self):
        return self._describe(self.chol.shape[:-2], self.chol.dtype, proposal=self.proposal)

    def quadratic_form(self, x: ArrayLike) -> jax.Array:
        """(x - center)^T A (x - center) for points x (..., d)."""
        x = _check_points(x, self.dim, self.chol.dtype)
        r = x - self.center
        return jnp.einsum("...i,ij,...j->...", r, self.A, r, precision="highest")

    @jax.default_matmul_precision("highest")
    def log_prob(self, x: ArrayLike, log_normalizer: ArrayLike) -> jax.Array:
        """The log density at points x (..., d), given its log normalizer.

        The normal density divided by P inside the ellipsoid, -inf outside; pass `log_normalizer`, the estimate
        `log_normalizer(key)[0]`, as in `TruncatedMVN.log_prob`. Points outside by no more than a relative
        sqrt(eps) of radius^2 (rounding, e.g. of samples on the boundary) count as inside. Differentiable with respect
        to x and the parameters.

        Args:
            x: points of shape (..., d).
            log_normalizer: log P, e.g. from `log_normalizer`.

        Returns:
            The log density, of shape x.shape[:-1].
        """
        self._check_unbatched("log_prob")
        x = _check_points(x, self.dim, self.chol.dtype)
        _check_log_normalizer(log_normalizer)
        slack = 1.0 + math.sqrt(float(jnp.finfo(x.dtype).eps))
        inside = self.quadratic_form(x) <= slack * self.radius**2
        return jnp.where(inside, self._log_density(x) - log_normalizer, -jnp.inf)

    # Interface of the shared engine (tiltax._engine).
    @property
    def _rows(self):
        return self.dim

    @property
    def _weight_rows(self):
        # The constrained coordinates come first; the free ones do not affect the weight (the last constrained one does
        # through the radial tilt, unless it is 0).
        return self.num_constrained

    def _log_density(self, x):
        q, logdet = whitened_norm(self.scale_tril, jnp.arange(self.dim), self.loc, x)
        return -0.5 * (q + logdet + self.dim * math.log(2 * math.pi))

    def _to_x(self, Y):
        # X = center + R V Y for the walk's coordinates Y (n, d); the same as loc + R V (Y - offset), but without the
        # rounding of Y - offset, which for ellipsoids far smaller than their offset would put draws outside.
        return self.center + Y @ self.chol.T

    def _walk(self, v, backend="jax"):
        def walk():
            return ellipsoid_walk(self.eigenvalues, self.offset, self.tilt, self.radial_tilt, self.radius, v)

        def twist():
            return twist_proposals(self.eigenvalues, self.offset, self.radial_tilt, self.radius, v)

        if self.proposal == "auto":  # chosen at run time; under vmap over a mixed batch, both run
            return lax.cond(self.use_twist, twist, walk)
        return twist() if self.proposal == "twist" else walk()


def _proposal(lam, delta, mu, theta, h):
    # Row k of the proposal in y = z + delta: y = c + s T, T ~ N(0, 1) truncated to [lo, hi], i.e. N(c, s^2)
    # truncated to |y| <= h, with a = 1 + theta lam, s^2 = 1 / a and c = (delta + mu) / a. (In z = y - delta the mean is
    # nu / a with nu = mu - theta lam delta, and delta + nu / a cancels for large theta lam delta.) Returns a, s, c, lo,
    # hi.
    a = 1.0 + theta * lam
    s = lax.rsqrt(a)
    c = (delta + mu) / a
    lo = scale_bound(shift_bound(-h, c), 1.0 / s)
    hi = scale_bound(shift_bound(h, c), 1.0 / s)
    return a, s, c, lo, hi


def _log_weight_terms(lam, delta, mu, theta, a, s, y):
    # The parts of a step's log weight other than the log mass of its interval, in y: log s + theta lam y^2 / 2 - mu y
    # + (mu delta + mu^2 / 2 - theta lam delta^2 / 2) / a. In z = y - delta they read log s + nu^2 / (2 a)
    # + (theta lam z / 2 - nu) z, whose terms of order theta lam delta^2 cancel.
    const = (mu * delta + 0.5 * mu * mu - 0.5 * theta * lam * delta**2) / a
    return jnp.log(s) + 0.5 * theta * lam * y * y - mu * y + const


def ellipsoid_walk(lam, delta, mu, theta, radius, v):
    """Maps uniforms v (d, n) to tilted proposals Y (d, n), the walk's coordinates with Y ~ N(delta, I) before
    truncation, and their log likelihood ratios psi (n,).

    Step k draws z_k from N(0, 1) tilted by exp(nu_k z_k - theta lam_k z_k^2 / 2), nu_k = mu_k - theta lam_k delta_k,
    truncated to |y_k| <= h_k (y_k = z_k + delta_k), h_k^2 = b_k / lam_k with the remaining budget
    b_k = r^2 - sum_{j<k} lam_j y_j^2 (carried as lam_k (h_k - |y_k|)(h_k + |y_k|), without the cancellation of the
    difference); coordinates with lam_k = 0 are unconstrained. The draw and its log weight are computed in y (see
    `_proposal` and `_log_weight_terms`), where no term grows with theta lam delta^2.
    """
    dtype = v.dtype
    tiny = float(jnp.finfo(dtype).tiny)

    def step(carry, inp):
        b, logw = carry
        lam_k, delta_k, mu_k, v_k = inp
        free = lam_k <= 0.0
        # A budget of 0 (rounding at the boundary) gives an interval of width ~sqrt(tiny): weight ~0, finite gradients.
        h = jnp.where(free, jnp.inf, jnp.sqrt(jnp.maximum(b, tiny) / jnp.where(free, 1.0, lam_k)))
        a, s, c, _, _ = _proposal(lam_k, delta_k, mu_k, theta, h)
        # T = (y - c) / s on the interval with midpoint -c / s and width 2 h / s, so that y = s (T + c / s) is s times
        # the draw's offset from the midpoint: no cancellation where the interval is far narrower than |c|.
        offset, logm = centered_truncated_normal_icdf(-c / s, scale_bound(2.0 * h, 1.0 / s), v_k)
        hs = jnp.where(free, 0.0, h)
        y = jnp.where(free, s * offset, jnp.clip(s * offset, -hs, hs))  # keep rounding inside the interval
        r = jnp.minimum(jnp.abs(y), hs)
        b = jnp.where(free, b, lam_k * (hs - r) * (hs + r))
        logw = logw + logm + _log_weight_terms(lam_k, delta_k, mu_k, theta, a, s, y)
        return (b, logw), y

    n = v.shape[1]
    init = (jnp.full((n,), radius**2, dtype), jnp.zeros((n,), dtype))
    (_, logw), Z = lax.scan(step, init, (lam, delta, mu, v))
    return Z, logw


def twist_proposals(lam, delta, theta, radius, v):
    """Maps uniforms v (d, n) to proposals Y (d, n) of the plain exponential twist and their log likelihood ratios
    (n,), -inf outside the ellipsoid.

    Y_k = delta_k / a_k + Phi^-1(v_k) / sqrt(a_k), a_k = 1 + theta lam_k, and the log ratio of N(delta, I) to this
    proposal is theta Q / 2 + sum_k [-log(a_k) / 2 - theta lam_k delta_k^2 / (2 a_k)] (the walk's log weight without
    the log masses of its intervals, `_log_weight_terms` with mu = 0), at most `_twist_bound` where Q <= r^2.

    For derivatives, the draws are held fixed in u_k = sqrt(lam_k) y_k / r (constrained coordinates), where the
    ellipsoid is the unit ball for every value of the parameters, and in y_k - delta_k (free ones): Y = sigma u with
    sigma_k = r / sqrt(lam_k), and the log weight gains log N(sigma u; delta, I) + sum_k log sigma_k, the log density
    of u, minus its value. The indicator then has no derivative to miss (differentiating it at fixed y would drop the
    boundary term: the derivative in the radius would be 0). The added terms are zero in value; with y = rho y0,
    rho = sigma / sigma0 (1 in value), they are alpha^T y0^2 + beta^T y0 + sum(gamma) for vectors alpha, beta, gamma
    that are zero in value and carry the derivatives.
    """
    free = lam <= 0.0
    lam0, delta0, r0 = lax.stop_gradient((lam, delta, radius))
    a = 1.0 + theta * lam0
    s = lax.rsqrt(a)
    y0 = (delta0 / a)[:, None] + s[:, None] * ndtri(v)
    y2 = y0 * y0
    inside = jnp.sum(lam0[:, None] * y2, axis=0) <= r0**2
    const = jnp.sum(jnp.log(s) - 0.5 * theta * lam0 * delta0**2 / a)
    sigma = jnp.where(free, 1.0, radius / jnp.sqrt(jnp.where(free, 1.0, lam)))
    rho = sigma / lax.stop_gradient(sigma)
    zero = lambda g: jnp.where(free, 0.0, g - lax.stop_gradient(g))
    alpha = 0.5 * theta * lam0 + zero(-0.5 * rho * rho)
    beta = zero(rho * delta)
    gamma = jnp.sum(zero(jnp.log(sigma) - 0.5 * delta * delta))
    logw = jnp.sum(alpha[:, None] * y2 + beta[:, None] * y0, axis=0) + (const + gamma)
    Y = jnp.where(free[:, None], y0 + (delta - delta0)[:, None], rho[:, None] * y0)
    # NaN parameters (a failed setup under tracing) give NaN weights, not -inf
    return Y, jnp.where(inside | jnp.isnan(logw), logw, -jnp.inf)


@jax.jit
@jax.default_matmul_precision("highest")
def _reduce(loc, cov, center, A, radius):
    """Y = V^T R^-1 (X - center) ~ N(delta, I) with the ellipsoid sum_i lam_i Y_i^2 <= r^2, eigenvalues decreasing.

    The eigenvectors V of R^T A R are not differentiable where eigenvalues coincide (e.g. a ball and an isotropic
    covariance), but the probability is. Within each group of equal eigenvalues (to rounding) the basis is rotated so
    that delta has a single nonzero entry there; then the derivative of P in the directions that rotate the basis within
    a group vanishes (the boundary moments E[Y Y^T | Q = r^2] are diagonal there), and the first-order perturbation of
    the decomposition, lam_i + dE_ii and V (I + Omega) with Omega_ij = dE_ij / (lam_j - lam_i) between groups and 0
    within, dE = V^T dM V, gives the exact derivative. It enters as `E - stop_gradient(E)`, which is zero in value.
    Eigenvalues that are close but not equal to rounding stay separate groups: the derivatives with respect to cov and
    A then divide Monte Carlo noise by their gap (a 2% error at a relative gap of 1e-4, useless at 1e-12).
    """
    d = loc.shape[0]
    eps = float(jnp.finfo(loc.dtype).eps)
    R = jnp.linalg.cholesky(cov)
    positive = jnp.all(jnp.isfinite(R))
    R = jnp.where(positive, R, jnp.nan)
    w = jax.scipy.linalg.solve_triangular(R, loc - center, lower=True)
    M = R.T @ A @ R
    M = 0.5 * (M + M.T)

    lam0, V0 = jnp.linalg.eigh(lax.stop_gradient(M))
    lam0, V0 = lam0[::-1], V0[:, ::-1]
    top = lam0[0]
    valid = (top > 0) & (lam0[-1] >= -math.sqrt(eps) * top)
    lam0 = jnp.where(lam0 > _ZERO_ULPS * d * eps * top, lam0, 0.0)
    group = jnp.concatenate([jnp.zeros(1, int), jnp.cumsum(lam0[:-1] - lam0[1:] > _TIE_ULPS * d * eps * top)])
    same = group[:, None] == group[None, :]

    # Householder reflections, one per group of two or more, that map delta's part in the group to its first entry.
    delta0 = V0.T @ lax.stop_gradient(w)
    first = jnp.argmax(same, axis=1)  # the first member of each coordinate's group
    U = jnp.where(same, delta0[None, :], 0.0)  # row i: delta restricted to the group of i
    norm = jnp.sqrt(jnp.sum(U * U, axis=1))
    lead = U[jnp.arange(d), first]
    sign = jnp.where(lead < 0, -1.0, 1.0)
    H = U + (sign * norm)[:, None] * jnp.eye(d, dtype=loc.dtype)[first]
    use = (jnp.arange(d) == first) & (jnp.sum(same, axis=1) > 1) & (norm > 0)
    hh = jnp.sum(H * H, axis=1)
    coef = jnp.where(use, 2.0 / jnp.where(use, hh, 1.0), 0.0)
    V0 = V0 - (V0 @ H.T) @ (coef[:, None] * H)

    # The first-order perturbation of the decomposition (zero in value), for the derivatives.
    E = V0.T @ M @ V0
    dE = E - lax.stop_gradient(E)
    gap = lam0[None, :] - lam0[:, None]
    Omega = jnp.where(same, 0.0, dE / jnp.where(same, 1.0, gap))
    lam = jnp.where(lam0 > 0, lam0 + jnp.diagonal(dE), 0.0)
    V = V0 + V0 @ Omega
    nan = ~(valid & positive)
    return dict(eigenvalues=jnp.where(nan, jnp.nan, lam), offset=V.T @ w, chol=R @ V, scale_tril=R, valid=valid,
                positive_definite=positive)


def _mean_path(lam, delta, r2, theta):
    # The path of conditional means of the walk with radial tilt theta and mu = 0, in y: y_k is the mean of its
    # proposal given the earlier y, so that grad_mu of the bound vanishes there.
    def step(b, inp):
        lam_k, delta_k = inp
        free = lam_k <= 0.0
        h = jnp.where(free, jnp.inf, jnp.sqrt(jnp.maximum(b, 0.0) / jnp.where(free, 1.0, lam_k)))
        _, s, c, lo, hi = _proposal(lam_k, delta_k, jnp.zeros_like(lam_k), theta, h)
        pl, pu = _tilting._density_terms(lo, hi)
        # On intervals of width near rounding (tiny ellipsoids), pl - pu cancels; the mean stays in the interval.
        y = c + s * jnp.clip(pl - pu, lo, hi)
        return jnp.where(free, b, b - lam_k * y**2), y

    return lax.scan(step, r2, (lam, delta))[1]


def _initial_radial_tilt(lam, delta, r2):
    # theta >= 0 with E[Q] = r^2 for the untruncated proposal N(delta / a, 1 / a), a = 1 + theta lam, or 0 if
    # E[Q] <= r^2 already at theta = 0. E[Q] decreases in theta, so the root is found by bisection on log(theta lam_max)
    # over [-30, 690]: tiny ellipsoids need theta ~ d / r^2 (1e30 and more), which Newton's method from 0, at most
    # doubling theta per step, does not reach.
    def excess(t):
        a = 1.0 + jnp.exp(t) * lam
        return jnp.sum(lam * (1.0 / a + (delta / a) ** 2)) - r2

    shift = jnp.log(jnp.max(lam))

    def body(_, bracket):
        lo, hi = bracket
        mid = 0.5 * (lo + hi)
        above = excess(mid) > 0
        return jnp.where(above, mid, lo), jnp.where(above, hi, mid)

    lo, hi = lax.fori_loop(0, 100, body, (jnp.asarray(-30.0, lam.dtype) - shift, jnp.asarray(690.0, lam.dtype) - shift))
    return jnp.where(excess(-jnp.inf) > 0, jnp.exp(hi), 0.0)


def _truncated_square(h, delta):
    # E[Y^2] for Y ~ N(delta, 1) truncated to |Y| <= h (h may be inf).
    lo, hi = shift_bound(-h, delta), shift_bound(h, delta)
    pl, pu = _tilting._density_terms(lo, hi)
    mean = pl - pu  # of T = Y - delta
    lo_, hi_ = jnp.where(jnp.isinf(lo), 0.0, lo), jnp.where(jnp.isinf(hi), 0.0, hi)
    second = 1.0 + lo_ * pl - hi_ * pu  # E[T^2]
    return delta**2 + 2.0 * delta * mean + second


def greedy_order(lam, delta, r2, largest_first=True):
    """The walk order: at each step the remaining direction with the largest (or smallest) conditional probability
    P(|Y_i| <= h_i) given the budget left by the earlier ones, which is updated by their expected squared radius
    lam_i E[Y_i^2 | |Y_i| <= h_i]. Directions with eigenvalue 0 come last either way."""
    p = lam.shape[0]
    free = lam <= 0.0

    def body(j, carry):
        b, perm, placed = carry
        h = jnp.where(free, jnp.inf, jnp.sqrt(jnp.maximum(b, 0.0) / jnp.where(free, 1.0, lam)))
        score = normal_box_log_prob(shift_bound(-h, delta), shift_bound(h, delta))
        score = -score if largest_first else score
        # Placed directions rank last, then the free ones, then the others by score. Once the expected squared radius
        # exhausts the budget (tiny ellipsoids), the scores are inf: capped below the free and placed ranks, so that no
        # direction is placed twice.
        big = jnp.finfo(lam.dtype).max
        score = jnp.where(jnp.isnan(score), big / 2, jnp.minimum(score, big / 2))
        k = jnp.argmin(jnp.where(placed, jnp.inf, jnp.where(free, big, score)))
        b = jnp.where(free[k], b, b - lam[k] * _truncated_square(h[k], delta[k]))
        return b, perm.at[j].set(k), placed.at[k].set(True)

    init = (r2, jnp.zeros(p, int), jnp.zeros(p, bool))
    return lax.fori_loop(0, p, body, init)[1]


def _unpack(u, p):
    # u = (y[:p-1], mu[:p-1], tau): y_{p-1} = mu_{p-1} = 0, since the last constrained draw does not move any interval.
    zero = jnp.zeros((1,), u.dtype)
    return jnp.concatenate([u[: p - 1], zero]), jnp.concatenate([u[p - 1 : 2 * p - 2], zero]), u[2 * p - 2]


def _budgets(y, lam, r2):
    # b_k = r^2 - sum_{j<k} lam_j y_j^2
    s = lam * y**2
    return r2 - (jnp.cumsum(s) - s)


def ellipsoid_bound(u, lam, delta, r2):
    """The bound function M = tau / 2 + W(y; mu, theta), theta = tau / r^2, for u = (y[:p-1], mu[:p-1], tau).

    The log weight of a proposal is psi = theta Q(y) / 2 + W(y) with Q = sum_k lam_k y_k^2 and
    W = sum_k [log s_k + log P(lo_k < T < hi_k) + (mu_k delta_k + mu_k^2 / 2 - theta lam_k delta_k^2 / 2) / a_k
    - mu_k y_k] (the walk's log weight without theta Q / 2; see `_log_weight_terms`). W is concave in y on the
    projection of the ellipsoid (Lemma 1), and Q <= r^2 there, so for theta >= 0 every proposal has psi <= M at a
    stationary point in y.
    """
    p = lam.shape[0]
    y, mu, tau = _unpack(u, p)
    theta = tau / r2
    b = _budgets(y, lam, r2)
    free = lam <= 0.0
    h = jnp.where(free, jnp.inf, jnp.sqrt(jnp.where(free, 1.0, b) / jnp.where(free, 1.0, lam)))
    a, s, c, _, _ = _proposal(lam, delta, mu, theta, h)
    const = (mu * delta + 0.5 * mu * mu - 0.5 * theta * lam * delta**2) / a
    log_mass = centered_box_log_prob(-c / s, scale_bound(2.0 * h, 1.0 / s))
    return 0.5 * tau + jnp.sum(jnp.log(s) + log_mass + const - mu * y)


def _twist_bound(lam, delta, r2, theta):
    """log B(theta) = theta r^2 / 2 + sum_k [-log(1 + theta lam_k) / 2 - theta lam_k delta_k^2 / (2 (1 + theta lam_k))],
    the Chernoff bound of the exponential twist of Q: with mu = 0, every step's log weight is at most its terms without
    the log mass of its interval (a mass is at most 1), whose sum is at most log B(theta) on the ellipsoid (Q <= r^2).
    So the walk with mu = 0 and any theta >= 0 has this bound, whether or not a saddle point was found."""
    a = 1.0 + theta * lam
    return 0.5 * theta * r2 + jnp.sum(-0.5 * jnp.log(a) - 0.5 * theta * lam * delta**2 / a)


def _prepare(lam, delta, radius, tol, max_iter, perm=None):
    """The walk order (greedy, or `perm`), the minimax tilt and the bound psi* for the constrained coordinates."""
    p = lam.shape[0]
    r2 = radius**2
    lam_, delta_, r2_ = lax.stop_gradient((lam, delta, r2))
    if perm is None:
        perm = greedy_order(lam_, delta_, r2_)
    lam, delta = lam[perm], delta[perm]
    lam_, delta_ = lam_[perm], delta_[perm]
    theta_twist = _initial_radial_tilt(lam_, delta_, r2_)  # the minimizer of the Chernoff bound B(theta)
    twist = _twist_bound(lam, delta, r2, theta_twist)
    if p == 1:  # the walk is then the exact conditional, and no tilt can do better
        u, converged = jnp.zeros((1,), lam.dtype), jnp.asarray(True)
    else:
        free = lam_ <= 0.0
        # The solve runs in u / D: each z_k in units of its half-width min(1, r / sqrt(lam_k)) and mu_k in the inverse
        # units. Newton steps do not depend on the units, but the linear solve and the line search do: for tiny
        # ellipsoids z is of order r (1e-15 and below) while tau is of order d, and the unscaled Hessian is singular to
        # working precision.
        width = jnp.where(free, 1.0, jnp.minimum(1.0, jnp.sqrt(r2_ / jnp.where(free, 1.0, lam_))))
        D = jnp.concatenate([width[: p - 1], 1.0 / width[: p - 1], jnp.ones(1, lam.dtype)])
        # A ridge of 1e-6 |mu|^2 / 2 keeps mu from drifting where the bound is flat in mu (narrow intervals, where its
        # terms in mu cancel to first order in the width); large mu would cost precision in the walk. The bound stays
        # valid: it is evaluated without the ridge, at a point that maximizes it over y for the tilt found.
        def bound(w):
            u = D * w
            return ellipsoid_bound(u, lam_, delta_, r2_) + 0.5e-6 * jnp.sum(_unpack(u, p)[1] ** 2)

        def admissible(w):  # inside the projection of the ellipsoid, and a proper proposal
            y, _, tau = _unpack(D * w, p)
            inside = jnp.all(jnp.where(free, 1.0, _budgets(y, lam_, r2_)) > 0.0)
            return inside & jnp.all(1.0 + tau / r2_ * lam_ > 0.0)

        def solve(theta0, radial):
            # Start at the path of conditional means of the walk with tilt theta0 and mu = 0, where grad_mu M = 0.
            y0 = _mean_path(lam_, delta_, r2_, theta0)
            w0 = jnp.concatenate([y0[: p - 1], jnp.zeros(p - 1, lam.dtype), (theta0 * r2_)[None]]) / D
            if radial:
                w, ok = _tilting.solve_saddle(bound, w0, tol, max_iter, admissible)[:2]
                return D * w, ok
            fixed = lambda y: jnp.concatenate([y, jnp.zeros((1,), y.dtype)])
            y, ok, _ = _tilting.solve_saddle(lambda y: bound(fixed(y)), w0[:-1], tol, max_iter,
                                             lambda y: admissible(fixed(y)))
            return D * fixed(y), ok

        # With the radial tilt theta = tau / r^2 >= 0; where its optimum would be negative (the ellipsoid holds most of
        # the mass, so that shrinking does not pay) or the solve fails, without it (theta = 0, the plain walk).
        u, ok = solve(theta_twist, True)
        ok = ok & (u[-1] >= 0.0)
        u, converged = lax.cond(ok, lambda: (u, ok), lambda: solve(jnp.zeros((), lam.dtype), False))
        u = lax.stop_gradient(u)
    _, mu, tau = _unpack(u, p)
    # The saddle point is held fixed; by the envelope theorem log_bound still has the derivative of the bound.
    log_bound = ellipsoid_bound(u, lam, delta, r2)
    theta = lax.stop_gradient(tau / r2)
    if p > 1:
        # The exponential twist of Q (mu = 0, theta = theta*) always has a valid bound, log B(theta*). Where the saddle
        # point was not found, or its bound is looser, the walk uses the twist instead: no failed iterate becomes the
        # tilt, and the acceptance rate is never below that of rejection from the twisted normal.
        fallback = ~(converged & jnp.isfinite(log_bound)) | (twist < log_bound)
        mu = jnp.where(fallback, 0.0, mu)
        theta = jnp.where(fallback, theta_twist, theta)
        log_bound = jnp.where(fallback, twist, log_bound)
        converged = jnp.asarray(True)
    converged = converged & jnp.isfinite(log_bound)
    # The tilt is held fixed too: the estimator is unbiased for every tilt. The plain twist's tilt and bound are
    # returned as well, for proposal="auto".
    return dict(perm=perm, tilt=lax.stop_gradient(mu), radial_tilt=theta, log_bound=log_bound, converged=converged,
                twist_tilt=theta_twist, twist_bound=twist)


@jax.jit
def _prepare_twist(lam, delta, radius):
    """The setup of the plain twist, in the layout of `_prepare`'s parts: theta minimizes the Chernoff bound B(theta)
    (held fixed, as the walk's tilts), and log B(theta) is the bound."""
    r2 = radius**2
    theta = _initial_radial_tilt(*lax.stop_gradient((lam, delta, r2)))
    log_bound = _twist_bound(lam, delta, r2, theta)
    return dict(perm=jnp.arange(lam.shape[0]), tilt=jnp.zeros_like(lam), radial_tilt=theta, log_bound=log_bound,
                converged=jnp.isfinite(log_bound), twist_tilt=theta, twist_bound=log_bound)


_prepare_jit, _prepare_searched = _tilting._compiled(_prepare)
