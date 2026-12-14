# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""The unified skew-normal (Arellano-Valle and Azzalini, 2006) and the unified skew-t (Arellano-Valle and Genton,
2010), optionally truncated to a box: selection distributions X0 | U + gamma > 0 of a jointly normal or t vector."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, Self

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import betainc, gammaln
from jax.typing import ArrayLike

from tiltax._engine import (
    NotPositiveDefiniteError,
    Prepared,
    _check_log_normalizer,
    _check_points,
    _is_concrete,
    check_bounds,
    precision_hint,
    standardize_matrix,
    warn_user,
    whitened_norm,
)
from tiltax._linear import LinearTruncatedMVN, LinearTruncatedMVT
from tiltax._tmvn import mvn_box_log_prob
from tiltax._tmvt import _log_gamma_ratio, mvt_box_log_prob, student_t_log_density
from tiltax._univariate import normal_box_log_prob

_FIELDS = ["latent", "loc", "chol", "cond_map", "cond_cov", "gamma", "lower", "upper"]


class _Selection(Prepared):
    """Shared by `UnifiedSkewNormal` and `UnifiedSkewT`: X = X0 | U + gamma > 0 (and lower <= X0 <= upper) for a jointly
    normal or t vector (U, X0), as the last d coordinates of a linear-constraint problem in m + d dimensions."""

    @classmethod
    @jax.default_matmul_precision("highest")
    def _prepare(cls, loc, cov, Delta, gamma, Gamma, lower, upper, make_latent, matrix):
        # `matrix` is the user's name of cov ("cov" or "shape"). Whether the bounds are concrete is decided on the
        # inputs: under `jit`, even constant arrays become tracers once converted.
        bounds_known = _is_concrete(lower, upper)
        bounds_np = (np.asarray(lower, float), np.asarray(upper, float)) if bounds_known else None
        dtype = jnp.result_type(*(jnp.asarray(a) for a in (loc, cov, Delta, gamma, Gamma, lower, upper)), float)
        loc, cov = standardize_matrix(cls.__name__, ("loc", matrix), loc, cov, dtype)
        Delta, gamma, Gamma, lower, upper = (jnp.asarray(a, dtype) for a in (Delta, gamma, Gamma, lower, upper))
        d = loc.shape[0]
        if Delta.ndim < 2:
            try:
                Delta = jnp.broadcast_to(Delta, (d,))[:, None]
            except ValueError:
                raise ValueError(f"Delta must have shape (d, m) = ({d}, m), or be a scalar or of shape (d,) for m = 1; "
                                 f"got {Delta.shape}.") from None
        m = Delta.shape[1]
        if Delta.shape != (d, m):
            raise ValueError(f"Delta must have shape (d, m) = ({d}, m); got {Delta.shape}.")
        gamma = jnp.broadcast_to(gamma, (m,))
        Gamma = jnp.broadcast_to(Gamma, (m, m)) if Gamma.ndim == 0 and m == 1 else Gamma
        if Gamma.shape != (m, m):
            raise ValueError(f"Gamma must have shape (m, m) = ({m}, {m}); got {Gamma.shape}.")
        try:
            lower, upper = jnp.broadcast_to(lower, (d,)), jnp.broadcast_to(upper, (d,))
        except ValueError:
            raise ValueError(f"lower and upper must be scalars or have shape ({d},); got {lower.shape} and "
                             f"{upper.shape}.") from None
        if _is_concrete(Gamma):
            g = np.asarray(Gamma)
            if np.max(np.abs(g - g.T), initial=0.0) > math.sqrt(np.finfo(g.dtype).eps) * np.max(np.abs(g), initial=0.0):
                warn_user("Gamma is not symmetric; its symmetric part (Gamma + Gamma.T) / 2 is used.")
        Gamma = 0.5 * (Gamma + Gamma.T)
        cross = jnp.sqrt(jnp.diagonal(cov))[:, None] * Delta  # Cov(X0, U), (d, m)
        joint = jnp.block([[Gamma, cross.T], [cross, cov]])
        if _is_concrete(cov, Delta, gamma, Gamma):
            if not all(np.isfinite(np.asarray(a)).all() for a in (Delta, gamma, Gamma)):
                raise ValueError("Delta, gamma and Gamma must be finite.")

            def negative(a):  # a negative eigenvalue beyond rounding
                return np.linalg.eigvalsh(a)[0] < -math.sqrt(np.finfo(a.dtype).eps) * np.max(np.abs(a))

            hint = precision_hint(dtype)
            if negative(np.asarray(cov)):
                raise NotPositiveDefiniteError(f"{matrix} is not positive definite in {jnp.dtype(dtype)}: it has a "
                                               f"negative eigenvalue beyond rounding.{hint}")
            if negative(np.asarray(Gamma)):
                raise NotPositiveDefiniteError(f"Gamma is not positive definite in {jnp.dtype(dtype)}.{hint}")
            if negative(np.asarray(joint)):
                raise NotPositiveDefiniteError(
                    f"The joint matrix [[Gamma, (omega Delta)^T], [omega Delta, {matrix}]] of (U, X0) is not positive "
                    f"semi-definite: Delta is too large for {matrix} and Gamma.")
        # The rows of the bounded coordinates of X0 depend only on which bounds are finite, known if the bounds are
        # concrete (also when the other parameters are traced, as under `grad` with respect to them); traced bounds
        # get a row for every coordinate, with infinite bounds where there are none.
        if bounds_known:
            lo, up = (np.broadcast_to(b, (d,)) for b in bounds_np)
            check_bounds(lo, up)
            bounded = np.flatnonzero(np.isfinite(lo) | np.isfinite(up))
        else:
            bounded = np.arange(d)
        A = jnp.eye(m + d, dtype=dtype)[np.r_[np.arange(m), m + bounded]]
        latent = make_latent(jnp.concatenate([jnp.zeros(m, dtype), loc]), joint, A,
                             jnp.concatenate([-gamma, lower[bounded]]),
                             jnp.concatenate([jnp.full(m, jnp.inf, dtype), upper[bounded]]))
        chol = jnp.linalg.cholesky(cov)
        cond_map = jax.scipy.linalg.cho_solve((chol, True), cross).T
        cond_cov = Gamma - cond_map @ cross
        return cls(latent=latent, loc=loc, chol=chol, cond_map=cond_map, cond_cov=0.5 * (cond_cov + cond_cov.T),
                   gamma=gamma, lower=lower, upper=upper)


    @property
    def dim(self) -> int:
        """The dimension d."""
        return self.loc.shape[-1]

    @property
    def num_latent(self) -> int:
        """The number m of selection variables."""
        return self.gamma.shape[-1]

    @property
    def log_bound(self):
        """`psi*` of the latent problem; see `TruncatedMVN`."""
        return self.latent.log_bound

    @property
    def converged(self):
        """Whether the setup succeeded; see `TruncatedMVN`."""
        return self.latent.converged

    @property
    def acceptance_rate(self):
        """The pilot estimate of the acceptance rate of `sample`."""
        return self.latent.acceptance_rate

    def __repr__(self):
        return self._describe(self.loc.shape[:-1], self.loc.dtype, num_latent=self.num_latent)

    def _check_unbatched(self, method):
        if self.loc.ndim != 1:
            raise ValueError(
                f"This {type(self).__name__} holds a batch of problems (batch shape {self.loc.shape[:-1]}); call "
                f"`{method}` under jax.vmap, e.g. jax.vmap(lambda t, k: t.{method}(k, n))(batch, keys).")

    def sample(self, key: jax.Array, n: int, *, batch_size: int | None = None, max_rounds: int | None = None,
               return_info: bool = False, backend: str = "jax") -> jax.Array | tuple[jax.Array, dict]:
        """Draws `n` exact iid samples (n, d); see `TruncatedMVN.sample` and, for rows checked by rejection (more
        selection variables and bounded coordinates than m + d allows to tilt on), `LinearTruncatedMVN.sample`."""
        self._check_unbatched("sample")
        out = self.latent.sample(key, n, batch_size=batch_size, max_rounds=max_rounds, return_info=return_info,
                                 backend=backend)
        if return_info:
            return out[0][:, self.num_latent :], out[1]
        return out[:, self.num_latent :]

    def log_normalizer(self, key: jax.Array, n: int = 10_000, *, qmc: bool = True, num_shifts: int = 12,
                       backend: str = "jax") -> tuple[jax.Array, jax.Array]:
        """Estimates log P(U + gamma > 0, lower <= X0 <= upper) with its relative error; see
        `TruncatedMVN.log_normalizer`.

        Without truncation of X, this is log Phi_m(gamma; Gamma), the normalizer of the SUN density (for probit
        regression and GP classification, the marginal likelihood).
        """
        self._check_unbatched("log_normalizer")
        return self.latent.log_normalizer(key, n, qmc=qmc, num_shifts=num_shifts, backend=backend)

    @jax.default_matmul_precision("highest")
    def log_prob(self, x: ArrayLike, log_normalizer: ArrayLike, *, key: jax.Array | None = None,
                 n: int = 2000) -> jax.Array:
        """The log density at points x (..., d), given the log normalizer, -inf outside the bounds.

        The density is f_X0(x) P(U + gamma > 0 | X0 = x) / P, with P from `log_normalizer`. For m = 1 the conditional
        probability is a univariate one, computed exactly; for m > 1 it is an m-dimensional orthant probability,
        estimated by minimax tilting for each point with `n` points (`key` is needed), which costs a tilting setup
        per point. Differentiable with respect to x and the parameters (see the subclasses for exceptions).
        """
        self._check_unbatched("log_prob")
        x = _check_points(x, self.dim, self.loc.dtype)
        _check_log_normalizer(log_normalizer)
        q, logdet = whitened_norm(self.chol, jnp.arange(self.dim), self.loc, x)
        bound = -self.gamma - (x - self.loc) @ self.cond_map.T  # U given X0 = x must exceed this, (..., m)
        if self.num_latent > 1 and key is None:
            raise ValueError("For m > 1, log_prob estimates an m-dimensional orthant probability per point; pass "
                             "key=jax.random.key(...).")
        log_sel = self._selection_log_prob(bound, q, key, n)
        inside = jnp.all((x >= self.lower) & (x <= self.upper), axis=-1)
        return jnp.where(inside, self._x0_log_density(x, q, logdet) + log_sel - log_normalizer, -jnp.inf)

    def _orthant(self, bound, key, prob):
        # log P(V > bound) per point for m > 1, by `prob(key, bound_point)`, vmapped over the points
        flat = bound.reshape(-1, self.num_latent)
        out = jax.vmap(prob)(jax.random.split(key, flat.shape[0]), flat)
        return out.reshape(bound.shape[:-1])

    def expectation(self, key: jax.Array, f: Callable[[jax.Array], Any], n: int = 10_000, *, qmc: bool = True,
                    num_shifts: int = 12, return_info: bool = False, backend: str = "jax") -> tuple:
        """Estimates E[f(X)] without accept-reject; see `TruncatedMVN.expectation`."""
        self._check_unbatched("expectation")
        return self.latent.expectation(key, _OfTail(f, self.num_latent), n, qmc=qmc, num_shifts=num_shifts,
                                       return_info=return_info, backend=backend)

    def weighted_sample(self, key: jax.Array, n: int, *, backend: str = "jax") -> tuple[jax.Array, jax.Array]:
        """Draws `n` iid proposals (n, d) and their log importance weights; see `TruncatedMVN.weighted_sample`."""
        self._check_unbatched("weighted_sample")
        x, logw = self.latent.weighted_sample(key, n, backend=backend)
        return x[:, self.num_latent :], logw

    def astype(self, dtype) -> Self:
        """Casts all floating-point fields; see `TruncatedMVN.astype`."""
        return jax.tree.map(lambda a: a.astype(dtype) if jnp.issubdtype(a.dtype, jnp.floating) else a, self)



@partial(jax.tree_util.register_dataclass, data_fields=_FIELDS, meta_fields=[])
@dataclass(frozen=True, repr=False, init=False)
class UnifiedSkewNormal(_Selection):
    """The unified skew-normal SUN_{d,m}(loc, cov, Delta, gamma, Gamma), optionally truncated to lower <= X <= upper.

    With omega = sqrt(diag(cov)), let (U, X0) be jointly normal, U ~ N_m(0, Gamma), X0 ~ N_d(loc, cov) and
    Cov(X0, U) = omega Delta (that is, Delta is the cross-covariance of U with the standardized X0). Then
    X = X0 | U + gamma > 0 is SUN-distributed, with density

        phi_d(x - loc; cov) Phi_m(gamma + B (x - loc); Gamma - B omega Delta) / Phi_m(gamma; Gamma),
        B = (omega Delta)^T cov^-1,

    where Phi_m(a; S) = P(V <= a) for V ~ N_m(0, S). The SUN contains the skew-normal of Azzalini and Dalla Valle
    (m = 1, gamma = 0) and its extended version, and it is the exact posterior of probit regression and of GP
    classification under a Gaussian prior (Durante, 2019). Since (U, X0) is jointly normal and the selection is a box
    for U, sampling X, also truncated to a box, is sampling a normal under linear constraints: a `LinearTruncatedMVN`
    in m + d dimensions with the rows of U and of the bounded coordinates of X0, so draws are exact, and the
    normalizer P(U + gamma > 0, lower <= X0 <= upper) has an error bar and gradients.

    Build it with `UnifiedSkewNormal.create`. Azzalini's skew-normal SN_d(loc, cov, alpha) is
    `create(loc, cov, delta[:, None], 0.0, 1.0)` with delta = Omega_bar alpha / sqrt(1 + alpha^T Omega_bar alpha) and
    Omega_bar the correlation matrix of cov.

    Attributes:
        latent: the `LinearTruncatedMVN` of (U, X0), whose last d coordinates are X.
        loc: the location of X0 (shape (d,)).
        chol: the lower Cholesky factor of cov (for `log_prob`).
        cond_map: B, mapping x - loc to E[U | X0 = x].
        cond_cov: Gamma - B omega Delta, the covariance of U given X0.
        gamma: the selection thresholds (shape (m,)).
        lower: the lower bounds of the truncation of X (-inf if none).
        upper: the upper bounds of the truncation of X (inf if none).

    References:
        Arellano-Valle, R. B. and Azzalini, A. (2006). On the unification of families of skew-normal distributions.
        Scandinavian Journal of Statistics, 33(3), 561-574.
        Durante, D. (2019). Conjugate Bayes for probit regression via unified skew-normal distributions. Biometrika,
        106(4), 765-779.
    """

    latent: LinearTruncatedMVN
    loc: jax.Array
    chol: jax.Array
    cond_map: jax.Array
    cond_cov: jax.Array
    gamma: jax.Array
    lower: jax.Array
    upper: jax.Array

    @classmethod
    @jax.default_matmul_precision("highest")
    def create(cls, loc: ArrayLike, cov: ArrayLike, Delta: ArrayLike, gamma: ArrayLike, Gamma: ArrayLike, *,
               lower: ArrayLike = -np.inf, upper: ArrayLike = np.inf, tol: float | None = None, max_iter: int = 100,
               pilot: int = 256, ordering: str | ArrayLike = "greedy") -> UnifiedSkewNormal:
        """Prepares SUN_{d,m}(loc, cov, Delta, gamma, Gamma), truncated to [lower, upper] if bounds are given.

        Args:
            loc: (d,) location xi.
            cov: (d, d) positive definite scale matrix Omega (the covariance of X0).
            Delta: (d, m) skewness: the cross-covariance of the standardized X0 with U (a scalar or (d,) for m = 1).
            gamma: (m,) thresholds of the selection U + gamma > 0, or a scalar.
            Gamma: (m, m) covariance of U, or a scalar for m = 1. The usual parameterization has a correlation
                matrix; any positive definite Gamma is accepted. The joint covariance of (U, X0) must be positive
                semi-definite.
            lower: (d,) lower bounds of a truncation of X, or a scalar (default: none).
            upper: (d,) upper bounds of a truncation of X, or a scalar (default: none).
            tol: as in `TruncatedMVN.create`.
            max_iter: as in `TruncatedMVN.create`.
            pilot: as in `TruncatedMVN.create`.
            ordering: as in `TruncatedMVN.create`, for the tilted rows (U first, then the bounded coordinates).

        Returns:
            The prepared `UnifiedSkewNormal`.
        """
        make = lambda *args: LinearTruncatedMVN.create(*args, tol=tol, max_iter=max_iter, pilot=pilot,
                                                       ordering=ordering)
        return cls._prepare(loc, cov, Delta, gamma, Gamma, lower, upper, make, "cov")

    def _x0_log_density(self, x, q, logdet):
        return -0.5 * (q + logdet + self.dim * math.log(2 * math.pi))

    def _selection_log_prob(self, bound, q, key, n):
        # U given X0 = x is N(B (x - loc), cond_cov)
        if self.num_latent == 1:
            return _degenerate_safe(bound[..., 0], self.cond_cov[0, 0], lambda c: normal_box_log_prob(c, jnp.inf))
        zero = jnp.zeros(self.num_latent, bound.dtype)
        return self._orthant(bound, key, lambda k, b: mvn_box_log_prob(k, zero, self.cond_cov, b, jnp.inf, n)[0])


@partial(jax.tree_util.register_dataclass, data_fields=_FIELDS, meta_fields=[])
@dataclass(frozen=True, repr=False, init=False)
class UnifiedSkewT(_Selection):
    """The unified skew-t SUT_{d,m}(loc, shape, Delta, gamma, Gamma, df), optionally truncated to lower <= X <= upper.

    As `UnifiedSkewNormal`, with (U, X0) jointly Student-t with `df` degrees of freedom and shape matrix
    [[Gamma, (omega Delta)^T], [omega Delta, shape]] (Arellano-Valle and Genton, 2010): X = X0 | U + gamma > 0. The
    skew-t of Azzalini and Capitanio is the case m = 1, gamma = 0. Sampling X, also truncated to a box, is sampling
    the t under linear constraints: a `LinearTruncatedMVT` in m + d dimensions, so draws are exact, and the normalizer
    P(U + gamma > 0, lower <= X0 <= upper) (a t orthant probability without truncation) has an error bar and
    gradients, also with respect to df. The density is

        t_d(x; loc, shape, df) T_m((gamma + B (x - loc)) / s(x); Gamma - B omega Delta, df + d) / P,

    with s(x)^2 = (df + delta(x)) / (df + d), delta(x) the squared Mahalanobis distance of x - loc under `shape`, and
    T_m(a; S, nu) the probability that the t_nu(0, S) vector lies below a: given X0 = x, U is a t with df + d degrees
    of freedom and its shape scaled by s(x)^2 (the conditional law of the multivariate t; see the report).

    Build it with `UnifiedSkewT.create`. The attributes are those of `UnifiedSkewNormal`, with `latent` a
    `LinearTruncatedMVT` (`latent.projected.df` is df) and `chol` factoring `shape`.

    References:
        Arellano-Valle, R. B. and Genton, M. G. (2010). Multivariate unified skew-elliptical distributions. Chilean
        Journal of Statistics, 1(1), 17-33.
        Azzalini, A. and Capitanio, A. (2003). Distributions generated by perturbation of symmetry with emphasis on a
        multivariate skew t-distribution. Journal of the Royal Statistical Society Series B, 65(2), 367-389.
    """

    latent: LinearTruncatedMVT
    loc: jax.Array
    chol: jax.Array
    cond_map: jax.Array
    cond_cov: jax.Array
    gamma: jax.Array
    lower: jax.Array
    upper: jax.Array

    @classmethod
    def create(cls, loc: ArrayLike, shape: ArrayLike, Delta: ArrayLike, gamma: ArrayLike, Gamma: ArrayLike, *,
               df: ArrayLike, lower: ArrayLike = -np.inf, upper: ArrayLike = np.inf, tol: float | None = None,
               max_iter: int = 100, pilot: int = 256, ordering: str | ArrayLike = "greedy") -> UnifiedSkewT:
        """Prepares SUT_{d,m}(loc, shape, Delta, gamma, Gamma, df), truncated to [lower, upper] if bounds are given.

        Args:
            loc: (d,) location xi.
            shape: (d, d) positive definite shape matrix Omega of X0.
            Delta: (d, m) skewness, as in `UnifiedSkewNormal.create` (with the shape matrix in place of the
                covariance).
            gamma: (m,) thresholds of the selection U + gamma > 0, or a scalar.
            Gamma: (m, m) shape matrix of U, or a scalar for m = 1.
            df: degrees of freedom, a scalar >= 1 (keyword-only).
            lower: (d,) lower bounds of a truncation of X, or a scalar (default: none).
            upper: (d,) upper bounds of a truncation of X, or a scalar (default: none).
            tol: as in `TruncatedMVT.create`.
            max_iter: as in `TruncatedMVT.create`.
            pilot: as in `TruncatedMVT.create`.
            ordering: as in `TruncatedMVT.create`, for the tilted rows.

        Returns:
            The prepared `UnifiedSkewT`.
        """
        make = lambda *args: LinearTruncatedMVT.create(*args, df=df, tol=tol, max_iter=max_iter, pilot=pilot,
                                                       ordering=ordering)
        return cls._prepare(loc, shape, Delta, gamma, Gamma, lower, upper, make, "shape")

    @property
    def df(self):
        """The degrees of freedom."""
        return self.latent.projected.df

    def _x0_log_density(self, x, q, logdet):
        return student_t_log_density(x, self.loc, self.chol, jnp.arange(self.dim), self.df)

    def _selection_log_prob(self, bound, q, key, n):
        # U given X0 = x is t_(df + d)(B (x - loc), s^2 cond_cov), s^2 = (df + delta) / (df + d). For m = 1 the
        # probability comes from the t distribution function, exactly, but JAX has no derivative of the incomplete
        # beta function with respect to df.
        nu = self.df + self.dim
        scaled = bound / jnp.sqrt((self.df + q) / nu)[..., None]
        if self.num_latent == 1:
            return _degenerate_safe(scaled[..., 0], self.cond_cov[0, 0], lambda c: _t_log_sf(c, nu))
        zero = jnp.zeros(self.num_latent, bound.dtype)
        return self._orthant(scaled, key,
                             lambda k, b: mvt_box_log_prob(k, zero, self.cond_cov, b, jnp.inf, n, df=nu)[0])


def _degenerate_safe(bound, var, log_sf):
    """log P(U > bound) for U = sqrt(var) V, from the log survival function of V; var is clamped at 0 (at the
    feasibility limit of Delta it rounds to -1e-16), where U = 0 and the probability is the indicator of bound < 0."""
    sd = jnp.sqrt(jnp.maximum(var, 0.0))
    positive = sd > 0
    log_p = log_sf(bound / jnp.where(positive, sd, 1.0))
    return jnp.where(positive, log_p, jnp.where(bound < 0, 0.0, -jnp.inf))


def _t_log_sf(c, df):
    """log P(T > c) for T ~ t_df, by the regularized incomplete beta function, in three ranges, each fed stand-in
    inputs elsewhere (so that no range's infinite derivative reaches the gradient of another):

    - |c| >= 1: P(T > |c|) = I_x(df/2, 1/2) / 2 with x = df / (df + c^2), accurate in the tails for every df; where it
      underflows (P below 1e-308), the leading term of the asymptotic series, P = f(c) (df + c^2) / ((df - 1) c) with
      the density f, in log space (its relative error, O(1/c^2 + 1/df), is negligible against |log P| > 700);
    - eps^(1/5) <= |c| < 1: P(T > c) = (1 - sign(c) I_y(1/2, df/2)) / 2 with y = c^2 / (df + c^2), as Cephes' stdtr
      (the first form has an infinite derivative in x at x = 1, c = 0; this one cancels in the tails, so it is used
      only near the center, where P is near 1/2);
    - smaller |c|: the Taylor series 1/2 - t(0) (c - (df + 1) c^3 / (6 df)), whose next term, of order c^5 for every df,
      is below rounding (the second form has an infinite derivative in y at y = 0).

    The relative error is about 1e-9, and 1e-7 for df above 1e7, where JAX's incomplete beta function keeps about seven
    digits.
    """
    tail = jnp.abs(c) >= 1.0
    tiny = jnp.abs(c) < float(jnp.finfo(jnp.result_type(c, float)).eps) ** 0.2
    middle = ~tail & ~tiny
    c2 = c * c
    x = jnp.where(tail, df / (df + c2), 0.5)
    half = 0.5 * betainc(0.5 * df, 0.5, x)  # P(T > |c|)
    ca = jnp.where(tail, jnp.abs(c), 2.0)
    log_density = (_log_gamma_ratio(0.5 * df, 0.5) + 0.5 * jnp.log(0.5 * df) - 0.5 * jnp.log(df * math.pi)
                   - 0.5 * (df + 1.0) * jnp.log1p(ca * ca / df))
    log_asymptotic = log_density + jnp.log(df + ca * ca) - jnp.log(df - 1.0) - jnp.log(ca)
    log_half = jnp.where(half > 0, jnp.log(jnp.where(half > 0, half, 1.0)), log_asymptotic)
    log_tail = jnp.where(c >= 0, log_half, jnp.log1p(-half))
    y = jnp.where(middle, c2 / (df + c2), 0.5)
    log_middle = jnp.log(0.5 * (1.0 - jnp.sign(c) * betainc(0.5, 0.5 * df, y)))
    log_t0 = gammaln(0.5 * (df + 1.0)) - gammaln(0.5 * df) - 0.5 * jnp.log(df * math.pi)
    ct = jnp.where(tiny, c, 0.0)
    log_tiny = jnp.log(0.5 - jnp.exp(log_t0) * (ct - (df + 1.0) * ct**3 / (6.0 * df)))
    return jnp.where(tail, log_tail, jnp.where(middle, log_middle, log_tiny))


class _OfTail:
    # f of the last coordinates of the latent point; compares by value, so that jit reuses the compilation for f.
    def __init__(self, f, m):
        self.f, self.m = f, m

    def __call__(self, w):
        return self.f(w[..., self.m :])

    def __hash__(self):
        return hash((self.f, self.m))

    def __eq__(self, other):
        return type(other) is type(self) and (other.f, other.m) == (self.f, self.m)
