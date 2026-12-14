# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""Preprocessing for minimax tilting (Botev, 2017): variable reordering with Cholesky, and the tilting saddle point.

Everything here runs once per problem, is written with fixed shapes (masks instead of dynamic slices) and therefore
works under `jit` and `vmap`, so many problems can be prepared in parallel.
"""

import math
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.scipy.special import gammaln

from tiltax._univariate import MILLS_CUTOFF, log_ndtr, mills_series, normal_box_log_prob, scale_bound

_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _density_terms(lt, ut):
    # phi(lt) / P and phi(ut) / P per row, P = Phi(ut) - Phi(lt); the gradient of log P in (lt, ut) is (-pl, pu).
    w = normal_box_log_prob(lt, ut)
    return jnp.exp(-0.5 * lt**2 - w) * _INV_SQRT_2PI, jnp.exp(-0.5 * ut**2 - w) * _INV_SQRT_2PI


def cholperm(cov, lower, upper, reorder=True):
    """Cholesky factorization with the variable reordering of Gibson, Glasbey and Elston (1994).

    At each step, the remaining variable with the smallest conditional probability of satisfying its bounds is moved
    to the front. Returns the lower Cholesky factor of the permuted covariance, the permuted bounds, the permutation,
    the smallest pivot relative to its tolerance (below -1 if `cov` is not positive semi-definite at the working
    precision), and the path of conditional means z (in whitened coordinates) that guided the ordering. With
    `reorder=False` the given order is kept.

    A Schur complement pivot may be negative by up to sqrt(eps) times its variance plus the rounding error of the
    factorization (64 d eps times the largest variance); pivots below eps times max(variance, eps * largest variance)
    are raised to that, so singular covariances, also with zero variances, give a valid, nearly degenerate factor.
    """
    d = cov.shape[-1]
    eps = float(jnp.finfo(cov.dtype).eps)
    idx = jnp.arange(d)
    var = jnp.diag(cov)
    top = lax.stop_gradient(jnp.max(var))

    def floor(var):  # the smallest pivot used
        return eps * jnp.maximum(var, eps * top)

    def tolerance(var):  # how negative a pivot may be from rounding
        return jnp.maximum(math.sqrt(eps) * var + 64.0 * d * eps * top, jnp.finfo(cov.dtype).tiny)

    def body(j, carry):
        # The variables stay in place: Lt[m] is column m of the factor in their original order, pos their positions
        # in the order and arr its inverse; sumsq and shift are each row's sum of squares and its product with z so
        # far. Rows >= j of Lt and entries >= j of z are still zero, so full products equal the partial ones.
        Lt, sumsq, shift, arr, pos, z, min_pivot = carry
        kp = j
        if reorder:
            # The order and the path z need no derivatives (the order is piecewise constant, z only starts the Newton
            # solve), so they are computed from values alone; this also keeps infinite bounds out of the backward pass.
            var_, sumsq_, shift_, lower_, upper_ = lax.stop_gradient((var, sumsq, shift, lower, upper))
            s = jnp.sqrt(jnp.maximum(var_ - sumsq_, floor(var_)))
            pr = normal_box_log_prob((lower_ - shift_) / s, (upper_ - shift_) / s)
            kp = jnp.argmin(jnp.where(idx >= j, pr[arr], jnp.inf))  # the first position among equal probabilities
        k, a = arr[kp], arr[j]
        arr = arr.at[j].set(k).at[kp].set(a)
        pos = pos.at[a].set(kp).at[k].set(j)

        pivot = var[k] - sumsq[k]
        tol, low = lax.stop_gradient((tolerance(var[k]), floor(var[k])))
        min_pivot = jnp.minimum(min_pivot, jnp.where(var[k] >= -tol, pivot / tol, -jnp.inf))
        Ljj = jnp.sqrt(jnp.where(pivot <= low, low, pivot))
        rest = pos > j
        col = jnp.where(rest, (cov[:, k] - Lt[:, k] @ Lt) / Ljj, jnp.where(idx == k, Ljj, 0.0))
        Lt = Lt.at[j].set(col)
        sumsq = sumsq + jnp.where(rest, col * col, 0.0)

        # Expected value of the j-th truncated normal given the previous ones: guides the ordering and starts the
        # tilting solve.
        col_, Ljj_, shift_k, lk, uk = lax.stop_gradient((col, Ljj, shift[k], lower[k], upper[k]))
        pl, pu = _density_terms((lk - shift_k) / Ljj_, (uk - shift_k) / Ljj_)
        z = z.at[j].set(pl - pu)
        shift = shift + jnp.where(rest, col_ * (pl - pu), 0.0)
        return Lt, sumsq, shift, arr, pos, z, min_pivot

    zeros = jnp.zeros_like(var)
    init = (jnp.zeros_like(cov), zeros, lax.stop_gradient(zeros), idx, idx, zeros, jnp.asarray(jnp.inf, cov.dtype))
    Lt, _, _, perm, _, z, min_pivot = lax.fori_loop(0, d, body, init)
    return Lt.T[perm], lower[perm], upper[perm], perm, jnp.where(top > 0, min_pivot, -jnp.inf), lax.stop_gradient(z)


# Where `_factorize` runs `cholperm` as the Warp kernel of `tiltax._warp_setup`: "auto" on GPUs if Warp is installed
# (float32 and float64), "never", or "always" (also on CPU, where Warp runs it with cooperative CPU blocks; for tests).
# Read when the setup is traced.
SETUP_KERNEL = "auto"


@partial(jax.custom_jvp, nondiff_argnums=(3,))
def _kernel_cholperm(cov, lower, upper, reorder):
    from tiltax import _warp_setup

    return _warp_setup.cholperm(cov, lower, upper, reorder)


def _chol_tangent(L, dA, raised):
    """The tangent of the factor L of `cholperm(A, ..., reorder=False)` along dA, of which `cholperm` reads the lower
    triangle: dL = L Phi(L^-1 dA L^-T), Phi the lower triangle with half the diagonal (Murray, 2016), with the pivots
    in `raised` held fixed, as `cholperm` holds the pivots it raised to their floor. Then L L^T = A + E with E diagonal,
    and dE makes dL_jj = 0 there, a triangular system in the raised pivots (L^-1 squared, since X_jj = (L^-1 dA L^-T)_jj
    + sum_k (L^-1)_jk^2 dE_k). Three triangular solves in place of the d steps of the recurrence (forward and, under
    `grad`, backward)."""
    dA = jnp.tril(dA) + jnp.tril(dA, -1).T
    X = jax.scipy.linalg.solve_triangular(L, jax.scipy.linalg.solve_triangular(L, dA, lower=True).T, lower=True)
    inv = jax.scipy.linalg.solve_triangular(L, jnp.eye(L.shape[0], dtype=L.dtype), lower=True)
    M = jnp.where(raised[:, None] & raised[None, :], inv**2, 0.0) + jnp.diag(jnp.where(raised, 0.0, 1.0))
    dE = jax.scipy.linalg.solve_triangular(M, jnp.where(raised, -jnp.diag(X), 0.0), lower=True)
    X = X + (inv * dE) @ inv.T
    return L @ (jnp.tril(X, -1) + 0.5 * jnp.diag(jnp.diag(X)))


@_kernel_cholperm.defjvp
def _kernel_cholperm_jvp(reorder, primals, tangents):
    # The tangents of `cholperm` in the order found, which is what `cholperm` differentiates (the order is piecewise
    # constant), in closed form; the smallest pivot and the path z get none (as there: the first only feeds a check, the
    # second only starts the Newton solve). The precision is explicit: the rule is traced outside the callers'
    # default_matmul_precision.
    cov, lower, upper = primals
    dcov, dlower, dupper = tangents
    out = _kernel_cholperm(cov, lower, upper, reorder)
    chol, _, _, perm, min_pivot, z = out
    eps = float(jnp.finfo(cov.dtype).eps)
    var = jnp.diag(cov)
    top = jnp.max(var)
    var = var[perm]
    with jax.default_matmul_precision("highest"):
        raised = var - jnp.sum(jnp.tril(chol, -1) ** 2, axis=1) <= eps * jnp.maximum(var, eps * top)
        dchol = _chol_tangent(chol, dcov[perm][:, perm], raised)
    return out, (dchol, dlower[perm], dupper[perm], np.zeros(perm.shape, jax.dtypes.float0), jnp.zeros_like(min_pivot),
                 jnp.zeros_like(z))


def _setup_kernel(dtype):
    # Whether `_factorize` may use the Warp kernel: None, "gpu" (on GPUs only) or "always".
    if SETUP_KERNEL == "never" or jnp.dtype(dtype) not in (jnp.dtype(jnp.float32), jnp.dtype(jnp.float64)):
        return None
    if SETUP_KERNEL == "auto" and jax.default_backend() != "gpu":
        return None
    try:
        from tiltax import _warp_setup  # noqa: F401
    except ImportError:
        return None
    return "gpu" if SETUP_KERNEL == "auto" else "always"


def fast_cholperm(cov, lower, upper, reorder=True):
    """`cholperm`, by the Warp kernel of `tiltax._warp_setup` where it applies (see `SETUP_KERNEL`): the same results to
    rounding and the same derivatives, in one launch instead of about ten per step."""
    where = _setup_kernel(cov.dtype)
    if where is None:
        return cholperm(cov, lower, upper, reorder)
    kernel = lambda cov, lower, upper: _kernel_cholperm(cov, lower, upper, reorder)
    if where == "always":
        return kernel(cov, lower, upper)
    # on the platform the computation is lowered for: the kernel needs CUDA blocks
    return lax.platform_dependent(cov, lower, upper, cuda=kernel,
                                  default=lambda cov, lower, upper: cholperm(cov, lower, upper, reorder))


def _split(y, d):
    zero = jnp.zeros((1,), y.dtype)
    return jnp.concatenate([y[: d - 1], zero]), jnp.concatenate([y[d - 1 :], zero])


def _shifted_bounds(y, L, lower, upper):
    d = lower.shape[0]
    x, mu = _split(y, d)
    c = L @ x
    return x, mu, lower - mu - c, upper - mu - c


def psi(y, L, lower, upper):
    """Botev's psi(x; mu) for y = (x[:-1], mu[:-1]); `L` is the scaled Cholesky factor with zero diagonal."""
    x, mu, lt, ut = _shifted_bounds(y, L, lower, upper)
    return jnp.sum(normal_box_log_prob(lt, ut) + 0.5 * mu**2 - x * mu)


def _grad_psi(y, L, lower, upper, with_jac=False):
    # Analytic gradient (and Jacobian) of psi, written to avoid catastrophic cancellation.
    d = lower.shape[0]
    x, mu, lt, ut = _shifted_bounds(y, L, lower, upper)
    pl, pu = _density_terms(lt, ut)
    P = pl - pu
    grad = jnp.concatenate([(L.T @ P - mu)[: d - 1], (mu - x + P)[: d - 1]])
    if not with_jac:
        return grad

    lt = jnp.where(jnp.isinf(lt), 0.0, lt)
    ut = jnp.where(jnp.isinf(ut), 0.0, ut)
    dP = -(P**2) + lt * pl - ut * pu
    if with_jac == "factors":  # for _psi_newton_step
        return grad, (L, dP)
    return grad, _psi_jacobian(L, dP)


def _psi_jacobian(L, dP):
    d = L.shape[0]
    DL = dP[:, None] * L
    mx = (DL - jnp.eye(d, dtype=L.dtype))[: d - 1, : d - 1]
    xx = (L.T @ DL)[: d - 1, : d - 1]
    return jnp.block([[xx, mx.T], [mx, jnp.diag(1.0 + dP[: d - 1])]])


def _psi_newton_step(factors, rhs):
    """Solves J step = rhs for the Jacobian J = [[A, B^T], [B, D]] of `_grad_psi` from its factors (L, dP), by the
    Schur complement of the diagonal D = diag(1 + dP) (the variances of the truncated normals, positive): with
    m = d - 1, C = L[:m, :m] + I and l = L[m, :m], the complement is S = C^T diag(dP / D) C - I + dP[m] l l^T, and -S
    is symmetric positive definite (dP <= 0), so one Cholesky factorization of half the size replaces the LU of J. If
    it fails, the LU of J."""
    L, dP = factors
    m = L.shape[0] - 1
    Lm, ell, p, last = L[:m, :m], L[m, :m], dP[:m], dP[m]
    D = 1.0 + p
    r1, r2 = rhs[:m], rhs[m:]
    C = Lm + jnp.eye(m, dtype=L.dtype)
    M = jnp.eye(m, dtype=L.dtype) + (C.T * (-p / D)) @ C - last * jnp.outer(ell, ell)
    v = r2 / D
    dx = jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(M, lower=True), Lm.T @ (p * v) - v - r1)
    step = jnp.concatenate([dx, (r2 - (p * (Lm @ dx) - dx)) / D])
    return lax.cond(jnp.all(jnp.isfinite(step)), lambda: step, lambda: jnp.linalg.solve(_psi_jacobian(L, dP), rhs))


# From this dimension on, the Newton steps of `solve_tilting` solve by `_psi_newton_step` (on an RTX 5090, cuSOLVER's
# LU of the 2(d - 1) Jacobian takes 0.50 ms at d = 100 and 12.7 ms at d = 1000 in float64, the Cholesky factorization
# of the complement 0.40 and 3.1 ms; below, the call latency dominates and the LU is faster).
SCHUR_FROM = 100


_FLOOR_ULPS = 256  # rounding error of a gradient entry, in units of eps times the magnitude of its terms


def _newton(fun, y0, tol, max_iter, admissible=None, floor=None, solve=jnp.linalg.solve):
    """Solves fun(y) = 0 for a gradient `fun` (with `fun(y, True)` returning (g, Jacobian)) by damped Newton steps.
    `solve(Jacobian, rhs)` solves the Newton system (for a Jacobian that `fun` returns in factored form).

    Backtracking on 0.5 * |g|^2, for which the Newton step is a descent direction since the Jacobian is symmetric.
    `admissible(y)` (optional) rejects points outside the domain, e.g. a negative radius. `floor(y)` (optional) is the
    rounding error of each gradient entry, which `tol` comes on top of: near very narrow intervals the gradient's
    terms are large and cancel, so it cannot get below that. The iteration stops when every entry is within
    tol + floor, or when the line search finds no decrease (then it has not converged). Returns y, whether every
    entry is within tol + floor, and the number of Newton steps taken.
    """
    if floor is None:
        floor = lambda y: 0.0

    def small(g, y):
        return jnp.all(jnp.abs(g) <= tol + floor(y))

    def merit(y):
        g = fun(y)
        f = 0.5 * jnp.sum(g * g)
        ok = ~jnp.isnan(f) if admissible is None else ~jnp.isnan(f) & admissible(y)
        return jnp.where(ok, f, jnp.inf)

    # The Newton steps and their line searches share one loop, whose iterations are a step's first trial or a halving
    # (a GPU then waits for one loop predicate per evaluation, not two). The Jacobian and the step are evaluated in
    # every iteration and used in a step's first one only; halvings are rare.
    def cond(c):
        return (~c["done"]) & (c["searching"] | (c["it"] < max_iter))

    def body(c):
        y, new = c["y"], ~c["searching"]
        g, jac = fun(y, True)
        step = solve(jac, -g)
        step = jnp.where(jnp.all(jnp.isfinite(step)), step, -g)
        step = jnp.where(new, step, c["step"])
        f0 = jnp.where(new, 0.5 * jnp.sum(g * g), c["f0"])
        converged = jnp.where(new, small(g, y), c["converged"])
        t = jnp.where(new, jnp.ones((), y.dtype), 0.5 * c["t"])
        f = merit(y + t * step)
        # Armijo backtracking (sufficient decrease 1e-4 t f0), halving the step at most ~27 times. A converged step
        # leaves y as it is whatever the line search finds, so it is not searched.
        searching = (f > (1.0 - 1e-4 * t) * f0) & (t > 1e-8) & ~converged
        stalled = ~(f < f0)
        last = ~searching  # the step's last trial
        y = jnp.where(last & ~(converged | stalled), y + t * step, y)
        return dict(y=y, it=c["it"] + last, done=last & (converged | stalled), searching=searching, step=step, f0=f0,
                    t=t, converged=converged)

    zero = jnp.zeros((), y0.dtype)
    init = dict(y=y0, it=jnp.asarray(0), done=jnp.asarray(False), searching=jnp.asarray(False),
                step=jnp.zeros_like(y0), f0=zero, t=zero, converged=jnp.asarray(False))
    c = lax.while_loop(cond, body, init)
    return c["y"], small(fun(c["y"]), c["y"]), c["it"]


def _floor_psi(y, L, lower, upper):
    # Rounding error of each entry of _grad_psi: eps times the magnitude of its terms.
    d = lower.shape[0]
    x, mu, lt, ut = _shifted_bounds(y, L, lower, upper)
    pl, pu = _density_terms(lt, ut)
    mag = pl + pu
    scale = jnp.concatenate([(jnp.abs(L).T @ mag + jnp.abs(mu))[: d - 1], (jnp.abs(mu) + jnp.abs(x) + mag)[: d - 1]])
    return _FLOOR_ULPS * float(jnp.finfo(y.dtype).eps) * scale


def solve_tilting(L, lower, upper, tol, max_iter, y0=None):
    """Finds the minimax tilting parameters by solving grad psi = 0 with a damped Newton method.

    Starts from `y0` (default zero, as in Botev's code). Returns y = (x*[:-1], mu*[:-1]), whether the gradient
    reached `tol` (beyond its rounding error), and the number of Newton steps.
    """
    d = lower.shape[0]
    if y0 is None:
        y0 = jnp.zeros(2 * (d - 1), L.dtype)
    if d >= SCHUR_FROM:
        return _newton(lambda y, jac=False: _grad_psi(y, L, lower, upper, jac and "factors"), y0, tol, max_iter,
                       floor=lambda y: _floor_psi(y, L, lower, upper), solve=_psi_newton_step)
    return _newton(lambda y, jac=False: _grad_psi(y, L, lower, upper, jac), y0, tol, max_iter,
                   floor=lambda y: _floor_psi(y, L, lower, upper))


def default_tol(dtype):
    return {jnp.dtype(jnp.float64): 1e-10, jnp.dtype(jnp.float32): 1e-4}.get(jnp.dtype(dtype), 1e-4)


def _factorize(loc, cov, lower, upper, perm):
    """The reordered Cholesky factorization of `cov` (by the greedy heuristic, or in the order `perm` if given), in
    the coordinates of the walk: the factor scaled to unit diagonal minus the identity, and the centered bounds scaled
    by its diagonal.

    If `cov` is not positive semi-definite at the working precision (a pivot beyond its tolerance, see `cholperm`),
    the factor and the bounds are NaN, so that every result computed from them is NaN too, also per problem under
    `vmap`.
    """
    d = loc.shape[0]
    if perm is None:
        chol, lt, ut, perm, min_pivot, z = fast_cholperm(cov, lower - loc, upper - loc)
    else:
        chol, lt, ut, _, min_pivot, z = fast_cholperm(cov[perm][:, perm], (lower - loc)[perm], (upper - loc)[perm],
                                                      reorder=False)
    positive = min_pivot >= -1.0
    chol = jnp.where(positive, chol, jnp.nan)
    diag = jnp.diag(chol)
    lt, ut = scale_bound(lt, 1.0 / diag), scale_bound(ut, 1.0 / diag)
    L = chol / diag[:, None] - jnp.eye(d, dtype=chol.dtype)
    return chol, perm, L, lt, ut, z, positive


def prepare(loc, cov, lower, upper, tol, max_iter, perm=None):
    """Runs all one-off computations for sampling from N(loc, cov) truncated to [lower, upper].

    The variables are ordered by the greedy heuristic of `cholperm`, or as given by `perm`.
    """
    d = loc.shape[0]
    chol, perm, L, lt, ut, z, positive = _factorize(loc, cov, lower, upper, perm)

    if d == 1:
        y, converged = jnp.zeros((0,), chol.dtype), jnp.asarray(True)
    else:
        # Start at the untilted path: x = conditional means, mu = 0. This satisfies the mu-half of the stationarity
        # conditions and typically converges in a few Newton steps where the zero start needs hundreds or fails on
        # ill-conditioned covariances (e.g. dense Matern grids with d >= 250).
        y0 = jnp.concatenate([z[: d - 1], jnp.zeros(d - 1, z.dtype)])
        # The estimator P-hat of P is unbiased for every tilt, so the saddle point needs no derivative: holding it fixed
        # keeps grad P-hat unbiased for grad P (grad log P-hat is the ratio grad P-hat / P-hat: consistent) and makes
        # the gradient reverse-mode (the Newton solve is a while_loop). By the envelope theorem, log_bound still gets
        # the derivative of the bound.
        y, converged, _ = solve_tilting(*lax.stop_gradient((L, lt, ut)), tol, max_iter, lax.stop_gradient(y0))
    _, tilt = _split(y, d)
    log_bound = psi(y, L, lt, ut)
    converged = converged & positive & jnp.isfinite(log_bound)
    return dict(chol=chol, perm=perm, factor=L, scaled_lower=lt, scaled_upper=ut, tilt=tilt,
                log_bound=log_bound, converged=converged, positive_definite=positive)


def search_order(prepare_with, d, key, rounds, candidates, group=None):
    """Variable order with a smaller bound psi*, by a local search over transpositions, and its prepared problem.

    P does not depend on the order, so the acceptance rate P / exp(psi*) rises exactly as psi* falls. Starting from
    the greedy order, each round evaluates `candidates` random transpositions of the current order in parallel and
    keeps the best if it lowers psi*. `prepare_with(perm)` runs the setup for an order (None: the greedy one).
    `group` (optional) is the number of candidates set up at once.
    """
    start = prepare_with(None)

    def score(parts):
        return jnp.where(parts["converged"], parts["log_bound"], jnp.inf)

    # Candidates are set up in parallel, in groups small enough that their Newton Jacobians ((2d)^2 each) stay below
    # about 2^26 elements.
    if group is None:
        group = max(1, min(candidates, 2**26 // (4 * d * d)))

    def body(_, carry):
        perm, best, key = carry
        key, ka, kb = jax.random.split(key, 3)
        a = jax.random.randint(ka, (candidates,), 0, d)
        b = (a + jax.random.randint(kb, (candidates,), 1, d)) % d  # b != a
        perms = jax.vmap(lambda a, b: perm.at[a].set(perm[b]).at[b].set(perm[a]))(a, b)
        scores = lax.map(lambda p: score(prepare_with(p)), perms, batch_size=group)
        i = jnp.argmin(scores)
        better = scores[i] < best - 1e-9 * jnp.abs(best)  # a relative margin, so that rounding cannot cycle
        return jnp.where(better, perms[i], perm), jnp.where(better, scores[i], best), key

    if d < 2:
        return start
    perm, _, _ = lax.fori_loop(0, rounds, body, (start["perm"], score(start), key))
    return prepare_with(perm)


def _compiled(prepare_fn):
    """`prepare_fn` jitted, and `prepare_fn` in the order found by `search_order`, jitted."""

    @partial(jax.jit, static_argnames=("max_iter", "rounds", "candidates"))
    @jax.default_matmul_precision("highest")
    def searched(*args, tol, max_iter, key, rounds=16, candidates=64):
        return search_order(lambda p: prepare_fn(*args, tol, max_iter, p), args[0].shape[0], key, rounds, candidates)

    return jax.jit(jax.default_matmul_precision("highest")(prepare_fn), static_argnames=("max_iter",)), searched


prepare_jit, prepare_searched = _compiled(prepare)


# ------------------------------------------------------------------------------------------- multivariate Student-t
# Botev & L'Ecuyer (2015): X = sqrt(nu) Z / R with Z ~ N(0, Sigma) and R ~ chi_nu, so l <= X <= u becomes
# R l / sqrt(nu) <= Z <= R u / sqrt(nu). The proposal draws R from N(eta, 1) truncated to R > 0, then the tilted walk
# with the bounds scaled by R / sqrt(nu). The unknowns are y = (x[:-1], r, mu[:-1], eta), 2d in all, and psi is
# concave in (x, r) for nu >= 1, so the saddle point again gives a valid bound.


def radial_log_constant(df):
    """log of sqrt(2 pi) / (2^(nu/2 - 1) Gamma(nu/2)), the chi_nu density's constant relative to a unit normal."""
    return 0.5 * math.log(2.0 * math.pi) - gammaln(0.5 * df) - (0.5 * df - 1.0) * math.log(2.0)


def radial_terms(eta):
    """For N(eta, 1) truncated to R > 0: h = phi(eta) / Phi(eta), the variance 1 - eta h - h^2, and
    eta^2 / 2 + log Phi(eta); for eta < -MILLS_CUTOFF by the Mills series, where the direct formulas cancel."""
    far = eta < -MILLS_CUTOFF
    x = jnp.where(far, -eta, MILLS_CUTOFF)
    S, T = mills_series(x)
    e = jnp.where(far, 0.0, eta)
    log_phi = log_ndtr(e)
    h = jnp.exp(-0.5 * e**2 - log_phi) * _INV_SQRT_2PI
    return (jnp.where(far, x / S, h), jnp.where(far, 1.0 - T / S**2, 1.0 - e * h - h**2),
            jnp.where(far, jnp.log(S / x) - 0.5 * math.log(2.0 * math.pi), 0.5 * e**2 + log_phi))


_LARGE_DF = 100.0  # from here on, the radial log weight is computed relative to the mode of chi_nu


def _chi_mode_constant(df):
    """K(nu) = log chi_nu(r) at the mode r = sqrt(nu - 1) (so that log chi_nu(R) = (nu - 1) log(R / r)
    - (R^2 - r^2) / 2 + K(nu)), an O(1) quantity; by Stirling's series for large nu, where the direct formula cancels
    (its terms are O(nu log nu))."""
    m = df - 1.0
    big = df >= _LARGE_DF
    ms = jnp.where(big, m, 1e3)  # stand-in, so that the unused branch has finite gradients
    z = 0.5 * (ms + 1.0)
    stirling = (0.5 * math.log(2.0) + 0.5 - 0.5 * math.log(2.0 * math.pi) - 0.5 * ms * jnp.log1p(1.0 / ms)
                - 1.0 / (12.0 * z) + 1.0 / (360.0 * z**3) - 1.0 / (1260.0 * z**5))
    md = jnp.where(big, 1.0, m)
    direct = (0.5 * md * jnp.log(jnp.where(md > 0, md, 1.0)) - 0.5 * md - (0.5 * (md + 1.0) - 1.0) * math.log(2.0)
              - gammaln(0.5 * (md + 1.0)))
    return jnp.where(big, stirling, direct)


def radial_log_weight(R, eta, df):
    """log of chi_nu(R) / g(R), with g the N(eta, 1) density truncated to R > 0.

    For large nu, chi_nu concentrates near sqrt(nu) and the terms of (nu - 1) log R - eta R + ... are O(nu log nu) while
    their sum is O(1) (about 1e13 against 1 at nu = 1e12, which left no correct digit in float64, and far fewer nu in
    float32); there the weight is computed relative to the mode r = sqrt(nu - 1), where R - r is exact.
    """
    g = radial_terms(eta)[2]  # eta^2 / 2 + log Phi(eta)
    direct = (df - 1.0) * jnp.log(R) - eta * R + g + radial_log_constant(df)
    big = df >= _LARGE_DF
    r = jnp.sqrt(jnp.where(big, df - 1.0, 1.0))
    # (R - eta)^2 / 2 + log Phi(eta), without cancellation for either sign of eta
    normal = jnp.where(eta > 0, 0.5 * (R - eta) ** 2 + log_ndtr(jnp.maximum(eta, 0.0)), R * (0.5 * R - eta) + g)
    stable = ((df - 1.0) * jnp.log1p((R - r) / r) - 0.5 * (R - r) * (R + r) + normal + 0.5 * math.log(2.0 * math.pi)
              + _chi_mode_constant(df))
    return jnp.where(big, stable, direct)


def _split_t(y, d):
    zero = jnp.zeros((1,), y.dtype)
    x = jnp.concatenate([y[: d - 1], zero])
    mu = jnp.concatenate([y[d : 2 * d - 1], zero])
    return x, y[d - 1], mu, y[2 * d - 1]


def psi_t(y, L, lower, upper, df):
    """Botev and L'Ecuyer's psi for the Student-t, y = (x[:-1], r, mu[:-1], eta); bounds scaled by diag(chol)."""
    d = lower.shape[0]
    x, r, mu, eta = _split_t(y, d)
    s = r / jnp.sqrt(df)
    c = L @ x
    lt, ut = scale_bound(lower, s) - mu - c, scale_bound(upper, s) - mu - c
    return jnp.sum(normal_box_log_prob(lt, ut) + 0.5 * mu**2 - x * mu) + radial_log_weight(r, eta, df)


def _grad_psi_t(y, L, lower, upper, df, with_jac=False):
    # Analytic gradient and Jacobian of psi_t. Per row, w = log P(lt < Z < ut) moves with (lt, ut) by (a, b) per unit
    # of r (a, b the bounds over sqrt(nu)) and by (-1, -1) per unit of mu_k or c_k; H_ll, H_lu, H_uu are the second
    # derivatives of w in (lt, ut). Infinite bounds contribute nothing and get finite stand-ins.
    d = lower.shape[0]
    x, r, mu, eta = _split_t(y, d)
    sq = jnp.sqrt(df)
    a, b = lower / sq, upper / sq
    c = L @ x
    lt, ut = scale_bound(a, r) - mu - c, scale_bound(b, r) - mu - c
    pl, pu = _density_terms(lt, ut)
    P = pl - pu
    af, bf = jnp.where(jnp.isinf(a), 0.0, a), jnp.where(jnp.isinf(b), 0.0, b)
    h, var_r, _ = radial_terms(eta)
    grad = jnp.concatenate([(L.T @ P - mu)[: d - 1], (jnp.sum(bf * pu - af * pl) - eta + (df - 1.0) / r)[None],
                            (mu - x + P)[: d - 1], (eta - r + h)[None]])
    if not with_jac:
        return grad

    ltf, utf = jnp.where(jnp.isinf(lt), 0.0, lt), jnp.where(jnp.isinf(ut), 0.0, ut)
    Hll, Huu, Hlu = ltf * pl - pl**2, -utf * pu - pu**2, pl * pu
    dP = Hll + 2.0 * Hlu + Huu  # as dP of the normal case
    G = af * Hll + (af + bf) * Hlu + bf * Huu  # minus the derivative of P_k in r
    S = af**2 * Hll + 2.0 * af * bf * Hlu + bf**2 * Huu
    DL = dP[:, None] * L
    m = d - 1
    xx = (L.T @ DL)[:m, :m]
    mx = (DL - jnp.eye(d, dtype=L.dtype))[:m, :m]
    xr, mr = -(L.T @ G)[:m], -G[:m]
    rr = jnp.sum(S) - (df - 1.0) / r**2
    ee = var_r
    zm, z1 = jnp.zeros((m, 1), L.dtype), jnp.zeros((1, 1), L.dtype)
    one = jnp.ones((1, 1), L.dtype)
    jac = jnp.block([
        [xx, xr[:, None], mx.T, zm],
        [xr[None, :], rr[None, None], mr[None, :], -one],
        [mx, mr[:, None], jnp.diag(1.0 + dP[:m]), zm],
        [zm.T, -one, zm.T, ee[None, None] + z1],
    ])
    return grad, jac


def _floor_psi_t(y, L, lower, upper, df):
    # Rounding error of each entry of _grad_psi_t: eps times the magnitude of its terms.
    d = lower.shape[0]
    x, r, mu, eta = _split_t(y, d)
    sq = jnp.sqrt(df)
    a, b = lower / sq, upper / sq
    c = L @ x
    pl, pu = _density_terms(scale_bound(a, r) - mu - c, scale_bound(b, r) - mu - c)
    af, bf = jnp.where(jnp.isinf(a), 0.0, a), jnp.where(jnp.isinf(b), 0.0, b)
    h = radial_terms(eta)[0]
    mag = pl + pu
    scale = jnp.concatenate([(jnp.abs(L).T @ mag + jnp.abs(mu))[: d - 1],
                             (jnp.sum(jnp.abs(bf) * pu + jnp.abs(af) * pl) + jnp.abs(eta) + (df - 1.0) / r)[None],
                             (jnp.abs(mu) + jnp.abs(x) + mag)[: d - 1], (jnp.abs(eta) + jnp.abs(r) + h)[None]])
    return _FLOOR_ULPS * float(jnp.finfo(y.dtype).eps) * scale


def prepare_t(loc, shape, lower, upper, df, tol, max_iter, perm=None):
    """Runs all one-off computations for sampling the Student-t (loc, shape, df) truncated to [lower, upper]."""
    d = loc.shape[0]
    # The greedy order is that of the normal with the same shape matrix and bounds, as in Botev's mvrandt.
    chol, perm, L, lt, ut, z, positive = _factorize(loc, shape, lower, upper, perm)
    # The accept-reject bound needs df >= 1 (checked in `create` outside of tracing); otherwise all results are NaN.
    valid = (df >= 1.0) & jnp.isfinite(df)
    chol, L = jnp.where(valid, chol, jnp.nan), jnp.where(valid, L, jnp.nan)
    # At r = sqrt(nu) the bounds are unscaled, so the conditional means of the ordering again satisfy the mu-half of
    # the stationarity conditions; eta = sqrt(nu) is Botev's start for the radial tilt.
    sq = jnp.sqrt(df).astype(chol.dtype)
    y0 = jnp.concatenate([z[: d - 1], sq[None], jnp.zeros(d - 1, z.dtype), sq[None]])
    L_, lt_, ut_, df_, y0 = lax.stop_gradient((L, lt, ut, df, y0))

    def solve(y0):
        return _newton(lambda y, jac=False: _grad_psi_t(y, L_, lt_, ut_, df_, jac), y0, tol, max_iter,
                       admissible=lambda y: y[d - 1] > 0, floor=lambda y: _floor_psi_t(y, L_, lt_, ut_, df_))[:2]

    y, converged = solve(y0)
    # Far in the tails (bounds of hundreds of scale units and more) the saddle point has a small radius, which the
    # start above does not reach. Then start where the bounds, scaled by r / sqrt(nu), are O(1), with the conditional
    # means scaled alike and eta = -1/r, where the mean of N(eta, 1) truncated to R > 0 is about r.
    reach = jnp.max(jnp.where(jnp.isinf(lt_), 0.0, jnp.abs(lt_)), initial=1.0)
    reach = jnp.maximum(reach, jnp.max(jnp.where(jnp.isinf(ut_), 0.0, jnp.abs(ut_)), initial=1.0))
    s = 1.0 / reach
    r0 = sq * s
    y1 = lax.stop_gradient(jnp.concatenate([y0[: d - 1] * s, r0[None], jnp.zeros(d - 1, z.dtype), (-1.0 / r0)[None]]))
    y, converged = lax.stop_gradient(lax.cond(converged, lambda: (y, converged), lambda: solve(y1)))
    x, r, mu, eta = _split_t(y, d)
    log_bound = psi_t(y, L, lt, ut, df)
    converged = converged & positive & jnp.isfinite(log_bound) & (r > 0)
    return dict(chol=chol, perm=perm, factor=L, scaled_lower=lt, scaled_upper=ut, tilt=mu, radial_tilt=eta,
                log_bound=log_bound, converged=converged, positive_definite=positive)


prepare_t_jit, prepare_t_searched = _compiled(prepare_t)


# ------------------------------------------------------------------------------------- generic saddle point (autodiff)
# For proposals whose psi has no hand-written derivatives (order constraints, general radial laws, ellipsoids): the
# gradient and the Hessian come from autodiff, which is cheap enough for the 2(d - 1) + O(1) unknowns of the setup.


def solve_saddle(psi_fn, y0, tol, max_iter, admissible=None, split=None):
    """Solves grad psi_fn(y) = 0 by the damped Newton method of `_newton`, with derivatives by autodiff.

    `psi_fn(y)` is a scalar function, concave in the proposal part of y and convex in the tilting part, so its
    Hessian is symmetric (and indefinite); `admissible(y)` (optional) rejects points outside its domain. Infinite
    interval endpoints must not depend on y (see `shift_bound`), or the Hessian is NaN. Returns y, whether the gradient
    reached `tol` (beyond a rounding floor of 256 eps times the magnitude of y), and the number of Newton steps.

    The floor is too small far in the tails, where the gradient's terms are huge (Mills ratios of distant bounds, the
    radial terms of scale mixtures) and the iteration stalls with a gradient that is only rounding. With `split`, the
    index where the tilting part of y begins, a stalled solve also counts as converged if the Newton decrements
    g^T H^-1 g of both parts are at rounding level (16 eps (1 + |psi|)): the first bounds the excess of max psi over the
    bound (which must vanish for exact sampling), the second the loss of tilt.
    """
    grad = jax.grad(psi_fn)
    hess = jax.hessian(psi_fn)

    def fun(y, jac=False):
        return (grad(y), hess(y)) if jac else grad(y)

    def floor(y):
        return _FLOOR_ULPS * float(jnp.finfo(y.dtype).eps) * (1.0 + jnp.abs(y))

    y, converged, steps = _newton(fun, y0, tol, max_iter, admissible=admissible, floor=floor)
    if split is not None:
        g, H = fun(y, True)
        decrement = lambda a, b: jnp.abs(g[a:b] @ jnp.linalg.solve(H[a:b, a:b], g[a:b]))
        limit = 16.0 * float(jnp.finfo(y.dtype).eps) * (1.0 + jnp.abs(psi_fn(y)))
        converged = converged | ((decrement(0, split) <= limit) & (decrement(split, y.shape[0]) <= limit))
    return y, converged, steps
