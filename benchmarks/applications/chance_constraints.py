"""Shared lateral dynamics, first-exit risk estimate and SLSQP solver for the joint chance-constraint studies
(`benchmarks/applications/drone_gates.py` and `benchmarks/applications/chance_squeeze.py`).
"""

import dataclasses
import time
from functools import partial

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import lax
from jax.scipy.special import log_ndtr, logsumexp
from scipy.optimize import minimize

from tiltax import TruncatedMVN

DT, T, SPEED = 0.1, 80, 10.0          # s, steps, m/s: an 80 m stretch of road
SIGMA_W = 1.0                          # m/s^2, lateral disturbance (gusts, camber, steering noise)
SIGMA_MEAS = (0.1, 0.1)                # m, m/s: errors of the measured lateral position and velocity
HALF_WIDTH, CAR, LANE = 3.5, 0.9, -1.75  # road half width, car half width, centre of the right lane (m)
LANE_WEIGHT = 4.0                      # weight of the squared distance from the lane centre against the effort
SEGMENTS = 8                           # co-designed gains: LQR gains times exp(theta), theta constant over 1 s
Z_BACKOFF = 2.0                        # back-off in standard errors of the tiltax estimates
A_DYN = np.array([[1.0, DT], [0.0, 1.0]])
B_DYN = np.array([0.5 * DT**2, DT])


# ------------------------------------------------------------------------------------------------------- the model
def lqr_gain():
    from scipy.linalg import solve_discrete_are

    Q, R = np.diag([1.0, 0.1]), np.array([[0.5]])
    P = solve_discrete_are(A_DYN, B_DYN[:, None], Q, R)
    return np.linalg.solve(B_DYN[None] @ P @ B_DYN[:, None] + R, B_DYN[None] @ P @ A_DYN)[0]


def responses(K, replan=False):
    """Responses of the offsets e_1..e_n and of the feedback inputs u_0..u_n-1 (gains K, (n, 2)) to the noise: column t
    is a disturbance w_t, columns n + 2t and n + 2t + 1 the measurement errors at step t; scaled by their deviations.
    With `replan`, the nominal path starts at the measured state, so the initial deviation is minus its error."""
    n = K.shape[0]
    A, B = jnp.asarray(A_DYN), jnp.asarray(B_DYN)
    scale = jnp.concatenate([jnp.full(n, SIGMA_W), jnp.tile(jnp.asarray(SIGMA_MEAS), n)])
    cols = jnp.arange(3 * n)

    def step(X, inp):                           # column j of X: the deviation's response to noise source j
        t, k = inp
        eta = jnp.stack([cols == n + 2 * t, cols == n + 2 * t + 1]).astype(X.dtype)
        u = -k @ (X + eta)                      # u = -K (x + eta - xbar)
        X = A @ X + jnp.outer(B, u + (cols == t))
        return X, (X[0], u)

    X0 = -jnp.stack([cols == n, cols == n + 1]).astype(float) if replan else jnp.zeros((2, 3 * n))
    _, (Me, Mu) = lax.scan(step, X0, (jnp.arange(n), K))
    return Me * scale, Mu * scale


def plan_response(n=T):
    """Phi: response of the offsets to the plan, which enters like a disturbance but is not fed back."""
    return responses(jnp.zeros((n, 2)))[0][:, :n] / SIGMA_W


@dataclasses.dataclass(eq=False)  # hashed by identity: a static argument of the jitted functions
class Problem:
    """Plan v (and, if `codesign`, the gains K) -> mean and covariance of the constrained offsets, and the cost."""
    name: str
    lo: np.ndarray
    hi: np.ndarray
    span: np.ndarray
    sigma_edge: float
    K0: np.ndarray
    codesign: bool = False

    def split(self, z):
        """Decision -> plan v (T,) and gains K (T, 2); if co-designed, K = K0 exp(theta), theta piecewise constant."""
        if not self.codesign:
            return z, jnp.asarray(self.K0)
        return z[:T], self.K0 * jnp.exp(jnp.repeat(z[T:].reshape(SEGMENTS, 2), T // SEGMENTS, axis=0))

    def mean_cov(self, z):
        # y_t = e_t - (offset of the truck's edge, along the truck): the edge's uncertainty adds a shared term
        v, K = self.split(z)
        Me, _ = responses(K)
        cov = Me @ Me.T + self.sigma_edge**2 * jnp.outer(self.span, self.span) + 1e-10 * jnp.eye(T)
        return LANE + plan_response() @ v, cov

    def cost(self, z):
        """Expected sum of u_t^2 + LANE_WEIGHT (e_t - LANE)^2, times DT."""
        v, K = self.split(z)
        Me, Mu = responses(K)
        return DT * (v @ v + jnp.sum(Mu**2) + LANE_WEIGHT * (jnp.sum((plan_response() @ v) ** 2) + jnp.sum(Me**2)))


# ------------------------------------------------------------------------------------------- risks and their bounds
def log_marginals(m, cov, lo, hi):
    sd = jnp.sqrt(jnp.diag(cov))
    return log_ndtr((lo - m) / sd), log_ndtr((m - hi) / sd)


def boole_log_risk(m, cov, lo, hi):
    return logsumexp(jnp.concatenate(log_marginals(m, cov, lo, hi)))


def select(m, cov, lo, hi, size):
    """The `size` coordinates most likely to be violated (in time order), and which side dominates at each."""
    la, lb = (np.asarray(a) for a in log_marginals(m, cov, lo, hi))
    R = np.sort(np.argsort(-np.logaddexp(la, lb))[:size])
    return jnp.asarray(R), jnp.asarray(la[R] >= lb[R])


def boxes(l, h, lower_side, first_exit):
    """Boxes of the exact risk on the selected coordinates: one (all safe), or one per step t of the first exit
    (safe before t, outside on the dominant side at t, free after t)."""
    if not first_exit:
        return l[None], h[None]
    i = jnp.arange(l.shape[0])
    before, at = i[None] < i[:, None], i[None] == i[:, None]
    lows = jnp.where(before, l, jnp.where(at & ~lower_side[:, None], h[:, None], -jnp.inf))
    ups = jnp.where(before, h, jnp.where(at & lower_side[:, None], l[:, None], jnp.inf))
    return lows, ups


@partial(jax.jit, static_argnames=("first_exit",))
def setups(m, cov, lo, hi, R, lower_side, first_exit):
    """tiltax setups (greedy order, saddle-point tilt) of the boxes at the reference plan, in one vmapped call."""
    lows, ups = boxes(lo[R], hi[R], lower_side, first_exit)
    return jax.vmap(lambda a, b: TruncatedMVN.create(m[R], cov[R][:, R], a, b, pilot=0))(lows, ups)


def exact_log_risk(ref, m, cov, lo, hi, key, first_exit, n, fixed_cov=False):
    """log of the risk upper estimate: tiltax on the selected coordinates (order and tilt of the reference setups held
    fixed), plus the marginals of the other coordinates and sides; and its relative standard error. With `fixed_cov`
    (cov is the reference's), only the scaled bounds are recomputed for the new mean."""
    S, R, lower_side = ref
    mR, cR = m[R], cov[R][:, R]

    def refit(t):  # the reference order and tilt, with the Cholesky factor and bounds of the current (m, cov)
        u = TruncatedMVN.create(mR, cR, t.lower, t.upper, ordering=t.perm, max_iter=0, pilot=0)
        return dataclasses.replace(u, tilt=t.tilt)

    def shift(t):  # the same, cheaper, when only the mean moved: bounds (b - m)[perm] / diag(chol), infinite ones kept
        def scaled(b):
            inf = jnp.isinf(b)
            return (jnp.where(inf, b, jnp.where(inf, 0.0, b) - mR))[t.perm] / jnp.diag(t.chol)

        return dataclasses.replace(t, loc=mR, scaled_lower=scaled(t.lower), scaled_upper=scaled(t.upper))

    t = jax.vmap(shift if fixed_cov else refit)(S)
    lp, rel = jax.vmap(lambda ti, k: ti.log_normalizer(k, n))(t, jax.random.split(key, S.loc.shape[0]))
    la, lb = log_marginals(m, cov, lo, hi)
    out = jnp.ones(m.shape[0], bool).at[R].set(False)
    rest = [jnp.where(out, la, -jnp.inf), jnp.where(out, lb, -jnp.inf)]
    if first_exit:
        log_exact, se = logsumexp(lp), jnp.sqrt(jnp.sum((rel * jnp.exp(lp)) ** 2))
        rest.append(jnp.where(lower_side, lb[R], la[R]))   # first exits on the other side: by their marginals
    else:
        log_exact, se = jnp.log(-jnp.expm1(lp[0])), rel[0] * jnp.exp(lp[0])
    log_risk = logsumexp(jnp.concatenate([log_exact[None]] + rest))
    return log_risk, se / jnp.exp(log_risk), logsumexp(jnp.concatenate(rest))


def _log_risk(z, aux, pb, method, n):
    m, cov = pb.mean_cov(z)
    if method == "boole":
        return boole_log_risk(m, cov, pb.lo, pb.hi)
    return exact_log_risk(aux[0], m, cov, pb.lo, pb.hi, aux[1], method == "exact-fe", n, not pb.codesign)[0]


def _margins(z, aux, pb, method):
    m, cov = pb.mean_cov(z)
    lo_m, hi_m = (aux * jnp.sqrt(jnp.diag(cov)),) * 2 if method != "scenario" else aux
    return jnp.concatenate([m - pb.lo - lo_m, pb.hi - m - hi_m])


exact_risk = jax.jit(exact_log_risk, static_argnames=("first_exit", "n", "fixed_cov"))
log_risk = jax.jit(_log_risk, static_argnames=("pb", "method", "n"))
log_risk_grad = jax.jit(jax.grad(_log_risk), static_argnames=("pb", "method", "n"))
margins = jax.jit(_margins, static_argnames=("pb", "method"))
margins_jac = jax.jit(jax.jacfwd(_margins), static_argnames=("pb", "method"))
cost = jax.jit(lambda z, pb: pb.cost(z), static_argnames=("pb",))
cost_grad = jax.jit(jax.grad(lambda z, pb: pb.cost(z)), static_argnames=("pb",))
mean_cov = jax.jit(lambda z, pb: pb.mean_cov(z), static_argnames=("pb",))


# --------------------------------------------------------------------------------------------------------- solvers
def slsqp(pb, z0, cons, maxiter=500):
    """SLSQP on the jitted cost; the first calls (compilation) happen before the clock starts."""
    bounds = [(None, None)] * T + [(-2.0, 2.3)] * (2 * SEGMENTS) if pb.codesign else None  # gains 0.14-10x LQR
    f, df = (lambda z: float(cost(z, pb))), (lambda z: np.asarray(cost_grad(z, pb)))
    f(z0), df(z0), cons["fun"](z0), cons["jac"](z0)
    t0 = time.perf_counter()
    res = minimize(f, z0, jac=df, constraints=[cons], bounds=bounds, method="SLSQP",
                   options=dict(maxiter=maxiter, ftol=1e-9))
    return res, time.perf_counter() - t0


def status(res):
    return dict(success=bool(res.success), message=str(res.message))


def risk_constraint(pb, method, delta, aux=None, n=0, backoff=0.0):
    g = lambda z: float(np.log(delta) - backoff - log_risk(z, aux, pb, method, n))
    dg = lambda z: -np.asarray(log_risk_grad(z, aux, pb, method, n))
    return dict(type="ineq", fun=g, jac=dg)


def margin_constraint(pb, method, aux):
    return dict(type="ineq", fun=lambda z: np.asarray(margins(z, aux, pb, method)),
                jac=lambda z: np.asarray(margins_jac(z, aux, pb, method)))


def solve_exact(pb, delta, z0, method, cfg, key):
    """Outer passes: setups at the current plan, SLSQP with those held fixed, the last pass with 4x the points."""
    fe, n = method == "exact-fe", cfg["n_fe"] if method == "exact-fe" else cfg["n_direct"]
    schedule = tuple(n * k for k in cfg["passes"])
    z, elapsed, nit, nfev, k, passes = z0, 0.0, 0, 0, 0, 0
    while k < len(schedule):
        m, cov = mean_cov(z, pb)
        R, side = select(m, cov, pb.lo, pb.hi, cfg["size"])
        ref = (setups(m, cov, pb.lo, pb.hi, R, side, fe), R, side)
        exact_risk(ref, m, cov, pb.lo, pb.hi, key, fe, schedule[k])           # compiles on first use
        t0 = time.perf_counter()
        ref = (setups(m, cov, pb.lo, pb.hi, R, side, fe), R, side)
        _, rel, _ = exact_risk(ref, m, cov, pb.lo, pb.hi, key, fe, schedule[k])
        elapsed += time.perf_counter() - t0
        backoff = np.log1p(Z_BACKOFF * float(rel))
        res, t = slsqp(pb, z, risk_constraint(pb, method, delta, (ref, key), schedule[k], backoff))
        moved = float(np.max(np.abs(np.asarray(mean_cov(res.x, pb)[0] - m))))
        z, elapsed, nit, nfev, passes = res.x, elapsed + t, nit + res.nit, nfev + res.nfev, passes + 1
        k = len(schedule) - 1 if k == 0 and moved < 1e-3 else k + 1  # converged already: go to the final pass
    return z, elapsed, nit, nfev, dict(passes=passes, rel_err=float(rel), points=schedule[-1], **status(res))


def safe_start(pb):
    """A plan with 6-sd margins at every step (a QP): feasible for every formulation and delta >= 1e-6."""
    res, _ = slsqp(pb, np.zeros(T), margin_constraint(pb, "per-step", jnp.full(T, 6.0)))
    return res.x
