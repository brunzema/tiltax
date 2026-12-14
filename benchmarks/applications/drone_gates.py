"""Joint chance constraints for a drone flying a two-storey indoor course in gusts: exact (tiltax) against Boole.

Scenario. A small quadrotor (0.4 m span, 0.12 m tall) flies a course in the vertical plane of a hall 10 m wide and
6.2 m high, with a mezzanine floor at 3.0-3.2 m and a hatch in it at the right (x = 7.9-9.7 m). From a hover at the
lower left it flies through a high window in wall A, a low window in wall B and a 1 m long slot between a crate and a
duct, up through the hatch, back left through a high window in wall C on the upper floor, and stops hovering at the
upper left: from rest to rest in T = 120 steps of 0.1 s. Each axis is a double integrator x = (p, dp/dt),
x_{t+1} = A x_t + B (u_t + g_t), with gusts g_t: an Ornstein-Uhlenbeck acceleration, sd 0.85 m/s^2 and correlation
time 1 s, in each axis (independent, stationary at the start). The input u_t = a_t - K (xhat_t - xbar_t) is the
planned acceleration a_t plus an LQR feedback on the deviation of the measured state xhat_t = x_t + eta_t
(eta ~ N(0, diag(3 cm, 5 cm/s)^2)) from the nominal path xbar. The positions y = (p^x_1..T, p^z_1..T) are then
N(start + Phi a, Sigma), Sigma fixed by the gains (sd 0.14 m once the gusts are stationary), and the gusts correlate
the steps strongly (0.86 at 0.5 s, 0.6 at 1 s). The plan minimizes the expected effort, DT times the sum of |u_t|^2
(the feedback's part, 20.8, is the same for every plan), subject to P(the flight stays in its corridor) >= 1 - delta.

The corridor is time-indexed, as in Blackmore, Ono & Williams (2011): every obstacle (grown by the drone's half
sizes), at every step, is excluded by one half-plane, the one with the largest margin in sd at the plan. Beside an
obstacle that is the face toward the drone; diagonally off a corner it is the tangent through the corner with the
normal Sigma_t^-1 (m_t - c), whose margin is the Mahalanobis distance from the corner (a face would count most
diagonal deviations as violations). With the hall's walls, floor and ceiling the corridor is a polytope
{lo <= G y <= hi}: the 2T positions, then up to SLOTS corner rows. Each corridor implies no collision, so the
collision risk is at most the corridor risk; the route (which side of every obstacle) comes from a reference plan
through WAYPOINTS. The half-planes are re-chosen at the new plan between passes until the cost settles.

Formulations (SLSQP with jitted values and gradients; Boole and per-step start from a plan with 4-sd margins, exact
from Boole's plan, which is feasible and close):

- per-step: P(row i violated below) <= delta and P(above) <= delta for every row (linear margins of
            Phi^-1(1 - delta) sd). Not a bound on the joint risk.
- boole:    sum_i P(row i violated) <= delta. With the per-row risks free this is the optimal risk allocation of
            Blackmore & Ono (sum delta_i <= delta with delta_i = P_i at the optimum): safe, conservative.
- exact:    tiltax's estimate of the corridor risk by the first-exit decomposition of the car study
            (benchmarks/applications/chance_constraints.py): 1 - P = sum_k P(rows before k in, row k out), box
            probabilities of the D = 64 rows most likely to be violated (at most two per step, which keeps them
            linearly independent), each with tiltax's relative-error control; the other rows by their marginals, so
            the estimate stays an upper bound. Each pass holds the variable order, Cholesky factor and tilt of the
            current plan fixed and uses common random numbers (a smooth deterministic constraint with an unbiased
            gradient); the last pass has 4x the points; back-off risk (1 + 2 rel_err) <= delta.

Every plan is validated by closed-loop rollouts of the true dynamics (gusts, noisy measurements, feedback), enough for
~mc_events expected violations; they count corridor violations (the event every formulation bounds) and collisions
(the drone's box overlapping an obstacle or the hall at a step). tiltax re-estimates the risk with fresh points.
Results in benchmarks/results/app_drone_gates.json (per method and delta, and in meta.extra the scene, the nominal
paths and 150 rollouts per method at delta = 5%); the figure is benchmarks/figures/drone_gates.py.

    python -m benchmarks.applications.drone_gates [--quick]
"""

import argparse
import dataclasses
import time
from functools import partial

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import lax
from scipy.linalg import solve_discrete_are
from scipy.optimize import minimize
from scipy.stats import norm

from benchmarks.applications.chance_constraints import boole_log_risk, exact_log_risk, log_marginals, setups
from benchmarks.common import save

DT, T = 0.1, 120                       # s, steps
HALL = (10.0, 6.2)                     # m: width and height of the hall
DRONE = (0.2, 0.06)                    # m: half span and half height of the drone
SIGMA_GUST, TAU_GUST = 0.85, 1.0       # m/s^2, s: Ornstein-Uhlenbeck gusts in each axis
SIGMA_MEAS = (0.03, 0.05)              # m, m/s: errors of the measured position and velocity
LQR_Q, LQR_R = (20.0, 2.0), 0.5        # LQR weights of the feedback (position, velocity; input)
START, GOAL = (0.8, 1.0), (0.9, 4.3)   # m: hover points (at rest)
OBSTACLES = (                          # (x0, x1, z0, z1), m
    ("wall A, below the window", (2.4, 2.6, 0.0, 1.4)),
    ("wall A, above the window", (2.4, 2.6, 2.8, 3.0)),
    ("wall B, below the window", (4.9, 5.1, 0.0, 0.3)),
    ("wall B, above the window", (4.9, 5.1, 1.7, 3.0)),
    ("crate", (6.2, 7.2, 0.0, 0.7)),
    ("duct", (6.2, 7.2, 1.95, 3.0)),
    ("mezzanine, left of the hatch", (0.0, 7.9, 3.0, 3.2)),
    ("mezzanine, right of the hatch", (9.7, 10.0, 3.0, 3.2)),
    ("wall C, below the window", (3.6, 3.8, 3.2, 4.4)),
    ("wall C, above the window", (3.6, 3.8, 5.8, 6.2)),
)
# Waypoints (time [s], x, z) of the reference plan, through the openings: it fixes the route (which side of every
# obstacle the drone keeps to), the first corridor and a safe start
WAYPOINTS = ((1.6, 2.5, 2.1), (3.5, 5.0, 1.0), (4.8, 6.7, 1.5), (6.4, 8.8, 2.5), (7.4, 8.8, 3.8), (9.7, 3.7, 5.1))
Z_BACKOFF = 2.0                        # back-off in standard errors of the tiltax estimates
PASSES, SETTLED = 8, 1e-4              # at most this many corridors per plan (re-chosen in between), until the
                                       # cost changes by less than SETTLED (relative)
CORNERS, CORNER_MAX, SLOTS = 3, 8.0, 192  # corner rows: per step, farthest (sd), in all
BIG = 1e3                              # m: the bound of one-sided and free rows (infinite ones give NaN gradients)
METHODS = ("per-step", "boole", "exact")
START_OF = dict(boole="safe", exact="boole")  # warm starts

QUICK = dict(deltas=(0.2, 0.05, 0.01), n_fe=64, n_check=256, size=64, mc_events=400, mc_chunk=2**17, mc_max=2**20,
             show=0.05, keep=150)
FULL = dict(deltas=(0.2, 0.1, 0.05, 0.02, 0.01, 0.005), n_fe=128, n_check=2048, size=64, mc_events=4000,
            mc_chunk=2**18, mc_max=2**21, show=0.05, keep=150)
A_DYN = np.array([[1.0, DT], [0.0, 1.0]])
B_DYN = np.array([0.5 * DT**2, DT])


# ------------------------------------------------------------------------------------------------------- the model
def lqr_gain():
    P = solve_discrete_are(A_DYN, B_DYN[:, None], np.diag(LQR_Q), np.array([[LQR_R]]))
    return np.linalg.solve(B_DYN[None] @ P @ B_DYN[:, None] + LQR_R, B_DYN[None] @ P @ A_DYN)[0]


def responses(k, n=T):
    """Responses of the positions p_1..p_n and feedback inputs u_0..u_n-1 of one axis to its noise (gain k, (2,)):
    column 0 is the initial gust, 1 + t the gust's innovation at step t, 1 + n + 2t and 2 + n + 2t the measurement
    errors at step t; scaled by their deviations."""
    alpha = np.exp(-DT / TAU_GUST)
    A, B, k = jnp.asarray(A_DYN), jnp.asarray(B_DYN), jnp.asarray(k)
    cols = jnp.arange(1 + 3 * n)
    scale = jnp.concatenate([jnp.array([SIGMA_GUST]), jnp.full(n, SIGMA_GUST * np.sqrt(1 - alpha**2)),
                             jnp.tile(jnp.asarray(SIGMA_MEAS), n)])

    def step(carry, t):                         # column j of X, G: the deviation's and the gust's response to j
        X, G = carry
        eta = jnp.stack([cols == 1 + n + 2 * t, cols == 2 + n + 2 * t]).astype(X.dtype)
        u = -k @ (X + eta)
        X = A @ X + jnp.outer(B, u + G)
        G = alpha * G + (cols == 1 + t)
        return (X, G), (X[0], u)

    _, (Mp, Mu) = lax.scan(step, (jnp.zeros((2, 1 + 3 * n)), (cols == 0).astype(float)), jnp.arange(n))
    return np.asarray(Mp * scale), np.asarray(Mu * scale)


def plan_response(n=T):
    """Phi (n, n): positions p_1..p_n from the planned accelerations a_0..a_n-1, and their velocities."""
    t, s = np.arange(1, n + 1)[:, None], np.arange(n)[None]
    return np.where(s < t, DT**2 * (t - s - 0.5), 0.0), np.where(s < t, DT, 0.0)


@dataclasses.dataclass(eq=False)  # hashed by identity: a static argument of the jitted functions
class Problem:
    """Plan z = (a^x_0..T-1, a^z_0..T-1) -> mean of the positions y = (p^x_1..T, p^z_1..T); their fixed covariance
    and the constant part of the expected effort (the feedback's). The corridor is passed separately."""
    cov: np.ndarray
    effort0: float

    def __post_init__(self):
        self.sd = np.sqrt(np.diag(self.cov))

    def mean(self, z):
        Phi = jnp.asarray(plan_response()[0])
        return jnp.concatenate([START[0] + Phi @ z[:T], START[1] + Phi @ z[T:]])

    def cost(self, z):
        return DT * float(np.dot(z, z)) + self.effort0


def problem():
    """Covariance of y (the axes are independent and alike) and the expected feedback effort."""
    Mp, Mu = responses(lqr_gain())
    C = Mp @ Mp.T
    cov = np.block([[C, np.zeros_like(C)], [np.zeros_like(C), C]]) + 1e-10 * np.eye(2 * T)
    return Problem(cov, 2 * DT * float(np.sum(Mu**2)))


def terminal(z):
    """Nominal position and velocity at T minus the goal (at rest): linear equalities."""
    Phi, Vel = plan_response()
    return np.r_[START[0] + Phi[-1] @ z[:T] - GOAL[0], START[1] + Phi[-1] @ z[T:] - GOAL[1], Vel[-1] @ z[:T],
                 Vel[-1] @ z[T:]]


def terminal_jac():
    Phi, Vel = plan_response()
    J = np.zeros((4, 2 * T))
    J[0, :T], J[1, T:], J[2, :T], J[3, T:] = Phi[-1], Phi[-1], Vel[-1], Vel[-1]
    return J


def reference_plan():
    """The least-effort plan through WAYPOINTS, from rest to rest at the goal (a QP with equalities, by KKT)."""
    Phi, _ = plan_response()
    rows, rhs = [terminal_jac()], [-terminal(np.zeros(2 * T))]
    for tw, xw, zw in WAYPOINTS:
        i = round(tw / DT) - 1
        r = np.zeros((2, 2 * T))
        r[0, :T], r[1, T:] = Phi[i], Phi[i]
        rows.append(r)
        rhs.append(np.array([xw - START[0], zw - START[1]]))
    E, e = np.vstack(rows), np.concatenate(rhs)
    K = np.block([[2 * np.eye(2 * T), E.T], [E, np.zeros((len(e), len(e)))]])
    return np.linalg.solve(K, np.r_[np.zeros(2 * T), e])[: 2 * T]


# ------------------------------------------------------------------------------------------------------ the corridor
def grown(box):
    """An obstacle grown by the drone's half sizes: the positions of its centre that collide."""
    x0, x1, z0, z1 = box
    return x0 - DRONE[0], x1 + DRONE[0], z0 - DRONE[1], z1 + DRONE[1]


@dataclasses.dataclass(eq=False)
class Corridor:
    """Rows lo <= G y <= hi: the 2T positions (x, then z) with the bounds of the faces and of the hall, then the rows
    at corners, n . p_t >= n . c, padded to SLOTS with free rows (fixed shapes: one compilation). With the step of
    every row (-1 for padding), the choice of every obstacle at every step (to see whether it settled) and the
    corner rows by step (T, CORNERS, 3), as (n_x, n_z, n . c), for the rollouts."""
    G: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    step: np.ndarray
    choice: np.ndarray
    corners: np.ndarray

    def rows(self, pb):
        """(G, Cov(G y), lo, hi) as JAX arrays."""
        return tuple(jnp.asarray(a) for a in (self.G, self.G @ pb.cov @ self.G.T, self.lo, self.hi))


def corridor(m, sd):
    """The time-indexed corridor of a plan with mean m and sd (both (2T,)), as in Blackmore, Ono & Williams (2011):
    every obstacle, at every step, by one half-plane that excludes its grown box, the one with the largest margin in
    sd. Beside the box it is the face toward the drone; diagonally off a corner, the tangent through the corner with
    the normal Sigma_t^-1 (m_t - c), whose margin is the Mahalanobis distance from the corner (at most CORNERS such rows
    per step, the nearest; corners farther than CORNER_MAX sd keep a face)."""
    x, z, sx, sz = m[:T], m[T:], sd[:T], sd[T:]
    lo = np.r_[np.full(T, DRONE[0]), np.full(T, DRONE[1])]
    hi = np.r_[np.full(T, HALL[0] - DRONE[0]), np.full(T, HALL[1] - DRONE[1])]
    choice, candidates = np.zeros((len(OBSTACLES), T), int), []
    for k, (_, box) in enumerate(OBSTACLES):
        x0, x1, z0, z1 = grown(box)
        margin = np.stack([(x0 - x) / sx, (x - x1) / sx, (z0 - z) / sz, (z - z1) / sz])  # left right below above
        choice[k] = np.argmax(margin, axis=0)
        mx, mz = margin[:2].max(0), margin[2:].max(0)
        for t in np.flatnonzero((mx > 0) & (mz > 0) & (np.hypot(mx, mz) < CORNER_MAX)):
            candidates.append((np.hypot(mx[t], mz[t]), t, k, x0 if x[t] < x0 else x1, z0 if z[t] < z0 else z1))
    G = np.zeros((2 * T + SLOTS, 2 * T))
    G[np.arange(2 * T), np.arange(2 * T)] = 1.0
    G[2 * T:, 0] = 1.0                                                   # padding: free rows
    lo, hi = np.r_[lo, np.full(SLOTS, -BIG)], np.r_[hi, np.full(SLOTS, BIG)]
    step = np.r_[np.arange(T), np.arange(T), np.full(SLOTS, -1)]
    corners, per_step, j = np.zeros((T, CORNERS, 3)), np.zeros(T, int), 2 * T
    corners[..., 2] = -1.0                                               # 0 >= -1: no row
    for _, t, k, cx, cz in sorted(candidates):
        if per_step[t] == CORNERS or j == 2 * T + SLOTS:
            continue
        n = np.array([(x[t] - cx) / sx[t] ** 2, (z[t] - cz) / sz[t] ** 2])
        n /= np.linalg.norm(n)
        G[j] = 0.0
        G[j, t], G[j, T + t] = n
        lo[j], step[j] = n @ (cx, cz), t
        corners[t, per_step[t]] = (*n, lo[j])
        choice[k, t] = 4 + 2 * int(x[t] > cx) + int(z[t] > cz)
        per_step[t], j = per_step[t] + 1, j + 1
    for k, (_, box) in enumerate(OBSTACLES):                             # the faces of the others
        x0, x1, z0, z1 = grown(box)
        c = choice[k]
        hi[:T] = np.where(c == 0, np.minimum(hi[:T], x0), hi[:T])
        lo[:T] = np.where(c == 1, np.maximum(lo[:T], x1), lo[:T])
        hi[T:2 * T] = np.where(c == 2, np.minimum(hi[T:2 * T], z0), hi[T:2 * T])
        lo[T:2 * T] = np.where(c == 3, np.maximum(lo[T:2 * T], z1), lo[T:2 * T])
    return Corridor(G, lo, hi, step, choice, corners)


def collides(px, pz):
    """Whether the drone's box at (px, pz) (arrays of any shape) overlaps an obstacle, the floor, the ceiling or a
    side wall."""
    out = (px < DRONE[0]) | (px > HALL[0] - DRONE[0]) | (pz < DRONE[1]) | (pz > HALL[1] - DRONE[1])
    for _, box in OBSTACLES:
        x0, x1, z0, z1 = grown(box)
        out = out | ((px > x0) & (px < x1) & (pz > z0) & (pz < z1))
    return out


def clearance(m):
    """Smallest distance between the drone's box on the nominal path and an obstacle (m)."""
    x, z = m[:T], m[T:]
    d = np.inf
    for _, (x0, x1, z0, z1) in OBSTACLES:
        dx = np.maximum(0.0, np.maximum(x0 - x, x - x1) - DRONE[0])
        dz = np.maximum(0.0, np.maximum(z0 - z, z - z1) - DRONE[1])
        d = min(d, float(np.min(np.hypot(dx, dz))))
    return d


# ---------------------------------------------------------------------------------------------- risks and solvers
def _log_risk(z, rows, aux, pb, method, n):
    G, cov, lo, hi = rows
    m = G @ pb.mean(z)
    if method == "boole":
        return boole_log_risk(m, cov, lo, hi)
    return exact_log_risk(aux[0], m, cov, lo, hi, aux[1], True, n, True)[0]


def _margins(z, rows, k, pb):
    G, cov, lo, hi = rows
    m, sd = G @ pb.mean(z), jnp.sqrt(jnp.diag(cov))
    out = jnp.concatenate([m - lo - k * sd, hi - m - k * sd])
    return jnp.where(jnp.isfinite(out), out, 1.0)                     # padding and one-sided rows: always met


exact_risk = jax.jit(exact_log_risk, static_argnames=("first_exit", "n", "fixed_cov"))
log_risk = jax.jit(_log_risk, static_argnames=("pb", "method", "n"))
log_risk_grad = jax.jit(jax.grad(_log_risk), static_argnames=("pb", "method", "n"))
margins = jax.jit(_margins, static_argnames=("pb",))
margins_jac = jax.jit(jax.jacfwd(_margins), static_argnames=("pb",))
mean = jax.jit(lambda z, pb: pb.mean(z), static_argnames=("pb",))


def plan_mean(pb, z):
    return np.asarray(mean(jnp.asarray(z), pb))


def slsqp(pb, z0, cons, maxiter=500):
    """SLSQP on the effort, from rest to rest at the goal; the first calls (compilation) happen before the clock."""
    J = terminal_jac()
    eq = dict(type="eq", fun=terminal, jac=lambda z: J)
    cons["fun"](z0), cons["jac"](z0)
    t0 = time.perf_counter()
    res = minimize(pb.cost, z0, jac=lambda z: 2 * DT * z, constraints=[eq, cons], method="SLSQP",
                   options=dict(maxiter=maxiter, ftol=1e-10))
    return res, time.perf_counter() - t0


def risk_constraint(pb, rows, method, delta, aux=None, n=0, backoff=0.0):
    g = lambda z: float(np.log(delta) - backoff - log_risk(jnp.asarray(z), rows, aux, pb, method, n))
    dg = lambda z: -np.asarray(log_risk_grad(jnp.asarray(z), rows, aux, pb, method, n))
    return dict(type="ineq", fun=g, jac=dg)


def margin_constraint(pb, rows, k):
    return dict(type="ineq", fun=lambda z: np.asarray(margins(jnp.asarray(z), rows, k, pb)),
                jac=lambda z: np.asarray(margins_jac(jnp.asarray(z), rows, k, pb)))


def select_rows(m, cov, lo, hi, step, size):
    """`select` of the car study for rows: the `size` rows most likely to be violated, at most two per step (rows at
    one step act on one 2-d position, so the selected rows are linearly independent), in order; and the dominant
    side of each."""
    la, lb = (np.asarray(a) for a in log_marginals(m, cov, lo, hi))
    C = np.asarray(cov)
    score, first, chosen = np.logaddexp(la, lb), np.full(T, -1), []
    for i in np.argsort(-score):
        t = step[i]
        if t < 0 or first[t] == -2:
            continue
        if first[t] >= 0:                                            # a second row at t: not (nearly) parallel
            j = first[t]
            if abs(C[i, j]) > 0.999 * np.sqrt(C[i, i] * C[j, j]):
                continue
            first[t] = -2
        else:
            first[t] = i
        chosen.append(i)
        if len(chosen) == size:
            break
    R = np.sort(chosen)
    return jnp.asarray(R), jnp.asarray(la[R] >= lb[R])


def reference_setups(pb, cor, z, size, first_exit):
    """tiltax setups of the corridor's selected rows at plan z, and the row mean."""
    G, cov, lo, hi = rows = cor.rows(pb)
    m = G @ mean(jnp.asarray(z), pb)
    R, side = select_rows(m, cov, lo, hi, cor.step, size)
    return (setups(m, cov, lo, hi, R, side, first_exit), R, side), m, rows


def solve(pb, method, delta, z0, cfg):
    """Plan for one formulation from z0. Each pass chooses the corridor at the current plan and solves with it fixed,
    until the cost changes by less than SETTLED (at most PASSES; the corner rows converge geometrically). For the
    exact formulation a pass also holds the tiltax setups of the current plan fixed (with common random numbers),
    and a final pass with 4x the points follows.
    Returns the plan, its corridor, the solve time (s, without compilation) and details."""
    key = jax.random.key(0)
    z, elapsed, nit, nfev, info = np.asarray(z0, float), 0.0, 0, 0, {}
    cor = corridor(plan_mean(pb, z), pb.sd)
    final, passes = False, 0
    while True:
        rows = cor.rows(pb)
        if method == "per-step":
            res, t = slsqp(pb, z, margin_constraint(pb, rows, float(norm.isf(delta))))
        elif method == "boole":
            res, t = slsqp(pb, z, risk_constraint(pb, rows, "boole", delta))
        else:
            n = cfg["n_fe"] * (4 if final else 1)
            ref, m, rows = reference_setups(pb, cor, z, cfg["size"], True)
            exact_risk(ref, m, *rows[1:], key, True, n, True)                     # compiles on first use
            t0 = time.perf_counter()
            ref, m, rows = reference_setups(pb, cor, z, cfg["size"], True)
            _, rel, rest = exact_risk(ref, m, *rows[1:], key, True, n, True)
            elapsed += time.perf_counter() - t0
            backoff = np.log1p(Z_BACKOFF * float(rel))
            res, t = slsqp(pb, z, risk_constraint(pb, rows, "exact", delta, (ref, key), n, backoff))
            info = dict(rel_err=float(rel), points=n, dropped_plan=float(np.exp(rest)))
        moved = float(np.max(np.abs(plan_mean(pb, res.x) - plan_mean(pb, z))))
        settled = abs(pb.cost(res.x) - pb.cost(z)) < SETTLED * pb.cost(z)
        z, elapsed, nit, nfev, passes = res.x, elapsed + t, nit + res.nit, nfev + res.nfev, passes + 1
        if final or (method != "exact" and (settled or passes >= PASSES)):
            break
        final = method == "exact" and (settled or passes >= PASSES - 1)
        cor = corridor(plan_mean(pb, z), pb.sd)
    return z, cor, elapsed, nit, nfev, dict(passes=passes, moved=moved, success=bool(res.success),
                                            message=str(res.message), **info)


def safe_start(pb):
    """The least-effort plan with 4-sd margins at every step (a QP) from the reference plan through the waypoints:
    feasible for Boole down to delta ~ 1e-3."""
    z = reference_plan()
    for _ in range(PASSES):
        res, _ = slsqp(pb, z, margin_constraint(pb, corridor(plan_mean(pb, z), pb.sd).rows(pb), 4.0))
        z = res.x
    if not res.success:
        print("safe start:", res.message)
    return z


# ------------------------------------------------------------------------------------------------------ validation
@partial(jax.jit, static_argnames=("n", "keep"))
def simulate(key, plan, k, lo, hi, corners, n, keep=0):
    """Closed-loop rollouts of the true dynamics (gusts, feedback on noisy measurements around the nominal path):
    flags of a corridor violation and of a collision at any step, and the first `keep` paths."""
    A, B, k = jnp.asarray(A_DYN), jnp.asarray(B_DYN), jnp.asarray(k)
    alpha = np.exp(-DT / TAU_GUST)
    kg, kw = jax.random.split(key)
    p0 = jnp.array([[START[0], 0.0], [START[1], 0.0]])                # (axis, state)

    def step(carry, inp):
        X, xbar, g, bad, hit = carry                                   # X (n, axis, state), g (n, axis)
        t, a, l, h, c = inp                                            # a, l, h: (axis,), c: (CORNERS, 3)
        noise = jax.random.normal(jax.random.fold_in(kw, t), (n, 2, 3))
        measured = X + noise[..., 1:] * jnp.asarray(SIGMA_MEAS)
        u = a - (measured - xbar) @ k
        X = X @ A.T + (u + g)[..., None] * B
        xbar = xbar @ A.T + a[:, None] * B
        g = alpha * g + SIGMA_GUST * np.sqrt(1 - alpha**2) * noise[..., 0]
        p = X[..., 0]
        bad = bad | jnp.any((p < l) | (p > h), axis=1) | jnp.any(p @ c[:, :2].T < c[:, 2], axis=1)
        return (X, xbar, g, bad, hit | collides(p[:, 0], p[:, 1])), p[:keep]

    init = (jnp.broadcast_to(p0, (n, 2, 2)), p0, SIGMA_GUST * jax.random.normal(kg, (n, 2)), jnp.zeros(n, bool),
            jnp.zeros(n, bool))
    inputs = (jnp.arange(T), plan.reshape(2, T).T, lo[:2 * T].reshape(2, T).T, hi[:2 * T].reshape(2, T).T, corners)
    (_, _, _, bad, hit), paths = lax.scan(step, init, inputs)
    return bad, hit, jnp.transpose(paths, (1, 2, 0))                   # paths (keep, axis, T)


def validate(pb, z, cor, delta, cfg, key, keep=0):
    """Violation and collision rates of closed-loop rollouts (enough for ~mc_events expected violations, capped), and
    tiltax's first-exit estimate of the corridor risk with fresh points."""
    chunk = cfg["mc_chunk"]
    n = int(min(cfg["mc_max"], max(chunk, 2 ** np.ceil(np.log2(cfg["mc_events"] / delta)))))
    bad, hit, paths = 0, 0, None
    for i in range(max(1, n // chunk)):
        b, h, p = simulate(jax.random.fold_in(key, i), jnp.asarray(z), lqr_gain(), jnp.asarray(cor.lo),
                           jnp.asarray(cor.hi), jnp.asarray(cor.corners), min(n, chunk), keep if i == 0 else 0)
        bad, hit = bad + int(b.sum()), hit + int(h.sum())
        if i == 0:
            flags, crashed, paths = np.asarray(b[:keep]), np.asarray(h[:keep]), np.asarray(p)
    p_mc, p_hit = bad / n, hit / n
    ref, m, rows = reference_setups(pb, cor, z, cfg["size"], True)
    lr, rel, rest = exact_risk(ref, m, *rows[1:], jax.random.fold_in(key, 10**6), True, cfg["n_check"], True)
    se = lambda p: float(np.sqrt(max(p, 1 / n) * (1 - p) / n))
    out = dict(violation_mc=p_mc, violation_se=se(p_mc), collision_mc=p_hit, collision_se=se(p_hit), rollouts=n,
               violation_tiltax=float(np.exp(lr)), violation_tiltax_se=float(np.exp(lr) * rel),
               dropped=float(np.exp(rest)))
    if not keep:
        return out, None
    return out, dict(paths=np.round(paths, 3).tolist(), violated=flags.tolist(), collided=crashed.tolist())


def summary(pb, z, cor):
    m = plan_mean(pb, z)
    G, cov, lo, hi = cor.rows(pb)
    la, lb = (np.asarray(a) for a in log_marginals(G @ jnp.asarray(m), cov, lo, hi))
    return dict(cost=pb.cost(z), effort=DT * float(np.dot(z, z)), clearance=clearance(m),
                boole_bound=float(np.sum(np.exp(la) + np.exp(lb))),
                worst_step=float(np.max(np.exp(np.maximum(la, lb)))),
                corner_rows=int(np.sum(cor.step[2 * T:] >= 0))), m


# ----------------------------------------------------------------------------------------------------- experiments
def show(rec):
    print({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in rec.items() if k != "message"}, flush=True)


def sweep(cfg, pb, records, extra):
    safe = safe_start(pb)
    extra["nominal"], extra["rollouts"] = {m: {} for m in METHODS}, {}
    for delta in cfg["deltas"]:
        warm = dict(safe=safe)
        for method in METHODS:
            z, cor, t, nit, nfev, info = solve(pb, method, delta, warm[START_OF.get(method, "safe")], cfg)
            warm[method] = z
            keep = cfg["keep"] if delta == cfg["show"] else 0
            check, paths = validate(pb, z, cor, delta, cfg, jax.random.key(1), keep)
            summ, m = summary(pb, z, cor)
            rec = dict(method=method, delta=delta, **summ, **check, time=t, iterations=int(nit),
                       evaluations=int(nfev), **info)
            records.append(rec)
            show(rec)
            extra["nominal"][method][str(delta)] = np.round(m, 4).tolist()
            if keep:
                extra["rollouts"][method] = paths


def run(cfg):
    t0 = time.perf_counter()
    pb = problem()
    m_ref = plan_mean(pb, reference_plan())
    extra = dict(hall=HALL, drone=DRONE, start=START, goal=GOAL, dt=DT, steps=T,
                 obstacles=[dict(name=n, box=b) for n, b in OBSTACLES], waypoints=WAYPOINTS,
                 reference=np.round(m_ref, 4).tolist(), sd=np.round(pb.sd, 5).tolist(), sigma_gust=SIGMA_GUST,
                 tau_gust=TAU_GUST, sigma_meas=SIGMA_MEAS, lqr_gain=lqr_gain().tolist(), shown_delta=cfg["show"],
                 config=cfg)
    records = []
    sweep(cfg, pb, records, extra)
    print(f"total {time.perf_counter() - t0:.0f} s")
    return records, extra


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="fewer deltas, points and rollouts (CPU, minutes)")
    args = parser.parse_args()
    records, extra = run(QUICK if args.quick else FULL)
    save("app_drone_gates", records, extra=extra, quick=args.quick)
