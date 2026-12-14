"""Joint chance constraints with oncoming traffic: the car of chance_constraints.py passes the parked truck while an
oncoming car passes it, and has to thread the gap between the two.

Scenario. Road, car, lateral dynamics, noise, LQR feedback and cost are those of
benchmarks.applications.chance_constraints (a car at 10 m/s, lateral offset e positive to the left, starting in the
centre of the right lane, LANE = -1.75 m; T = 80 steps of 0.1 s; the expected sum of u_t^2 + 4 (e_t - LANE)^2). An
18 m truck is parked on the right, its left edge at -1.4 m. While the car is alongside it, an oncoming car (4.5 x 1.8
m), slowed to 5 m/s and moved over to the left edge of the road (its right side at 1.7 m), meets it at s = 32 m. With
2 m kept to the truck and 3 m to the oncoming car, front and back, the car is alongside the truck for s = 17.75-44.25
m and alongside the oncoming car, which approaches at 15 m/s, for s = 27-37 m: a time-indexed upper limit. There the
corridor of the car's centre is squeezed from both sides to [-0.5, 0.8] m, 1.3 m for a lateral sd of 0.16 m from the
noise alone. Everything stays linear-Gaussian, so the joint risk is a Gaussian box probability.

Scenarios. "uncertain" (the one of the figure): the truck's edge (sd 0.1 m, as in chance_constraints) and the oncoming
car's lateral position (sd 0.15 m) are Gaussian offsets shared by all steps alongside them, independent of each other
and of the noise. The constrained vector is then e_t minus the offset of the obstacle that sets the limit; where the
two limits of a step move with different offsets (along the truck: the truck's below, the road's or the oncoming
car's above), each gets a one-sided coordinate of its own (107 coordinates for 80 steps), and the safe set stays a
box. "known": no offsets, one two-sided coordinate per step.

Formulations (SLSQP, outer passes with fixed setups, common random numbers and back-off as in chance_constraints):

- per-step: P(a coordinate outside its limit) <= delta for every coordinate and side; linear margins. Not a bound on
            the joint risk.
- boole:    the sum of these probabilities <= delta (the optimal risk allocation): safe and conservative.
- exact-fe: tiltax's first-exit estimate of the joint risk, with the back-off risk (1 + 2 rel_err) <= delta.
- exact:    tiltax's direct estimate of log P (its error of 1 - P grows like 1/sqrt(delta)), the same back-off; with
            --direct only. It matches exact-fe where it starts from the boole plan, but from the safe plan (delta
            below Boole's limit) it is slow and not robust: minutes per solve on a CPU, and in --quick at delta = 1%
            SLSQP ends at its iteration limit with an unusable plan (recorded with success False).

Feasibility. Any mean path can be planned (the plan's response Phi is invertible) and Boole's bound is separable in
the mean, so its smallest value over all plans is the sum over the steps of each step's smallest risk (at the
corridor's centre weighted by the sd of its two sides): about 1.5% here, and below it Boole's bound has no feasible
plan. The shared offsets are what hurt it: the 11 steps alongside the oncoming car see the same offset, which the bound
counts 11 times. The smallest joint risk of any mean path, tiltax's first-exit estimate minimized over the path itself
(L-BFGS, setups fixed per pass), is about 0.3%: the exact constraint finds plans down to there. Below a formulation's
smallest value its records are marked infeasible and not solved. per-step and boole start from a safe plan (a QP: the
margins of the safest offsets where the corridor is narrow, CAP = 4 sd elsewhere; Boole's bound there is within 1% of
its smallest value), the tiltax formulations from the boole plan, or from the safe plan where Boole is infeasible.

Validation as in chance_constraints: closed-loop rollouts of the true dynamics, each with its own draw of the
obstacles' offsets (violations are also counted per obstacle, which shows where each plan spends its risk), enough for
~4000 expected violations and at least 2^20, and tiltax's first-exit estimate with fresh points. Clearances are those
of the mean path, car body to obstacle. 150 rollouts per formulation at delta = 5% are kept for the figure
(benchmarks/figures/chance_squeeze.py). Writes benchmarks/results/app_chance_squeeze.json (after each scenario).

    python -m benchmarks.applications.chance_squeeze [--quick] [--direct]
"""

import argparse
import dataclasses
import time
from collections import namedtuple
from functools import partial

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import lax
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import norm

from benchmarks.applications import chance_constraints as cc
from benchmarks.common import save

T, DT, SPEED, LANE, CAR, HALF_WIDTH = cc.T, cc.DT, cc.SPEED, cc.LANE, cc.CAR, cc.HALF_WIDTH
A_DYN, B_DYN, SIGMA_W, SIGMA_MEAS = cc.A_DYN, cc.B_DYN, cc.SIGMA_W, cc.SIGMA_MEAS
LENGTH = 4.5   # m, length of the car
FAR = 100.0    # m: the missing side of a one-sided coordinate (never active)
CAP = 4.0      # sd: margins of the safe start where the corridor is wide

# centre: of the body along the road when the car is level with it (a parked obstacle: its centre); edge: lateral
# position of the side facing the car; speed: along the road (negative: oncoming); gap: kept to it front and back
Obstacle = namedtuple("Obstacle", "name side centre length width edge sigma speed gap")
OBSTACLES = (
    Obstacle("truck", "right", 31.0, 18.0, 2.5, -1.4, 0.1, 0.0, 2.0),
    Obstacle("oncoming car", "left", 32.0, 4.5, 1.8, 1.7, 0.15, -5.0, 3.0),
)
METHODS = ("per-step", "boole", "exact-fe", "exact")

QUICK = dict(deltas=(0.2, 0.05, 0.01), scenarios=("uncertain",), methods=("per-step", "boole", "exact-fe"),
             passes=(1, 2), n_direct=2**12, n_fe=64, size=48, mc_events=400, mc_chunk=2**18, mc_max=2**20,
             min_passes=2, keep=150, show=0.05)
FULL = dict(deltas=(0.2, 0.1, 0.05, 0.02, 0.01, 0.005), scenarios=("uncertain", "known"), methods=METHODS[:3],
            passes=(1, 1, 4), n_direct=2**13, n_fe=128, size=48, mc_events=4000, mc_chunk=2**20, mc_max=2**24,
            min_passes=3, keep=150, show=0.05)


# ------------------------------------------------------------------------------------------------------- the model
def window(o):
    """Positions s of the car (its centre) at which it is alongside obstacle `o`, the gap included: the obstacle
    passes at the relative speed SPEED - speed."""
    half = (LENGTH + o.length) / 2 + o.gap
    return o.centre - half * SPEED / abs(SPEED - o.speed), o.centre + half * SPEED / abs(SPEED - o.speed)


def corridor(obstacles, uncertain):
    """Constraint coordinates y = e_t - (lateral offset of the obstacle that sets the limit), lo <= y <= hi. At each
    step the limits of the road and of the obstacles alongside; limits that move with the same offset (all of them
    if the obstacles are known) are one coordinate, the others one-sided coordinates of their own. Returns the
    positions s, the coordinates (step, lo, hi, loading on the offsets in sd, owner of each side: an obstacle or
    the road, len(obstacles)) and the nominal limits of every step."""
    s = SPEED * DT * np.arange(1, T + 1)
    k, road = len(obstacles), len(obstacles)
    wins = [window(o) for o in obstacles]
    rows = []
    for t in range(T):
        near = [j for j, (a, b) in enumerate(wins) if a <= s[t] <= b]
        lims = [(obstacles[j].edge + CAR, FAR, j) if obstacles[j].side == "right" else
                (-FAR, obstacles[j].edge - CAR, j) for j in near]
        if not any(obstacles[j].side == "right" for j in near):
            lims.append((-HALF_WIDTH + CAR, FAR, road))
        if not any(obstacles[j].side == "left" for j in near):
            lims.append((-FAR, HALF_WIDTH - CAR, road))
        groups = {}
        for lo, hi, j in lims:
            group = j if uncertain and j < road and obstacles[j].sigma > 0 else road
            g = groups.setdefault(group, [-FAR, FAR, road, road])
            if lo > g[0]:
                g[0], g[2] = lo, j
            if hi < g[1]:
                g[1], g[3] = hi, j
        for group, (lo, hi, own_lo, own_hi) in groups.items():
            load = np.zeros(k)
            if group < road:
                load[group] = obstacles[group].sigma
            rows.append((t, lo, hi, load, own_lo, own_hi))
    step = np.array([r[0] for r in rows])
    lo, hi = np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
    nominal_lo = np.array([lo[(step == t) & (lo > -FAR)].max() for t in range(T)])
    nominal_hi = np.array([hi[(step == t) & (hi < FAR)].min() for t in range(T)])
    return dict(s=s, step=step, lo=lo, hi=hi, load=np.array([r[3] for r in rows]),
                owner_lo=np.array([r[4] for r in rows]), owner_hi=np.array([r[5] for r in rows]),
                nominal_lo=nominal_lo, nominal_hi=nominal_hi, windows=wins)


@dataclasses.dataclass(eq=False, kw_only=True)  # hashed by identity, like Problem
class Squeeze(cc.Problem):
    """chance_constraints.Problem with the constraint coordinates of `corridor`: lo, hi per coordinate, `step` its
    time step and `load` its loading on the obstacles' offsets (independent standard normals, scaled by their sd)."""
    step: np.ndarray = None
    load: np.ndarray = None

    def mean_cov(self, z):
        v, K = self.split(z)
        C = cc.responses(K)[0][self.step]
        S = jnp.asarray(self.load)
        cov = C @ C.T + S @ S.T + 1e-10 * jnp.eye(len(self.step))
        return (LANE + cc.plan_response() @ v)[self.step], cov


def problem(name, obstacles):
    c = corridor(obstacles, uncertain=name == "uncertain")
    K0 = np.tile(cc.lqr_gain(), (T, 1))
    pb = Squeeze(name, c["lo"], c["hi"], np.zeros(T), 0.0, K0, step=c["step"], load=c["load"])
    return pb, c


def offset_sd():
    """Standard deviation of the offsets e_t under the LQR feedback (the same for every plan)."""
    Me = cc.responses(jnp.tile(jnp.asarray(cc.lqr_gain()), (T, 1)))[0]
    return np.sqrt(np.asarray(jnp.sum(Me**2, axis=1)))


# ------------------------------------------------------------------------------------------- the safest positions
def step_risks(pb, sd):
    """Boole's risk of step t, the sum over its coordinates and sides, as a function of the mean offset m there."""
    def risk(t, m):
        r = pb.step == t
        return float(np.sum(norm.cdf((pb.lo[r] - m) / sd[r]) + norm.cdf((m - pb.hi[r]) / sd[r])))
    return risk


def safest_offsets(pb):
    """Per step, the mean offset that minimizes Boole's risk of that step (the corridor's centre weighted by the
    sd of its two sides), and that risk: Boole's bound is separable in the mean and any mean path can be planned, so
    its smallest value is their sum and Boole's bound is infeasible below it."""
    sd = np.sqrt(np.diag(np.asarray(cc.mean_cov(jnp.zeros(T), pb)[1])))  # fixed gains: the same for every plan
    risk = step_risks(pb, sd)
    best, minimum = np.zeros(T), np.zeros(T)
    for t in range(T):
        r = pb.step == t
        a, b = pb.lo[r][pb.lo[r] > -FAR].max(), pb.hi[r][pb.hi[r] < FAR].min()
        res = minimize_scalar(lambda m: np.log(risk(t, m) + 1e-300), bounds=(a, b), method="bounded",
                              options=dict(xatol=1e-6))
        best[t], minimum[t] = res.x, risk(t, res.x)
    return best, minimum, sd


def safe_start(pb):
    """A plan with the margins of the safest offsets where the corridor is narrow and CAP sd elsewhere (a QP): Boole's
    bound there exceeds its smallest value by the tails beyond CAP sd only."""
    best, _, sd = safest_offsets(pb)
    m = best[pb.step]
    z = np.minimum(CAP, np.minimum(np.where(pb.lo > -FAR, (m - pb.lo) / sd, np.inf),
                                   np.where(pb.hi < FAR, (pb.hi - m) / sd, np.inf)))
    res, _ = cc.slsqp(pb, np.zeros(T), cc.margin_constraint(pb, "per-step", jnp.asarray(z * (1 - 1e-3))))
    return res.x


def min_joint_risk(pb, cfg, key, e0):
    """The smallest joint risk of any mean path (tiltax's first-exit estimate, minimized over the offsets directly by
    L-BFGS, setups fixed per pass), with its relative error and the path: below it, no plan meets the joint
    constraint."""
    _, cov = cc.mean_cov(jnp.zeros(T), pb)
    lo, hi, step = jnp.asarray(pb.lo), jnp.asarray(pb.hi), jnp.asarray(pb.step)
    f = jax.jit(jax.value_and_grad(lambda e, ref: cc.exact_log_risk(ref, e[step], cov, lo, hi, key, True, cfg["n_fe"],
                                                                    fixed_cov=True)[0]))

    def references(e):
        m = jnp.asarray(e)[step]
        R, side = cc.select(m, cov, lo, hi, cfg["size"])
        return m, (cc.setups(m, cov, lo, hi, R, side, True), R, side)

    e = np.asarray(e0, float)
    for _ in range(cfg["min_passes"]):
        _, ref = references(e)
        res = minimize(lambda x: tuple(np.asarray(a) for a in f(jnp.asarray(x), ref)), e, jac=True, method="L-BFGS-B")
        e = res.x
    m, ref = references(e)
    lr, rel, _ = cc.exact_risk(ref, m, cov, lo, hi, jax.random.fold_in(key, 1), True, 4 * cfg["n_fe"])
    return float(np.exp(lr)), float(rel), e


# --------------------------------------------------------------------------------------------------------- solvers
def solve(pb, method, delta, cfg, z0):
    """Plan for one formulation from z0 (chance_constraints' SLSQP and tiltax outer passes); returns the decision,
    solve time (s), SLSQP counts and details."""
    if method == "per-step":
        z = jnp.full(len(pb.step), norm.isf(delta))
        res, t = cc.slsqp(pb, z0, cc.margin_constraint(pb, method, z))
        return res.x, t, res.nit, res.nfev, cc.status(res)
    if method == "boole":
        res, t = cc.slsqp(pb, z0, cc.risk_constraint(pb, method, delta))
        return res.x, t, res.nit, res.nfev, cc.status(res)
    return cc.solve_exact(pb, delta, z0, method, cfg, jax.random.key(0))


# ------------------------------------------------------------------------------------------------------ validation
def step_arrays(pb, c, k):
    """The coordinates of each step, padded to the same number per step, for the rollouts."""
    P = np.bincount(pb.step, minlength=T).max()
    lo, hi = np.full((T, P), -FAR), np.full((T, P), FAR)
    load = np.zeros((T, P, k))
    own_lo, own_hi = np.zeros((T, P, k + 1)), np.zeros((T, P, k + 1))
    for t in range(T):
        for p, r in enumerate(np.flatnonzero(pb.step == t)):
            lo[t, p], hi[t, p], load[t, p] = pb.lo[r], pb.hi[r], pb.load[r]
            own_lo[t, p, c["owner_lo"][r]] = pb.lo[r] > -FAR
            own_hi[t, p, c["owner_hi"][r]] = pb.hi[r] < FAR
    return tuple(jnp.asarray(a) for a in (lo, hi, load, own_lo, own_hi))


@partial(jax.jit, static_argnames=("n", "keep"))
def simulate(key, v, K, arrays, n, keep=0):
    """chance_constraints.simulate with several obstacles: closed-loop rollouts of the true dynamics, each with its
    own draw of the obstacles' offsets; flags of any violation and of a violation at each obstacle (and the road),
    the first `keep` offset paths and obstacle offsets."""
    lo, hi, load, own_lo, own_hi = arrays
    A, B = jnp.asarray(A_DYN), jnp.asarray(B_DYN)
    kw, ko = jax.random.split(key)
    offsets = jax.random.normal(ko, (n, load.shape[2]))        # in sd: the loads carry the scale
    x0 = jnp.array([LANE, 0.0])

    def step(carry, inp):
        x, xbar, hit = carry
        t, vt, kt, lt, ht, Lt, Ol, Oh = inp
        w, eta = jnp.split(jax.random.normal(jax.random.fold_in(kw, t), (n, 3)), [1], axis=1)
        x_measured = x + eta * jnp.asarray(SIGMA_MEAS)
        x = x @ A.T + (vt - (x_measured - xbar) @ kt + SIGMA_W * w[:, 0])[:, None] * B
        xbar = A @ xbar + B * vt
        y = x[:, :1] - offsets @ Lt.T                          # (n, coordinates of the step)
        hit = hit | ((y < lt).astype(float) @ Ol + (y > ht).astype(float) @ Oh > 0)
        return (x, xbar, hit), x[:keep, 0]

    init = (jnp.broadcast_to(x0, (n, 2)), x0, jnp.zeros((n, own_lo.shape[2]), bool))
    (_, _, hit), paths = lax.scan(step, init, (jnp.arange(T), v, K, lo, hi, load, own_lo, own_hi))
    return hit, paths.T, offsets[:keep]


def validate(pb, arrays, z, delta, cfg, key, names, keep=0):
    """chance_constraints.validate for the squeeze: the violation rate of closed-loop rollouts (overall and at each
    obstacle) and tiltax's first-exit estimate of the risk with fresh points."""
    v, K = (np.asarray(a) for a in pb.split(jnp.asarray(z)))
    chunk = cfg["mc_chunk"]
    n = int(min(cfg["mc_max"], max(chunk, 2 ** np.ceil(np.log2(cfg["mc_events"] / delta)))))
    bad, by = 0, np.zeros(len(names))
    for i in range(max(1, n // chunk)):
        h, p, o = simulate(jax.random.fold_in(key, i), v, K, arrays, min(n, chunk), keep if i == 0 else 0)
        bad += int(jnp.any(h, axis=1).sum())
        by += np.asarray(h.sum(0))
        if i == 0:
            flags, paths, offsets = np.asarray(jnp.any(h, axis=1)[:keep]), np.asarray(p), np.asarray(o)
    p_mc = bad / n
    m, cov = cc.mean_cov(jnp.asarray(z), pb)
    R, side = cc.select(m, cov, pb.lo, pb.hi, cfg["size"])
    ref = (cc.setups(m, cov, pb.lo, pb.hi, R, side, True), R, side)
    lr, rel, rest = cc.exact_risk(ref, m, cov, pb.lo, pb.hi, jax.random.fold_in(key, 10**6), True, 4 * cfg["n_fe"])
    out = dict(violation_mc=p_mc, violation_se=float(np.sqrt(max(p_mc, 1 / n) * (1 - p_mc) / n)), rollouts=n,
               violation_tiltax=float(np.exp(lr)), violation_tiltax_se=float(np.exp(lr) * rel),
               dropped=float(np.exp(rest)), **{f"hit_{name}": float(b / n) for name, b in zip(names, by)})
    paths = dict(rollouts=paths.tolist(), violated=flags.tolist(), offsets=offsets.tolist()) if keep else None
    return out, paths


def summary(pb, c, z, obstacles):
    """Cost, the clearance kept at the mean to each obstacle (car body to obstacle, m) and the bounds at the plan."""
    m, cov = (np.asarray(a) for a in cc.mean_cov(jnp.asarray(z), pb))
    e = LANE + np.asarray(cc.plan_response() @ pb.split(jnp.asarray(z))[0])
    out = dict(cost=float(cc.cost(jnp.asarray(z), pb)), boole=float(np.exp(cc.boole_log_risk(m, cov, pb.lo, pb.hi))))
    for o, (a, b) in zip(obstacles, c["windows"]):
        near = (c["s"] >= a) & (c["s"] <= b)
        gap = e - (o.edge + CAR) if o.side == "right" else (o.edge - CAR) - e
        out[f"clearance_{slug(o)}"] = float(np.min(gap[near]))
    return out, e


def slug(o):
    return o.name.replace(" ", "_")


# ----------------------------------------------------------------------------------------------------- experiments
def sweep(cfg, records, extra, scenario):
    names = [slug(o) for o in OBSTACLES] + ["road"]
    pb, c = problem(scenario, OBSTACLES)
    arrays = step_arrays(pb, c, len(OBSTACLES))
    t0 = time.perf_counter()
    safe = safe_start(pb)
    t_safe = time.perf_counter() - t0
    best, minimum, _ = safest_offsets(pb)
    t0 = time.perf_counter()
    min_joint, min_joint_rel, _ = min_joint_risk(pb, cfg, jax.random.key(3), best)
    thresholds = dict(min_boole=float(minimum.sum()), min_joint=min_joint, min_joint_rel=min_joint_rel,
                      time_min_joint=time.perf_counter() - t0, coordinates=len(pb.step), time_safe=t_safe)
    extra["thresholds"][scenario] = thresholds
    extra["paths"][scenario] = {}
    print(scenario, {k: f"{v:.4g}" for k, v in thresholds.items()}, flush=True)
    for delta in cfg["deltas"]:
        done = {}
        for method in cfg["methods"]:
            limit = thresholds["min_boole" if method == "boole" else "min_joint"]
            base = dict(experiment="sweep", scenario=scenario, method=method, delta=delta)
            if method != "per-step" and delta < limit:
                rec = dict(base, feasible=False, success=False, message=f"delta below the smallest risk of any "
                           f"plan under this formulation ({limit:.4g})")
                records.append(rec)
                cc.show(rec)
                continue
            start = "boole" if method.startswith("exact") and "boole" in done else "safe"
            z0, t_start = done[start] if start != "safe" else (safe, t_safe)
            z, t, nit, nfev, info = solve(pb, method, delta, cfg, z0)
            done[method] = (z, t)
            keep = cfg["keep"] if delta == cfg["show"] else 0
            check, paths = validate(pb, arrays, z, delta, cfg, jax.random.key(1), names, keep)
            summ, e = summary(pb, c, z, OBSTACLES)
            rec = dict(base, feasible=True, **summ, **check, time=t, start=start, time_start=t_start,
                       iterations=int(nit), evaluations=int(nfev), **info)
            records.append(rec)
            cc.show(rec)
            if keep:
                extra["paths"][scenario][method] = dict(mean=e.tolist(), plan=np.asarray(z).tolist(), **paths)


def run(cfg, quick):
    records = []
    pb, c = problem("known", OBSTACLES)
    extra = dict(paths={}, thresholds={}, s=c["s"].tolist(), lo=c["nominal_lo"].tolist(), hi=c["nominal_hi"].tolist(),
                 sd=offset_sd().tolist(), half_width=HALF_WIDTH, car=CAR, length=LENGTH, lane=LANE, dt=DT,
                 speed=SPEED, shown_delta=cfg["show"],
                 obstacles=[dict(o._asdict(), key=slug(o), window=list(window(o))) for o in OBSTACLES],
                 config=dict(cfg))
    t0 = time.perf_counter()
    for scenario in cfg["scenarios"]:
        sweep(cfg, records, extra, scenario)
        extra["total_seconds"] = time.perf_counter() - t0
        save("app_chance_squeeze", records, extra=extra, quick=quick)  # after each scenario
    print(f"total {extra['total_seconds']:.0f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="fewer deltas, points and rollouts (CPU, minutes)")
    parser.add_argument("--direct", action="store_true", help="also the direct tiltax estimate (exact)")
    args = parser.parse_args()
    cfg = QUICK if args.quick else FULL
    run(dict(cfg, methods=cfg["methods"] + ("exact",)) if args.direct else cfg, args.quick)
