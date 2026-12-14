"""Constrained state estimation: a sprung mass between two end stops, exact posterior against estimators from control.

A lightly damped mass on a spring (natural frequency 0.5 Hz, damping ratio 0.1), driven by white-noise forces, moves
between hard end stops at p = +-1, like a vibration isolator or the proof mass of an inertial sensor. Its state
x_t = (p_t, v_t), sampled every dt = 0.05 s for T = 100 steps, follows the exact discretization x_{t+1} = F x_t + w_t,
w_t ~ N(0, Q), started in its stationary law. The force intensity sets the stationary position sd to 1/1.645, so the
unconstrained prior's 90% band is the travel between the stops: the Gaussian model is sensible on its own (a whole
trajectory stays inside with prior probability 0.36), and the stops matter where the data bring the mass near them.
Positions are measured every 4th step with sd 0.25; velocities are never measured.

The trajectory X = (p_0, v_0, ..., p_99, v_99) has a Gaussian prior and likelihood, so without the stops its posterior
is the Kalman (RTS) smoother's Gaussian N(m, S); with them it is N(m, S) conditioned on -1 <= A X <= 1, A selecting the
positions: d = 200 under 100 two-sided constraints, which tiltax samples exactly for all replicates in one jit(vmap).

Estimators (all batched over replicates with jit(vmap); moments in float64, draws in float32):
- Kalman smoother: N(m, S), ignoring the stops.
- projection (Simon & Chia 2002): the filtered mean is projected onto the rail (in the P^-1 metric) at every step and
  propagated, the covariance kept; then an RTS pass, whose smoothed means are projected the same way.
- truncation (Simon & Simon 2010): the filtered Gaussian is truncated to the rail and moment matched at every step; then
  an RTS pass on these moments, whose smoothed marginals are truncated the same way (intervals from their exact draws).
- MAP / MHE: the constrained posterior mode, i.e. full-information moving-horizon estimation (Rao, Rawlings & Mayne
  2003), a QP solved exactly by a primal-dual active-set method in y = A X and checked against SciPy's BVLS; intervals
  and the joint event from the Laplace approximation N(x_MAP, S), positions limited to the rail.
- particle smoother: a fully adapted auxiliary particle filter, whose proposal is the transition conditioned on the
  measurement and truncated to the rail (Pitt & Shephard 1999), with backward simulation (FFBS; Godsill, Doucet & West
  2004) of as many trajectories as particles. Consistent for the exact posterior; run with the particles that take at
  least tiltax's wall time, and with at least 8x that.
- exact (tiltax): draws from the constrained posterior (float64 setup, float32 sampling).

Truth: (i) well-specified, drawn exactly from the constrained prior (tiltax), so the exact posterior is calibrated by
construction; (ii) misspecified, a physical simulation of the same oscillator with impacts at the stops (coefficient of
restitution 0.5, 20 substeps per step). Conditioning a Gaussian on the stops makes paths bend away from them; impacts
make the mass bounce off them instead, so it spends more time at the stops than the model expects.

Metrics per case: RMSE of the posterior mean and coverage and width of 90% intervals, for positions and velocities,
over all times and at times "near a stop", selected on the data (the unconstrained smoother mean beyond +-0.8), not on
the truth; for the joint event "within 0.1 of a stop for at least 3 consecutive steps", which only trajectory draws can
answer, the Brier score and calibration (mean predicted minus observed frequency); and the RMS distance of posterior
means from the exact posterior's (Monte Carlo floor ~ sd / sqrt(draws)). 95% intervals from a cluster bootstrap over
replicates, also for ratios to the exact posterior's metric (paired). Timing: median of 3 calls of the batched
computation for all replicates after a warm-up call, whose extra time is reported as compile time.

    python -m benchmarks.applications.state_estimation [--quick]
"""

import argparse
import functools
import math
import time

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import lax
from scipy.linalg import expm
from scipy.optimize import lsq_linear
from scipy.stats import norm

from benchmarks.common import save, timed
from tiltax import LinearTruncatedMVN, normal_box_log_prob, truncated_normal

OMEGA, ZETA = np.pi, 0.1  # rad/s (0.5 Hz), damping ratio
DT, T = 0.05, 100
SD_P = 1 / norm.ppf(0.95)  # stationary position sd: the prior's 90% band is the travel [-1, 1]
MEAS_SD, MEAS_EVERY = 0.25, 4
RESTITUTION = 0.5  # of the impacts in the misspecified truth
LEVEL = 0.9
NEAR = 0.8  # "near a stop": |smoother mean| > NEAR
EPS, DWELL = 0.1, 3  # joint event: |p_t| >= 1 - EPS for at least DWELL consecutive steps
Z = norm.ppf((1 + LEVEL) / 2)
F32 = jnp.float32


def model(dt=DT):
    """Transition F, noise covariance Q and stationary covariance of the state for steps of `dt`."""
    Ac = np.array([[0.0, 1.0], [-(OMEGA**2), -2 * ZETA * OMEGA]])
    S_inf = np.diag([SD_P**2, (OMEGA * SD_P) ** 2])  # the stationary law has independent p and v
    F = expm(Ac * dt)
    return F, S_inf - F @ S_inf @ F.T, S_inf


F, Q, S_INF = model()
A = np.kron(np.eye(T), [1.0, 0.0])  # selects the positions
H = A[::MEAS_EVERY]
MEASURED = np.arange(T) % MEAS_EVERY == 0


def prior_cov():
    """Covariance of X: Cov(x_t, x_s) = F^(t-s) S_inf for t >= s."""
    powers = [np.eye(2)]
    for _ in range(T - 1):
        powers.append(F @ powers[-1])
    C = np.zeros((2 * T, 2 * T))
    for t in range(T):
        for s in range(t + 1):
            C[2 * t:2 * t + 2, 2 * s:2 * s + 2] = powers[t - s] @ S_INF
            C[2 * s:2 * s + 2, 2 * t:2 * t + 2] = (powers[t - s] @ S_INF).T
    return C


COV0 = prior_cov()
_G = np.linalg.solve(H @ COV0 @ H.T + MEAS_SD**2 * np.eye(len(H)), H @ COV0).T  # smoother gain (shared)
S_POST = COV0 - _G @ H @ COV0
S_POST = 0.5 * (S_POST + S_POST.T)  # the posterior covariance does not depend on the data
SD_POST = np.sqrt(np.diag(S_POST)).reshape(T, 2)
L_POST = np.linalg.cholesky(S_POST)
LAM_Y = np.linalg.inv(A @ S_POST @ A.T)  # precision of the positions, for the MAP in y = A X
GAIN_Y = S_POST @ A.T @ LAM_Y


def smoother_mean(y):
    """Mean of the Gaussian posterior of X given y (the RTS smoother, in batch form; the prior mean is 0)."""
    return y @ _G.T


def dwell(p):
    """Whether |p_t| >= 1 - EPS for at least DWELL consecutive steps (p: (..., T))."""
    near = jnp.abs(p) >= 1 - EPS
    run = near[..., :T - DWELL + 1]
    for k in range(1, DWELL):
        run = run & near[..., k:T - DWELL + 1 + k]
    return run.any(-1)


def from_draws(x, joint=True):
    """Mean, 90% interval and the joint-event probability from draws x (n, T, 2), in float64."""
    q = jnp.quantile(x, jnp.array([(1 - LEVEL) / 2, (1 + LEVEL) / 2], x.dtype), axis=0)
    event = dwell(x[..., 0]).mean() if joint else jnp.nan
    out = dict(mean=x.mean(0), lo=q[0], hi=q[1], event=event, paths=x[:10])
    return jax.tree.map(lambda a: jnp.asarray(a, jnp.float64), out)


def gaussian_summary(key, mean, n, clip):
    """Summary of N(mean, S_POST) (mean (T, 2)), position intervals limited to the rail if `clip`; event from draws."""
    lo, hi = mean - Z * SD_POST, mean + Z * SD_POST
    if clip:
        lo, hi = lo.at[:, 0].max(-1.0), hi.at[:, 0].min(1.0)
    x = mean.reshape(-1).astype(F32) + jax.random.normal(key, (n, 2 * T), F32) @ L_POST.T.astype(F32)
    x = x.reshape(n, T, 2)
    return dict(mean=mean, lo=lo, hi=hi, event=dwell(x[..., 0]).mean().astype(jnp.float64),
                paths=x[:10].astype(jnp.float64))


# Kalman filter and RTS smoother with the stops enforced per step (Simon & Chia 2002; Simon & Simon 2010).

def project(m, P):
    """Projects the mean onto the rail in the P^-1 metric (the covariance is kept)."""
    k = P[:, 0] / P[0, 0]
    return m + k * (jnp.clip(m[0], -1.0, 1.0) - m[0]), P


def truncate(m, P):
    """Moments of N(m, P) truncated to -1 <= p <= 1."""
    s = jnp.sqrt(P[0, 0])
    a, b = (-1.0 - m[0]) / s, (1.0 - m[0]) / s
    log_mass = normal_box_log_prob(a, b)
    pa = jnp.exp(jax.scipy.stats.norm.logpdf(a) - log_mass)
    pb = jnp.exp(jax.scipy.stats.norm.logpdf(b) - log_mass)
    mu = pa - pb
    var = jnp.maximum(1.0 + a * pa - b * pb - mu**2, 1e-12)  # of the standardized position
    k = P[:, 0] / P[0, 0]
    return m + k * s * mu, P + jnp.outer(k, k) * P[0, 0] * (var - 1.0)


def constrained_rts(y, constrain):
    """Smoothed means and covariances (T, 2), (T, 2, 2) of the filter that applies `constrain` at every step."""
    obs = jnp.zeros(T).at[::MEAS_EVERY].set(y)

    def step(carry, inp):
        m, P = carry  # predicted
        yt, measured = inp
        k = P[:, 0] / (P[0, 0] + MEAS_SD**2)
        mf = jnp.where(measured, m + k * (yt - m[0]), m)
        Pf = jnp.where(measured, P - jnp.outer(k, P[0]), P)
        mf, Pf = constrain(mf, Pf)
        return (F @ mf, F @ Pf @ F.T + Q), (mf, Pf, m, P)

    _, (mf, Pf, mp, Pp) = lax.scan(step, (jnp.zeros(2), jnp.asarray(S_INF)), (obs, jnp.asarray(MEASURED)))

    def back(carry, inp):
        ms, Ps = carry
        mf_t, Pf_t, mp_next, Pp_next = inp
        J = jnp.linalg.solve(Pp_next, F @ Pf_t).T
        ms, Ps = mf_t + J @ (ms - mp_next), Pf_t + J @ (Ps - Pp_next) @ J.T
        return (ms, Ps), (ms, Ps)

    _, (ms, Ps) = lax.scan(back, (mf[-1], Pf[-1]), (mf[:-1], Pf[:-1], mp[1:], Pp[1:]), reverse=True)
    return jnp.concatenate([ms, mf[-1:]]), jnp.concatenate([Ps, Pf[-1:]])


def truncated_draws(key, m, P, n):
    """n draws per step from N(m_t, P_t) truncated to the rail, independent over time: (n, T, 2) in float32."""
    k1, k2 = jax.random.split(key)
    m, P = m.astype(F32), P.astype(F32)
    s = jnp.sqrt(P[:, 0, 0])
    p = m[:, 0] + s * truncated_normal(k1, (-1.0 - m[:, 0]) / s, (1.0 - m[:, 0]) / s, shape=(n, T))
    r = P[:, 0, 1] / P[:, 0, 0]
    v = m[:, 1] + r * (p - m[:, 0]) + jnp.sqrt(P[:, 1, 1] - r * P[:, 0, 1]) * jax.random.normal(k2, (n, T), F32)
    return jnp.stack([p, v], -1)


# Constrained MAP (full-information MHE) by a primal-dual active-set method (Hintermueller, Ito & Kunisch 2003).

def map_estimate(m, iters=30):
    """argmin (x - m)^T S^-1 (x - m) s.t. -1 <= A x <= 1, solved in y = A x; returns x and the KKT violation."""
    mu = A @ m
    c, scale = LAM_Y @ mu, np.diag(LAM_Y)  # objective y^T LAM y / 2 - c^T y

    def body(_, carry):
        y, lam = carry
        upper, lower = lam / scale + y - 1.0 > 0, lam / scale + y + 1.0 < 0
        active = upper | lower
        M = jnp.where(active[:, None], jnp.eye(T), LAM_Y)
        y = jnp.linalg.solve(M, jnp.where(active, jnp.where(upper, 1.0, -1.0), c))
        return y, jnp.where(active, c - LAM_Y @ y, 0.0)

    y, lam = lax.fori_loop(0, iters, body, (mu, jnp.zeros(T)))
    kkt = jnp.max(jnp.concatenate([jnp.abs(y) - 1.0, jnp.where(y > 0, -lam, lam),
                                   jnp.abs(jnp.where(lam == 0, LAM_Y @ y - c, 0.0))]))
    return m + GAIN_Y @ (y - mu), kkt


def map_bvls(y):
    """The same MAP from SciPy's bounded-variable least squares (prior whitened by its Cholesky factor), as a check."""
    W = np.linalg.inv(np.linalg.cholesky(COV0))
    lb = np.where(np.arange(2 * T) % 2 == 0, -1.0, -np.inf)
    return lsq_linear(np.vstack([W, H / MEAS_SD]), np.r_[np.zeros(2 * T), y / MEAS_SD], (lb, -lb), method="bvls",
                      tol=1e-12).x


# Fully adapted auxiliary particle filter + backward simulation, in float32.

def particle_smoother(y, key, n):
    """n trajectories (n, T, 2) by backward simulation from n filter particles, for the constrained model."""
    F_, Q_, S0 = (jnp.asarray(a, F32) for a in (F, Q, S_INF))
    obs, measured = jnp.zeros(T, F32).at[::MEAS_EVERY].set(y.astype(F32)), jnp.asarray(MEASURED)

    def condition(mu, C, yt, h):
        # N(mu_i, C) given the measurement (if any); the gain is shared. Also returns each particle's log evidence.
        s = C[0, 0] + MEAS_SD**2
        k = C[:, 0] / s
        loglik = -0.5 * (yt - mu[:, 0]) ** 2 / s
        return (jnp.where(h, mu + (yt - mu[:, :1]) * k, mu), jnp.where(h, C - jnp.outer(k, C[0]), C),
                jnp.where(h, loglik, 0.0))

    def rail(mu, C):
        s = jnp.sqrt(C[0, 0])
        return (-1.0 - mu[:, 0]) / s, (1.0 - mu[:, 0]) / s

    def propose(key, mu, C):
        # Draws from N(mu_i, C) truncated to the rail.
        k1, k2 = jax.random.split(key)
        p = mu[:, 0] + jnp.sqrt(C[0, 0]) * truncated_normal(k1, *rail(mu, C))
        r = C[0, 1] / C[0, 0]
        v = mu[:, 1] + r * (p - mu[:, 0]) + jnp.sqrt(C[1, 1] - r * C[0, 1]) * jax.random.normal(k2, p.shape, F32)
        return jnp.stack([p, v], -1)

    def cdf(logw):
        c = jnp.cumsum(jnp.exp(logw - jnp.max(logw, -1, keepdims=True)), -1)
        return c / c[..., -1:]

    def step(x, inp):
        key, yt, h = inp
        mu, C, loglik = condition(x @ F_.T, Q_, yt, h)
        logw = loglik + normal_box_log_prob(*rail(mu, C))  # p(y_t, p_t on the rail | x_{t-1}): resample, then propagate
        ka, kp = jax.random.split(key)
        u = (jax.random.uniform(ka, (), F32) + jnp.arange(n, dtype=F32)) / n  # systematic resampling
        x = propose(kp, mu[jnp.minimum(jnp.searchsorted(cdf(logw), u), n - 1)], C)
        return x, x

    k0, kf, kb = jax.random.split(key, 3)
    mu0, C0, _ = condition(jnp.zeros((n, 2), F32), S0, obs[0], measured[0])
    x0 = propose(k0, mu0, C0)
    _, xs = lax.scan(step, x0, (jax.random.split(kf, T - 1), obs[1:], measured[1:]))
    xs = jnp.concatenate([x0[None], xs])  # (T, n, 2), equally weighted filter particles
    L_inv = jnp.linalg.inv(jnp.linalg.cholesky(Q_))

    def back(x_next, inp):
        key, x_t = inp
        r = (x_next[:, None, :] - (x_t @ F_.T)[None]) @ L_inv.T  # (trajectories, particles, 2)
        u = jax.random.uniform(key, (n, 1), F32)  # one index per trajectory, by inverting its row's cdf
        x = x_t[jnp.minimum(jnp.sum(cdf(-0.5 * jnp.sum(r**2, -1)) < u, -1), n - 1)]
        return x, x

    _, traj = lax.scan(back, xs[-1], (jax.random.split(kb, T - 1), xs[:-1]), reverse=True)
    return jnp.concatenate([traj, xs[-1:]]).transpose(1, 0, 2)


@functools.cache
def particle_method(n):
    def run(y, keys):  # chunks of replicates bound the memory of the backward pass, (chunk, n, n)
        return lax.map(lambda a: from_draws(particle_smoother(a[0], a[1], n)), (y, keys),
                       batch_size=max(1, 2**26 // n**2))
    return jax.jit(run)


def methods(n, batch_size):
    """Each method maps (y, key) of one replicate to its summary; jit(vmap) is applied by the caller."""
    def smoother(y, key):
        return gaussian_summary(key, smoother_mean(y).reshape(T, 2), n, clip=False)

    def projection(y, key):
        ms, Ps = constrained_rts(y, project)
        ms, _ = jax.vmap(project)(ms, Ps)
        sd = jnp.sqrt(jnp.diagonal(Ps, 0, 1, 2))
        return dict(mean=ms, lo=(ms - Z * sd).at[:, 0].max(-1.0), hi=(ms + Z * sd).at[:, 0].min(1.0), event=jnp.nan,
                    paths=jnp.zeros((10, T, 2)))

    def truncation(y, key):
        ms, Ps = constrained_rts(y, truncate)
        out = from_draws(truncated_draws(key, ms, Ps, n), joint=False)
        return dict(out, mean=jax.vmap(truncate)(ms, Ps)[0])

    def mhe(y, key):
        x, kkt = map_estimate(smoother_mean(y))
        return dict(gaussian_summary(key, x.reshape(T, 2), n, clip=True), kkt=kkt)

    def exact(y, key):
        t = LinearTruncatedMVN.create(smoother_mean(y), S_POST, A, -np.ones(T), np.ones(T))
        x, info = t.astype(F32).sample(key, n, batch_size=batch_size, return_info=True)
        return dict(from_draws(x.reshape(n, T, 2)), accepted=info["num_accepted"], acceptance=info["acceptance_rate"])

    return {"Kalman smoother": smoother, "projection": projection, "truncation": truncation, "MAP / MHE": mhe,
            "exact (tiltax)": exact}


def bench(f, *args, reps=3):
    """Median wall time of `reps` calls after a warm-up call, the warm-up's extra time (compilation), the output."""
    first, out = timed(lambda: f(*args))
    wall = float(np.median([timed(lambda: f(*args))[0] for _ in range(reps)]))
    return wall, first - wall, jax.tree.map(np.asarray, out)


def particles_for(budget, y, keys, start=64, cap=2**14):
    """The fewest particles (a multiple of 64, from `start`) whose smoother takes at least `budget` s; its bench."""
    n, res = start, bench(particle_method(start), y, keys)
    while res[0] < budget and n < cap:  # the cost is dominated by the backward pass, ~ n^2
        n = min(cap, max(n + 64, 64 * math.ceil(n * min(math.sqrt(1.1 * budget / res[0]), 4.0) / 64)))
        res = bench(particle_method(n), y, keys)
    return n, res


# Truth: the constrained prior (well-specified) or a physical simulation with impacts (misspecified).

def truth_constrained(key, replicates):
    t = LinearTruncatedMVN.create(np.zeros(2 * T), COV0, A, -np.ones(T), np.ones(T))
    x, info = t.sample(key, replicates, return_info=True)
    return np.asarray(x).reshape(replicates, T, 2), float(info["acceptance_rate"])


def truth_impacts(rng, replicates, substeps=20, burn_in=200):
    """The free oscillator between the stops, with partially elastic impacts; started after a burn-in of 10 s."""
    Fs, Qs, _ = model(DT / substeps)
    Ls = np.linalg.cholesky(Qs)
    x, out = np.zeros((replicates, 2)), []
    for step in range(burn_in + T):
        for _ in range(substeps):
            x = x @ Fs.T + rng.standard_normal((replicates, 2)) @ Ls.T
            hit = np.abs(x[:, 0]) > 1.0
            x[hit, 0] = np.sign(x[hit, 0]) * (1.0 - RESTITUTION * (np.abs(x[hit, 0]) - 1.0))
            x[hit, 1] *= -RESTITUTION
        if step >= burn_in:
            out.append(x.copy())
    return np.stack(out, 1)


# Metrics with a cluster bootstrap over replicates.

HEADLINE = ["rmse_p_near", "cov_p_near", "rmse_v_near", "cov_v_near", "brier", "calibration"]


def per_replicate(out, truth, near, ref):
    """Per-replicate numerators and denominators of each metric."""
    err, inside = out["mean"] - truth, (truth >= out["lo"]) & (truth <= out["hi"])
    dev, width = out["mean"] - ref["mean"], out["hi"] - out["lo"]
    ones, nn = np.ones_like(near, float), near.astype(float)
    stats = {}
    for j, c in enumerate("pv"):
        for suffix, w in [("", ones), ("_near", nn)]:
            stats[f"rmse_{c}{suffix}"] = (np.sum(w * err[..., j] ** 2, 1), w.sum(1))
            stats[f"cov_{c}{suffix}"] = (np.sum(w * inside[..., j], 1), w.sum(1))
            stats[f"width_{c}{suffix}"] = (np.sum(w * width[..., j], 1), w.sum(1))
        stats[f"dev_{c}_near"] = (np.sum(nn * dev[..., j] ** 2, 1), nn.sum(1))
    event, single = np.asarray(dwell(truth[..., 0]), float), np.ones(len(near))
    stats["brier"] = ((out["event"] - event) ** 2, single)
    stats["calibration"] = (out["event"] - event, single)
    stats["dev_event"] = (np.abs(out["event"] - ref["event"]), single)
    stats["violations"] = (np.sum(np.abs(out["mean"][..., 0]) > 1.0, 1), ones.sum(1))
    return stats


def bootstrap(stats, ref_stats, weights):
    """Each metric with its 95% cluster-bootstrap interval, and for the headline metrics the ratio to the exact
    posterior's metric with a paired interval (same resampled replicates)."""
    def value(num, den, k, w=None):
        r = num.sum() / den.sum() if w is None else (w @ num) / (w @ den)
        return np.sqrt(r) if k.startswith(("rmse", "dev_p", "dev_v")) else r

    rec = {}
    for k, (num, den) in stats.items():
        rec[k] = float(value(num, den, k))
        boot = value(num, den, k, weights)
        rec[k + "_ci"] = np.percentile(boot, [2.5, 97.5]).tolist() if np.isfinite(rec[k]) else [math.nan] * 2
        if k in HEADLINE and k != "calibration" and np.isfinite(rec[k]):
            ref = value(*ref_stats[k], k, weights)
            rec[k + "_vs_exact"] = rec[k] / float(value(*ref_stats[k], k))
            rec[k + "_vs_exact_ci"] = np.percentile(boot / ref, [2.5, 97.5]).tolist()
    return rec


def fmt(rec, k):
    v, (lo, hi) = rec[k], rec[k + "_ci"]
    return f"{'-':>21s}" if not np.isfinite(v) else f"{v:6.3f} [{lo:6.3f},{hi:6.3f}]"


def run(replicates, n):
    batch_size = 2 * n  # proposals per round; acceptance rates are above 0.5 here, so mostly one round
    keys = jax.random.split(jax.random.key(2), replicates)
    weights = np.random.default_rng(9).multinomial(replicates, np.full(replicates, 1 / replicates), size=2000)
    x_wellspec, truth_acceptance = truth_constrained(jax.random.key(0), replicates)
    cases = {"well-specified": x_wellspec, "impacts": truth_impacts(np.random.default_rng(1), replicates)}
    fns = {name: jax.jit(jax.vmap(f)) for name, f in methods(n, batch_size).items()}
    records, timing, extra, sizes = [], {}, {}, None
    for case, truth in cases.items():
        y = truth[:, ::MEAS_EVERY, 0] + MEAS_SD * np.random.default_rng(3).standard_normal((replicates, len(H)))
        outs = {}
        for name, f in fns.items():
            wall, compile_time, outs[name] = bench(f, y, keys)
            timing.setdefault(name, []).append((wall, compile_time))
        if sizes is None:  # particles chosen on the first case against tiltax's time there, kept for the second
            budgets = {f"particle smoother ({k} time)": f * timing["exact (tiltax)"][0][0] for k, f in [("equal", 1),
                                                                                                    ("8x", 8)]}
            sizes = {}
            for name, budget in budgets.items():
                sizes[name], res = particles_for(budget, y, keys, start=max([64, *sizes.values()]))
                timing[name], outs[name] = [res[:2]], res[2]
        else:
            for name, N in sizes.items():
                wall, compile_time, outs[name] = bench(particle_method(N), y, keys)
                timing[name].append((wall, compile_time))

        ex = outs["exact (tiltax)"]
        near = np.abs(smoother_mean(y).reshape(replicates, T, 2)[..., 0]) > NEAR  # selected on the data
        base = dict(case=case, replicates=replicates, draws=n, fraction_near=float(near.mean()),
                    event_rate=float(np.mean(dwell(truth[..., 0]))))
        print(f"\n{case}: {base}\n{'':31s}" + "".join(f"{k:>23s}" for k in HEADLINE))
        ref_stats = per_replicate(ex, truth, near, ex)
        for name in ["Kalman smoother", "projection", "truncation", "MAP / MHE", "particle smoother (equal time)",
                     "particle smoother (8x time)", "exact (tiltax)"]:
            rec = dict(base, method=name, **bootstrap(per_replicate(outs[name], truth, near, ex), ref_stats, weights))
            records.append(rec)
            print(f"{name:31s}" + "  ".join(fmt(rec, k) for k in HEADLINE))
            print(f"{'':31s}" + "  ".join(f"{k} {rec[k]:.3f}" for k in [
                "rmse_p", "cov_p", "rmse_v", "cov_v", "width_p_near", "width_v_near", "dev_p_near", "dev_v_near",
                "dev_event", "violations"]), flush=True)
        rts, _ = constrained_rts(jnp.asarray(y[0]), lambda m, P: (m, P))
        checks = dict(case=case, method="checks", mhe_kkt=float(np.max(outs["MAP / MHE"]["kkt"])),
                      mhe_vs_bvls=max(float(np.max(np.abs(map_bvls(y[r]) - outs["MAP / MHE"]["mean"][r].reshape(-1))))
                                      for r in range(3)),
                      rts_vs_batch=float(np.max(np.abs(np.asarray(rts).reshape(-1) - smoother_mean(y[0])))),
                      min_acceptance=float(np.min(ex["acceptance"])), all_accepted=bool(np.all(ex["accepted"] == n)))
        records.append(checks)
        print(checks)

        r = int(np.argmax(near.sum(1)))  # the replicate with the most data-selected times near a stop
        extra[case] = dict(replicate=r, truth=truth[r].tolist(), y=y[r].tolist(), near=near[r].tolist(),
                           methods={k: dict(mean=v["mean"][r].tolist(), lo=v["lo"][r].tolist(),
                                            hi=v["hi"][r].tolist(), event=float(v["event"][r]))
                                    for k, v in outs.items()},
                           paths={k: outs[k]["paths"][r].tolist()
                                  for k in ["exact (tiltax)", "particle smoother (equal time)"]})

    print()
    for name, ts in timing.items():  # compiled on the first case; the wall time is the median over both cases
        rec = dict(case="timing", method=name, replicates=replicates, draws=n,
                   wall=float(np.median([t[0] for t in ts])), compile=float(ts[0][1]))
        if name in sizes:
            rec.update(particles=sizes[name], draws=sizes[name], budget=budgets[name])
        records.append(rec)
        print(rec)
    records.append(dict(case="timing", method="truth", truth_acceptance=truth_acceptance, d=2 * T, m=T))

    # The original NumPy sampler on one replicate (box form via a square completion of A), for scale.
    from minimax_tilting_sampler import TruncatedMVN as Reference

    A_sq = np.vstack([A, np.kron(np.eye(T), [0.0, 1.0])])
    m0 = smoother_mean(cases["well-specified"][0, ::MEAS_EVERY, 0])
    t0 = time.perf_counter()
    Reference(A_sq @ m0, A_sq @ S_POST @ A_sq.T, np.r_[-np.ones(T), np.full(T, -np.inf)],
              np.r_[np.ones(T), np.full(T, np.inf)], seed=0).sample(n)
    records.append(dict(case="timing", method="original-one-replicate", time=time.perf_counter() - t0, draws=n))
    print(records[-1])
    extra.update(t=(np.arange(T) * DT).tolist(), t_meas=(np.arange(T)[::MEAS_EVERY] * DT).tolist())
    return records, extra


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="32 replicates and 1000 draws (CPU, ~3 min)")
    parser.add_argument("--replicates", type=int, default=None, help="default 512 (32 with --quick)")
    args = parser.parse_args()
    replicates = args.replicates or (32 if args.quick else 512)
    records, extra = run(replicates, 1000 if args.quick else 2000)
    save("app_state_estimation", records, quick=args.quick, extra=extra)
