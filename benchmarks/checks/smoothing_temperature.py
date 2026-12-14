# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Paul Brunzema
"""The smoothing temperature of the polytope bound in the rare-event limit: the a posteriori loss bound of the
smoothed minimax bound against the exact one, and a temperature scaled to keep that loss below eps.

For the smoothed saddle point (z*, mu*) at temperature tau, with M_tau = psi_tau(z*, mu*) the bound that tiltax uses
and M_0 = inf_mu sup_z psi_0(z; mu) the minimax bound with the exact endpoints:

    L_tau = min_mu psi_0(z*; mu) <= M_0 <= M_tau,
    M_tau - L_tau <= sum_k [delta_lo_k s_lo_k + delta_up_k s_up_k]          (B1: concavity of log Z)
                  <  sum_k [delta_lo_k / eta_lo_k + delta_up_k / eta_up_k]  (B2: Var T > 0)
                  <= tau sum_k [log J_lo_k / eta_lo_k + log J_up_k / eta_up_k] = tau S   (B3)

with delta the gap between exact and smoothed endpoint, s = phi(endpoint) / Z the derivative of log Z in it, and eta
the distance of z*_k from the exact endpoint, all at (z*, mu_hat), mu_hat = argmin_mu psi_0(z*; mu) (one convex
problem per coordinate). The scaled temperature is tau = eps / S, iterated from the default 0.01 until tau S <= eps.

The polytope is the vertex family of benchmarks/checks/rare_event_efficiency.py (d = 10, m = 20, 10 active rows),
at its gammas (P from 1e-2 to 1e-300) and log P (2^21 QMC points) from benchmarks/results/rare_event_efficiency.json.
The solves use tiltax's internal psi and Newton solver with the library's continuation in steps of at most 2.5x.

    JAX_PLATFORMS=cpu uv run --group bench python -m benchmarks.checks.smoothing_temperature
    # writes benchmarks/results/smoothing_temperature.json (about a minute on a laptop CPU)
    # a subset of the targets (-log10 P), for a quick check: ... smoothing_temperature 2,300
"""

import math
import sys
import warnings

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import scipy.special as sp

from benchmarks.checks.rare_event_efficiency import MEAN, SIGMA, vertex_rows
from benchmarks.common import load, save
from tiltax import PolytopeTruncatedMVN
from tiltax._polytope import _endpoints, _mean_path, _psi
from tiltax._tilting import solve_saddle
from tiltax._univariate import normal_box_log_prob

EPS = 0.01  # target loss in log alpha
TAU_DEFAULT = 0.01
TAU_START = 0.05
TAU_FLOOR = 1e-7  # the reference continuation goes down to this
TOL, MAX_ITER = 1e-10, 100
N_RED = 2**20  # QMC points for P of the reduced (active rows only) polytope


def schedule(tau_from, tau_to):
    """Geometric steps of at most 2.5x from tau_from down to tau_to (the library's continuation rule), excluding
    tau_from."""
    if tau_to >= tau_from:
        return []
    steps = math.ceil(math.log(tau_from / tau_to) / math.log(2.5))
    return [tau_from * (tau_to / tau_from) ** (i / steps) for i in range(1, steps + 1)]


def make(A, lower):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PolytopeTruncatedMVN.create(MEAN, SIGMA, A, lower, np.full(len(lower), np.inf), smoothing=TAU_START,
                                           pilot=0)


@jax.jit
def _solve(y0, tau, pieces):
    d = pieces[1].shape[0]
    psi = lambda y: _psi(y, *pieces, tau)
    return solve_saddle(psi, y0, TOL, MAX_ITER, admissible=lambda y: jnp.isfinite(psi(y)), split=d - 1)


_psi_jit = jax.jit(_psi)
_psi0_jit = jax.jit(lambda y, *pieces: _psi(y, *pieces, None))


class Problem:
    """The pieces of one polytope in the walk's whitened coordinates, and jitted solves of the smoothed saddle."""

    def __init__(self, t):
        self.t = t
        self.pieces = (t.lower_coef, t.lower_offset, t.upper_coef, t.upper_offset)
        self.d = t.lower_offset.shape[0]
        pieces = self.pieces
        self.solve = lambda y0, tau: _solve(y0, tau, pieces)
        self.psi = lambda y, tau: _psi_jit(y, *pieces, tau)
        self.psi0 = lambda y: _psi0_jit(y, *pieces)
        d = self.d
        z0 = _mean_path(*pieces)
        self.y_start = jnp.concatenate([z0[: d - 1], jnp.zeros(d - 1)])

    def continuation(self, taus, y0=None):
        """Solves at each tau in turn from y0 (default: the library's start, at TAU_START first); returns a list of
        (tau, y, converged, steps, M_tau), stopping at the first failure."""
        y = self.y_start if y0 is None else y0
        out = []
        for tau in taus:
            y_new, ok, steps = self.solve(y, tau)
            ok = bool(ok)
            out.append(dict(tau=tau, y=y_new, converged=ok, steps=int(steps), M=float(self.psi(y_new, tau))))
            if not ok:
                break
            y = y_new
        return out

    def certificate(self, y, tau):
        """The lower bound L_tau = min_mu psi_0(z*; mu) on M_0 and the bounds B1, B2, B3 on M_tau - L_tau, at the
        smoothed saddle point y = (z*_{<d}, mu*_{<d})."""
        d = self.d
        z = jnp.concatenate([y[: d - 1], jnp.zeros(1)])
        lo, up = (np.asarray(v) for v in _endpoints(*self.pieces, z, None))
        lo_t, up_t = (np.asarray(v) for v in _endpoints(*self.pieces, z, tau))
        zk = np.asarray(z)
        inside = bool(np.all((lo[: d - 1] < zk[: d - 1]) & (zk[: d - 1] < up[: d - 1])))
        n_lo = np.asarray(jnp.sum(jnp.isfinite(self.pieces[1]), axis=1))
        n_up = np.asarray(jnp.sum(jnp.isfinite(self.pieces[3]), axis=1))
        res = dict(inside=inside, J_lo=n_lo.tolist(), J_up=n_up.tolist())
        if not inside:
            return dict(res, L=-math.inf)
        mu = self.exact_tilt(lo[: d - 1], up[: d - 1], zk[: d - 1])
        mu_full = np.r_[mu, 0.0]
        y_hat = jnp.asarray(np.r_[zk[: d - 1], mu])
        L = float(self.psi0(y_hat))
        psi_tau_hat = float(self.psi(y_hat, tau))
        a, b = lo - mu_full, up - mu_full
        log_z = np.asarray(normal_box_log_prob(jnp.asarray(a), jnp.asarray(b)))
        with np.errstate(over="ignore", invalid="ignore"):
            s_lo = np.where(np.isfinite(a), np.exp(-0.5 * a**2 - 0.5 * math.log(2 * math.pi) - log_z), 0.0)
            s_up = np.where(np.isfinite(b), np.exp(-0.5 * b**2 - 0.5 * math.log(2 * math.pi) - log_z), 0.0)
        mean_t = s_lo - s_up  # E[T_k] on the exact tilted interval: z_k - mu_hat_k for k < d
        eta_lo = np.where(np.isfinite(a), mean_t - np.where(np.isfinite(a), a, 0.0), np.inf)
        eta_up = np.where(np.isfinite(b), np.where(np.isfinite(b), b, 0.0) - mean_t, np.inf)
        d_lo = np.where(np.isfinite(lo), lo - np.where(np.isfinite(lo_t), lo_t, 0.0), 0.0)
        d_up = np.where(np.isfinite(up), np.where(np.isfinite(up_t), up_t, 0.0) - up, 0.0)
        log_j = lambda n: np.log(np.maximum(n, 1))
        B1 = float(np.sum(d_lo * s_lo + d_up * s_up))
        B2 = float(np.sum(d_lo / eta_lo + d_up / eta_up))
        S = float(np.sum(log_j(n_lo) / eta_lo + log_j(n_up) / eta_up))
        return dict(res, L=L, psi_tau_at_mu_hat=psi_tau_hat, B1=B1, B2=B2, S=S, B3=tau * S,
                    delta_lo=d_lo.tolist(), delta_up=d_up.tolist(), s_lo=s_lo.tolist(), s_up=s_up.tolist(),
                    eta_lo=eta_lo.tolist(), eta_up=eta_up.tolist(), endpoint_lo=lo.tolist(),
                    tilted_lo=a.tolist(), z=zk.tolist(), mu_hat=mu_full.tolist())

    @staticmethod
    def exact_tilt(lo, up, z):
        """mu_hat_k = argmin_mu log Z(lo_k - mu, up_k - mu) + mu^2 / 2 - mu z_k, i.e. the mu at which the mean of
        N(mu, 1) truncated to [lo_k, up_k] is z_k (increasing in mu), by bisection on the derivative."""
        return np.asarray(_exact_tilt(jnp.asarray(lo), jnp.asarray(up), jnp.asarray(z)))


@jax.jit
def _exact_tilt(lo, up, z):
    def deriv(mu):
        return mu - z + jax.grad(lambda m: jnp.sum(normal_box_log_prob(lo - m, up - m)))(mu)

    width = 10.0 + 4.0 / jnp.minimum(z - lo, up - z)

    def widen(_, c):
        left, right, w = c
        bad_l, bad_r = deriv(left) > 0, deriv(right) < 0
        return jnp.where(bad_l, left - w, left), jnp.where(bad_r, right + w, right), 2.0 * w

    left, right, _ = jax.lax.fori_loop(0, 40, widen, (z - width, z + width, width))

    def bisect(_, c):
        left, right = c
        mid = 0.5 * (left + right)
        pos = deriv(mid) > 0
        return jnp.where(pos, left, mid), jnp.where(pos, mid, right)

    left, right = jax.lax.fori_loop(0, 300, bisect, (left, right))
    return 0.5 * (left + right)


def check_mills():
    """The inequalities behind B2 on a grid: phi(a) / Z(a, b) * (E T - a) < 1 and phi(b) / Z(a, b) * (b - E T) < 1,
    and Birnbaum's h(a) < (a + sqrt(a^2 + 4)) / 2 for the one-sided case."""
    a = np.linspace(-30, 60, 901)
    worst = []
    for w in [1e-3, 0.1, 1.0, 5.0, np.inf]:
        b = a + w
        np.seterr(over="ignore")
        log_z = np.asarray(normal_box_log_prob(jnp.asarray(a), jnp.asarray(b)))
        s_a = np.exp(-0.5 * a**2 - 0.5 * math.log(2 * math.pi) - log_z)
        s_b = np.where(np.isfinite(b), np.exp(-0.5 * np.where(np.isfinite(b), b, 0) ** 2
                                                  - 0.5 * math.log(2 * math.pi) - log_z), 0.0)
        mean = s_a - s_b
        worst.append(dict(width=float(w), max_lo=float(np.max(s_a * (mean - a))),
                          max_up=float(np.max(np.where(np.isfinite(b), s_b * (np.where(np.isfinite(b), b, 0) - mean),
                                                       0.0)))))
    h = np.exp(-0.5 * a**2 - 0.5 * math.log(2 * math.pi) - sp.log_ndtr(-a))
    birnbaum = float(np.max(h - 0.5 * (a + np.sqrt(a**2 + 4))))
    return dict(products=worst, birnbaum_max_excess=birnbaum)


def cold_starts(targets=(2, 100, 300), taus=(0.05, 0.01, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7)):
    """The Newton trade-off: one solve at each tau from the library's start, without the continuation."""
    A, b = vertex_rows()
    prev = {r["target"]: r for r in load("rare_event_efficiency")["records"]
            if r["family"] == "polytope (vertex)" and r["variant"] == "default basis"}
    out = []
    for target in targets:
        g = prev[target]["gamma"]
        prob = Problem(make(A, g * b))
        for tau in taus:
            y, ok, steps = prob.solve(prob.y_start, tau)
            out.append(dict(gamma=g, target=target, tau=tau, converged=bool(ok), steps=int(steps),
                            M=float(prob.psi(y, tau))))
            print(f"cold start gamma={g:7.3f} tau={tau:.0e} converged={bool(ok)} steps={int(steps)}", flush=True)
    return out


def convexity_trade_off(dims=(20, 40), taus=(0.05, 0.01, 1e-3, 1e-4, 1e-5, 1e-6)):
    """The Newton trade-off where pieces nearly tie at the saddle point: convexity with bounds on a hat basis
    (benchmarks/checks/polytope_acceptance.py). For each tau, one solve from the library's start (cold) and the
    continuation from 0.05 in steps of at most 2.5x, with the loss bound at the continued solution."""
    from benchmarks.checks.polytope_acceptance import convex_hat_posterior

    out = []
    for d in dims:
        loc, cov, A, lower, upper = convex_hat_posterior(d)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t = PolytopeTruncatedMVN.create(loc, cov, A, lower, upper, smoothing=TAU_START, pilot=0)
        prob = Problem(t)
        for tau in taus:
            y, ok, steps = prob.solve(prob.y_start, tau)
            cont = prob.continuation([TAU_START] + schedule(TAU_START, tau))
            last = cont[-1]
            c = prob.certificate(last["y"], last["tau"]) if last["converged"] else {}
            rec = dict(d=d, tau=tau, cold_converged=bool(ok), cold_steps=int(steps), cold_M=float(prob.psi(y, tau)),
                       cont_converged=bool(last["converged"]),
                       cont_solves=len(cont), cont_steps=sum(p["steps"] for p in cont), cont_M=last["M"],
                       inside=c.get("inside"), B1=c.get("B1"), S=c.get("S"), certificate=last["M"] - c["L"]
                       if c.get("inside") else None)
            out.append(rec)
            print(f"convexity d={d} tau={tau:.0e}: cold converged={rec['cold_converged']} steps={rec['cold_steps']} | "
                  f"continuation converged={rec['cont_converged']} solves={rec['cont_solves']} "
                  f"steps={rec['cont_steps']}"
                  f" M={rec['cont_M']:.4f} B1={rec['B1']} S={rec['S']}", flush=True)
    return out


def run():
    A, b = vertex_rows()
    prev = [r for r in load("rare_event_efficiency")["records"]
            if r["family"] == "polytope (vertex)" and r["variant"] == "default basis"]
    records = []
    if len(sys.argv) > 1:  # a subset of the targets, for a quick check
        prev = [r for r in prev if r["target"] in {int(v) for v in sys.argv[1].split(",")}]
    for r in prev:
        g, log_p = r["gamma"], r["log_p"]
        prob = Problem(make(A, g * b))
        # the library's default: 0.05 -> 0.01, and the study's 0.001
        default = prob.continuation([TAU_START] + schedule(TAU_START, TAU_DEFAULT))
        fine = prob.continuation(schedule(TAU_DEFAULT, 1e-3), default[-1]["y"]) if default[-1]["converged"] else []
        # the reference: continue down to TAU_FLOOR; M_0 <= every M_tau, and M_0 >= every L_tau
        ref_path = prob.continuation(schedule(1e-3, TAU_FLOOR), fine[-1]["y"]) if fine and fine[-1]["converged"] \
            else []
        path = default + fine + ref_path
        conv = [p for p in path if p["converged"]]
        M_upper = min(p["M"] for p in conv)
        certs = {p["tau"]: prob.certificate(p["y"], p["tau"]) for p in conv}
        L_best = max(c["L"] for c in certs.values())
        # the scaled temperature: tau = EPS / S at the current solution, continued until tau S <= EPS
        cur = default[-1]
        scaled_iters = []
        for _ in range(6):
            c = prob.certificate(cur["y"], cur["tau"])
            scaled_iters.append(dict(tau=cur["tau"], S=c.get("S"), tauS=cur["tau"] * c.get("S", math.inf),
                                     steps=cur["steps"]))
            if c["inside"] and cur["tau"] * c["S"] <= EPS:
                break
            tau_new = EPS / c["S"] if c["inside"] else cur["tau"] / 2.5
            stage = prob.continuation(schedule(cur["tau"], tau_new), cur["y"])
            if not stage[-1]["converged"]:
                break
            cur = stage[-1]
            cur["total_steps"] = sum(p["steps"] for p in stage)
            scaled_iters[-1]["continuation_solves"] = len(stage)
            scaled_iters[-1]["continuation_steps"] = cur["total_steps"]
        scaled = cur
        scaled_cert = prob.certificate(scaled["y"], scaled["tau"])

        def summary(p):
            c = certs.get(p["tau"]) or prob.certificate(p["y"], p["tau"])
            out = dict(tau=p["tau"], converged=p["converged"], steps=p["steps"], M=p["M"],
                       alpha=math.exp(log_p - p["M"]),
                       loss_upper=p["M"] - L_best, loss_lower=p["M"] - M_upper, certificate=p["M"] - c["L"])
            out.update({k: c[k] for k in ("inside", "B1", "B2", "B3", "S") if k in c})
            return out

        at = {round(p["tau"], 12): p for p in conv}
        rec = dict(gamma=g, log_p=log_p, neg_log10_p=-log_p / math.log(10), log_bound_study=r["log_bound"],
                   M0_lower=L_best, M0_upper=M_upper, alpha0_upper=math.exp(log_p - L_best),
                   alpha0_lower=math.exp(log_p - M_upper),
                   tau_min_converged=min(p["tau"] for p in conv), path=[summary(p) for p in path],
                   default=summary(default[-1]), tau_001=summary(at[round(1e-3, 12)]) if round(1e-3, 12) in at
                   else None, scaled=dict(summary(scaled), iterations=scaled_iters,
                                          J_lo=scaled_cert["J_lo"], J_up=scaled_cert["J_up"],
                                          eta_lo=scaled_cert.get("eta_lo"), s_lo=scaled_cert.get("s_lo"),
                                          tilted_lo=scaled_cert.get("tilted_lo"),
                                          endpoint_lo=scaled_cert.get("endpoint_lo")))
        # the reduced polytope (active rows only), as in the study's comparison
        red = make(A[:10], g * b[:10])
        red_lp, _ = red.log_normalizer(jax.random.key(7), N_RED)
        rec["reduced"] = dict(log_p=float(red_lp), M=float(red.log_bound),
                              alpha=math.exp(float(red_lp) - float(red.log_bound)))
        records.append(rec)
        d, s = rec["default"], rec["scaled"]
        print(f"gamma={g:7.3f} -log10P={rec['neg_log10_p']:6.1f} | M0 in [{L_best:.5f}, {M_upper:.5f}] "
              f"alpha0 in [{rec['alpha0_lower']:.4f}, {rec['alpha0_upper']:.4f}] | "
              f"tau=0.01: loss<={d['loss_upper']:.4f}"
              f" B1={d.get('B1', float('nan')):.4f} B3={d.get('B3', float('nan')):.4f} alpha={d['alpha']:.4f} | "
              f"tau=1e-3: alpha={rec['tau_001']['alpha']:.4f} | scaled tau={s['tau']:.2e} loss<={s['loss_upper']:.4f}"
              f" B3={s.get('B3', float('nan')):.4f} alpha={s['alpha']:.4f} | "
              f"reduced alpha={rec['reduced']['alpha']:.4f}"
              f" | min tau {rec['tau_min_converged']:.1e}", flush=True)
    return records


if __name__ == "__main__":
    mills = check_mills()
    print(mills, flush=True)
    cold = cold_starts()
    convexity = convexity_trade_off()
    records = run()
    save("smoothing_temperature", records, mills=mills, cold_starts=cold, convexity=convexity, eps=EPS,
         tau_floor=TAU_FLOOR, tol=TOL)
