# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Paul Brunzema
"""Acceptance rates of PolytopeTruncatedMVN with basis="auto" against its default basis.

basis="auto" runs the setup in the default basis (the rows least likely to hold) and in the rows along which the normal
is most concentrated (`concentrated`: smallest standard deviation per unit norm), both in the greedy order of their box
problem, and keeps the smaller bound psi*. The acceptance rate of an exact sampler is P / exp(psi*) with the same P in
every basis, so it is computed from the most accurate estimate of P, without sampling. The families:

- `convex`: the hat-basis posteriors of polytope_acceptance.py (convexity, bounds [-0.5, 0.5]; `loose`: [-1, 1]), with
  the second differences in reverse order (curvatures first, `curvatures_first`) as a reference; `prior`: the
  Matern-5/2 prior with lengthscale 0.3 on the knots, convexity and bounds [-1, 1] (polytope_notes.md, 3.3).
- `monotone`: the hat-basis posterior given non-monotone data, constrained to first differences >= 0 and values in
  [-0.5, 0.5].
- `random`: m = 2d random unit normals a_i x <= 1 and a random correlated normal (three seeds), up to dimensions where
  the elimination exceeds max_rows (`projected` false: the folded walk).

When the default basis wins, the bound of the concentrated basis is computed separately (`concentrated`). Setup times on
the first call (`setup_s`) include compilation (and depend on what compiled before); `setup_warm_s` is a second call
with the same arguments. About an hour on an M2 CPU, half of it the random polytopes with d = 16.

    uv run python -m benchmarks.checks.polytope_basis_auto     # writes benchmarks/results/polytope_basis_auto.json
"""

import time
import warnings

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np

from benchmarks.checks.polytope_acceptance import convex_hat_posterior, second_difference_basis
from benchmarks.common import save
from tiltax import _polytope
from tiltax._polytope import PolytopeTruncatedMVN

N = 2**17  # QMC points per estimate of log P


def matern52(t, ell):
    r = np.sqrt(5.0) * np.abs(t[:, None] - t[None]) / ell
    return (1 + r + r**2 / 3) * np.exp(-r)


def convex_prior(d, bound=1.0, ell=0.3):
    t = np.linspace(0, 1, d)
    A = np.vstack([second_difference_basis(d)[2:], np.eye(d)])
    lower = np.r_[np.zeros(d - 2), np.full(d, -bound)]
    upper = np.r_[np.full(d - 2, np.inf), np.full(d, bound)]
    return np.zeros(d), matern52(t, ell) + 1e-8 * np.eye(d), A, lower, upper


def monotone_hat_posterior(d, bound=0.5, ell=0.2, noise=0.01):
    """As convex_hat_posterior, given data that decrease twice, with first differences >= 0 and bounds."""
    t = np.linspace(0, 1, d)
    xo, yo = np.array([0.0, 0.2, 0.5, 0.75, 1.0]), np.array([-0.4, -0.1, -0.3, 0.3, 0.2])
    K = matern52(t, ell)
    Phi = np.maximum(0.0, 1.0 - np.abs(xo[:, None] - t[None]) / (t[1] - t[0]))
    S = Phi @ K @ Phi.T + noise * np.eye(len(xo))
    gain = np.linalg.solve(S, Phi @ K).T
    cov = K - gain @ Phi @ K
    A = np.vstack([np.diff(np.eye(d), axis=0), np.eye(d)])
    lower = np.r_[np.zeros(d - 1), np.full(d, -bound)]
    upper = np.r_[np.full(d - 1, np.inf), np.full(d, bound)]
    return gain @ yo, 0.5 * (cov + cov.T) + 1e-8 * np.eye(d), A, lower, upper


def random_polytope(d, seed):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(2 * d, d))
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    W = rng.normal(size=(d, d)) / np.sqrt(d)
    return 0.3 * rng.normal(size=d), 0.5 * np.eye(d) + W @ W.T, A, np.full(2 * d, -np.inf), np.ones(2 * d)


def timed_create(*args, **kwargs):
    t0 = time.perf_counter()
    t = PolytopeTruncatedMVN.create(*args, **kwargs)
    jax.block_until_ready(t.log_bound)
    return t, time.perf_counter() - t0


def describe(t):
    return dict(log_bound=float(t.log_bound), projected=bool(t.projected), num_folded=int(t.num_folded),
                max_pieces_lower=int(np.max(np.sum(np.isfinite(np.asarray(t.lower_offset)), axis=1))),
                max_pieces_upper=int(np.max(np.sum(np.isfinite(np.asarray(t.upper_offset)), axis=1))),
                converged=bool(t.converged))


def measure(family, d, problem, reference=None, **extra):
    loc, cov, A, lower, upper = problem
    rec = dict(family=family, d=d, rows=len(A), **extra)
    A_red, lo_red, up_red = _polytope._irredundant_rows(A, lower.copy(), upper.copy())[:3]
    candidates = _polytope._candidate_bases(loc, cov, A_red, lo_red, up_red)
    rec.update(irredundant_rows=len(A_red), candidates=len(candidates))
    walks = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the elimination may exceed max_rows (recorded as projected false)
        for name, basis in (("default", None), ("auto", "auto")):
            t, setup = timed_create(loc, cov, A, lower, upper, basis=basis, pilot=0)
            _, warm = timed_create(loc, cov, A, lower, upper, basis=basis, pilot=0)
            walks[name] = t
            rec[name] = dict(describe(t), setup_s=setup, setup_warm_s=warm)
        won = [i for i, B in enumerate(candidates) if _polytope._same_flag(B, np.asarray(walks["auto"].basis))]
        rec["winner"] = ["default", "concentrated"][won[0]] if won else "?"
        if len(candidates) > 1 and rec["winner"] == "default":
            walks["concentrated"] = PolytopeTruncatedMVN.create(loc, cov, A, lower, upper, basis=candidates[1],
                                                                pilot=0)
            rec["concentrated"] = describe(walks["concentrated"])
        if reference is not None:
            walks["curvatures_first"] = PolytopeTruncatedMVN.create(loc, cov, A, lower, upper, basis=reference,
                                                                    pilot=0)
            rec["curvatures_first"] = describe(walks["curvatures_first"])
    estimates = []
    for name, t in walks.items():
        if name == "auto" and rec["winner"] == "default":
            continue  # the default walk
        if t.projected or not any(w.projected for w in walks.values()):
            log_p, rel_err = t.log_normalizer(jax.random.key(0), N)
            estimates.append((float(rel_err), float(log_p)))
    rel_err, log_p = min(estimates)
    rec.update(log_p=log_p, rel_err=rel_err)
    for name in walks:
        rec[name]["acceptance"] = float(np.exp(log_p - rec[name]["log_bound"]))
    rec["gain"] = rec["auto"]["acceptance"] / rec["default"]["acceptance"]
    rec["setup_ratio_warm"] = rec["auto"]["setup_warm_s"] / rec["default"]["setup_warm_s"]
    print(f"{family} d={d}{' ' + str(extra) if extra else ''}: log P {log_p:.3f} +- {rel_err:.3f}; default "
          f"{rec['default']['acceptance']:.3g} ({rec['default']['setup_warm_s']:.2f} s), auto "
          f"{rec['auto']['acceptance']:.3g} ({rec['auto']['setup_warm_s']:.2f} s, {rec['winner']})"
          + "".join(f"; {k} {rec[k]['acceptance']:.3g}" for k in ("concentrated", "curvatures_first") if k in rec)
          + "".join(f"; {k} not projected" for k in walks if not rec[k]["projected"]), flush=True)
    return rec


CONVEX = [10, 20, 30, 40, 50, 60, 80, 100]
LOOSE = [10, 20, 30]
PRIOR = [10, 20, 40, 60]
MONOTONE = [10, 20, 40, 60]
RANDOM = [4, 6, 8, 10, 12, 14, 16]
SEEDS = [0, 1, 2]


def main():
    records = [measure("convex", d, convex_hat_posterior(d), second_difference_basis(d)[::-1], bound=0.5)
               for d in CONVEX]
    records += [measure("convex", d, convex_hat_posterior(d, bound=1.0), second_difference_basis(d)[::-1], bound=1.0,
                        loose=True) for d in LOOSE]
    records += [measure("convex", d, convex_prior(d), second_difference_basis(d)[::-1], bound=1.0, prior=True)
                for d in PRIOR]
    records += [measure("monotone", d, monotone_hat_posterior(d), bound=0.5) for d in MONOTONE]
    records += [measure("random", d, random_polytope(d, seed), seed=seed) for d in RANDOM for seed in SEEDS]
    save("polytope_basis_auto", records, n=N, max_rows=4000, convex=CONVEX, loose=LOOSE, prior=PRIOR,
         monotone=MONOTONE, random=RANDOM, seeds=SEEDS)


if __name__ == "__main__":
    main()
