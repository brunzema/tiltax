# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Paul Brunzema
"""Acceptance rates of PolytopeTruncatedMVN (exact projections) against LinearTruncatedMVN after reduce_constraints
(rows beyond a basis checked by rejection), for convexity with bounds on a hat basis.

The problem: knot values of a hat basis on d knots in [0, 1] with a Matern-5/2 prior (lengthscale 0.2), given noisy
values of the interpolant (variance 0.01) at the five points of the MCQMC 2018 instance (benchmarks/papers), which are
not convex, constrained to second differences >= 0 and values in [-0.5, 0.5]: 2d - 2 rows. PolytopeTruncatedMVN runs
with its default basis (that of LinearTruncatedMVN), with the second differences in reverse order as the basis
(curvatures first, the slope and the level last), and folded (default basis, max_rows=1: no elimination, each row bounds
the last coordinate it involves and a proposal that meets an empty interval has weight 0). With bounds [-1, 1] (`loose`
records) the rows checked by rejection rarely bind and all three samplers should be close. The acceptance rate of an
exact sampler is P / exp(psi*), with P the most accurate of the estimates (for LinearTruncatedMVN, P includes the rows
checked by rejection and psi* is the bound of its tilted rows), so no sampling is needed. Setup times on the first call
include compilation; `setup_warm_s` is a second call with the same shapes, of which `projection_s` is the
Fourier-Motzkin elimination on the host.

    uv run python -m benchmarks.checks.polytope_acceptance     # writes benchmarks/results/polytope_acceptance.json
"""

import time
import warnings

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from benchmarks.common import save
from tiltax import LinearTruncatedMVN, _polytope, reduce_constraints
from tiltax._polytope import PolytopeTruncatedMVN

N = 2**17  # QMC points per estimate of log P


def second_difference_basis(d):
    """Rows x_1, x_2 - x_1 and the second differences x_k - 2 x_{k-1} + x_{k-2}."""
    T = np.zeros((d, d))
    T[0, 0] = 1.0
    T[1, :2] = [-1.0, 1.0]
    for k in range(2, d):
        T[k, k - 2 : k + 1] = [1.0, -2.0, 1.0]
    return T


def convex_hat_posterior(d, bound=0.5, ell=0.2, noise=0.01):
    t = np.linspace(0, 1, d)
    xo, yo = np.array([0.0, 0.2, 0.5, 0.75, 1.0]), np.array([0.0, -0.5, -0.3, 0.5, 0.4])
    r = np.sqrt(5.0) * np.abs(t[:, None] - t[None]) / ell
    K = (1 + r + r**2 / 3) * np.exp(-r)
    Phi = np.maximum(0.0, 1.0 - np.abs(xo[:, None] - t[None]) / (t[1] - t[0]))
    S = Phi @ K @ Phi.T + noise * np.eye(len(xo))
    gain = np.linalg.solve(S, Phi @ K).T
    cov = K - gain @ Phi @ K
    A = np.vstack([second_difference_basis(d)[2:], np.eye(d)])
    lower = np.r_[np.zeros(d - 2), np.full(d, -bound)]
    upper = np.r_[np.full(d - 2, np.inf), np.full(d, bound)]
    return gain @ yo, 0.5 * (cov + cov.T) + 1e-8 * np.eye(d), A, lower, upper


def timed_create(*args, **kwargs):
    t0 = time.perf_counter()
    t = PolytopeTruncatedMVN.create(*args, **kwargs)
    jax.block_until_ready(t.log_bound)
    return t, time.perf_counter() - t0


def projection_time(A, lower, upper, basis, d):
    """The host part of `create` alone: irredundant rows and Fourier-Motzkin elimination in the basis."""
    t0 = time.perf_counter()
    A_red, lo_red, up_red, center, scale = _polytope._irredundant_rows(A, lower.copy(), upper.copy())
    G, h = _polytope._halfspaces(A_red, lo_red, up_red)
    _polytope._projections(np.linalg.solve(basis.T, G.T).T, (h - G @ center) / scale, 4000)  # as in create
    return time.perf_counter() - t0


VARIANTS = [("default", None, {}), ("second_differences_reversed", "reversed", {}), ("folded", None, {"max_rows": 1})]


def measure(d, bound):
    loc, cov, A, lower, upper = convex_hat_posterior(d, bound=bound)
    rec = dict(d=d, rows=len(A), bound=bound)
    t0 = time.perf_counter()
    A_r, lo_r, up_r = reduce_constraints(A, lower, upper)
    lin = LinearTruncatedMVN.create(loc, cov, A_r, lo_r, up_r, pilot=0)
    jax.block_until_ready(lin.log_bound)
    lin_setup = time.perf_counter() - t0
    log_p_sub, _ = lin.projected.log_normalizer(jax.random.key(1), N)
    estimates = []
    T = second_difference_basis(d)
    for name, basis_kind, kw in VARIANTS:
        basis = None if basis_kind is None else T[::-1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the folded walk warns that the elimination stopped, by design
            t, setup = timed_create(loc, cov, A, lower, upper, basis=basis, pilot=0, **kw)
            _, warm = timed_create(loc, cov, A, lower, upper, basis=np.asarray(t.basis), pilot=0, **kw)
        log_p, rel_err = t.log_normalizer(jax.random.key(0), N)
        n_lo = int(np.max(np.sum(np.isfinite(np.asarray(t.lower_offset)), axis=1)))
        n_up = int(np.max(np.sum(np.isfinite(np.asarray(t.upper_offset)), axis=1)))
        rec[name] = dict(log_bound=float(t.log_bound), log_p=float(log_p), rel_err=float(rel_err),
                         setup_s=setup, setup_warm_s=warm,
                         projection_s=0.0 if kw else projection_time(A, lower, upper, np.asarray(t.basis), d),
                         projected=bool(t.projected), num_folded=int(t.num_folded), max_pieces_lower=n_lo,
                         max_pieces_upper=n_up, converged=bool(t.converged))
        if t.projected:  # P from the walks that need no empty-interval weights
            estimates.append((float(rel_err), float(log_p)))
    rel_err, log_p = min(estimates)
    rec.update(log_p=log_p, rel_err=rel_err)
    for name, _, _ in VARIANTS:
        rec[name]["acceptance"] = float(np.exp(log_p - rec[name]["log_bound"]))
    rec["linear"] = dict(log_bound=float(lin.log_bound), setup_s=lin_setup,
                         rejection_rows=int(lin.extra_A.shape[0]),
                         acceptance=float(np.exp(log_p - float(lin.log_bound))),
                         acceptance_subset=float(jnp.exp(log_p_sub - lin.log_bound)),
                         pass_rate=float(np.exp(log_p - float(log_p_sub))))
    print(f"d={d} bound={bound}: log P {log_p:.3f} +- {rel_err:.3f}; linear {rec['linear']['acceptance']:.2e}; "
          + "; ".join(f"{name} {rec[name]['acceptance']:.3g} ({rec[name]['setup_warm_s']:.1f} s)"
                      for name, _, _ in VARIANTS), flush=True)
    return rec


def main():
    records = [measure(d, 0.5) for d in [10, 20, 30, 40, 50, 60, 80, 100]]
    records += [dict(measure(d, 1.0), loose=True) for d in [6, 10, 20, 30]]
    save("polytope_acceptance", records, problem="convexity and bounds [-0.5, 0.5] (loose: [-1, 1]) on a hat basis, "
         "MCQMC 2018 data", n=N)


if __name__ == "__main__":
    main()
