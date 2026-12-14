# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""Reserves under a joint chance constraint: minimize the cost subject to P(all demands are covered) >= 1 - delta.

A utility holds reserves x_i in d regions whose demands D ~ N(mu, Sigma) are correlated (a common weather factor and
neighbouring regions). Holding a unit costs c_i, and all regions must be covered at once with probability 1 - delta:

    minimize c^T x  subject to  P(D <= x) >= 1 - delta.

P(D <= x) is a box probability, and tiltax gives it with its gradient in the upper bounds x, so the problem goes to
SLSQP (scipy) as a smooth constraint log P(D <= x) >= log(1 - delta) with an exact Jacobian from jax. The classical
alternative is Boole's (Bonferroni's) inequality, which needs no joint probability: give every region the risk
delta / d. It meets the constraint, but it ignores the correlation and the costs, and holds more reserve than needed.
Both designs are checked by Monte Carlo.

    uv run python examples/chance_constraint.py           # about 5 s on a CPU
    uv run python examples/chance_constraint.py --plot    # also saves chance_constraint.png
"""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)
from jax.scipy.stats import norm

from tiltax import mvn_box_log_prob

DELTA = 0.05


def problem(d=10):
    """Mean demands, their covariance (a common factor, neighbours and a regional part) and the unit costs."""
    i = np.arange(d)
    mu = 100.0 + 10.0 * i
    sd = 0.15 * mu
    corr = 0.5 + 0.4 * np.exp(-np.abs(i[:, None] - i[None]) / 2.0) + 0.1 * np.eye(d)
    cost = np.linspace(1.0, 3.0, d)[::-1]  # the remote regions (small i) are the expensive ones
    return jnp.asarray(mu), jnp.asarray(sd[:, None] * corr * sd[None]), jnp.asarray(cost)


def main(quick=False, plot=False):
    n_points, n_mc = (2**12, 100_000) if quick else (2**14, 1_000_000)
    mu, Sigma, cost = problem()
    d = len(mu)
    sd = jnp.sqrt(jnp.diag(Sigma))
    key = jax.random.key(0)  # fixed lattice shifts: the estimate is a smooth deterministic function of x

    # Standardized reserves z: x = mu + sd * z, so that z is of order one for the optimizer.
    @jax.jit
    def log_prob(z):
        return mvn_box_log_prob(key, mu, Sigma, -jnp.inf, mu + sd * z, n_points)

    value_and_jac = jax.jit(jax.value_and_grad(lambda z: log_prob(z)[0]))
    cache = {}

    def constraint_value_and_jac(z):  # SLSQP asks for the value and the Jacobian separately; compute both once
        if z.tobytes() not in cache:
            v, g = value_and_jac(z)
            cache[z.tobytes()] = float(v) - np.log1p(-DELTA), np.asarray(g)
        return cache[z.tobytes()]

    z_boole = jnp.full(d, norm.ppf(1 - DELTA / d))  # each region at risk delta / d
    scale = float(cost @ (sd * z_boole))  # the objective relative to the cost of Boole's design, for SLSQP's ftol
    res = minimize(lambda z: (float(cost @ (sd * z)) / scale, np.asarray(cost * sd) / scale), np.asarray(z_boole),
                   jac=True, method="SLSQP", options={"ftol": 1e-6, "maxiter": 100},
                   constraints=[{"type": "ineq", "fun": lambda z: constraint_value_and_jac(z)[0],
                                 "jac": lambda z: constraint_value_and_jac(z)[1]}])
    z_joint = jnp.asarray(res.x)

    # Monte Carlo check of both designs, with the same demand draws.
    D = jax.random.multivariate_normal(jax.random.key(2), mu, Sigma, (n_mc,))
    print(f"d = {d} regions, joint risk delta = {DELTA}; SLSQP: {res.message} ({res.nit} iterations)\n")
    print(f"{'design':10}{'total cost':>12}{'reserve cost':>14}{'P(D <= x), tiltax':>24}{'Monte Carlo':>20}")
    results = {}
    for name, z in [("Boole", z_boole), ("joint", z_joint)]:
        x = mu + sd * z
        log_p, rel_err = log_prob(z)
        p_mc = float(jnp.mean(jnp.all(x >= D, axis=1)))
        se_mc = np.sqrt(p_mc * (1 - p_mc) / n_mc)
        p = float(jnp.exp(log_p))
        print(f"{name:10}{float(cost @ x):12.1f}{float(cost @ (x - mu)):14.1f}{p:15.5f} +- {p * rel_err:.0e}"
              f"{p_mc:12.5f} +- {se_mc:.0e}")
        results[name] = {"total_cost": float(cost @ x), "reserve_cost": float(cost @ (x - mu)), "P": p,
                         "P_monte_carlo": p_mc, "se_monte_carlo": se_mc, "z": np.asarray(z)}
    saving = 1 - results["joint"]["reserve_cost"] / results["Boole"]["reserve_cost"]
    print(f"\nthe joint design meets the risk delta = {DELTA} at {saving:.1%} less reserve cost; Boole's design "
          f"overshoots (risk {1 - results['Boole']['P']:.3f})")
    print("standardized reserves z_i = (x_i - mu_i) / sd_i (Boole: "
          f"{float(z_boole[0]):.3f} everywhere):\n  " + " ".join(f"{float(v):.2f}" for v in z_joint))
    results["saving"] = float(saving)

    if plot:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5, 3))
        ax.bar(np.arange(d) - 0.2, z_boole, 0.4, label="Boole (delta / d each)")
        ax.bar(np.arange(d) + 0.2, z_joint, 0.4, label="joint chance constraint")
        ax.set_xlabel("region (unit cost decreasing)")
        ax.set_ylabel("reserve above the mean / sd")
        ax.legend(fontsize=8)
        fig.tight_layout()
        path = Path(__file__).with_suffix(".png")
        fig.savefig(path, dpi=150)
        print(f"saved {path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="fewer points and Monte Carlo draws (the smoke test)")
    parser.add_argument("--plot", action="store_true", help="save the two designs next to the script")
    args = parser.parse_args()
    main(quick=args.quick, plot=args.plot)
