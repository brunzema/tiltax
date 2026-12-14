# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""GP regression under shape constraints: exact posterior draws of a monotone and of a convex function.

The function values on a grid have a Gaussian posterior given noisy observations. Conditioning it on a shape at the
grid points (virtual observations of the derivative's sign, as in Da Veiga and Marrel, 2012, or Lopez-Lopera et al.,
2018) gives a truncated normal, from which tiltax draws exact iid samples:

- monotone with values in [0, 1] (a dose-response curve): x[i] <= x[i + 1] on the grid, an `OrderTruncatedMVN`;
- convex with bounds (a cost curve): second differences >= 0 and values in an interval, a `PolytopeTruncatedMVN`.

`log_normalizer` gives the posterior probability of the shape under the unconstrained GP, which the fraction of
unconstrained draws that satisfy it estimates as well (but not when it is tiny).

    uv run python examples/constrained_gp.py           # about 20 s on a CPU
    uv run python examples/constrained_gp.py --plot    # also saves constrained_gp.png
"""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from tiltax import OrderTruncatedMVN, PolytopeTruncatedMVN


def gp_posterior(x_obs, y_obs, grid, lengthscale, sf, noise, prior_mean):
    """Mean and covariance of the GP posterior of the function values on the grid (squared-exponential kernel)."""
    k = lambda a, b: sf**2 * jnp.exp(-0.5 * (a[:, None] - b[None]) ** 2 / lengthscale**2)
    gain = jnp.linalg.solve(k(x_obs, x_obs) + noise**2 * jnp.eye(len(x_obs)), k(x_obs, grid)).T
    mean = prior_mean + gain @ (y_obs - prior_mean)
    cov = k(grid, grid) - gain @ k(x_obs, grid) + 1e-8 * jnp.eye(len(grid))  # a little jitter for the Cholesky factor
    return mean, cov


def summarize(name, dist, draws, free, satisfied, truth, key, n_points):
    """Prints and returns the probability of the shape, the violations, the error of the mean and the band width."""
    log_p, rel_err = dist.log_normalizer(key, n_points)
    ok = satisfied(free)
    q_c, q_f = np.quantile(draws, [0.05, 0.95], axis=0), np.quantile(free, [0.05, 0.95], axis=0)
    rmse = lambda m: float(np.sqrt(np.mean((m - truth) ** 2)))
    res = {"P_shape": float(jnp.exp(log_p)), "rel_err": float(rel_err), "free_violating": float(1 - ok.mean()),
           "constrained_violating": float(1 - satisfied(draws).mean()),
           "rmse_constrained": rmse(draws.mean(0)), "rmse_free": rmse(free.mean(0)),
           "band_constrained": float(np.mean(q_c[1] - q_c[0])), "band_free": float(np.mean(q_f[1] - q_f[0])),
           "acceptance_rate": float(dist.acceptance_rate)}
    print(f"{name}: P(shape | data) under the unconstrained GP = {res['P_shape']:.2e} +- {rel_err:.0e} (relative); "
          f"unconstrained draws violating it: {res['free_violating']:.1%} (constrained draws: "
          f"{res['constrained_violating']:.0%})")
    print(f"  {'':16} {'RMSE of the mean':>17} {'mean 90% band':>14}")
    print(f"  {'unconstrained':16} {res['rmse_free']:17.4f} {res['band_free']:14.3f}")
    print(f"  {'constrained':16} {res['rmse_constrained']:17.4f} {res['band_constrained']:14.3f}   "
          f"(acceptance rate {res['acceptance_rate']:.3f})")
    return res, q_c, q_f


def main(quick=False, plot=False):
    n_draws, n_points = (500, 2_000) if quick else (5_000, 10_000)
    d = 20 if quick else 30  # grid points
    grid = jnp.linspace(0.0, 1.0, d)
    rng = np.random.default_rng(0)
    results, figures = {}, {}

    # Monotone with values in [0, 1]: a dose-response curve (an Emax model), 15 noisy measurements at random doses.
    curve = lambda x: 0.1 + 0.92 * x / (x + 0.15)
    x_obs = jnp.asarray(np.sort(rng.uniform(0, 1, 15)))
    y_obs = curve(x_obs) + 0.15 * jnp.asarray(rng.standard_normal(15))
    mean, cov = gp_posterior(x_obs, y_obs, grid, 0.25, 0.5, 0.15, 0.5)
    increasing = np.stack([np.arange(d - 1), np.arange(1, d)], axis=1)  # x[i] <= x[i + 1]
    mono = OrderTruncatedMVN.create(mean, cov, increasing, 0.0, 1.0)
    draws = np.asarray(mono.sample(jax.random.key(0), n_draws))
    free = np.asarray(jax.random.multivariate_normal(jax.random.key(1), mean, cov, (n_draws,)))
    shape_ok = lambda f: np.all(np.diff(f, axis=1) >= 0, axis=1) & np.all((f >= 0) & (f <= 1), axis=1)
    results["monotone"], *figures["monotone"] = summarize(
        "monotone, in [0, 1]", mono, draws, free, shape_ok, np.asarray(curve(grid)), jax.random.key(2), n_points)
    figures["monotone"] += [x_obs, y_obs, curve(grid), draws]

    # Convex with bounds: a cost curve with values in [0, 1.2], 8 noisy measurements.
    cost = lambda x: 0.2 + 2.5 * (x - 0.4) ** 2
    x_obs = jnp.linspace(0.05, 0.95, 8)
    y_obs = cost(x_obs) + 0.08 * jnp.asarray(rng.standard_normal(8))
    mean, cov = gp_posterior(x_obs, y_obs, grid, 0.3, 0.5, 0.08, 0.5)
    D2 = np.diff(np.eye(d), n=2, axis=0)  # second differences
    A = np.vstack([D2, np.eye(d)])
    lower, upper = np.r_[np.zeros(d - 2), np.zeros(d)], np.r_[np.full(d - 2, np.inf), np.full(d, 1.2)]
    convex = PolytopeTruncatedMVN.create(mean, cov, A, lower, upper)
    draws = np.asarray(convex.sample(jax.random.key(3), n_draws))
    free = np.asarray(jax.random.multivariate_normal(jax.random.key(4), mean, cov, (n_draws,)))
    tol = 1e-9  # rounding of A x
    shape_ok = lambda f: np.all((f @ A.T >= lower - tol) & (f @ A.T <= upper + tol), axis=1)
    results["convex"], *figures["convex"] = summarize(
        "convex, in [0, 1.2]", convex, draws, free, shape_ok, np.asarray(cost(grid)), jax.random.key(5), n_points)
    figures["convex"] += [x_obs, y_obs, cost(grid), draws]

    if plot:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
        for ax, (name, (q_c, q_f, xo, yo, truth, draws)) in zip(axes, figures.items()):
            ax.fill_between(grid, *q_f, color="0.85", label="unconstrained 90%")
            ax.fill_between(grid, *q_c, color="C0", alpha=0.35, label=f"{name} 90%")
            ax.plot(grid, draws[:5].T, color="C0", lw=0.6)
            ax.plot(grid, truth, "k--", lw=1, label="truth")
            ax.plot(xo, yo, "ko", ms=4)
            ax.set_title(name)
            ax.legend(fontsize=7)
        fig.tight_layout()
        path = Path(__file__).with_suffix(".png")
        fig.savefig(path, dpi=150)
        print(f"saved {path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="a coarser grid and fewer draws (the smoke test)")
    parser.add_argument("--plot", action="store_true", help="save the posterior bands next to the script")
    args = parser.parse_args()
    main(quick=args.quick, plot=args.plot)
