# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""Regression with censored measurements (detection limits) and correlated errors, by exact maximum likelihood.

Daily concentrations y_t = b0 + b1 x_t + e_t with AR(1) errors e are measured by an assay that reports only "< LOD"
below its detection limit and "> ULOQ" above its upper limit of quantification. The likelihood of a series is the
density of the observed values times the probability of the censored block given them, a box probability in as many
dimensions as there are censored days (Tobin, 1958, for independent errors; the AR(1) errors couple them). tiltax
estimates it with an error bar and a gradient (`tiltax.models.censored_log_likelihood`), so the regression
coefficients and the error parameters are fitted by gradient ascent. The naive fit replaces the censored values by the
limits and treats them as observed; it shrinks the slope and the error scale. Given the fit, the censored values are
imputed by exact draws of their conditional law.

    uv run python examples/censored_regression.py           # about 15 s on a CPU
    uv run python examples/censored_regression.py --plot    # also saves censored_regression.png
"""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from tiltax import TruncatedMVN
from tiltax.models import censored_log_likelihood, condition_on_observed

TRUTH = {"b0": 1.0, "b1": 0.8, "sigma": 0.6, "rho": 0.6}
LOD, ULOQ = 0.7, 2.0  # detection limit and upper limit of quantification


def ar1(sigma, rho, T):
    t = jnp.arange(T)
    return sigma**2 * rho ** jnp.abs(t[:, None] - t[None])


def unpack(params):
    """Unconstrained parameters -> b0, b1, sigma > 0, |rho| < 1."""
    b0, b1, log_sigma, z = params
    return b0, b1, jnp.exp(log_sigma), jnp.tanh(z)


def adam(value_and_grad, params, steps, lr):
    """Plain Adam for gradient ascent, with a new key (new lattice shifts) at every step."""
    m = v = jnp.zeros_like(params)
    for step in range(steps):
        _, g = value_and_grad(params, jax.random.key(step))
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g**2
        params = params + lr * (m / (1 - 0.9 ** (step + 1))) / (jnp.sqrt(v / (1 - 0.999 ** (step + 1))) + 1e-8)
    return params


def main(quick=False, plot=False):
    T, steps, n_points = (40, 100, 1_000) if quick else (100, 300, 2_000)
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.uniform(-1, 1, T))  # a covariate, e.g. the temperature
    cov_true = ar1(TRUTH["sigma"], TRUTH["rho"], T)
    y_latent = TRUTH["b0"] + TRUTH["b1"] * x + jnp.asarray(rng.multivariate_normal(np.zeros(T), np.asarray(cov_true)))
    below, above = np.asarray(y_latent < LOD), np.asarray(y_latent > ULOQ)
    observed = ~(below | above)  # a static NumPy mask: it fixes the dimension of the censored block
    y = jnp.where(observed, y_latent, jnp.nan)  # what the lab reports
    lower = jnp.where(above, ULOQ, -jnp.inf)  # the interval of each censored value
    upper = jnp.where(below, LOD, jnp.inf)
    print(f"{T} days: {below.mean():.0%} below the detection limit, {above.mean():.0%} above the upper limit")

    # Exact maximum likelihood: log f(y_O) + log P(censored values in their intervals | y_O), with its gradient.
    def log_lik(params, key):
        b0, b1, sigma, rho = unpack(params)
        return censored_log_likelihood(key, b0 + b1 * x, ar1(sigma, rho, T), y, lower, upper, observed, n=n_points)

    start = jnp.zeros(4)
    exact = adam(jax.jit(jax.value_and_grad(lambda p, k: log_lik(p, k)[0])), start, steps, 0.05)
    ll, rel_err = log_lik(exact, jax.random.key(steps))

    # Naive: the limits stand in for the censored values, and the series is treated as fully observed.
    y_sub = jnp.where(below, LOD, jnp.where(above, ULOQ, y_latent))

    def naive_log_lik(params, key):
        b0, b1, sigma, rho = unpack(params)
        return jax.scipy.stats.multivariate_normal.logpdf(y_sub, b0 + b1 * x, ar1(sigma, rho, T))

    naive = adam(jax.jit(jax.value_and_grad(naive_log_lik)), start, steps, 0.05)
    ll_naive, _ = log_lik(naive, jax.random.key(steps))  # the censored likelihood at the naive fit

    fits = {"exact": dict(zip(TRUTH, map(float, unpack(exact)))), "naive": dict(zip(TRUTH, map(float, unpack(naive))))}
    print(f"\n{'':10}{'truth':>8}{'censored MLE':>14}{'naive':>8}")
    for name, value in TRUTH.items():
        print(f"{name:10}{value:8.3f}{fits['exact'][name]:14.3f}{fits['naive'][name]:8.3f}")
    print(f"censored log-likelihood {ll:.2f} (relative error of the likelihood {rel_err:.0e}) at the MLE, "
          f"{ll_naive:.2f} at the naive fit")
    err = {k: float(np.sqrt(sum((fits[k][p] - TRUTH[p]) ** 2 for p in TRUTH))) for k in fits}
    print(f"distance to the truth: censored MLE {err['exact']:.3f}, naive {err['naive']:.3f}")

    # Imputation at the fit: exact draws of the censored values given the observed ones, in their intervals.
    b0, b1, sigma, rho = unpack(exact)
    c = condition_on_observed(b0 + b1 * x, ar1(sigma, rho, T), observed, y)
    cens = np.flatnonzero(~observed)
    draws = TruncatedMVN.create(c.loc, c.cov, lower[cens], upper[cens]).sample(jax.random.key(99), 2_000)
    imputed = draws.mean(0)
    rmse = lambda v: float(jnp.sqrt(jnp.mean((v - y_latent[cens]) ** 2)))
    print(f"censored values: RMSE of the imputed means {rmse(imputed):.3f}, of the limits {rmse(y_sub[cens]):.3f}")

    if plot:
        import matplotlib.pyplot as plt

        t = np.arange(T)
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(t, y_latent, color="0.7", lw=1, label="true concentration")
        ax.plot(t[observed], y_latent[observed], "k.", label="measured")
        ax.plot(t[~observed], y_sub[cens], "rv", ms=4, label="censored (reported limit)")
        ax.errorbar(t[cens], imputed, yerr=draws.std(0), fmt="C0o", ms=3, lw=1, label="imputed (exact draws)")
        for level in (LOD, ULOQ):
            ax.axhline(level, color="r", lw=0.6, ls="--")
        ax.legend(fontsize=7, ncol=4, loc="upper left")
        fig.tight_layout()
        path = Path(__file__).with_suffix(".png")
        fig.savefig(path, dpi=150)
        print(f"saved {path}")
    return {"exact": fits["exact"], "naive": fits["naive"], "distance_exact": err["exact"],
            "distance_naive": err["naive"], "log_lik": float(ll), "log_lik_naive_fit": float(ll_naive),
            "rmse_imputed": rmse(imputed), "rmse_limits": rmse(y_sub[cens])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="a shorter series and fewer steps (the smoke test)")
    parser.add_argument("--plot", action="store_true", help="save the series and the imputations next to the script")
    args = parser.parse_args()
    main(quick=args.quick, plot=args.plot)
