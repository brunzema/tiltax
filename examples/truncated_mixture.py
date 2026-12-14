# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""Fitting a Gaussian mixture to data seen only inside a box, by the exact truncated likelihood.

A detector (or a survey, or a sensor with a limited range) records only the points that fall inside a box, here two
overlapping populations in the plane of which one lies half outside. The density of a recorded point is the mixture
density divided by P(box) = sum_k w_k P_k(box). tiltax gives log P(box) of the mixture (`TruncatedMixture`) with its
gradient in the weights, means and covariances, so the truncated log-likelihood is maximized by gradient ascent. The
naive fit ignores the truncation: it pulls the means into the box and shrinks the covariances. The fitted P(box)
estimates the fraction of points that were recorded, which the data do not show; here it is checked against it.

    uv run python examples/truncated_mixture.py           # about 10 s on a CPU
    uv run python examples/truncated_mixture.py --plot    # also saves truncated_mixture.png
"""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
from jax.scipy.special import logsumexp
from jax.scipy.stats import multivariate_normal

from tiltax import TruncatedMixture

WEIGHTS = np.array([0.6, 0.4])
LOCS = np.array([[-0.5, -0.2], [1.5, 1.2]])
COVS = np.array([[[0.6, 0.3], [0.3, 0.5]], [[0.4, -0.15], [-0.15, 0.3]]])
LOWER, UPPER = np.array([-1.0, -1.0]), np.array([2.0, 1.5])


def unpack(params):
    """11 unconstrained parameters -> weights, means and covariances (by Cholesky factors with a log diagonal)."""
    logit, locs, chol = params[0], params[1:5].reshape(2, 2), params[5:].reshape(2, 3)
    L = jnp.zeros((2, 2, 2)).at[:, [0, 1], [0, 1]].set(jnp.exp(chol[:, :2])).at[:, 1, 0].set(chol[:, 2])
    return jax.nn.softmax(jnp.array([0.0, logit])), locs, L @ jnp.swapaxes(L, -1, -2)


def mixture_log_density(x, weights, locs, covs):
    comp = jax.vmap(lambda m, S: multivariate_normal.logpdf(x, m, S))(locs, covs)  # (K, n)
    return logsumexp(comp + jnp.log(weights)[:, None], axis=0)


def adam(value_and_grad, params, steps, lr):
    """Plain Adam for gradient ascent, with a new key (new lattice shifts) at every step."""
    m = v = jnp.zeros_like(params)
    for step in range(steps):
        _, g = value_and_grad(params, jax.random.key(step))
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g**2
        params = params + lr * (m / (1 - 0.9 ** (step + 1))) / (jnp.sqrt(v / (1 - 0.999 ** (step + 1))) + 1e-8)
    return params


def describe(params):
    w, locs, covs = unpack(params)
    order = jnp.argsort(locs[:, 0])  # the component on the left first (the labels are arbitrary)
    w, locs, covs = w[order], locs[order], covs[order]
    sds = jnp.sqrt(jnp.diagonal(covs, axis1=1, axis2=2))
    return {"weights": np.asarray(w), "locs": np.asarray(locs), "sds": np.asarray(sds),
            "corr": np.asarray(covs[:, 0, 1] / (sds[:, 0] * sds[:, 1]))}


def main(quick=False, plot=False):
    n_total, steps, n_points = (2_000, 300, 1_024) if quick else (4_000, 400, 4_096)
    rng = np.random.default_rng(0)
    labels = rng.random(n_total) < WEIGHTS[1]
    z = np.stack([rng.multivariate_normal(LOCS[k], COVS[k], n_total) for k in range(2)])
    x_all = np.where(labels[:, None], z[1], z[0])
    inside = np.all((x_all >= LOWER) & (x_all <= UPPER), axis=1)
    x = jnp.asarray(x_all[inside])  # only these are recorded
    print(f"{len(x)} of {n_total} points recorded inside the box ({inside.mean():.1%})")

    def truncated_log_lik(params, key):  # the mean log-likelihood per recorded point
        w, locs, covs = unpack(params)
        log_p, _ = TruncatedMixture.create(w, locs, covs, LOWER, UPPER, pilot=0).log_normalizer(key, n_points)
        return jnp.mean(mixture_log_density(x, w, locs, covs)) - log_p

    def naive_log_lik(params, key):
        return jnp.mean(mixture_log_density(x, *unpack(params)))

    m = x.mean(0)
    start = jnp.concatenate([jnp.zeros(1), m - jnp.array([0.5, 0.0]), m + jnp.array([0.5, 0.0]), jnp.zeros(6)])
    exact = adam(jax.jit(jax.value_and_grad(truncated_log_lik)), start, steps, 0.03)
    naive = adam(jax.jit(jax.value_and_grad(naive_log_lik)), start, steps, 0.03)

    truth = {"weights": WEIGHTS, "locs": LOCS, "sds": np.sqrt(np.diagonal(COVS, axis1=1, axis2=2)),
             "corr": COVS[:, 0, 1] / np.prod(np.sqrt(np.diagonal(COVS, axis1=1, axis2=2)), axis=1)}
    fits = {"truth": truth, "truncated": describe(exact), "naive": describe(naive)}
    rows = [("weight", lambda f, k: f["weights"][k]), ("mean x", lambda f, k: f["locs"][k, 0]),
            ("mean y", lambda f, k: f["locs"][k, 1]), ("sd x", lambda f, k: f["sds"][k, 0]),
            ("sd y", lambda f, k: f["sds"][k, 1]), ("corr", lambda f, k: f["corr"][k])]
    print(f"\n{'':22}" + "".join(f"{name:>11}" for name in fits))
    for k in range(2):
        for label, get in rows:
            print(f"component {k + 1}, {label:8}" + "".join(f"{get(f, k):11.3f}" for f in fits.values()))
    err = {name: float(np.max(np.abs(fits[name]["locs"] - LOCS))) for name in ("truncated", "naive")}
    print(f"largest error of a mean: truncated fit {err['truncated']:.3f}, naive {err['naive']:.3f}")

    # The fitted P(box) is the expected fraction of recorded points, which the data alone do not show.
    p_box = {}
    for name, (w, locs, covs) in [("truth", (WEIGHTS, LOCS, COVS)), ("truncated", unpack(exact)),
                                  ("naive", unpack(naive))]:
        log_p, rel_err = TruncatedMixture.create(w, locs, covs, LOWER, UPPER).log_normalizer(jax.random.key(1), 2**14)
        p_box[name] = float(jnp.exp(log_p))
    print(f"P(box): truth {p_box['truth']:.3f}, truncated fit {p_box['truncated']:.3f}, naive fit "
          f"{p_box['naive']:.3f} (relative errors about {rel_err:.0e}); recorded fraction {inside.mean():.3f}")

    if plot:
        import matplotlib.pyplot as plt

        g0, g1 = np.meshgrid(np.linspace(-3, 3.5, 120), np.linspace(-2.5, 3, 100))
        grid = jnp.asarray(np.stack([g0, g1], -1).reshape(-1, 2))
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
        for ax, (name, params) in zip(axes, [("truncated likelihood", exact), ("naive", naive)]):
            dens = np.exp(np.asarray(mixture_log_density(grid, *unpack(params)))).reshape(g0.shape)
            ax.plot(x_all[~inside, 0], x_all[~inside, 1], ".", color="0.8", ms=1.5, label="not recorded")
            ax.plot(x[:, 0], x[:, 1], "k.", ms=1.5, label="recorded")
            ax.contour(g0, g1, dens, levels=6, cmap="viridis")
            ax.add_patch(plt.Rectangle(LOWER, *(UPPER - LOWER), fill=False, color="r"))
            ax.set_title(name)
            ax.legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        path = Path(__file__).with_suffix(".png")
        fig.savefig(path, dpi=150)
        print(f"saved {path}")
    return {"truncated": fits["truncated"], "naive": fits["naive"], "mean_error_truncated": err["truncated"],
            "mean_error_naive": err["naive"], "P_box": p_box, "recorded": float(inside.mean())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="fewer points and steps (the smoke test)")
    parser.add_argument("--plot", action="store_true", help="save the two fits next to the script")
    args = parser.parse_args()
    main(quick=args.quick, plot=args.plot)
