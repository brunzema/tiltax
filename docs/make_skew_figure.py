# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""The figure of the unified skew-normal and skew-t (docs/figures/skew.pdf and .png).

    uv run --group bench python docs/make_skew_figure.py

(a) the skew-normal and the skew-t (alpha = 4, df = 3), untruncated and truncated to [-0.5, 1.5]: densities from
`log_prob` and histograms of exact draws; (b) a bivariate unified skew-t with m = 2 selection variables, truncated to a
box: density contours (each point needs a 2-d t orthant probability) and exact draws; (c) the posterior of a probit
coefficient on nearly separable data: exact draws of the unified skew-normal posterior against the Laplace
approximation.
"""

import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as st
from matplotlib.patches import Rectangle
from scipy import optimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmarks.plotstyle as ps
from tiltax import UnifiedSkewNormal, UnifiedSkewT


def main():
    ps.apply()
    fig, axes = plt.subplots(1, 3, figsize=(ps.PAGE, 2.25))

    # (a) univariate skew-normal and skew-t
    ax = axes[0]
    alpha = 4.0
    delta = alpha / np.sqrt(1 + alpha**2)
    grid = np.linspace(-1.5, 4.0, 400)[:, None]
    for i, (name, make) in enumerate([
            ("skew-normal", lambda **b: UnifiedSkewNormal.create(np.zeros(1), np.eye(1), delta, 0.0, 1.0, **b)),
            ("skew-$t_3$", lambda **b: UnifiedSkewT.create(np.zeros(1), np.eye(1), delta, 0.0, 1.0, df=3.0, **b))]):
        for bounds, ls in [({}, "-"), (dict(lower=-0.5, upper=1.5), "--")]:
            dist = make(**bounds)
            log_p, _ = dist.log_normalizer(jax.random.key(0), 50_000)
            x = np.asarray(dist.sample(jax.random.key(1), 20_000))[:, 0]
            if not bounds:
                ax.hist(x, bins=np.linspace(-1.5, 4.0, 80), density=True, histtype="step", lw=0.8,
                        color=ps.lighten(ps.TAB10[i], 0.45))
            label = name + (", truncated" if bounds else "")
            ax.plot(grid[:, 0], np.exp(np.asarray(dist.log_prob(grid, log_p))), ls, color=ps.TAB10[i], lw=1.0,
                    label=label)
    ax.set(xlim=(-1.5, 4.0), ylim=(0, 1.0), xlabel="$x$", ylabel="density")
    ax.legend(loc="upper right", fontsize=5.5, borderaxespad=0.3)
    ax.text(0.03, 0.97, "(a) histograms: draws", transform=ax.transAxes, va="top", fontsize=6.5)

    # (b) a bivariate unified skew-t with two selection variables, truncated to a box
    ax = axes[1]
    loc, shape = np.zeros(2), np.array([[1.0, 0.4], [0.4, 1.0]])
    Delta = np.array([[0.55, -0.2], [0.1, 0.5]])
    gamma, Gamma = np.array([0.3, -0.2]), np.array([[1.0, 0.3], [0.3, 1.0]])
    lower, upper = np.array([-1.0, -1.5]), np.array([2.5, 2.0])
    sut = UnifiedSkewT.create(loc, shape, Delta, gamma, Gamma, df=4.0, lower=lower, upper=upper)
    log_p, _ = sut.log_normalizer(jax.random.key(2), 50_000)
    k = 60
    g = np.stack(np.meshgrid(np.linspace(-1.2, 2.7, k), np.linspace(-1.7, 2.2, k)), -1)
    dens = np.exp(np.asarray(sut.log_prob(g.reshape(-1, 2), log_p, key=jax.random.key(3), n=1000))).reshape(k, k)
    x = np.asarray(sut.sample(jax.random.key(4), 1500))
    ax.scatter(*x.T, s=1.5, color=ps.TAB10[2], lw=0, rasterized=True)
    ax.contour(g[..., 0], g[..., 1], dens, levels=7, colors="0.25", linewidths=0.6)
    ax.add_patch(Rectangle(lower, *(upper - lower), fill=False, lw=1.0, color="k"))
    ax.set(xlim=(-1.4, 2.9), ylim=(-1.9, 2.75), xlabel="$x_1$", ylabel="$x_2$")
    ax.text(0.03, 0.97, "(b) SUT$_{2,2}$, $\\nu=4$, truncated", transform=ax.transAxes, va="top", fontsize=7)

    # (c) a probit posterior: exact (unified skew-normal) against the Laplace approximation
    ax = axes[2]
    rng = np.random.default_rng(3)
    n, nu2 = 25, 25.0
    X = np.c_[np.ones(n), rng.standard_normal(n)]
    y = (X @ np.array([0.5, 3.0]) + 0.3 * rng.standard_normal(n) > 0).astype(float)  # nearly separable
    Xs = (2 * y - 1)[:, None] * X
    Om = nu2 * np.eye(2)
    post = UnifiedSkewNormal.create(np.zeros(2), Om, Om @ Xs.T / np.sqrt(nu2), np.zeros(n), Xs @ Om @ Xs.T + np.eye(n))
    beta = np.asarray(post.sample(jax.random.key(5), 20_000))
    neg = lambda b: -(st.norm.logcdf(Xs @ b).sum() - 0.5 * b @ b / nu2)
    mode = optimize.minimize(neg, np.zeros(2), method="BFGS").x
    w = st.norm.pdf(Xs @ mode) / st.norm.cdf(Xs @ mode)
    curvature = (w * (w + Xs @ mode))[:, None, None] * (Xs[:, :, None] * Xs[:, None, :])
    laplace_cov = np.linalg.inv(curvature.sum(0) + np.eye(2) / nu2)
    b = np.linspace(0, beta[:, 1].max(), 300)
    ax.hist(beta[:, 1], bins=80, density=True, color=ps.lighten(ps.TAB10[4], 0.5), label="exact (SUN) draws")
    ax.plot(b, st.norm.pdf(b, mode[1], np.sqrt(laplace_cov[1, 1])), color="k", lw=1.0, label="Laplace")
    ax.set(xlabel="$\\beta_1$", ylabel="posterior density", xlim=(0, np.quantile(beta[:, 1], 0.999)))
    ax.legend(loc="upper right", fontsize=5.5, borderaxespad=0.3)
    ax.text(0.03, 0.97, f"(c) probit, $n={n}$", transform=ax.transAxes, va="top", fontsize=7.5)
    print("probit acceptance", float(post.acceptance_rate), "mean", beta.mean(0), "laplace mode", mode)
    fig.tight_layout(w_pad=0.6)
    ps.save(fig, Path(__file__).parent / "figures" / "skew")


if __name__ == "__main__":
    main()
