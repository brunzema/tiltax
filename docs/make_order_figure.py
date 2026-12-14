# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""The figure of order constraints (docs/figures/order.pdf and .png).

    uv run --group bench python docs/make_order_figure.py

(a) a GP posterior on a grid of 40 points conditioned to be increasing with values in [0, 1]: exact draws; (b) a GP
on a 7 x 7 grid conditioned to be increasing in both inputs: the mean of exact draws and one draw; (c) acceptance rates
of OrderTruncatedMVN relative to LinearTruncatedMVN (rows beyond a basis checked by rejection), for constraints that
bind and for mild ones, from benchmarks/results/order_acceptance.json (benchmarks/checks/order_acceptance.py).
"""

import json
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmarks.plotstyle as ps
from tiltax import OrderTruncatedMVN

ROOT = Path(__file__).resolve().parents[1]


def kernel(a, b, ell, var=0.2):
    D = ((a[:, None] - b[None]) ** 2).sum(-1)
    return var * np.exp(-0.5 * D / ell**2)


def posterior(grid, x, y, ell, noise=0.05**2, prior_mean=0.5):
    """GP posterior (mean, covariance) at `grid` given noisy observations y at x."""
    Kxx = kernel(x, x, ell) + noise * np.eye(len(x))
    Kgx = kernel(grid, x, ell)
    mean = prior_mean + Kgx @ np.linalg.solve(Kxx, y - prior_mean)
    cov = kernel(grid, grid, ell) - Kgx @ np.linalg.solve(Kxx, Kgx.T)
    return mean, 0.5 * (cov + cov.T) + 1e-6 * np.eye(len(grid))


def main():
    ps.apply()
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 3, figsize=(ps.PAGE, 2.3), gridspec_kw=dict(width_ratios=[1.15, 0.85, 1.1]))

    # (a) monotone GP regression in 1-d
    ax = axes[0]
    f = lambda t: 0.1 + 0.8 / (1 + np.exp(-12 * (t - 0.55)))
    xs = np.sort(rng.uniform(0, 1, 12))
    ys = f(xs) + 0.05 * rng.standard_normal(12)
    grid = np.linspace(0, 1, 40)
    mean, cov = posterior(grid[:, None], xs[:, None], ys, ell=0.15)
    relations = np.stack([np.arange(39), np.arange(1, 40)], 1)
    o = OrderTruncatedMVN.create(mean, cov, relations, 0.0, 1.0, ordering="search")
    draws = np.asarray(o.sample(jax.random.key(0), 2000))
    sd = np.sqrt(np.diag(cov))
    ax.fill_between(grid, mean - 2 * sd, mean + 2 * sd, color="0.88", lw=0, label="unconstrained, $\\pm2$ sd")
    for i in range(25):
        ax.plot(grid, draws[i], color=ps.TAB10[0], lw=0.5, alpha=0.6, label="exact draws" if i == 0 else None)
    ax.plot(grid, draws.mean(0), color=ps.darken(ps.TAB10[0], 0.4), lw=1.4, label="constrained mean")
    ax.plot(xs, ys, "o", color="k", ms=2.5, label="data")
    for y0, y1 in ((-0.15, 0.0), (1.0, 1.15)):  # outside the bounds [0, 1]
        ax.axhspan(y0, y1, facecolor="none", edgecolor="0.78", hatch="////", lw=0, zorder=0.5)
    ax.axhline(0.0, color="0.35", lw=0.9, ls=(0, (4, 2)), zorder=0.6)
    ax.axhline(1.0, color="0.35", lw=0.9, ls=(0, (4, 2)), zorder=0.6, label="bounds 0 and 1")
    ax.set(xlim=(0, 1), ylim=(-0.15, 1.15), xlabel="$t$", ylabel="$f(t)$")
    leg = ax.legend(loc="upper left", fontsize=ps.NOTE, borderaxespad=0.3, frameon=True, framealpha=0.92,
                    facecolor="white", edgecolor="none")
    leg.set_zorder(5)
    ax.text(0.97, 0.03, f"(a) increasing,\nin [0, 1]\nacceptance {float(o.acceptance_rate):.2f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=ps.PANEL, zorder=5,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=1.5))
    print("(a) acceptance", float(o.acceptance_rate))

    # (b) monotone in both inputs on a 7 x 7 grid
    ax = axes[1]
    n = 7
    g = np.stack(np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij"), -1).reshape(-1, 2)
    xs2 = rng.uniform(0, 1, (15, 2))
    f2 = lambda p: 0.2 + 0.3 * p[:, 0] + 0.3 * p[:, 1] ** 2
    ys2 = f2(xs2) + 0.08 * rng.standard_normal(15)
    mean2, cov2 = posterior(g, xs2, ys2, ell=0.35)
    idx = np.arange(n * n).reshape(n, n)
    rel2 = np.concatenate([np.stack([idx[:-1].ravel(), idx[1:].ravel()], 1),
                           np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()], 1)])
    o2 = OrderTruncatedMVN.create(mean2, cov2, rel2, 0.0, 1.0, ordering="search")
    draws2 = np.asarray(o2.sample(jax.random.key(1), 2000))
    print("(b) acceptance", float(o2.acceptance_rate))
    im = ax.imshow(draws2.mean(0).reshape(n, n).T, origin="lower", extent=(-0.5 / (n - 1), 1 + 0.5 / (n - 1)) * 2,
                   cmap="viridis", vmin=0, vmax=1)
    ax.plot(*xs2.T, "o", color="w", mec="k", ms=3, mew=0.5)
    ax.set(xlabel="$t_1$", ylabel="$t_2$")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=ps.NOTE, width=0.5, length=2)
    cb.outline.set_linewidth(0.5)
    ax.set_title(f"(b) increasing in $t_1$, $t_2$; acceptance {float(o2.acceptance_rate):.1e}",
                 fontsize=ps.PANEL, fontweight="normal", pad=4)
    cb.set_label("mean of exact draws", fontsize=ps.NOTE)

    # (c) acceptance rates relative to the linear-constraint formulation
    ax = axes[2]
    path = ROOT / "benchmarks" / "results" / "order_acceptance.json"
    if path.exists():
        records = json.loads(path.read_text())["records"]
        families = [("1-d", "o", ps.TAB10[0], "1-d, binding"), ("2-d", "s", ps.TAB10[1], "2-d, binding"),
                    ("2-d mild", "^", ps.TAB10[2], "2-d, mild")]
        for kind, marker, color, label in families:
            rec = [r for r in records if r["kind"] == kind]
            d = [r["d"] for r in rec]
            ax.semilogy(d, [r["order_search"] / r["linear"] for r in rec], marker + "-", color=color, ms=3.5,
                        label=label)
            ax.semilogy(d, [r["order_greedy"] / r["linear"] for r in rec], marker + ":", color=color, ms=3.0,
                        mfc="none")
        ax.axhline(1.0, color="0.4", lw=0.8)
        ax.plot([], [], "k-", label="searched order")
        ax.plot([], [], "k:", label="greedy order")
        ax.set(xlabel="dimension $d$", ylabel="acceptance, order / linear", ylim=(0.25, 3e5))
        ax.legend(loc="upper left", fontsize=ps.DENSE, ncol=2, borderaxespad=0.3, columnspacing=0.8,
                  handlelength=1.5)
    ax.text(0.97, 0.03, "(c) acceptance ratio", transform=ax.transAxes, ha="right", va="bottom", fontsize=ps.PANEL)
    fig.tight_layout(w_pad=1.0)
    ps.save(fig, ROOT / "docs" / "figures" / "order")


if __name__ == "__main__":
    main()
