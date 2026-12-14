# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""The 2-d figure of composition-rejection for truncated mixtures (docs/figures/mixture.pdf and .png).

    uv run --group bench python docs/make_mixture_figure.py

(a) the untruncated mixture and the box; (b) one round of composition-rejection: proposals pick component k with
probability q_k proportional to w_k exp(psi*_k) and are accepted with probability exp(psi_k - psi*_k), shown by
component (accepted) and in gray (rejected), over the contours of the truncated density from `log_prob`; (c) the
mixture weights w_k, the proposal's q_k and the weights pi_k = w_k P_k / P of the truncated components.
"""

import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmarks.plotstyle as ps
from tiltax import TruncatedMixture

# Component 1 reaches the box only with its tail, component 2 lies inside it and component 3 at its corner.
WEIGHTS = np.array([0.35, 0.3, 0.35])
LOCS = np.array([[-1.3, -1.6], [1.0, -0.4], [2.1, 1.5]])
COVS = np.array([[[1.0, 0.9], [0.9, 1.0]], [[0.25, -0.12], [-0.12, 0.5]], [[0.4, -0.25], [-0.25, 0.4]]])
LOWER, UPPER = np.array([-0.5, -1.0]), np.array([2.0, 1.5])
COLORS = [ps.TAB10[0], ps.TAB10[1], ps.TAB10[2]]


def main():
    ps.apply()
    mix = TruncatedMixture.create(WEIGHTS, LOCS, COVS, LOWER, UPPER)
    log_p, rel_err = mix.log_normalizer(jax.random.key(0), 100_000)
    _, _, info = mix.expectation(jax.random.key(1), lambda x: x[0], 100_000, return_info=True)
    pi = np.asarray(info["component_weights"])
    q = np.asarray(mix.proposal_probs)
    alpha = float(jnp.exp(log_p - mix.log_bound))
    print(f"P = {float(jnp.exp(log_p)):.4f} (rel. err. {float(rel_err):.1e}), acceptance {alpha:.3f}")
    print("w =", WEIGHTS, "q =", np.round(q, 3), "pi =", np.round(pi, 3))

    # One round of the algorithm, written out with the public pieces: labels from q, a proposal of the chosen
    # component and its log weight psi_k - psi*_k (from weighted_sample), accepted with that probability.
    rng = np.random.default_rng(2)
    n = 900
    labels = rng.choice(3, size=n, p=q)
    x, keep = np.zeros((n, 2)), np.zeros(n, bool)
    for k in range(3):
        comp = jax.tree.map(lambda a, k=k: a[k], mix.components)
        idx = np.flatnonzero(labels == k)
        xk, logw = comp.weighted_sample(jax.random.key(10 + k), max(len(idx), 1))
        x[idx], keep[idx] = np.asarray(xk)[: len(idx)], rng.random(len(idx)) < np.exp(np.asarray(logw))[: len(idx)]

    fig, axes = plt.subplots(1, 3, figsize=(ps.PAGE, 2.25), gridspec_kw=dict(width_ratios=[1, 1, 0.8]))
    lim = dict(xlim=(-3.6, 4.0), ylim=(-3.8, 3.4))

    # (a) the untruncated mixture and the box
    ax = axes[0]
    g = np.stack(np.meshgrid(np.linspace(*lim["xlim"], 300), np.linspace(*lim["ylim"], 300)), -1)
    dens = sum(w * np.exp(np.asarray(jax.tree.map(lambda a, k=k: a[k], mix.components)._log_density(g)))
               for k, w in enumerate(WEIGHTS))
    ax.contourf(g[..., 0], g[..., 1], dens, levels=12, cmap="Greys", alpha=0.75)
    for k in range(3):
        ax.plot(*LOCS[k], "o", color=COLORS[k], ms=5, mec=ps.darken(COLORS[k], 0.3))
        ax.annotate(f"$k={k + 1}$", LOCS[k], xytext=(5, 4), textcoords="offset points", fontsize=ps.NOTE)
    ax.add_patch(Rectangle(LOWER, *(UPPER - LOWER), fill=False, lw=1.2, color="k"))
    ax.set(**lim, xlabel="$x_1$", ylabel="$x_2$")
    ax.text(0.03, 0.95, "(a) mixture and box", transform=ax.transAxes, va="top", fontsize=ps.PANEL)

    # (b) composition-rejection over the truncated density
    ax = axes[1]
    gb = np.stack(np.meshgrid(np.linspace(LOWER[0], UPPER[0], 200), np.linspace(LOWER[1], UPPER[1], 200)), -1)
    ax.contour(gb[..., 0], gb[..., 1], np.exp(np.asarray(mix.log_prob(gb, log_p))), levels=6, colors="0.35",
               linewidths=0.6)
    ax.scatter(*x[~keep].T, s=3, color="0.6", marker="x", lw=0.5, label="rejected", rasterized=True)
    for k in range(3):
        sel = keep & (labels == k)
        ax.scatter(*x[sel].T, s=3, color=COLORS[k], lw=0, label=f"$k={k + 1}$", rasterized=True)
    ax.add_patch(Rectangle(LOWER, *(UPPER - LOWER), fill=False, lw=1.2, color="k"))
    pad = 0.2
    ax.set(xlim=(LOWER[0] - pad, UPPER[0] + pad), ylim=(LOWER[1] - pad, UPPER[1] + pad + 0.75), xlabel="$x_1$")
    ax.legend(loc="upper right", ncol=2, fontsize=ps.NOTE, markerscale=2.5, handletextpad=0.1, columnspacing=0.5,
              borderaxespad=0.2)
    ax.text(0.03, 0.97, "(b) one round", transform=ax.transAxes, va="top", fontsize=ps.PANEL)

    # (c) the three sets of weights
    ax = axes[2]
    width = 0.26
    proxies = []
    for j, (vals, name, hatch) in enumerate([(WEIGHTS, "$w_k$ (mixture)", ""), (q, "$q_k$ (proposal)", "///"),
                                             (pi, r"$\tilde w_k$ (truncated)", "...")]):
        ax.bar(np.arange(3) + (j - 1) * width, vals, width, color=[ps.lighten(c, 0.15 + 0.25 * j) for c in COLORS],
               edgecolor=[ps.darken(c, 0.3) for c in COLORS], hatch=hatch, lw=0.6)
        proxies.append(Patch(facecolor="0.9", edgecolor="0.3", hatch=hatch, lw=0.6, label=name))
    ax.set(xticks=range(3), xticklabels=["$k=1$", "$k=2$", "$k=3$"], ylim=(0, 1.2), ylabel="weight",
           yticks=np.arange(0, 1.01, 0.2))
    ax.grid(axis="x", visible=False)
    ax.legend(handles=proxies, loc="upper right", bbox_to_anchor=(1.0, 0.88), fontsize=ps.NOTE, handlelength=1.4)
    ax.text(0.03, 0.97, "(c) weights", transform=ax.transAxes, va="top", fontsize=ps.PANEL)
    fig.tight_layout(w_pad=0.6)
    ps.save(fig, Path(__file__).parent / "figures" / "mixture")


if __name__ == "__main__":
    main()
