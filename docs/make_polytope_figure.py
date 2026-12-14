# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""The figure of exact sampling in a convex polytope by exact projections (docs/figures/polytope.pdf and .png).

    uv run --group bench python docs/make_polytope_figure.py

(a) a correlated normal restricted to a hexagon, walked as x_1, then x_2 given x_1: x_1 is drawn on the projection of
the polygon onto the x_1 axis, x_2 on the chord above x_1, whose endpoints are the maximum of the affine pieces of the
lower boundary and the minimum of those of the upper boundary; the log-sum-exp smoothed endpoints used only for the
bound psi* lie just outside (with a larger temperature than tiltax's 0.05 so that they are visible); (b) one round of
tilted proposals, all inside the polygon, accepted with probability exp(psi - psi*); (c) acceptance rates for
convexity with bounds on a hat basis of d knots (a GP posterior fitted to non-convex data), from
benchmarks/results/polytope_acceptance.json: LinearTruncatedMVN with rows checked by rejection, the walk in its
coordinates with the rows placed in the walk at their last coordinate (folded, no projection; empty intervals have
weight 0), and with exact projections (Fourier-Motzkin) in the default basis and with the curvatures first.
"""

import json
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmarks.plotstyle as ps
from tiltax._tilting import solve_saddle
from tiltax._univariate import normal_box_log_prob, truncated_normal_icdf

ROOT = Path(__file__).resolve().parents[1]

# A hexagon (vertices counterclockwise) and a correlated normal centered near one of its corners.
VERTICES = np.array([[-1.3, -0.5], [0.1, -1.3], [1.5, -0.7], [1.7, 0.6], [0.5, 1.45], [-0.9, 1.0]])
LOC = np.array([1.5, 1.4])
COV = np.array([[0.8, 0.5], [0.5, 0.6]])
TAU_SHOWN = 0.3  # smoothing temperature drawn in (a), in conditional standard deviations (tiltax: 0.05)

# Panel (c): acceptance rates alpha = P / e^psi* from benchmarks/results/polytope_acceptance.json
# (benchmarks/checks/polytope_acceptance.py), the problem of the report's tab:polytope.


def halfspaces(V):
    """G x <= h for a convex polygon with counterclockwise vertices V."""
    E = np.roll(V, -1, axis=0) - V
    G = np.c_[E[:, 1], -E[:, 0]]  # outward normals
    return G, np.einsum("ij,ij->i", G, V)


def sections(G, h, x1):
    """Lower and upper endpoint of x_2 given x_1 (max / min of the affine pieces) and the pieces themselves."""
    lo_rows, up_rows = G[:, 1] < 0, G[:, 1] > 0
    lo_pieces = (h[lo_rows, None] - G[lo_rows, :1] * x1[None]) / G[lo_rows, 1:]
    up_pieces = (h[up_rows, None] - G[up_rows, :1] * x1[None]) / G[up_rows, 1:]
    return lo_pieces, up_pieces


def soft(pieces, tau, upper):
    s = -1.0 if upper else 1.0
    n = pieces.shape[0]
    return s * (tau * np.log(np.sum(np.exp(s * pieces / tau), axis=0)) - tau * np.log(n))


class PolygonWalk:
    """The two-step tilted walk on the polygon (x_1 on its projection, x_2 on the chord), with the minimax bound from
    the log-sum-exp smoothed endpoints (temperature tau in conditional standard deviations)."""

    def __init__(self, G, h, loc, cov, tau=0.05):
        self.G, self.h, self.loc = G, h, loc
        self.L = np.linalg.cholesky(cov)
        self.x1_range = (VERTICES[:, 0].min(), VERTICES[:, 0].max())  # the projection P_1
        lo_rows, up_rows = G[:, 1] < 0, G[:, 1] > 0
        # x_2 >= alpha_i + beta_i x_1 (lower pieces), x_2 <= gamma_j + delta_j x_1 (upper pieces)
        self.lo = (jnp.asarray(h[lo_rows] / G[lo_rows, 1]), jnp.asarray(-G[lo_rows, 0] / G[lo_rows, 1]))
        self.up = (jnp.asarray(h[up_rows] / G[up_rows, 1]), jnp.asarray(-G[up_rows, 0] / G[up_rows, 1]))
        L = self.L

        def psi(y):
            z1, mu1 = y[0], y[1]
            a1 = (self.x1_range[0] - loc[0]) / L[0, 0] - mu1
            b1 = (self.x1_range[1] - loc[0]) / L[0, 0] - mu1
            x1 = loc[0] + L[0, 0] * z1
            t = tau * L[1, 1]
            lo2 = t * jax.nn.logsumexp((self.lo[0] + self.lo[1] * x1) / t) - t * np.log(len(self.lo[0]))
            up2 = -t * jax.nn.logsumexp(-(self.up[0] + self.up[1] * x1) / t) + t * np.log(len(self.up[0]))
            c = loc[1] + L[1, 0] * z1
            return (normal_box_log_prob(a1, b1) + 0.5 * mu1**2 - mu1 * z1
                    + normal_box_log_prob((lo2 - c) / L[1, 1], (up2 - c) / L[1, 1]))

        x0 = VERTICES.mean(0)
        y0 = jnp.array([(x0[0] - loc[0]) / L[0, 0], 0.0])
        y, converged, _ = solve_saddle(psi, y0, 1e-10, 100, split=1)
        assert bool(converged)
        self.z1_star, self.mu1 = float(y[0]), float(y[1])
        self.log_bound = float(psi(y))

    def proposals(self, key, n):
        L, loc = self.L, self.loc
        v = np.asarray(jax.random.uniform(key, (2, n), minval=1e-300))
        a1 = (self.x1_range[0] - loc[0]) / L[0, 0] - self.mu1
        b1 = (self.x1_range[1] - loc[0]) / L[0, 0] - self.mu1
        t1, logm1 = truncated_normal_icdf(jnp.full(n, a1), jnp.full(n, b1), v[0])
        z1 = self.mu1 + np.asarray(t1)
        x1 = loc[0] + L[0, 0] * z1
        lo_p, up_p = sections(self.G, self.h, x1)
        lo2, up2 = lo_p.max(0), up_p.min(0)
        c = loc[1] + L[1, 0] * z1
        t2, logm2 = truncated_normal_icdf(jnp.asarray((lo2 - c) / L[1, 1]), jnp.asarray((up2 - c) / L[1, 1]), v[1])
        x2 = c + L[1, 1] * np.asarray(t2)
        psi = np.asarray(logm1) + 0.5 * self.mu1**2 - self.mu1 * z1 + np.asarray(logm2)
        return np.c_[x1, x2], psi


def main():
    ps.apply()
    G, h = halfspaces(VERTICES)
    walk = PolygonWalk(G, h, LOC, COV)
    fig, axes = plt.subplots(1, 3, figsize=(ps.PAGE, 2.45), gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
    xlim = (-1.75, 2.15)
    poly = np.r_[VERTICES, VERTICES[:1]]
    x1_lo, x1_hi = walk.x1_range
    grid = np.linspace(x1_lo, x1_hi, 400)
    lo_p, up_p = sections(G, h, grid)
    blue, orange, green = ps.TAB10[0], ps.TAB10[1], ps.TAB10[2]

    # (a) the walk's intervals
    ax = axes[0]
    ylim_a = (-1.75, 3.35)
    x, psi = walk.proposals(jax.random.key(0), 40_000)
    acc = np.log(np.asarray(jax.random.uniform(jax.random.key(1), (len(x),)))) <= psi - walk.log_bound
    draws = x[acc][:1500]
    ax.plot(*draws.T, ".", color=ps.lighten(blue, 0.35), ms=1.6, alpha=0.6, label="exact draws", zorder=1)
    # each affine piece, extended beyond its edge: the lower endpoint is their maximum, the upper one their minimum
    for (v0, v1), gi in zip(zip(VERTICES, np.roll(VERTICES, -1, axis=0)), G):
        if abs(gi[1]) < 1e-12:
            continue
        seg = v0 + np.linspace(-0.45, 1.45, 2)[:, None] * (v1 - v0)  # the edge, extended along itself
        ax.plot(*seg.T, color=green if gi[1] < 0 else orange, lw=0.5, ls=(0, (3, 2)), alpha=0.7, zorder=2)
    ax.plot(grid, lo_p.max(0), color=ps.darken(green, 0.2), lw=1.6, zorder=3,
            label="$\\lambda_2=\\max_i(\\alpha_i+\\beta_i x_1)$")
    ax.plot(grid, up_p.min(0), color=ps.darken(orange, 0.1), lw=1.6, zorder=3,
            label="$\\upsilon_2=\\min_j(\\gamma_j+\\delta_j x_1)$")
    t = TAU_SHOWN * walk.L[1, 1]
    ax.plot(grid, soft(lo_p, t, upper=False), color=ps.darken(green, 0.2), lw=0.8, ls=":", zorder=3)
    ax.plot(grid, soft(up_p, t, upper=True), color=ps.darken(orange, 0.1), lw=0.8, ls=":", zorder=3,
            label=f"smoothed, $\\tau={TAU_SHOWN}$ (bound only)")
    for xc in [-0.9, 0.2, 1.25]:
        lp, up = sections(G, h, np.array([xc]))
        ax.plot([xc, xc], [lp.max(), up.min()], color="k", lw=1.0, zorder=4)
        ax.plot([xc, xc], [lp.max(), up.min()], "_", color="k", ms=5, mew=1.0, zorder=4)
    ax.plot([], [], "k-", lw=1.0, label="chords: $x_2$ given $x_1$")
    ax.plot([x1_lo, x1_hi], [ylim_a[0] + 0.15] * 2, color="k", lw=2.2, solid_capstyle="butt", zorder=4)
    ax.text(x1_lo - 0.08, ylim_a[0] + 0.15, "$P_1$", ha="right", va="center", fontsize=ps.NOTE)
    ax.set(xlim=xlim, ylim=ylim_a, xlabel="$x_1$", ylabel="$x_2$")
    ax.legend(loc="upper left", fontsize=ps.DENSE, borderaxespad=0.25, handlelength=1.4, labelspacing=0.2)
    ax.text(0.96, 0.97, "(a) walk\nintervals", transform=ax.transAxes, ha="right", va="top", fontsize=ps.PANEL)

    # (b) one round of tilted proposals
    ax = axes[1]
    ylim_b = (-2.8, 3.05)
    g = np.stack(np.meshgrid(np.linspace(*xlim, 200), np.linspace(*ylim_b, 200)), -1)
    ax.contour(g[..., 0], g[..., 1], st.multivariate_normal(LOC, COV).pdf(g), levels=6, colors="0.6",
               linewidths=0.5)
    ax.plot(*poly.T, color="k", lw=0.9)
    xb, psib = walk.proposals(jax.random.key(2), 400)
    accb = np.log(np.asarray(jax.random.uniform(jax.random.key(3), (400,)))) <= psib - walk.log_bound
    ax.plot(*xb[accb].T, "o", color=blue, ms=2.2, mew=0, alpha=0.8, label=f"accepted ({accb.sum()})")
    ax.plot(*xb[~accb].T, "x", color="0.45", ms=2.4, mew=0.6, label=f"rejected ({(~accb).sum()})")
    ax.plot(*LOC, "+", color="k", ms=6, mew=1.2, label="mean of $N(m,\\Sigma)$")
    P = float(np.mean(np.exp(psi)))
    ax.set(xlim=xlim, ylim=ylim_b, xlabel="$x_1$")
    ax.legend(loc="lower left", fontsize=ps.NOTE, borderaxespad=0.25, handlelength=1.2, labelspacing=0.2)
    alpha = P / np.exp(walk.log_bound)
    ax.text(0.03, 0.97, f"(b) 400 tilted proposals,\n$\\alpha=P/e^{{\\psi^*}}={alpha:.2f}$",
            transform=ax.transAxes, ha="left", va="top", fontsize=ps.PANEL)
    print("acceptance (a, b)", acc.mean(), "estimate", P / np.exp(walk.log_bound), "P", P)

    # (c) acceptance against dimension, from the result file
    ax = axes[2]
    recs = json.loads((ROOT / "benchmarks" / "results" / "polytope_acceptance.json").read_text())["records"]
    tight = [r for r in recs if not r.get("loose")]
    loose = [r for r in recs if r.get("loose")]
    d = [r["d"] for r in tight]
    for key, fmt, color, label in [("linear", "s-", orange, "LinearTruncatedMVN, rejection rows"),
                                   ("folded", "^-", green, "rows in the walk, no projection"),
                                   ("default", "o-", blue, "projection, same basis and order"),
                                   ("second_differences_reversed", "D-", ps.TAB10[4], "projection, curvatures first")]:
        ax.semilogy(d, [r[key]["acceptance"] for r in tight], fmt, color=color, ms=3.5, label=label)
    keys = ("linear", "folded", "default", "second_differences_reversed")
    spread = max(max(r[k]["acceptance"] for k in keys) / min(r[k]["acceptance"] for k in keys) - 1 for r in loose)
    ax.semilogy([r["d"] for r in loose], [r["linear"]["acceptance"] for r in loose], color="0.45", lw=0.9,
                ls=(0, (4, 2)), label=f"bounds $\\pm1$: all within {100 * spread:.0f}%")
    ax.set(xlabel="knots $d$", ylabel="acceptance rate $\\alpha$", ylim=(1e-64, 1e3), xlim=(3, 107))
    ax.set_yticks([10.0**k for k in range(0, -61, -10)])
    ax.yaxis.set_minor_locator(plt.NullLocator())
    handles, labels = ax.get_legend_handles_labels()  # top to bottom in the order of the lines
    ax.legend([handles[k] for k in (4, 3, 2, 1, 0)], [labels[k] for k in (4, 3, 2, 1, 0)], loc="lower left",
              fontsize=ps.DENSE, borderaxespad=0.25, handlelength=1.5, labelspacing=0.2)
    ax.text(0.98, 0.56, "(c) convexity,\nbounds $\\pm0.5$", transform=ax.transAxes, ha="right", va="center",
            fontsize=ps.PANEL)
    fig.tight_layout(w_pad=0.8)
    ps.save(fig, ROOT / "docs" / "figures" / "polytope")


if __name__ == "__main__":
    main()
