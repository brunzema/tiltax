# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""The figure of normal distributions truncated to unions of boxes (docs/figures/union.pdf and .png).

    uv run --group bench python docs/make_union_figure.py

(a) the complement of a box, split into disjoint boxes, with exact draws colored by piece; (b) a union of three
overlapping quadrilaterals (polytopes), sampled with the Karp-Luby weight 1 / N(x); (c) the relative error of P(X
outside a box) for an equicorrelated normal in d = 10: the union estimator against 1 - P-hat(box), whose absolute error
is that of P-hat(box).
"""

import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as st
from matplotlib.patches import Polygon, Rectangle
from scipy import integrate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmarks.plotstyle as ps
from tiltax import TruncatedMVN, TruncatedUnion

LOC = np.array([0.3, -0.2])
COV = np.array([[1.0, 0.6], [0.6, 1.0]])


def equicorrelated_outside(d, rho, a):
    """P(max_i |X_i| > a) for the equicorrelated standard normal, by a 1-d integral without cancellation."""
    s = np.sqrt(1 - rho)

    def integrand(w):
        q = st.norm.cdf((-a - np.sqrt(rho) * w) / s) + st.norm.sf((a - np.sqrt(rho) * w) / s)
        return st.norm.pdf(w) * -np.expm1(d * np.log1p(-np.minimum(q, 1.0 - 1e-16)))

    return integrate.quad(integrand, -40, 40, epsabs=0, epsrel=1e-12, limit=500, points=[0.0])[0]


def quadrilateral(center, angle, across, along, shear=0.0):
    """Two rows and their bounds: a rectangle of half-widths (across, along) rotated by `angle` degrees about `center`,
    or a parallelogram if the second row is sheared."""
    t = np.deg2rad(angle)
    normal = np.array([-np.sin(t), np.cos(t)])
    a = np.stack([normal, np.array([np.cos(t), np.sin(t)]) + shear * normal])
    c = a @ np.asarray(center)
    return a, c - np.array([across, along]), c + np.array([across, along])


def contours(ax, lim):
    g = np.stack(np.meshgrid(np.linspace(*lim[0], 200), np.linspace(*lim[1], 200)), -1)
    dens = st.multivariate_normal(LOC, COV).pdf(g)
    ax.contour(g[..., 0], g[..., 1], dens, levels=6, colors="0.6", linewidths=0.5)


def main():
    ps.apply()
    fig, axes = plt.subplots(1, 3, figsize=(ps.PAGE, 2.3), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    lim = ((-3.2, 3.2), (-3.2, 3.2))

    # (a) the complement of a box: four non-empty pieces in 2-d, disjoint
    ax = axes[0]
    lower, upper = np.array([-1.0, -0.8]), np.array([1.2, 1.0])
    out = TruncatedUnion.outside(LOC, COV, lower, upper)
    x = np.asarray(out.sample(jax.random.key(0), 1500))
    first = np.argmax(~((x >= lower) & (x <= upper)), axis=1)  # the first coordinate outside: the piece
    piece = 2 * first + (x[np.arange(len(x)), first] > upper[first])
    contours(ax, lim)
    names = ["$x_1<l_1$", "$x_1>u_1$", "$x_2<l_2$", "$x_2>u_2$"]
    for k in range(4):
        sel = piece == k
        ax.scatter(*x[sel].T, s=2, color=ps.TAB10[k], lw=0, label=names[k], rasterized=True)
    ax.add_patch(Rectangle(lower, *(upper - lower), fill=False, lw=1.2, color="k"))
    ax.set(xlim=lim[0], ylim=lim[1], xlabel="$x_1$", ylabel="$x_2$")
    ax.text(0.03, 0.97, "(a) outside a box", transform=ax.transAxes, va="top", fontsize=ps.PANEL)
    center = [(0.5 * (lower[i] + upper[i]) - lim[i][0]) / (lim[i][1] - lim[i][0]) for i in range(2)]  # inside the box
    ax.legend(loc="center", bbox_to_anchor=center, fontsize=ps.NOTE, markerscale=2.5, handletextpad=0.1, frameon=True,
              framealpha=0.9, edgecolor="none", borderpad=0.3, ncol=2, columnspacing=0.5)

    # (b) a union of overlapping polytopes: three tilted quadrilaterals (two rows each) that overlap near the mean, so a
    # draw can lie in one, two or all three pieces
    ax = axes[1]
    pieces = [quadrilateral((-0.8, -0.3), 10, 0.9, 0.9), quadrilateral((0.3, 0.2), 35, 0.7, 1.1),
              quadrilateral((0.2, -1.0), -15, 0.6, 1.3, shear=0.5)]
    A, lows, highs = map(np.stack, zip(*pieces))
    union = TruncatedUnion.create(LOC, COV, lows, highs, A=A)
    x = np.asarray(union.sample(jax.random.key(1), 1500))
    ax_ = np.einsum("kmd,nd->nkm", A, x)
    count = np.sum(np.all((ax_ >= lows - 1e-9) & (ax_ <= highs + 1e-9), axis=-1), axis=1)
    contours(ax, lim)
    for c, color, name in [(1, ps.TAB10[0], "in 1 piece"), (2, ps.TAB10[1], "in 2 pieces"),
                           (3, ps.TAB10[3], "in 3 pieces")]:
        ax.scatter(*x[count == c].T, s=2, color=color, lw=0, label=name, rasterized=True)
    for a, lo, up in zip(A, lows, highs):  # the corners: A^-1 of the corners of the box of rows
        corners = np.array([[lo[0], lo[1]], [up[0], lo[1]], [up[0], up[1]], [lo[0], up[1]]]) @ np.linalg.inv(a).T
        ax.add_patch(Polygon(corners, closed=True, fill=False, lw=1.0, color="k"))
    ax.set(xlim=lim[0], ylim=lim[1], xlabel="$x_1$")
    ax.text(0.03, 0.97, "(b) union of polytopes", transform=ax.transAxes, va="top", fontsize=ps.PANEL)
    ax.legend(loc="lower left", fontsize=ps.NOTE, markerscale=2.5, handletextpad=0.1, borderaxespad=0.2)
    print("draws in 1, 2, 3 pieces:", [int(np.sum(count == c)) for c in (1, 2, 3)])

    # (c) relative error of P(outside) against its size
    ax = axes[2]
    d, rho = 10, 0.5
    cov = rho * np.ones((d, d)) + (1 - rho) * np.eye(d)
    rows = []
    for i, a in enumerate(np.linspace(2.5, 8.0, 12)):
        exact = equicorrelated_outside(d, rho, a)
        log_u, rel_u = TruncatedUnion.outside(np.zeros(d), cov, -a, a, pilot=0).log_normalizer(
            jax.random.key(10 + i), 50_000)
        log_b, rel_b = TruncatedMVN.create(np.zeros(d), cov, -a, a, pilot=0).log_normalizer(
            jax.random.key(50 + i), 50_000)
        rows.append((exact, abs(np.exp(float(log_u)) / exact - 1), float(rel_u),
                     abs(-np.expm1(float(log_b)) / exact - 1), float(rel_b) * np.exp(float(log_b)) / exact))
    exact, err_u, bar_u, err_b, bar_b = map(np.array, zip(*rows))
    ax.loglog(exact, np.maximum(err_u, 1e-12), "o-", color=ps.TAB10[0], ms=3.5, label="union of $2d$ boxes")
    ax.loglog(exact, bar_u, "--", color=ps.TAB10[0], lw=1.0)
    ax.loglog(exact, np.maximum(err_b, 1e-12), "s-", color=ps.TAB10[1], ms=3.5, label=r"$1-\hat P(\mathrm{box})$")
    ax.loglog(exact, bar_b, "--", color=ps.TAB10[1], lw=1.0)
    ax.plot([], [], "--", color="0.4", lw=1.0, label="estimated error")
    ax.axhline(1.0, color="0.4", lw=0.8, ls=":")
    ax.set(xlabel=r"$P(X\notin\mathrm{box})$, $d=10$, $\rho=1/2$", ylabel="relative error", ylim=(1e-10, 30))
    ax.invert_xaxis()
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.47), fontsize=ps.NOTE, ncol=1, borderaxespad=0.3)
    ax.text(0.03, 0.03, "(c) failure probability", transform=ax.transAxes, va="bottom", ha="left", fontsize=ps.PANEL)
    fig.tight_layout(w_pad=0.6)
    ps.save(fig, Path(__file__).parent / "figures" / "union")
    for exact, err_u, bar_u, err_b, bar_b in rows:
        print(f"P = {exact:.3e}  union err {err_u:.1e} (bar {bar_u:.1e})  1-P(box) err {err_b:.1e} (bar {bar_b:.1e})")


if __name__ == "__main__":
    main()
