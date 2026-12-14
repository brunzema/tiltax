# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Paul Brunzema
"""The figure of the normal truncated to an ellipsoid (docs/figures/ellipsoid.pdf and .png).

    uv run --group bench python docs/make_ellipsoid_figure.py

(a) a correlated normal in 2-d truncated to an ellipse: exact draws over the contours of the untruncated density, and
the walk's geometry: the first walk coordinate is confined to a strip between two tangents of the ellipse, the second
to a chord of the ellipse given the first. (b) P(|Y| <= r) for Y ~ N(delta, I) in d = 6, |delta| = 1, against r: tiltax,
SciPy's noncentral chi-square (exact) and plain Monte Carlo with 10^6 draws. (c) The relative errors of (b) against P.
(d) Acceptance rates for a ball around the mean, against d: the walk without the radial tilt (P / exp(psi*) at
theta = 0, which tends to V_d / 2^d for small balls) and with it (about 1 / sqrt(pi d)).
"""

import math
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy import stats
from scipy.special import erf, gammaln

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmarks.plotstyle as ps
from tiltax._ellipsoid import EllipsoidTruncatedMVN

LOC = np.array([0.6, -0.4])
COV = np.array([[1.0, 0.7], [0.7, 1.2]])
CENTER, A, RADIUS = np.array([0.2, 0.1]), np.array([[1.5, -0.6], [-0.6, 1.0]]), 1.0
D, NC = 6, 1.0  # panels (b) and (c)
TILT, PLAIN, SCIPY, MC = ps.TAB10[0], ps.TAB10[1], "0.2", ps.TAB10[5]
OPAQUE = dict(frameon=True, facecolor="white", edgecolor="none", framealpha=0.92, borderpad=0.3)  # legends over lines


def ellipse(t, k=400):
    # The boundary lam_1 y_1^2 + lam_2 y_2^2 = r^2 in the walk's coordinates y, mapped by x = loc + chol (y - offset).
    a = np.linspace(0, 2 * np.pi, k)
    y = np.stack([np.cos(a), np.sin(a)]) * (float(t.radius) / np.sqrt(np.asarray(t.eigenvalues)))[:, None]
    return LOC[:, None] + np.asarray(t.chol) @ (y - np.asarray(t.offset)[:, None])


def panel_geometry(ax):
    t = EllipsoidTruncatedMVN.create(LOC, COV, CENTER, RADIUS, A=A)
    x = np.asarray(t.sample(jax.random.key(0), 1500))
    chol, off, lam, r = (np.asarray(a) for a in (t.chol, t.offset, t.eigenvalues, t.radius))
    to_x = lambda y: LOC + chol @ (np.asarray(y) - off)  # walk coordinates y -> x
    g = np.stack(np.meshgrid(np.linspace(-2.6, 3.0, 200), np.linspace(-3.0, 2.6, 200)), -1)
    dens = np.exp(np.asarray(t._log_density(g)))
    ax.contour(g[..., 0], g[..., 1], dens, levels=6, colors="0.6", linewidths=0.6)
    ax.scatter(*x.T, s=2, color=TILT, lw=0, alpha=0.6, rasterized=True, label="exact draws")
    ax.plot(*ellipse(t), color="k", lw=1.1)
    # The strip |y_1| <= h_1 and chords |y_2| <= h_2(y_1) for a few y_1.
    h1 = r / math.sqrt(lam[0])
    for s in (-1, 1):
        ends = np.stack([to_x([s * h1, -2.4]), to_x([s * h1, 2.4])])
        ax.plot(*ends.T, color=PLAIN, lw=0.9, ls=(0, (4, 2)))
    for i, u in enumerate([-0.75, 0.0, 0.55]):
        y1 = u * h1
        h2 = math.sqrt(max(r**2 - lam[0] * y1**2, 0.0) / lam[1])
        ends = np.stack([to_x([y1, -h2]), to_x([y1, h2])])
        ax.plot(*ends.T, color=PLAIN, lw=1.6, solid_capstyle="butt", label="chords $|y_2|\\leq h_2(y_1)$" if i == 0
                else None)
    ax.plot([], [], color=PLAIN, lw=0.9, ls=(0, (4, 2)), label="strip $|y_1|\\leq h_1$")
    ax.plot(*LOC, "+", color="k", ms=6, mew=1.0)
    ax.set(xlim=(-2.6, 3.0), ylim=(-3.0, 3.2), xlabel="$x_1$", ylabel="$x_2$", aspect="equal")
    ax.legend(loc="lower center", fontsize=ps.DENSE, markerscale=3, handlelength=1.4, borderaxespad=0.2, **OPAQUE)
    ax.text(0.03, 0.97, "(a) draws and walk", transform=ax.transAxes, va="top", fontsize=ps.PANEL,
            bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.85))
    print(f"(a) acceptance {float(t.acceptance_rate):.2f}, theta {float(t.radial_tilt):.3g}")


def small_balls():
    radii = np.geomspace(1e-3, 3.0, 15)
    loc = np.r_[math.sqrt(NC), np.zeros(D - 1)]
    rng = np.random.default_rng(1)
    mc_r2 = np.sum((rng.standard_normal((10**6, D)) + loc) ** 2, axis=1)
    rows = []
    for i, r in enumerate(radii):
        t = EllipsoidTruncatedMVN.create(loc, np.eye(D), np.zeros(D), r)
        log_p, rel_err = t.log_normalizer(jax.random.key(i))
        hits = int(np.sum(mc_r2 <= r**2))
        rows.append((r, stats.ncx2.logcdf(r**2, D, NC), float(log_p), float(rel_err), hits))
        print(f"(b) r = {r:.3g}: P = {math.exp(rows[-1][1]):.3e}, tiltax / exact - 1 = "
              f"{math.expm1(float(log_p) - rows[-1][1]):+.1e} (rel. err. {float(rel_err):.0e}), MC hits {hits}")
    return np.array(rows)


def panel_probability(ax, rows):
    r, exact, est, err, hits = rows.T
    ax.plot(r, np.exp(exact), color=SCIPY, lw=1.0, label="SciPy ncx2 (exact)")
    ax.plot(r, np.exp(est), "o", ms=3.5, color=TILT, mec=ps.darken(TILT, 0.3), mew=0.6, label="tiltax ($n=10^4$)")
    seen = hits > 0
    ax.plot(r[seen], hits[seen] / 1e6, "s", ms=3.5, mfc="none", color=MC, mew=0.8, label="Monte Carlo ($10^6$)")
    ax.plot(r[~seen], np.full((~seen).sum(), 2e-27), "v", ms=3.5, mfc="none", color=MC, mew=0.8)
    ax.set(xscale="log", yscale="log", xlabel="radius $r$", ylabel=r"$P(|Y|\leq r)$", ylim=(1e-27, 5))
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.08), fontsize=ps.NOTE, handlelength=1.4, borderaxespad=0.2)
    ax.text(0.03, 0.97, f"(b) small balls,\n$d={D}$", transform=ax.transAxes, va="top", fontsize=ps.PANEL)


def panel_errors(ax, rows):
    r, exact, est, err, hits = rows.T
    p = np.exp(exact)
    order = np.argsort(p)
    ax.plot(p[order], err[order], color=TILT, lw=1.0, label="tiltax, reported")
    ax.plot(p, np.abs(np.expm1(est - exact)), "o", ms=3.5, color=TILT, mec=ps.darken(TILT, 0.3), mew=0.6,
            label="tiltax, actual")
    grid = np.geomspace(1e-27, 1.0, 200)
    ax.plot(grid, np.sqrt((1 - grid) / (1e6 * grid)), color=MC, lw=1.0, ls=(0, (4, 2)), label="Monte Carlo, std.")
    seen = hits > 0
    ax.plot(p[seen], np.abs(hits[seen] / 1e6 / p[seen] - 1), "s", ms=3.5, mfc="none", color=MC, mew=0.8,
            label="Monte Carlo, actual")
    ax.set(xscale="log", yscale="log", xlabel=r"$P$", ylabel="relative error", ylim=(1e-6, 1e3), xlim=(1e-27, 3))
    ax.set_xticks([1e-25, 1e-15, 1e-5])
    ax.legend(loc="upper left", fontsize=ps.NOTE, handlelength=1.6, borderaxespad=0.2, **OPAQUE)
    ax.text(0.03, 0.03, "(c) relative errors", transform=ax.transAxes, va="bottom", fontsize=ps.PANEL)


def panel_acceptance(ax):
    dims = np.array([1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120])
    for r, marker in [(0.1, "o"), (1.0, "s")]:
        tilted, plain = [], []
        for d in dims:
            t = EllipsoidTruncatedMVN.create(np.zeros(d), np.eye(d), np.zeros(d), r, pilot=0)
            log_p = stats.chi2.logcdf(r**2, d)
            tilted.append(math.exp(log_p - float(t.log_bound)))
            # Without the radial tilt the bound of a ball around the mean is d log P(|Z| < r) (mu = 0 by symmetry).
            plain.append(math.exp(log_p - d * math.log(erf(r / math.sqrt(2)))))
        print(f"(d) r = {r}: tilted {np.round(tilted, 3)}, plain {np.array(plain)}")
        ax.plot(dims, tilted, marker=marker, ms=3.5, color=TILT, mec=ps.darken(TILT, 0.3), mew=0.6, lw=1.0)
        ax.plot(dims, plain, marker=marker, ms=3.5, color=PLAIN, mfc="none", mew=0.8, lw=1.0)
    grid = np.geomspace(1, 120, 100)
    ax.plot(grid, 1 / np.sqrt(np.pi * grid), color="0.35", lw=0.9, ls=(0, (1, 1.5)))
    vol = np.exp(0.5 * grid * np.log(np.pi) - gammaln(grid / 2 + 1) - grid * np.log(2))
    ax.plot(grid, vol, color="0.35", lw=0.9, ls=(0, (4, 2)))
    ax.annotate(r"$1/\sqrt{\pi d}$", (40, 1 / np.sqrt(np.pi * 40)), xytext=(0, -5), textcoords="offset points",
                ha="center", va="top", fontsize=ps.NOTE, color="0.3")
    ax.annotate(r"$V_d/2^d$", (6, np.exp(3 * np.log(np.pi) - gammaln(4) - 6 * np.log(2))), xytext=(-4, -2),
                textcoords="offset points", ha="right", va="top", fontsize=ps.NOTE, color="0.3")
    ax.set(xscale="log", yscale="log", xlabel="dimension $d$", ylabel="acceptance rate", ylim=(1e-12, 1e4))
    ax.set_yticks([1e-12, 1e-9, 1e-6, 1e-3, 1e0])
    handles = [Line2D([], [], color=TILT, lw=1.0, label="tilted"), Line2D([], [], color=PLAIN, lw=1.0, label="plain"),
               Line2D([], [], color="0.4", marker="o", ms=3.5, ls="none", label="$r=0.1$"),
               Line2D([], [], color="0.4", marker="s", ms=3.5, ls="none", label="$r=1$")]
    ax.legend(handles=handles, loc="lower left", fontsize=ps.NOTE, handlelength=1.4, borderaxespad=0.2)
    ax.text(0.97, 0.97, "(d) ball around\nthe mean", transform=ax.transAxes, va="top", ha="right",
            fontsize=ps.PANEL)


def main():
    ps.apply()
    rows = small_balls()
    fig, axes = plt.subplots(1, 4, figsize=(ps.PAGE, 2.3), gridspec_kw=dict(width_ratios=[1.05, 1, 1, 1]))
    panel_geometry(axes[0])
    panel_probability(axes[1], rows)
    panel_errors(axes[2], rows)
    panel_acceptance(axes[3])
    fig.tight_layout(w_pad=0.5)
    ps.save(fig, Path(__file__).parent / "figures" / "ellipsoid")


if __name__ == "__main__":
    main()
