# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""A lighter title-page figure than docs/make_headline_figure.py (docs/figures/teaser.pdf and .png): speed, accuracy
and scope in one strip at the text width.

    JAX_PLATFORMS=cpu uv run --group bench python docs/make_teaser_figure.py

left: exact tiltax draws from six classes in 2-D, drawn with the code of docs/make_gallery_figure.py;
middle: the time for n exact draws in d = 100 (the data of the headline figure's panel (a)) for tiltax on the GPU and
the CPU, R TruncatedNormal and Julia TruncatedMVN.jl on one core, and Julia on all cores (star);
right: the relative error against the time per estimate of P(X_i >= 3 for all i) in d = 100 (the headline figure's panel
(b)) for tiltax, R TruncatedNormal and the two Genz-type estimators of SciPy and R mvtnorm.
Series are labelled at the data instead of in a legend, and the panels have no titles (the caption names them by
position).
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs"))
import make_gallery_figure as gallery  # sets JAX_PLATFORMS=cpu unless set
import make_headline_figure as hf

import benchmarks.plotstyle as ps
from benchmarks.plots import log_axes, powers_of_ten, seconds, table

TN_QMC = ("r-truncatednormal-qmc", None)
SCIPY, MVTNORM = hf.GENZ[0], hf.GENZ[1]
SAMPLERS = [hf.GPU, hf.CPU, hf.JULIA, hf.TN]
ESTIMATORS = [hf.GPU, hf.CPU, TN_QMC, SCIPY, MVTNORM]
NAMES = {hf.GPU: "tiltax GPU", hf.CPU: "tiltax CPU", hf.JULIA: "Julia, 1 core", hf.TN: "R TruncatedNormal",
         TN_QMC: "R TruncatedNormal", SCIPY: "SciPy", MVTNORM: "R mvtnorm"}
# the six classes of the left panel: gallery key and its title
CLASSES = [("box", "box"), ("polytope", "polytope"), ("order", "order"),
           ("outside", "outside a box"), ("ellipsoid", "ellipsoid"), ("mixture", "mixture")]
OURS = {hf.GPU, hf.CPU}
DRAWS = 400
H = 2.0  # figure height (in)


def axes_in(fig, left, bottom, width, height):
    """Axes at a position given in inches."""
    W, Hf = fig.get_size_inches()
    return fig.add_axes([left / W, bottom / Hf, width / W, height / Hf])


def line(key):
    """The series style, with tiltax's lines thicker and on top."""
    return ps.style(*key) | (dict(lw=2.0, zorder=4) if key in OURS else dict(zorder=3))


def weight(key):
    return "bold" if key in OURS else "normal"


def sampling(ax):
    recs = hf.records("sampling_gpu", "sampling_cpu", "baselines_sampling")
    for key in SAMPLERS:
        ax.plot(*table(recs, "n", "sample", method=key[0], dtype=key[1], d=hf.D), **line(key))
    n_all, t_all, cores = hf.julia_all_cores()
    ax.plot([n_all], [t_all], linestyle="none", **hf.julia_all_style())
    n_gpu, t_gpu = table(recs, "n", "sample", method=hf.GPU[0], dtype=hf.GPU[1], d=hf.D)
    t_gpu_all = t_gpu[n_gpu == n_all][0]
    x = n_all * 0.7
    ax.annotate("", (x, t_gpu_all), xytext=(x, t_all),
                arrowprops=dict(arrowstyle="<->", color="0.3", lw=0.7, shrinkA=1.5, shrinkB=1.5))
    ax.text(x / 1.15, np.sqrt(t_gpu_all * t_all), f"{t_all / t_gpu_all:.0f}$\\times$", ha="right", va="center",
            fontsize=ps.NOTE, color="0.2")
    log_axes(ax, "exact draws $n$", "sampling time")
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=12))
    ax.xaxis.set_major_formatter(FuncFormatter(powers_of_ten))
    ax.yaxis.set_major_locator(LogLocator(base=100, numticks=12))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(1.0,), numticks=24))
    ax.yaxis.set_major_formatter(FuncFormatter(seconds))
    ax.set_xlim(55, 2e7)
    ax.set_ylim(5e-4, 2.5e3)
    # labels inside the axes: the CPU samplers stacked in the empty upper left, in the order of their lines (the star
    # with its marker), and tiltax GPU under its line
    stack = [(hf.TN, NAMES[hf.TN]), (hf.JULIA, NAMES[hf.JULIA]), (None, f"Julia, {cores} cores"),
             (hf.CPU, NAMES[hf.CPU])]
    for k, (key, text) in enumerate(stack):
        y, x = 0.95 - 0.1 * k, 0.04
        if key is None:
            ax.plot([0.065], [y - 0.035], transform=ax.transAxes, linestyle="none", clip_on=False,
                    **hf.julia_all_style(4.0))
            key, x = hf.JULIA, 0.1
        ax.text(x, y, text, transform=ax.transAxes, ha="left", va="top", fontsize=ps.NOTE,
                color=ps.darken(ps.SERIES[key][0], 0.15), fontweight=weight(key))
    ax.annotate(NAMES[hf.GPU], (1e4, t_gpu[n_gpu == 1e4][0]), xytext=(0, -4), textcoords="offset points", ha="center",
                va="top", fontsize=ps.NOTE, color=ps.darken(ps.SERIES[hf.GPU][0], 0.15), fontweight="bold")


def probability(ax):
    recs = hf.records("probability_gpu", "probability_cpu", "probability_scipy", "baselines_probability")
    curves = {}
    for key in ESTIMATORS:
        match = dict(method=key[0], d=hf.D, a=hf.A_PROBABILITY) | ({"dtype": key[1]} if key[1] else {})
        t = table(recs, "budget", "time", **match)[1]
        e = table(recs, "budget", "rel_err", **match)[1]
        ax.plot(t, e, **line(key))
        curves[key] = (t, e)
    # the Genz-type estimators: no correct digit at any budget
    ax.axhspan(0.1, 1e3, color=ps.lighten(ps.SERIES[SCIPY][0], 0.88), lw=0, zorder=0)
    log_axes(ax, "time per estimate", "relative error")
    ax.xaxis.set_major_locator(LogLocator(base=100, numticks=12))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=(1.0,), numticks=24))
    ax.xaxis.set_major_formatter(FuncFormatter(seconds))
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=12))
    ax.yaxis.set_major_formatter(FuncFormatter(powers_of_ten))
    ax.set_xlim(4e-3, 3e2)
    ax.set_ylim(1e-5, 40)
    return curves


def label_probability(ax, curves):
    def at(key, k, text, dx, dy, ha, va):
        t, e = curves[key]
        ax.annotate(text, (t[k], e[k]), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                    fontsize=ps.NOTE, color=ps.darken(ps.SERIES[key][0], 0.15), fontweight=weight(key))

    at(hf.GPU, -1, NAMES[hf.GPU], 0, -5, "center", "top")
    at(hf.CPU, -1, NAMES[hf.CPU], 0, -5, "center", "top")
    at(TN_QMC, 0, NAMES[TN_QMC], -2, 2.5, "left", "bottom")
    at(SCIPY, 0, NAMES[SCIPY], 0, -5, "left", "top")
    at(MVTNORM, -1, NAMES[MVTNORM], 2, 6.5, "right", "bottom")
    ax.text(0.04, 0.965, "Genz type: no correct digit", transform=ax.transAxes, ha="left", va="top", fontsize=ps.NOTE,
            color=ps.darken(ps.SERIES[SCIPY][0], 0.35))


def scope(fig, left, bottom, width, height, xs):
    """The six classes in a 2 x 3 grid of small squares with a title above each."""
    cols, rows, gap, head = 3, 2, 0.07, 0.15
    side = min((width - (cols - 1) * gap) / cols, (height - rows * head - (rows - 1) * 0.02) / rows)
    x0 = left + (width - cols * side - (cols - 1) * gap) / 2
    bottom += height - rows * (side + head) - (rows - 1) * 0.02  # top-aligned
    for k, (key, name) in enumerate(CLASSES):
        r, c = divmod(k, cols)
        ax = axes_in(fig, x0 + c * (side + gap), bottom + (rows - 1 - r) * (side + head + 0.02), side, side)
        ax.set_facecolor(gallery.TH["card"])
        gallery.draw_set(ax, key)
        gallery.contours(ax, key)
        x = xs[key][:DRAWS]
        ax.scatter(x[:, 0], x[:, 1], s=0.8, color=ps.TAB10[0], alpha=0.8, linewidths=0, rasterized=True, zorder=2)
        ax.set(xlim=(-gallery.LIM, gallery.LIM), ylim=(-gallery.LIM, gallery.LIM), xticks=[], yticks=[])
        ax.minorticks_off()
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(name, fontsize=ps.NOTE, pad=1.5)


def main():
    xs = gallery.compute()
    ps.apply()
    fig = plt.figure(figsize=(ps.TEXT, H))
    bottom, top = 0.36, 0.05
    ah = H - bottom - top
    scope(fig, 0.0, 0.02, 2.05, H - 0.02 - top, xs)
    ax0 = axes_in(fig, 2.55, bottom, 1.7, ah)
    ax1 = axes_in(fig, 4.8, bottom, 1.65, ah)
    sampling(ax0)
    curves = probability(ax1)
    label_probability(ax1, curves)
    ps.save(fig, ROOT / "docs" / "figures" / "teaser")


if __name__ == "__main__":
    main()
