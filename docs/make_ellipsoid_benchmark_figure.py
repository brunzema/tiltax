# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Paul Brunzema
"""The figure of the comparison with quadratic-form methods (docs/figures/ellipsoid_benchmark.pdf and .png).

    JAX_PLATFORMS=cpu uv run --group bench python docs/make_ellipsoid_benchmark_figure.py

From benchmarks/results/ellipsoid_baselines.json:
(a), (b) one row per method, one dot per problem at its -log10 P, colored by the class of its median relative error
over 10 seeds (n = 10^4 for the Monte Carlo methods); problems at the same P sit side by side in a small block, the best
first; the number of failures (error above 0.1) at the right of each row. (c) Reported against actual relative errors,
with the share within a factor of two. (d) Median time per estimate against d: tiltax, the twist and Ben Issaid et al.,
the deterministic methods as the range of their medians. (e) Acceptance of exact sampling, tiltax over the twist, on a
linear axis, colored by d. (f) Median time per exact draw. Line style: solid CPU float64, dashed GPU float64, dotted
GPU float32.
"""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import ScaledTranslation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmarks.plotstyle as ps
from benchmarks.common import RESULTS

N = 10_000  # points per estimate of the Monte Carlo methods in (a)-(d)
FAIL = 0.1  # relative error counted as a failure (the text's "error above 10%")
EQUAL = {"ball", "ball-offset"}
T = ps.TAB10

# families: tiltax blues, the other importance samplers red and orange, naive Monte Carlo gray, the deterministic
# methods (series and numerical inversion) purple
BLUE, BLUE_LIGHT = T[0], ps.lighten(T[0], 0.45)
RED, ORANGE, GRAY, PURPLE = T[3], T[1], T[7], T[4]

# (a), (b): rows from the top; (method, label, label color)
ROWS = [("tiltax", "tiltax (ours)", BLUE), ("twist-numpy", "exponential twist", RED),
        ("issaid-numpy", "Ben Issaid et al.", ORANGE), ("naive-mc", "naive Monte Carlo", GRAY),
        ("imhof-tight", "Imhof (tight tol.)", PURPLE), ("davies-tight", "Davies (acc $10^{-10}$)", PURPLE),
        ("ruben", "Ruben series", PURPLE), ("gx2", "gx2 (auto)", PURPLE), ("scipy", "SciPy chi2 / ncx2", PURPLE)]
N_MC = 4  # the first rows are the Monte Carlo methods
# error classes: upper bound, label, color (dark = accurate); failures are black crosses
GREENS = plt.get_cmap("Greens")
CLASSES = [(1e-10, r"$\leq 10^{-10}$", GREENS(0.95)), (1e-4, r"$10^{-10}$ to $10^{-4}$", GREENS(0.6)),
           (1e-2, r"$10^{-4}$ to $10^{-2}$", GREENS(0.36)), (FAIL, r"$10^{-2}$ to $0.1$", GREENS(0.14))]
BLOCK_ROWS = 5  # dots per column of a block of problems at the same P
DOT = 2.3  # points between dots of a block
X_LIM = (0.03, 160)

# (d), (f): (method, part, dtype) -> (color, marker, line style)
LINES = {("tiltax", "cpu-ryzen", "float64"): (BLUE, "o", "-"), ("tiltax", "gpu", "float64"): (BLUE_LIGHT, "o", "--"),
         ("tiltax", "gpu", "float32"): (BLUE, "o", ":"), ("twist-numpy", "cpu-ryzen", "float64"): (RED, "v", "-"),
         ("twist-jax", "gpu", "float64"): (ps.lighten(RED, 0.4), "v", "--"),
         ("twist-jax", "gpu", "float32"): (RED, "v", ":"), ("issaid-numpy", "cpu-ryzen", "float64"): (ORANGE, "s", "-")}
TIME_ESTIMATE = [("twist-numpy", "cpu-ryzen", "float64"), ("issaid-numpy", "cpu-ryzen", "float64"),
                 ("twist-jax", "gpu", "float64"), ("tiltax", "cpu-ryzen", "float64"), ("tiltax", "gpu", "float64")]
DETERMINISTIC = ["imhof-tight", "davies-tight", "ruben", "gx2", "scipy"]
TIME_SAMPLE = [("twist-numpy", "cpu-ryzen", "float64"), ("twist-jax", "gpu", "float64"),
               ("twist-jax", "gpu", "float32"), ("tiltax", "cpu-ryzen", "float64"), ("tiltax", "gpu", "float64"),
               ("tiltax", "gpu", "float32")]


def load():
    res = json.loads((RESULTS / "ellipsoid_baselines.json").read_text())
    return [r for r in res["records"] if r.get("status") != "failed"]


def pick(recs, method, part, dtype, kind="single", n=None):
    return [r for r in recs if (r["method"], r["part"], r["dtype"], r.get("kind")) == (method, part, dtype, kind)
            and (n is None or r.get("n") in (None, n))]


def rarity(log_p):
    return -np.asarray(log_p) / np.log(10)


def error_class(e):
    """Index into CLASSES, or len(CLASSES) for a failure (an estimate of 0 has error 1, a negative one more)."""
    for i, (upper, _, _) in enumerate(CLASSES):
        if e <= upper:
            return i
    return len(CLASSES)


def p_axis(ax):
    ax.set_xscale("log")
    ax.set_xlim(*X_LIM)
    ax.set_xticks([0.1, 1, 10, 100])
    ax.set_xticklabels(["0.1", "1", "10", "100"])
    ax.set_xlabel(r"$-\log_{10} P$")


def panel_strips(ax, recs, families, text, labels):
    fig = ax.figure
    groups = defaultdict(list)  # (offset in points) -> [(x, row, class)]
    for row, (method, _, _) in enumerate(ROWS):
        rs = [r for r in pick(recs, method, "cpu", "float64", n=N) if r["family"] in families]
        if not rs:
            ax.text(1.0, row, "equal weights only", ha="center", va="center", fontsize=ps.NOTE, color="0.5",
                    style="italic")
            continue
        at = defaultdict(list)
        for r in rs:
            at[round(float(rarity(r["log_p_ref"])), 2)].append(error_class(r["median_rel_err"]))
        for x, cls in at.items():
            cls = sorted(cls)
            k = len(cls)
            cols = math.ceil(k / BLOCK_ROWS)
            rows = math.ceil(k / cols)
            for j, c in enumerate(cls):
                col, sub = divmod(j, rows)
                dx = (col - (cols - 1) / 2) * DOT
                dy = ((rows - 1) / 2 - sub) * DOT
                groups[(dx, dy)].append((x, row, c))
        fails = sum(error_class(r["median_rel_err"]) == len(CLASSES) for r in rs)
        ax.text(1.02, row, f"{fails}", transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=ps.NOTE, color="0.1" if fails else "0.6")
    ax.text(1.02, -0.7, "fails", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=ps.NOTE,
            color="0.35")
    for (dx, dy), pts in groups.items():
        tr = ax.transData + ScaledTranslation(dx / 72, dy / 72, fig.dpi_scale_trans)
        for c in range(len(CLASSES) + 1):
            xs = [p[0] for p in pts if p[2] == c]
            ys = [p[1] for p in pts if p[2] == c]
            if not xs:
                continue
            if c < len(CLASSES):
                ax.plot(xs, ys, ls="none", marker="o", ms=2.3, mfc=CLASSES[c][2], mec=ps.darken(CLASSES[c][2], 0.3),
                        mew=0.3, transform=tr, clip_on=False)
            else:
                ax.plot(xs, ys, ls="none", marker="x", ms=2.2, color="0.05", mew=0.6, transform=tr, clip_on=False)
    ax.axhline(N_MC - 0.5, color="0.55", lw=0.5)
    ax.set_ylim(len(ROWS) - 0.5, -1.35)
    ax.set_yticks(range(len(ROWS)))
    ax.tick_params(axis="y", which="both", length=0)
    ax.grid(False, axis="y")
    if labels:
        ax.set_yticklabels([lab for _, lab, _ in ROWS])
        for tick, (_, _, color) in zip(ax.get_yticklabels(), ROWS):
            tick.set_color(ps.darken(color, 0.15))
    else:
        ax.set_yticklabels([])
    p_axis(ax)
    ps.panel(ax, text, xy=(0.03, 0.985))


def panel_calibration(ax, recs):
    grid = np.array([1e-5, 3.0])
    ax.fill_between(grid, grid / 2, 2 * grid, color="0.92", zorder=0)
    ax.plot(grid, grid, color="0.4", lw=0.8, ls=(0, (4, 2)))
    notes = []
    for method, name, color, marker in [("issaid-numpy", "Ben Issaid", ORANGE, "s"), ("twist-numpy", "twist", RED, "v"),
                                        ("tiltax", "tiltax", BLUE, "o")]:
        rs = [r for r in pick(recs, method, "cpu", "float64", n=N) if r.get("median_reported") is not None]
        ax.plot(np.clip([r["median_reported"] for r in rs], 1e-14, 1e2),
                np.clip([r["median_rel_err"] for r in rs], 1e-14, 1e2), ls="none", alpha=0.85, marker=marker,
                ms=ps.marker_size(marker, 3.0), mfc=ps.lighten(color, 0.3), mec=ps.darken(color, 0.25), mew=0.4)
        within = np.mean([r["within_2_reported"] for r in rs])  # over all problems and seeds
        notes.append((f"{name} {100 * within:.0f}%", color))
    ax.set(xscale="log", yscale="log", xlabel="reported relative error", ylabel="actual relative error",
           xlim=(1e-5, 3), ylim=(1e-6, 3))
    ax.set_xticks([1e-4, 1e-2, 1e0])
    ax.set_yticks([1e-6, 1e-4, 1e-2, 1e0])
    ax.text(0.97, 0.03 + 0.1 * len(notes), "within a factor 2:", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=ps.NOTE, color="0.35")
    for i, (note, color) in enumerate(reversed(notes)):
        ax.text(0.97, 0.03 + 0.1 * i, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=ps.NOTE,
                color=ps.darken(color, 0.2))
    ps.panel(ax, "(c) error bars")


def by_dimension(rs, value):
    acc = defaultdict(list)
    for r in rs:
        if r.get(value) is not None:
            acc[r["d"]].append(r[value])
    d = np.array(sorted(acc))
    return d, np.array([np.median(acc[k]) for k in d])


def d_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks([2, 5, 10, 20, 50, 100])
    ax.set_xticklabels(["2", "5", "10", "20", "50", "100"])
    ax.set_xlabel("dimension $d$")


def time_lines(ax, recs, keys, kind, value):
    for key in keys:
        d, t = by_dimension(pick(recs, *key, kind=kind, n=N if kind == "single" else None), value)
        color, marker, ls = LINES[key]
        filled = ls != ":"
        under = key[0] == "twist-numpy" and kind == "single"  # Ben Issaid et al. lies on it: drawn thinner on top
        ax.plot(d, t, color=color, ls=ls, lw=1.8 if under else 1.0, marker=marker,
                ms=ps.marker_size(marker, 3.6 if under else 2.4 if marker == "s" else 2.8),
                mfc=color if filled else "white", mec=ps.darken(color, 0.25) if filled else color, mew=0.5)


def panel_time_estimate(ax, recs):
    meds = [by_dimension(pick(recs, m, "cpu-ryzen", "float64", n=N), "time_s") for m in DETERMINISTIC]
    ds = sorted(set().union(*(set(d.tolist()) for d, _ in meds)))
    lo = [min(t[list(d).index(k)] for d, t in meds if k in d) for k in ds]
    hi = [max(t[list(d).index(k)] for d, t in meds if k in d) for k in ds]
    ax.fill_between(ds, lo, hi, color=ps.lighten(PURPLE, 0.7), lw=0, zorder=1)
    ax.text(2.3, 4e-5, "series and\ninversions", fontsize=ps.NOTE, color=ps.darken(PURPLE, 0.2), va="center")
    time_lines(ax, recs, TIME_ESTIMATE, "single", "time_s")
    ax.set(yscale="log", ylabel="time per estimate (s)", ylim=(1e-5, 0.5))
    d_axis(ax)
    ps.panel(ax, "(d) estimates, $n=10^4$")


def panel_acceptance(ax, recs):
    def by_problem(method):
        return {(r["family"], r["d"], r["kappa"], r["offset"], r["p_target"]): r
                for r in pick(recs, method, "cpu-ryzen", "float64", kind="sampling")}

    tilt, twist = by_problem("tiltax"), by_problem("twist-numpy")
    keys = [k for k in tilt if k in twist and tilt[k]["nan_rows"] == 0]
    dims = sorted({k[1] for k in keys})
    cmap = plt.get_cmap("Blues")
    shade = {d: cmap(0.35 + 0.65 * i / (len(dims) - 1)) for i, d in enumerate(dims)}
    for d in dims:
        ks = [k for k in keys if k[1] == d]
        ax.plot(rarity([tilt[k]["log_p_ref"] for k in ks]),
                [tilt[k]["acceptance"] / twist[k]["acceptance"] for k in ks], ls="none", marker="o", ms=2.8,
                mfc=shade[d], mec=ps.darken(shade[d], 0.3), mew=0.4, alpha=0.9, label=f"{d}")
    ax.axhline(1.0, color="0.4", lw=0.8, ls=(0, (4, 2)), zorder=1)
    ax.set(ylabel="acceptance, tiltax / twist", ylim=(0.9, 2.3))
    ax.set_yticks([1, 1.5, 2])
    p_axis(ax)
    ax.legend(title="$d$", loc="center right", bbox_to_anchor=(1.0, 0.6), ncol=2, fontsize=ps.DENSE,
              title_fontsize=ps.DENSE, handletextpad=0.05, columnspacing=0.6, borderaxespad=0.2)
    ps.panel(ax, "(e) exact sampling")


def panel_time_sample(ax, recs):
    time_lines(ax, recs, TIME_SAMPLE, "sampling", "time_per_sample_s")
    ax.set(yscale="log", ylabel="time per draw (s)", ylim=(5e-8, 3e-4))
    d_axis(ax)
    ps.panel(ax, "(f) exact draws")


def legends(fig):
    classes = [Line2D([], [], ls="none", label="(a), (b), median relative error:")]
    classes += [Line2D([], [], ls="none", marker="o", ms=3.5, mfc=c, mec=ps.darken(c, 0.3), mew=0.3, label=lab)
               for _, lab, c in CLASSES]
    classes.append(Line2D([], [], ls="none", marker="x", ms=3.5, color="0.05", mew=0.7, label="above 0.1 (failed)"))
    fig.legend(handles=classes, loc="lower center", bbox_to_anchor=(0.5, 1.045), ncol=6, handletextpad=0.1,
               handlelength=1.0, columnspacing=1.0, borderaxespad=0.0)
    methods = [Line2D([], [], color=BLUE, marker="o", ms=3, lw=1.0, label="tiltax (ours)"),
               Line2D([], [], color=RED, marker="v", ms=3, lw=1.0, label="exponential twist"),
               Line2D([], [], color=ORANGE, marker="s", ms=2.7, lw=1.0, label="Ben Issaid et al."),
               Patch(color=ps.lighten(PURPLE, 0.7), label="series, inversions (range)"),
               Line2D([], [], color="0.3", ls="-", lw=1.0, label="CPU, float64"),
               Line2D([], [], color="0.3", ls="--", lw=1.0, label="GPU, float64"),
               Line2D([], [], color="0.3", ls=":", lw=1.2, label="GPU, float32")]
    fig.legend(handles=methods, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=7, handletextpad=0.3,
               columnspacing=0.9, handlelength=1.8, borderaxespad=0.0)


def main():
    ps.apply()
    recs = load()
    fig = plt.figure(figsize=(ps.PAGE, 4.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1.0])
    a, b, c = (fig.add_subplot(gs[0, i]) for i in range(3))
    d, e, f = (fig.add_subplot(gs[1, i]) for i in range(3))
    panel_strips(a, recs, EQUAL, "(a) equal weights", labels=True)
    panel_strips(b, recs, {"geometric", "moderate", "general"}, "(b) unequal weights", labels=False)
    panel_calibration(c, recs)
    panel_time_estimate(d, recs)
    panel_acceptance(e, recs)
    panel_time_sample(f, recs)
    fig.tight_layout(w_pad=1.2, h_pad=0.8)
    legends(fig)
    ps.save(fig, Path(__file__).parent / "figures" / "ellipsoid_benchmark")


if __name__ == "__main__":
    main()
