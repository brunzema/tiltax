"""The figure of the truncated-mixture application (benchmarks/applications/truncated_mixture.py), from
benchmarks/results/app_truncated_mixture.json into docs/figures/truncated_mixture_app.pdf and .png.

    python -m benchmarks.figures.truncated_mixture

Four panels at the text width of the report: (a) a 2-d data set with the true mixture, the fit that ignores the box
and the exact fit; (b) the fit on the observed window (KL divergence of the truncated mixtures, i.e. held-out
log-likelihood) against the dimension at P = 0.2; (c) the time per fit against the dimension; (d) the fit on the window
against the observed mass P at d = 8. The error of the fitted population is in the table of the write-up. Only
benchmarks/plotstyle.py is shared with the other figure scripts (its newer constants are read with fallbacks).
"""

import json
import os
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter, NullLocator

import benchmarks.plotstyle as ps
from benchmarks.common import RESULTS, ROOT

FIGURES = Path(os.environ.get("TILTAX_FIGURES", ROOT / "docs" / "figures"))
TEXT = getattr(ps, "TEXT", 6.5)  # the text width of the report
NOTE = getattr(ps, "NOTE", 7)
PANEL = getattr(ps, "PANEL", 8.5)
MS = getattr(ps, "MARKERSIZE", 3.6) + 0.4

TGMM = "TruncatedGaussianMixtures.jl"
METHODS = {  # name in the results -> (color, marker, legend label)
    "tiltax MLE": (ps.TAB10[0], "o", "tiltax: exact MLE (Adam)"),
    "tiltax Lee-Scott EM": (ps.lighten(ps.TAB10[0], 0.45), "s", "tiltax: Lee\u2013Scott EM"),
    TGMM: (ps.TAB10[3], "v", "Lee\u2013Scott EM, TruncatedGaussianMixtures.jl"),
    "pygmmis": (ps.TAB10[2], "D", "pygmmis (imputation EM)"),
    "rejection SGD": (ps.TAB10[4], "^", "rejection SGD (Daskalakis et al.)"),
    "ignore": (ps.TAB10[1], "X", "EM ignoring the box"),
}
ORACLE = ("0.45", "oracle: EM on the $N$ draws before truncation")


def panel(ax, text, loc="upper left"):
    """The "(a) ..." label inside the axes, as plotstyle.panel draws it."""
    x, y, ha, va = {"upper left": (0.03, 0.97, "left", "top"), "upper right": (0.97, 0.97, "right", "top"),
                    "lower left": (0.03, 0.03, "left", "bottom"),
                    "lower right": (0.97, 0.03, "right", "bottom")}[loc]
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=PANEL, zorder=10,
            bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.85))


def log_y(ax):
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=12))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=12))
    ax.yaxis.set_minor_formatter(NullFormatter())


def powers_of_ten(x, _=None):
    return f"$10^{{{round(float(np.log10(x)))}}}$" if x > 0 else ""


def seconds(x, _=None):
    if x >= 1e3:
        return f"$10^{{{round(float(np.log10(x)))}}}$ s"
    if x >= 1:
        return f"{x:.3g} s"
    return f"{x * 1e3:.3g} ms"


def by(recs, part, key, em_iters):
    """{method: {key value: [records]}} of one part, with finished fits only (TruncatedGaussianMixtures.jl runs stopped
    by their time limit before all iterations are left out)."""
    out = defaultdict(lambda: defaultdict(list))
    for r in recs:
        if r.get("part") == part and r.get("kl_full") is not None and not (
                r["method"] == TGMM and r.get("iterations", em_iters) < em_iters):
            out[r["method"]][r[key]].append(r)
    return out


def summary(groups, field):
    """x, median, 25% and 75% quantiles of `field` per x."""
    xs = [x for x in sorted(groups) if any(r.get(field) is not None for r in groups[x])]
    vals = [np.array([r[field] for r in groups[x] if r.get(field) is not None]) for x in xs]
    return (np.array(xs, float), np.array([np.median(v) for v in vals]),
            np.array([np.quantile(v, 0.25) for v in vals]), np.array([np.quantile(v, 0.75) for v in vals]))


def style(method):
    color, marker, _ = METHODS[method]
    return dict(color=color, marker=marker, ms=MS * (0.85 if marker in "Ds" else 1.0), mfc=ps.lighten(color, 0.3),
                mec=ps.darken(color, 0.3), mew=0.6, lw=1.2, zorder=3)


def series(ax, groups, field, method, x_of=None):
    x, med, lo, hi = summary(groups, field)
    if x_of is not None:
        x = np.array([x_of(groups[k]) for k in sorted(groups) if any(r.get(field) is not None for r in groups[k])])
    if len(x):
        st = style(method)
        ax.plot(x, med, **st)
        ax.vlines(x, lo, hi, color=st["color"], lw=0.8, zorder=2)


def ellipses(ax, locs, covs, color, ls="-", lw=1.0, zorder=3):
    for m, S in zip(np.asarray(locs), np.asarray(covs)):  # the 2-sigma ellipse of each component
        vals, vecs = np.linalg.eigh(S)
        angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
        ax.add_patch(Ellipse(m, 4 * np.sqrt(vals[1]), 4 * np.sqrt(vals[0]), angle=angle, fill=False, ec=color, ls=ls,
                             lw=lw, zorder=zorder))


def dimension_axis(ax, dims):
    ax.set_xscale("log", base=2)
    ax.set_xticks(dims)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("dimension $d$")


def fig_truncated_mixture():
    path = RESULTS / "app_truncated_mixture.json"
    if not path.exists():
        return
    res = json.loads(path.read_text())
    recs, meta = res["records"], res["meta"]
    em_iters = meta["settings"]["em_iters"]
    fig = plt.figure(figsize=(TEXT, 4.6))
    top = fig.add_gridspec(1, 2, left=0.085, right=0.99, top=0.86, bottom=0.555, width_ratios=[1, 1.55], wspace=0.22)
    bottom = fig.add_gridspec(1, 2, left=0.085, right=0.99, top=0.455, bottom=0.085, wspace=0.27)
    ax_a, ax_b = fig.add_subplot(top[0]), fig.add_subplot(top[1])
    ax_c, ax_d = fig.add_subplot(bottom[0]), fig.add_subplot(bottom[1])

    # (a) the 2-d illustration
    il = meta["illustration"]
    x = np.asarray(il["x"])
    fits = {r["method"]: r for r in recs if r.get("part") == "illustration" and "params" in r}
    ax_a.scatter(x[:, 0], x[:, 1], s=0.5, color="0.6", alpha=0.45, lw=0, rasterized=True, zorder=1)
    lo, up = np.asarray(il["lower"]), np.asarray(il["upper"])
    ax_a.add_patch(Rectangle(lo, *(up - lo), fill=False, ec="k", lw=0.8, zorder=4))
    ellipses(ax_a, il["locs"], il["covs"], "k", ls=(0, (2.5, 1.5)), lw=0.9, zorder=2)
    for name in ("ignore", "tiltax MLE"):
        if name in fits:
            ellipses(ax_a, fits[name]["params"]["locs"], fits[name]["params"]["covs"], METHODS[name][0])
    ax_a.set_xlim(-3.1, 4.4)
    ax_a.set_ylim(-2.9, 4.2)
    ax_a.set_aspect("equal", adjustable="box")
    ax_a.grid(False)
    il_rec = next((r for r in recs if r.get("part") == "illustration"), None)
    panel(ax_a, "(a) $d=2$" + (f", $P={il_rec['p_true']:.2f}$" if il_rec else ""))

    # (b) the fit on the window and (c) the time per fit, against d
    dims = by(recs, "dims", "d", em_iters)
    for name in METHODS:
        if name in dims:
            series(ax_b, dims[name], "kl_box", name)
            series(ax_c, dims[name], "wall", name)
    if "oracle" in dims:
        x_, med, _, _ = summary(dims["oracle"], "kl_box")
        ax_b.plot(x_, med, color=ORACLE[0], ls=(0, (3, 2)), lw=1.0, zorder=2)
    # TruncatedGaussianMixtures.jl where it did not run all iterations: its measured time per iteration times the
    # iterations of the others (hollow), and where not one iteration finished, a lower bound (the time limit)
    color, marker, _ = METHODS[TGMM]
    hollow = dict(marker=marker, color=color, mfc="white", mec=color, ms=MS, mew=0.9, zorder=3)
    partial = [r for r in recs if r.get("part") == "dims" and r["method"] == TGMM and r.get("iter_time_median")
               and r.get("iterations", 0) < em_iters]
    pts = [(d, np.median([r["iter_time_median"] * em_iters for r in partial if r["d"] == d]))
           for d in sorted({r["d"] for r in partial})]
    unfinished = [r for r in recs if r.get("part") == "dims" and r["method"] == TGMM and r.get("status") == "timeout"]
    bounds = [(r["d"], (r.get("process_timeout") or meta["settings"].get("tgmm_long_timeout", 3600.0)) * em_iters)
              for r in unfinished]
    if pts or bounds:
        xs, ys = zip(*(pts + bounds))
        ax_c.plot(xs, ys, ls=(0, (1.5, 1.5)), lw=1.0, **hollow)
    for d, t in bounds:
        ax_c.annotate("", xy=(d, t * 25), xytext=(d, t * 1.4), arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9,
                                                                                mutation_scale=7))
    dim_values = sorted({r["d"] for r in recs if r.get("part") == "dims"})
    for ax in (ax_b, ax_c):
        log_y(ax)
        dimension_axis(ax, dim_values)
    ax_b.set_ylabel("KL(truth $\\|$ fit), window")
    ax_b.yaxis.set_major_formatter(FuncFormatter(powers_of_ten))
    p_dims = [r["p_true"] for g in dims.get("tiltax MLE", {}).values() for r in g]
    panel(ax_b, f"(b) window, $P={np.median(p_dims):.2g}$" if p_dims else "(b) window", "lower right")
    ax_c.set_ylabel("time per fit")
    ax_c.yaxis.set_major_formatter(FuncFormatter(seconds))
    if bounds:
        ax_c.set_ylim(top=60 * max(t for _, t in bounds))
    panel(ax_c, "(c) time, $P=0.2$", "upper left")
    if pts or bounds:
        ax_c.text(dim_values[2] * 0.93, max(ys) * 1.6, "per iteration\n$\\times$ " + str(em_iters), ha="right",
                  va="center", fontsize=NOTE, color=color)

    # (d) the fit on the window against P at d = 8
    mass = by(recs, "mass", "keep", em_iters)
    p_of = lambda group: np.median([r["p_true"] for r in group])
    for name in METHODS:
        if name in mass:
            series(ax_d, mass[name], "kl_box", name, x_of=p_of)
    if "oracle" in mass:
        keys = sorted(mass["oracle"])
        ax_d.plot([p_of(mass["oracle"][k]) for k in keys],
                  [np.median([r["kl_box"] for r in mass["oracle"][k]]) for k in keys], color=ORACLE[0],
                  ls=(0, (3, 2)), lw=1.0, zorder=2)
    log_y(ax_d)
    ax_d.set_xscale("log")
    ax_d.set_xlim(2.0, 5e-7)  # decreasing P to the right
    ax_d.xaxis.set_major_locator(FixedLocator([1.0, 1e-2, 1e-4, 1e-6]))
    ax_d.xaxis.set_minor_locator(FixedLocator(10.0 ** -np.arange(0, 8)))
    ax_d.xaxis.set_minor_formatter(NullFormatter())
    ax_d.xaxis.set_major_formatter(FuncFormatter(powers_of_ten))
    ax_d.yaxis.set_major_formatter(FuncFormatter(powers_of_ten))
    ax_d.set_xlabel("observed mass $P$")
    ax_d.set_ylabel("KL(truth $\\|$ fit), window")
    panel(ax_d, "(d) window, $d=8$", "lower left")

    handles = [Line2D([], [], **{k: v for k, v in style(m).items() if k != "zorder"}) for m in METHODS]
    labels = [lab for _, _, lab in METHODS.values()]
    handles += [Line2D([], [], color=ORACLE[0], ls=(0, (3, 2)), lw=1.0),
                Line2D([], [], color="k", ls=(0, (2.5, 1.5)), lw=0.9)]
    labels += [ORACLE[1], "(a) true components ($2\\sigma$ ellipses)"]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.53, 0.875), ncol=3, columnspacing=1.3,
               handletextpad=0.5, handlelength=2.0, frameon=False)
    ps.save(fig, FIGURES / "truncated_mixture_app")


if __name__ == "__main__":
    ps.apply()
    fig_truncated_mixture()
