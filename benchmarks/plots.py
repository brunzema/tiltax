"""Figures of the report (docs/report/tiltax.tex) and the README, from benchmarks/results/*.json, into docs/figures/.

    uv run --group bench python -m benchmarks.plots                        # every figure whose results exist
    uv run --group bench python -m benchmarks.plots probit scaling_vs_d    # selected figures

The style is that of benchmarks/plotstyle.py: strips at the report's text width (6.5 in, one column) with "(a) ..."
labels inside the axes, small legends inside the panels (or one compact row above them when many series share the
panels) and labels at the data.
"""

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, MultipleLocator, NullFormatter, NullLocator

import benchmarks.plotstyle as ps
from benchmarks.common import RESULTS, ROOT

FIGURES = Path(os.environ.get("TILTAX_FIGURES", ROOT / "docs" / "figures"))
SAMPLERS = [("tiltax-gpu-warp", "float32"), ("tiltax-gpu", "float32"), ("tiltax-gpu", "float64"),
            ("tiltax-cpu", "float32"), ("tiltax-cpu", "float64"), ("original", "float64"),
            ("r-truncatednormal", "float64"), ("julia-truncatedmvn", "float64"), ("r-tmvtnorm-rejection", "float64"),
            ("r-vecctmvn", "float64")]
# Legend labels of the speed figures (the captions say which device and precision each baseline runs in).
SHORT = {("tiltax-gpu-warp", "float32"): "tiltax GPU + Warp, f32", ("tiltax-gpu", "float32"): "tiltax GPU, f32",
         ("tiltax-gpu", "float64"): "tiltax GPU, f64", ("tiltax-cpu", "float32"): "tiltax CPU, f32",
         ("tiltax-cpu", "float64"): "tiltax CPU, f64", ("original", "float64"): "NumPy truncated-mvn-sampler",
         ("r-truncatednormal", "float64"): "R TruncatedNormal",
         ("julia-truncatedmvn", "float64"): "Julia TruncatedMVN.jl",
         ("r-tmvtnorm-rejection", "float64"): "R tmvtnorm, rejection",
         ("r-vecctmvn", "float64"): "R VeccTMVN (approx.)", ("scipy-genz", None): "SciPy / Genz",
         ("r-truncatednormal-qmc", None): "R TruncatedNormal, QMC",
         ("r-mvtnorm-genzbretz", None): "R mvtnorm / Genz-Bretz",
         ("r-tlrmvnmvt-tlrqmc", None): "R tlrmvnmvt, TLR-QMC", ("r-vecctmvn-pmvn", None): "R VeccTMVN (approx.)",
         ("botorch-mvnxpb", None): "BoTorch MVNXPB (GPU)"}


# ---------------------------------------------------------------------------------------------------- helpers


def records(prefix):
    out = []
    for path in sorted(RESULTS.glob(f"{prefix}*.json")):
        out += json.loads(path.read_text())["records"]
    return out


def meta(name):
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text())["meta"] if path.exists() else None


def table(recs, key, value, **match):
    """Mean of `value` per `key` over records matching `match` (duplicate configurations are averaged)."""
    acc = defaultdict(list)
    for r in recs:
        if all(r.get(k) == v for k, v in match.items()):
            acc[r[key]].append(r[value] if isinstance(value, str) else value(r))
    xs = sorted(acc)
    return np.array(xs, dtype=float), np.array([np.mean(acc[x]) for x in xs])


def log_axes(ax, xlabel=None, ylabel=None, x=True, y=True):
    """Log scales with ticks at the decades (minor ticks between them, no minor grid)."""
    if x:
        ax.set_xscale("log")
    if y:
        ax.set_yscale("log")
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    for axis, on in ((ax.xaxis, x), (ax.yaxis, y)):
        if on:
            axis.set_major_locator(LogLocator(base=10, numticks=12))
            axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=12))
            axis.set_minor_formatter(NullFormatter())


def every_other_decade(axis):
    """Major ticks on every second decade, the others as minor ticks (for axes that span many decades)."""
    axis.set_major_locator(LogLocator(base=100, numticks=12))
    axis.set_minor_locator(LogLocator(base=10, subs=(1.0,), numticks=24))
    axis.set_minor_formatter(NullFormatter())


def seconds(x, _=None):
    if x >= 100:
        return f"{x:.0f} s"
    if x >= 1:
        return f"{x:.3g} s"
    if x >= 1e-3:
        return f"{x * 1e3:.3g} ms"
    return f"{x * 1e6:.3g} µs"


def sci(x):
    """x in LaTeX scientific notation, e.g. 1.2\\times 10^{-6}."""
    mantissa, exponent = f"{x:.1e}".split("e")
    return rf"{mantissa}\times 10^{{{int(exponent)}}}"


def powers_of_ten(x, _=None):
    return f"$10^{{{round(np.log10(x))}}}$" if x > 0 else ""


def plain(x, _=None):
    return f"{x:g}"


def legend_top(fig, handles, labels, ncol, y=1.0, **kw):
    """One compact legend row (or a few) above the panels, for many series shared by all of them; entries are given
    row by row."""
    order = [k for c in range(ncol) for k in range(c, len(labels), ncol)]  # matplotlib fills column by column
    fig.legend([handles[k] for k in order], [labels[k] for k in order], loc="lower center", bbox_to_anchor=(0.5, y),
               ncol=ncol, columnspacing=1.2, handletextpad=0.4, borderaxespad=0.1, **kw)


def spread(y, gap):
    """Positions closest to the sorted targets y (least squares) that are at least `gap` apart."""
    blocks = []  # [count, mean of y_i - i * gap]
    for i, v in enumerate(y):
        blocks.append([1, v - i * gap])
        while len(blocks) > 1 and blocks[-2][1] > blocks[-1][1]:
            n, m = blocks.pop()
            blocks[-1][1] = (blocks[-1][1] * blocks[-1][0] + m * n) / (blocks[-1][0] + n)
            blocks[-1][0] += n
    z = [m for n, m in blocks for _ in range(n)]
    return [zi + i * gap for i, zi in enumerate(z)]


def end_labels(ax, items, dx=5, gap=None, fontsize=ps.NOTE, leader=True):
    """Labels next to the data instead of a legend: items are (x, y, text, color) in data coordinates; each label is
    placed `dx` points to the right of its point and the labels are spread vertically to at least `gap` points apart,
    with a thin leader to the point when one had to move. Call after the limits and the layout are final."""
    gap = gap or 1.25 * fontsize
    scale = 72.0 / ax.figure.dpi
    ys = [ax.transData.transform((x, y))[1] * scale for x, y, *_ in items]
    order = np.argsort(ys)
    placed = spread([ys[k] for k in order], gap)
    for k, p in zip(order, placed):
        x, y, text, color = items[k]
        dy = p - ys[k]
        arrow = dict(arrowstyle="-", color=color, lw=0.5, shrinkA=0, shrinkB=1.5) if leader and abs(dy) > 1 else None
        ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha="left", va="center",
                    fontsize=fontsize, color=ps.darken(color, 0.15), arrowprops=arrow, annotation_clip=False)


def no_xgrid(ax):
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", which="both", length=0)


def no_ygrid(ax):
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", which="both", length=0)


def percent(x, _=None):
    return f"{x:.0%}"


# ---------------------------------------------------------------------------------------------------- speed


def sampling_records():
    return records("sampling") + records("baselines_sampling")


def speed_legend(fig, keys, y=1.0):
    handles = [Line2D([], [], label=SHORT[k], **ps.style(*k)) for k in keys]
    legend_top(fig, handles, [h.get_label() for h in handles], ncol=5, y=y)


def fig_scaling_vs_d(recs):
    n_fixed = 10**4
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(ps.TEXT, 2.35))
    # The float32 runs are prepared in float64: one setup curve per device, drawn in the style of its float32 runs.
    for method in ["tiltax-gpu", "tiltax-cpu", "original", "r-truncatednormal", "julia-truncatedmvn"]:
        d, t = table(recs, "d", "setup", method=method, dtype="float64", n=n_fixed)
        if len(d):
            ax0.plot(d, t, **ps.style(method, "float32" if method.startswith("tiltax") else "float64"))
    log_axes(ax0, "dimension $d$", "setup time")
    ax0.yaxis.set_major_formatter(FuncFormatter(seconds))
    ps.panel(ax0, "(a) setup", "upper left")
    ax0.set_ylim(2e-5, 3e2)
    shown = []
    for key in SAMPLERS:
        d, t = table(recs, "d", "sample", method=key[0], dtype=key[1], n=n_fixed)
        if len(d):
            ax1.plot(d, n_fixed / t, **ps.style(*key))
            shown.append(key)
    log_axes(ax1, "dimension $d$", "exact samples / s")
    ax1.yaxis.set_major_formatter(FuncFormatter(powers_of_ten))
    ps.panel(ax1, f"(b) sampling, $n = 10^{{{int(np.log10(n_fixed))}}}$", "upper right")
    ax1.set_ylim(5, 5e8)
    for ax in (ax0, ax1):
        ax.xaxis.set_major_formatter(FuncFormatter(plain))
    fig.tight_layout(w_pad=1.2)
    speed_legend(fig, shown)
    ps.save(fig, FIGURES / "scaling_vs_d")


def fig_batch(recs, n=1000):
    fig, axes = plt.subplots(1, 2, figsize=(ps.TEXT, 2.2), sharey=True)
    for ax, d, tag in zip(axes, [10, 50], "ab"):
        for key in [s for s in SAMPLERS[:6] if s[0] != "tiltax-gpu-warp"]:
            B, t = table(recs, "B", "total", method=key[0], dtype=key[1], d=d)
            if len(B):
                ax.plot(B, B / t, label=SHORT[key], **ps.style(*key))
        log_axes(ax, "number of problems $B$", f"problems / s ($n = {n}$ each)" if d == 10 else None)
        ax.xaxis.set_major_formatter(FuncFormatter(powers_of_ten))
        ax.yaxis.set_major_formatter(FuncFormatter(powers_of_ten))
        ps.panel(ax, f"({tag}) $d = {d}$", "lower right" if tag == "a" else "upper right")
    axes[0].set_ylim(25, 4e5)
    fig.tight_layout(w_pad=0.8)
    handles, labels = axes[0].get_legend_handles_labels()
    legend_top(fig, handles, labels, ncol=5)
    ps.save(fig, FIGURES / "batch")


PROFILE_IMPLS = [("original", "NumPy truncated-mvn-sampler", ps.TAB10[1]), ("tiltax-cpu", "tiltax CPU", ps.TAB10[2]),
                 ("tiltax-gpu", "tiltax GPU", ps.TAB10[0]),
                 ("tiltax-gpu-warp", "tiltax GPU + Warp", ps.TAB10[9])]
PROFILE_GROUPS = [("setup", ["reorder +\nCholesky", "tilting\nsolve", "acceptance\npilot"]),
                  ("sampling", ["proposal\nwalk", "accept +\ntransform"]),
                  ("probability", ["estimate"]),
                  ("one-time", ["compile"]),
                  ("", ["total"])]


def _profile_stages(r):
    if r["method"] == "original":
        return {"reorder +\nCholesky": r["colperm"], "tilting\nsolve": r["tilting_solve"],
                "proposal\nwalk": r["mvnrnd"], "accept +\ntransform": max(r["accept_and_other"], 0.0),
                "total": r["total"]}
    stages = {"reorder +\nCholesky": r["cholperm"], "tilting\nsolve": r["tilting_solve"],
              "acceptance\npilot": r["acceptance_pilot"], "proposal\nwalk": r["uniforms"] + r["walk"],
              "accept +\ntransform": max(r["accept_and_other"], 0.0) + r["transform"],
              "compile": r["compile_create"] + r["compile_sample"],
              "total": r["setup_total"] + r["sample_total"]}
    if "log_normalizer" in r:
        stages["estimate"] = r["log_normalizer"]
    return stages


# saturation*.json: (file, label, color) of each GPU in panel (c) of the saturation figure, the H100 in tiltax's blue.
SATURATION_DEVICES = [("saturation", "H100", ps.TAB10[0]), ("saturation_rtx6000", "RTX PRO 6000", ps.TAB10[4]),
                      ("saturation_rtx5090", "RTX 5090", ps.TAB10[1])]


def fig_saturation(recs, devices=()):
    """Throughput of one call against its size on one GPU: (a) exact draws, each curve ending at the largest n that
    fits in device memory; (b) points of the probability estimator, ending at the time budget. Dimensions are labeled at
    the line ends, float32 and float64 in the styles of the other speed figures. With `devices` ((label, color,
    records) per GPU), (c) compares exact draws in d = 100 across the GPUs, each curve ending at its memory limit."""
    fig, axes = plt.subplots(1, 3 if devices else 2, figsize=(ps.TEXT, 2.35))
    axes[1].sharey(axes[0])
    axes[1].tick_params(labelleft=False)
    for ax, task, tag, what in zip(axes, ["sample", "log_normalizer"], "ab", ["exact draws", "estimator points"]):
        labels = []
        for d in sorted({r["d"] for r in recs}):
            for dtype in ["float32", "float64"]:
                n, t = table(recs, "n", "time", task=task, d=d, dtype=dtype)
                if len(n):
                    ax.plot(n, n / t, **ps.style("tiltax-gpu", dtype), markevery=3)
                    if dtype == "float32":
                        labels.append((n[-1], n[-1] / t[-1], f"$d = {d}$", ps.COLORS["tiltax-gpu"]))
        log_axes(ax, f"{what} per call $n$", "throughput (per second)" if task == "sample" else None)
        ax.xaxis.set_major_formatter(FuncFormatter(powers_of_ten))
        ax.yaxis.set_major_formatter(FuncFormatter(powers_of_ten))
        ps.panel(ax, f"({tag}) {'sample' if task == 'sample' else 'log_normalizer'}", "upper left")
        ax._end_labels = labels
    if devices:
        ax, handles = axes[2], []
        for name, color, drecs in devices:
            for dtype in ["float32", "float64"]:
                n, t = table(drecs, "n", "time", task="sample", d=100, dtype=dtype)
                if len(n):
                    c = color if dtype == "float32" else ps.lighten(color, 0.45)
                    marker = ps.SERIES[("tiltax-gpu", dtype)][1]
                    ax.plot(n, n / t, color=c, marker=marker, markersize=ps.marker_size(marker), markerfacecolor=c,
                            markeredgecolor=ps.darken(c, 0.25), markeredgewidth=0.5, markevery=3)
            handles.append(Line2D([], [], color=color, lw=2.5, label=name))
        log_axes(ax, "exact draws per call $n$")
        ax.xaxis.set_major_formatter(FuncFormatter(powers_of_ten))
        ax.yaxis.set_major_formatter(FuncFormatter(powers_of_ten))
        ax.set_ylim(1e4, 1e9)
        ps.panel(ax, "(c) sample, $d = 100$", "upper left")
        ps.legend(ax, handles=handles, loc="lower right", handlelength=1.2)
        ax._end_labels = []
    axes[0].set_ylim(5e4, 2e10)
    for ax in axes:
        ax.set_xlim(right=ax.get_xlim()[1] * (30 if devices and ax is not axes[2] else 5))
    if devices:  # the narrower panel (b) spans nine decades: label every other one, from 10^3
        axes[1].xaxis.set_major_locator(FixedLocator([10.0**k for k in range(3, 13, 2)]))
    fig.tight_layout(w_pad=0.8)
    for ax in axes:
        end_labels(ax, ax._end_labels)
    speed_legend(fig, [("tiltax-gpu", "float32"), ("tiltax-gpu", "float64")])
    ps.save(fig, FIGURES / "saturation")


def saturation_figure():
    runs = [(label, color, json.loads((RESULTS / f"{name}.json").read_text())["records"])
            for name, label, color in SATURATION_DEVICES if (RESULTS / f"{name}.json").exists()]
    if runs and SATURATION_DEVICES[0][1] == runs[0][0]:  # (a) and (b) are the H100's
        fig_saturation(runs[0][2], runs if len(runs) > 1 else ())


ENERGY_LABELS = {("tiltax-gpu-warp", "float32"): "tiltax + Warp, f32", ("tiltax-gpu", "float32"): "tiltax, f32",
                 ("tiltax-gpu", "float64"): "tiltax, f64", ("tiltax-cpu", "float32"): "tiltax, f32",
                 ("original", "float64"): "NumPy truncated-mvn-sampler",
                 ("julia-truncatedmvn", "float64"): "Julia TruncatedMVN.jl",
                 ("r-truncatednormal", "float64"): "R TruncatedNormal"}
ENERGY_GPU = [("tiltax-gpu-warp", "float32"), ("tiltax-gpu", "float32"), ("tiltax-gpu", "float64")]
ENERGY_CPU = [("tiltax-cpu-float32", ("tiltax-cpu", "float32")), ("original", ("original", "float64")),
              ("julia-truncatedmvn", ("julia-truncatedmvn", "float64")),
              ("r-truncatednormal", ("r-truncatednormal", "float64"))]


def energy_table(gpu, cpu, d, n=10**6):
    """Joules per 10^6 exact draws at dimension d: the GPU's board energy (NVML) for one call of n draws, and every CPU
    sampler on all cores at once (its best number of copies), charged at the CPU's rated power."""
    rows = []
    for method, dtype in ENERGY_GPU:
        r = next((x for x in gpu if x["method"] == method and x["dtype"] == dtype and x["d"] == d and x["n"] == n
                  and x.get("energy")), None)
        if r:
            rows.append(((method, dtype), 1e6 * r["energy"]["joules"] / n, "one GPU"))
    for method, key in ENERGY_CPU:
        rs = [x for x in cpu if x["method"] == method and x["d"] == d]
        if rs:
            best = max(rs, key=lambda x: x["throughput"])
            rows.append((key, 1e6 * best["joules_per_sample"], f"{best['copies']} cores"))
    return rows


def fig_energy(gpu, cpu):
    """Energy per 10^6 exact draws of the orthant problem, d = 10 and 100: tiltax on one GPU (board energy measured)
    against the CPU samplers on all cores of a CPU node (charged at the rated power of its CPUs)."""
    fig, axes = plt.subplots(1, 2, figsize=(ps.TEXT, 2.1), sharey=True)
    for ax, d, tag in zip(axes, [10, 100], "ab"):
        rows = energy_table(gpu, cpu, d)
        ys = np.arange(len(rows))[::-1]
        for y, (key, joules, where) in zip(ys, rows):
            color = ps.SERIES[key][0]
            ax.barh(y, joules, color=color, edgecolor=ps.darken(color, 0.25), linewidth=0.5, height=0.7)
            ax.text(joules * 1.15, y, f"{joules:.0f} J" if joules >= 100 else f"{joules:.2g} J", va="center",
                    fontsize=ps.NOTE)
        ax.set_xscale("log")
        ax.set_yticks(ys, [f"{ENERGY_LABELS[key]}, {where}" for key, _, where in rows])
        ax.set_xlabel("energy per $10^6$ exact draws (J)")
        ax.set_xlim(right=ax.get_xlim()[1] * 6)
        ax.xaxis.set_major_formatter(FuncFormatter(powers_of_ten))
        no_ygrid(ax)
        ps.panel(ax, f"({tag}) $d = {d}$", "upper right")
    fig.tight_layout(w_pad=0.8)
    ps.save(fig, FIGURES / "energy")


def fig_profile(recs):
    """Absolute time per stage: setup, then sampling n points, the probability estimate, and compilation."""
    def impl(r):
        return "tiltax-gpu-warp" if r.get("backend") == "warp" else r["method"]

    dims = sorted({r["d"] for r in recs})
    stages = [s for _, group in PROFILE_GROUPS for s in group]
    # create() is the same for both GPU backends and compiled once, in whichever row ran first: charge both.
    recs = [dict(r) for r in recs]
    for r in recs:
        if r.get("backend") == "warp":
            jax_row = next((x for x in recs if x["d"] == r["d"] and x["method"] == r["method"]
                            and x.get("backend") == "jax"), None)
            if jax_row is not None:
                r["compile_create"] = max(r["compile_create"], jax_row["compile_create"])
    fig, axes = plt.subplots(len(dims), 1, figsize=(ps.TEXT, 1.05 * len(dims) + 0.55), sharex=True)
    axes = np.atleast_1d(axes)
    width = 0.8 / len(PROFILE_IMPLS)
    all_values = []
    for ax, d, tag in zip(axes, dims, "abcdef"):
        for k, (key, label, color) in enumerate(PROFILE_IMPLS):
            r = next((r for r in recs if r["d"] == d and impl(r) == key), None)
            if r is None:
                continue
            values = _profile_stages(r)
            xs = [i + (k - (len(PROFILE_IMPLS) - 1) / 2) * width for i, s in enumerate(stages) if s in values]
            ys = [values[s] for s in stages if s in values]
            all_values += ys
            ax.bar(xs, ys, width=width * 0.9, color=color, edgecolor=ps.darken(color, 0.25), linewidth=0.4,
                   label=label)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=100, numticks=12))
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(1.0,), numticks=24))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_formatter(FuncFormatter(seconds))
        no_xgrid(ax)
        ps.panel(ax, f"({tag}) $d = {d}$", "upper left", xy=(0.008, 0.95))
        ax.set_ylabel("time")
        boundary = -0.5
        for _, group in PROFILE_GROUPS[:-1]:
            boundary += len(group)
            ax.axvline(boundary, color="0.6", lw=0.5, ls=(0, (3, 2)))
    low = 10 ** np.floor(np.log10(min(v for v in all_values if v > 0)))
    high = 10 ** np.ceil(np.log10(max(all_values)) + 0.8)
    for ax in axes:
        ax.set_ylim(low, high)
    start = -0.5
    for name, group in PROFILE_GROUPS:
        axes[0].text(start + len(group) / 2, 1.03, name, transform=axes[0].get_xaxis_transform(), ha="center",
                     va="bottom", fontsize=ps.PANEL)
        start += len(group)
    axes[-1].set_xticks(range(len(stages)), stages)
    axes[-1].tick_params(axis="x", length=0, labelsize=ps.NOTE + 0.5)
    axes[-1].set_xlim(-0.5, len(stages) - 0.5)
    ps.legend(axes[0], loc="upper center", bbox_to_anchor=(0.56, 1.0), ncol=4, handlelength=1.0,
              columnspacing=1.0, box=True)
    fig.tight_layout(h_pad=0.35)
    ps.save(fig, FIGURES / "profile")


PROBABILITY_METHODS = [("tiltax-gpu", "float32"), ("tiltax-gpu", "float64"), ("tiltax-cpu", "float64"),
                       ("r-truncatednormal-qmc", None), ("scipy-genz", None), ("r-mvtnorm-genzbretz", None),
                       ("r-tlrmvnmvt-tlrqmc", None), ("r-vecctmvn-pmvn", None)]


def fig_probability(recs, related):
    problems = sorted({(r["d"], r["a"]) for r in recs if r["method"].startswith("tiltax")})
    fig, axes = plt.subplots(1, len(problems), figsize=(ps.TEXT, 2.25), sharey=True)
    axes = np.atleast_1d(axes)
    shown = []
    for ax, (d, a), tag in zip(axes, problems, "abcdef"):
        for key in PROBABILITY_METHODS:
            match = dict(method=key[0], d=d, a=a) | ({"dtype": key[1]} if key[1] else {})
            t, e = table(recs, "budget", "time", **match)[1], table(recs, "budget", "rel_err", **match)[1]
            if len(t):
                ax.plot(t, np.maximum(e, 1e-16), **ps.style(*key))
                shown += [key] if key not in shown else []
        xpb = [r for r in related if r.get("method") == "botorch-mvnxpb" and r.get("d") == d and r.get("a") == a]
        if xpb:
            ax.plot([xpb[0]["time"]], [xpb[0]["rel_err"]], linestyle="none",
                    **ps.style("botorch-mvnxpb", size=5.5))
            shown += [("botorch-mvnxpb", None)] if ("botorch-mvnxpb", None) not in shown else []
        truth = next(r["log_prob_true"] for r in recs if r["d"] == d and r["a"] == a)
        ps.panel(ax, f"({tag}) $d = {d}$\n$P = {sci(np.exp(truth))}$", "lower left")
        log_axes(ax, "time per estimate", "relative error" if ax is axes[0] else None)
        ax.xaxis.set_major_formatter(FuncFormatter(seconds))
        ax.yaxis.set_major_formatter(FuncFormatter(powers_of_ten))
    axes[0].set_ylim(1e-8, 4)
    for ax in axes:  # times span up to five decades per panel: every decade, or every other one
        lo, hi = np.log10(ax.get_xlim())
        step = 1 if hi - lo <= 3.6 else 2
        ax.set_xticks([10.0**k for k in range(int(np.ceil(lo)), int(np.floor(hi)) + 1, step)])
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=24))
        ax.xaxis.set_minor_formatter(NullFormatter())
    fig.tight_layout(w_pad=0.4)
    handles = [Line2D([], [], label=SHORT[k], **ps.style(*k)) for k in shown if k[0] != "botorch-mvnxpb"]
    handles += [Line2D([], [], ls="none", label=SHORT[("botorch-mvnxpb", None)],
                       **ps.style("botorch-mvnxpb", size=5.5))]
    legend_top(fig, handles, [h.get_label() for h in handles], ncol=5)
    ps.save(fig, FIGURES / "probability")


RELATED_GROUPS = [
    ("(a) Hamiltonian and zig-zag MCMC", [("r-tmg", None), ("r-hdtg-harmonic", None), ("r-hdtg-zigzag", None),
                                          ("tmg-hmc", None)]),
    ("(b) Gibbs and elliptical slice MCMC", [("r-tmvtnorm-gibbs", None), ("botorch-liness-float32", None),
                                             ("botorch-liness-float64", None), ("blackjax-ess-float32", None),
                                             ("blackjax-ess-float64", None)]),
]
RELATED_LABELS = {("tiltax-gpu", "float32"): "tiltax GPU, exact iid",
                  ("original", "float64"): "NumPy truncated-mvn-sampler",
                  ("r-tmg", None): "R tmg, exact HMC", ("r-hdtg-harmonic", None): "R hdtg, harmonic",
                  ("r-hdtg-zigzag", None): "R hdtg, zig-zag", ("tmg-hmc", None): "tmg-hmc, exact HMC",
                  ("r-tmvtnorm-gibbs", None): "R tmvtnorm, Gibbs",
                  ("botorch-liness-float32", None): "BoTorch LinESS, f32",
                  ("botorch-liness-float64", None): "BoTorch LinESS, f64",
                  ("blackjax-ess-float32", None): "BlackJAX ESS, f32",
                  ("blackjax-ess-float64", None): "BlackJAX ESS, f64"}


def fig_related_sampling(related):
    """Effective samples per second against the dimension: tiltax's exact iid draws and the NumPy predecessor against
    the MCMC samplers, in two panels by kind of sampler, lines labeled at their ends (the four elliptical slice
    samplers, which coincide, in a legend)."""
    recs = [r for r in related if r.get("part") == "sampling"]
    if not recs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(ps.TEXT, 2.3), sharey=True)
    lines = []
    for ax, (title, keys) in zip(axes, RELATED_GROUPS):
        items = []
        for key in [("tiltax-gpu", "float32"), ("original", "float64"), *keys]:
            d, v = table(recs, "d", "ess_per_s_min", method=key[0])
            if not len(d):
                continue
            bundle = key[0].startswith(("botorch-liness", "blackjax-ess"))
            ax.plot(d, v, label=RELATED_LABELS[key] if bundle else None, **ps.style(*key))
            if not bundle:
                items.append((d[-1], v[-1], RELATED_LABELS[key], ps.SERIES[key][0]))
        lines.append(items)
        log_axes(ax, "dimension $d$", "effective samples / s" if ax is axes[0] else None)
        ax.set_xlim(7, 1500)
        ax.set_xticks([10, 20, 50, 100, 200])
        ax.xaxis.set_major_formatter(FuncFormatter(plain))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_formatter(FuncFormatter(powers_of_ten))
        ps.panel(ax, title, "upper right")
    axes[0].set_ylim(30, 2e9)  # room for tiltax at d = 10 (1.5e8) below the panel titles
    ps.legend(axes[1], loc="lower left")
    fig.tight_layout(w_pad=0.6)
    for ax, items in zip(axes, lines):
        end_labels(ax, items)
    ps.save(fig, FIGURES / "related_sampling")


def fig_ablation(related):
    recs = [r for r in related if r.get("part") == "ablation"]
    if not recs:
        return
    fig, ax = plt.subplots(figsize=(ps.COLUMN + 0.4, 2.2))
    items = []
    for i, (d, a) in enumerate(sorted({(r["d"], r["a"]) for r in recs})):
        color = [ps.TAB10[0], ps.TAB10[9], ps.TAB10[4]][i % 3]
        for method, marker, ls in [("tilted", "o", "-"), ("no tilting (Genz SOV)", "X", (0, (4, 2)))]:
            n, e = table(recs, "n", "rel_err", method=method, d=d, a=a)
            ax.plot(n, e, color=color, marker=marker, ls=ls, markersize=ps.marker_size(marker),
                    markerfacecolor=color if method == "tilted" else "white", markeredgecolor=ps.darken(color, 0.2),
                    markeredgewidth=0.6)
            if method == "tilted":
                items.append((n[-1], e[-1], f"$d={d}$, $a={a:g}$", color))
    log_axes(ax, "QMC points $n$", "relative error")
    ax.set_xlim(6e2, 2e7)
    ax.set_xticks([1e3, 1e4, 1e5, 1e6])
    ax.xaxis.set_major_formatter(FuncFormatter(powers_of_ten))
    ax.yaxis.set_major_formatter(FuncFormatter(powers_of_ten))
    style_handles = [Line2D([], [], color="0.3", marker="o", markersize=3.4, label="minimax tilting"),
                     Line2D([], [], color="0.3", ls=(0, (4, 2)), marker="X", markersize=3.8, markerfacecolor="white",
                            label="no tilting (Genz)")]
    ps.legend(ax, handles=style_handles, loc="lower left")
    fig.tight_layout()
    end_labels(ax, items)
    ps.save(fig, FIGURES / "ablation")


# ---------------------------------------------------------------------------------------------------- applications


ESTIMATOR_COLORS = {"Kalman smoother": ps.TAB10[1], "projection": ps.TAB10[3], "truncation": ps.TAB10[4],
                    "MAP / MHE": ps.TAB10[5], "particle smoother (equal time)": ps.TAB10[2],
                    "particle smoother (8x time)": ps.lighten(ps.TAB10[2], 0.45), "exact (tiltax)": ps.TAB10[0]}
ESTIMATOR_LABELS = {"particle smoother (equal time)": "particles, equal time",
                    "particle smoother (8x time)": r"particles, 8$\times$ time"}
SE_CASES = {"well-specified": ("o", "constrained prior"), "impacts": ("s", "impacts")}


def fig_state_estimation(m, recs):
    e = m["extra"]
    t = np.asarray(e["t"])
    fig = plt.figure(figsize=(ps.TEXT, 4.4))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.05], hspace=0.36, top=0.93)
    top = outer[0].subgridspec(1, 2, wspace=0.08)
    bottom = outer[1].subgridspec(1, 3, wspace=0.1)
    exact = ESTIMATOR_COLORS["exact (tiltax)"]
    for k, (case, title) in enumerate([("well-specified", "(a) truth from the constrained prior"),
                                       ("impacts", "(b) truth with impacts at the stops")]):
        ax = fig.add_subplot(top[k])
        c = e[case]
        for lo, hi in [(-2, -1), (1, 2)]:
            ax.axhspan(lo, hi, color="0.93", lw=0, zorder=0)
        for name, alpha in [("Kalman smoother", 0.2), ("exact (tiltax)", 0.28)]:
            r = c["methods"][name]
            ax.fill_between(t, np.asarray(r["lo"])[:, 0], np.asarray(r["hi"])[:, 0], color=ESTIMATOR_COLORS[name],
                            alpha=alpha, lw=0)
            ax.plot(t, np.asarray(r["mean"])[:, 0], color=ESTIMATOR_COLORS[name], lw=1.3, label=name)
        for path in c["paths"]["exact (tiltax)"][:5]:
            ax.plot(t, np.asarray(path)[:, 0], color=exact, lw=0.4, alpha=0.5)
        ax.plot(t, np.asarray(c["truth"])[:, 0], color="k", lw=1.0, label="truth")
        ax.plot(e["t_meas"], c["y"], "o", color="k", markersize=2.6, markerfacecolor="white", markeredgewidth=0.6,
                label="measurements")
        ax.set_ylim(-1.4, 1.7)
        ax.set_xlim(t[0], t[-1])
        ax.set_yticks([-1, 0, 1])
        ax.set_xlabel("time [s]")
        if k == 0:
            ax.set_ylabel("position $p_t$")
            fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.93), ncol=4,
                       fontsize=ps.NOTE, columnspacing=1.5, handlelength=1.6, frameon=False)
        else:
            ax.set_yticklabels([])
        ps.panel(ax, title, "upper left", box=False)

    names = list(ESTIMATOR_COLORS)
    by = {(r["case"], r["method"]): r for r in recs}
    panels = [("rmse_p_near", "position RMSE near stops", None, "(c)"),
              ("cov_p_near", "90% coverage near stops", 0.9, "(d)"),
              ("calibration", "joint event: predicted $-$ observed", 0.0, "(e)")]
    for k, (key, xlabel, target, tag) in enumerate(panels):
        a = fig.add_subplot(bottom[k])
        for j, (case, (marker, label)) in enumerate(SE_CASES.items()):
            for i, name in enumerate(names):
                r = by[(case, name)]
                if not np.isfinite(r[key]):
                    continue
                lo, hi = r[key + "_ci"]
                color = ESTIMATOR_COLORS[name]
                a.errorbar(r[key], i - 0.17 + 0.34 * j, xerr=[[r[key] - lo], [hi - r[key]]], fmt=marker,
                           color=color, ms=3.4, mfc=color if j == 0 else "white", mec=ps.darken(color, 0.2),
                           mew=0.8, elinewidth=0.8, capsize=0, label=label if i == len(names) - 1 else None)
        if target is not None:
            a.axvline(target, color="k", lw=0.8, ls=(0, (3, 2)), zorder=0)
        if key == "cov_p_near":
            a.set_xlim(0.6, 1.0)
            a.xaxis.set_major_formatter(FuncFormatter(percent))
        elif key == "calibration":
            a.set_xlim(-0.27, 0.2)
        else:
            a.set_xlim(0.09, 0.17)
        a.set_yticks(range(len(names)), [ESTIMATOR_LABELS.get(n, n) for n in names] if k == 0 else [])
        a.set_ylim(len(names) - 0.4, -1.2)
        a.set_xlabel(xlabel)
        no_ygrid(a)
        ps.panel(a, tag, "upper left", box=False)
        if k == 0:
            handles = [Line2D([], [], ls="none", marker=mk, color="0.3", mfc="0.3" if j == 0 else "white", ms=3.4,
                              mew=0.8, label=lab) for j, (mk, lab) in enumerate(SE_CASES.values())]
            ps.legend(a, handles=handles, loc="upper right", fontsize=ps.NOTE, handlelength=1.0, borderaxespad=0.2,
                      ncol=2, columnspacing=0.6, handletextpad=0.3)
    ps.save(fig, FIGURES / "state_estimation")


def fig_probit(m, recs):
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(ps.TEXT, 2.3), gridspec_kw=dict(width_ratios=[1.3, 1]))
    labels = [f"$n={r['n_obs']}$\n$p={r['p']}$" for r in recs]
    xs = np.arange(len(recs))
    w = 0.26
    for k, (key, name, color) in enumerate([("ess_per_s_iid", "tiltax: exact iid (GPU)", ps.COLORS["tiltax-gpu"]),
                                            ("ess_per_s_gibbs_median", "Gibbs, median coordinate",
                                             ps.COLORS["gibbs"]),
                                            ("ess_per_s_gibbs_min", "Gibbs, slowest coordinate", ps.TAB10[6])]):
        ax0.bar(xs + (k - 1) * w, [r[key] for r in recs], width=w * 0.95, color=color, label=name,
                edgecolor=ps.darken(color, 0.25), linewidth=0.5)
    ax0.set_yscale("log")
    ax0.set_xticks(xs, labels)
    ax0.tick_params(axis="x", length=0)
    ax0.set_ylabel("effective samples / s")
    ax0.yaxis.set_major_formatter(FuncFormatter(powers_of_ten))
    ax0.yaxis.set_minor_formatter(NullFormatter())
    ax0.set_ylim(top=max(r["ess_per_s_iid"] for r in recs) * 60)
    ax0.set_xlim(-0.55, len(recs) - 0.45)
    ps.legend(ax0, loc="upper right", fontsize=ps.NOTE)
    ax0.grid(axis="x", visible=False)
    for i, r in enumerate(recs):
        ax0.text(i - w, r["ess_per_s_iid"] * 1.3, f"acc. {r['acceptance']:.0e}".replace("e-0", "e-"), ha="center",
                 va="bottom", fontsize=ps.NOTE - 0.5, color="0.3")
    ps.panel(ax0, "(a) exact iid against Gibbs", "upper left")
    for i, e in enumerate(m["extras"][: len(recs)]):
        color = [ps.COLORS["gibbs"], ps.TAB10[6], ps.TAB10[8], ps.TAB10[9]][i % 4]
        ax1.plot(np.arange(len(e["acf_worst"])), e["acf_worst"], color=color, label=labels[i].replace("\n", ", "))
    ax1.axhline(0.0, color="k", lw=0.6)
    ax1.set_xlabel("lag [Gibbs iterations]")
    ax1.set_ylabel("autocorrelation")
    ax1.set_ylim(-0.05, 1.12)
    ps.legend(ax1, loc="lower center", bbox_to_anchor=(0.55, 0.02), ncol=2, fontsize=ps.NOTE, columnspacing=1.0,
              handlelength=1.4)
    ps.panel(ax1, "(b) Gibbs, slowest coordinate", "upper right")
    fig.tight_layout(w_pad=1.5)
    ps.save(fig, FIGURES / "probit")


CENSORED_COLORS = {"exact (tiltax)": ps.TAB10[0], "ignore upper limits": ps.TAB10[1],
                   "limit as detection": ps.TAB10[3], "half limit as detection": ps.TAB10[4]}
CENSORED_LABELS = {"exact (tiltax)": "exact (tiltax)", "ignore upper limits": "ignore the limits",
                   "limit as detection": "limit as a value", "half limit as detection": "half limit as a value"}
ORACLE = "oracle (no censoring)"  # simulations only: the measurements before censoring
ORACLE_COLOR = ps.TAB10[7]


def fig_censored_gp(m, recs):
    """The light curve with the posterior of the latent log-flux, and the posterior of (log tau, log sigma) under each
    treatment of the upper limits; the simulation study is in the report's table."""
    from scipy.ndimage import zoom

    e = m["extra"]
    t, y, s, det = (np.asarray(e[k]) for k in ("t", "y", "s", "det"))
    years = 2008.6 + t / 52.18
    fig = plt.figure(figsize=(ps.TEXT, 2.35))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.55, 1], wspace=0.28)
    ax = fig.add_subplot(gs[0])
    ax.fill_between(years, e["lo_gp"], e["hi_gp"], color=CENSORED_COLORS["ignore upper limits"], alpha=0.18, lw=0)
    ax.plot(years, e["mid_gp"], color=CENSORED_COLORS["ignore upper limits"], lw=0.8,
            label="GP ignoring the limits (median, 90%)")
    ax.fill_between(years, e["lo"], e["hi"], color=CENSORED_COLORS["exact (tiltax)"], alpha=0.3, lw=0)
    ax.plot(years, e["mid"], color=CENSORED_COLORS["exact (tiltax)"], lw=0.8, label="exact posterior (tiltax)")
    ax.errorbar(years[det], y[det], yerr=s[det], fmt="o", color="k", ms=1.6, elinewidth=0.35, capsize=0,
                label="detection")
    ax.plot(years[~det], y[~det], "v", color="0.45", ms=2.2, markeredgewidth=0, label="upper limit (95%)")
    ax.set_xlim(years[0], years[-1])
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
    ax.set_ylim(-8.65, -5.3)
    ax.set_xlabel("year", labelpad=1)
    ax.set_ylabel("$\\log_{10}$ flux [cm$^{-2}$ s$^{-1}$]")
    ps.legend(ax, loc="upper right", ncol=2, fontsize=ps.NOTE, columnspacing=1.0, handlelength=1.3,
              borderaxespad=0.25)
    ps.panel(ax, f"(a) PMN J0948+0022: {int(det.sum())} detections, {int((~det).sum())} upper limits",
             "lower left")

    # Posterior of (log tau, log sigma), marginalized over the mean, on each method's own fine grid (upsampled
    # smoothly in log density for drawing).
    a0 = fig.add_subplot(gs[1])
    for k, name in enumerate(CENSORED_COLORS):
        f = e["fine"][k]
        sig_axis, tau_axis = (np.asarray(f["axes"][j]) for j in (1, 2))
        log_post = zoom(np.log(np.maximum(np.asarray(f["marginal_sigma_tau"]), 1e-300)), 4, order=3)
        sig_axis = np.linspace(sig_axis[0], sig_axis[-1], log_post.shape[0])
        tau_axis = np.linspace(tau_axis[0], tau_axis[-1], log_post.shape[1])
        post = np.exp(log_post - log_post.max())
        post /= post.sum()
        levels = np.sort(post.ravel())[::-1]
        cum = np.cumsum(levels)
        thresholds = [levels[np.searchsorted(cum, q)] for q in (0.9, 0.5)]
        a0.contourf(tau_axis, sig_axis, post, levels=[thresholds[0], np.inf], colors=[CENSORED_COLORS[name]],
                    alpha=0.18)
        a0.contour(tau_axis, sig_axis, post, levels=sorted(set(thresholds)), colors=[CENSORED_COLORS[name]],
                   linewidths=[0.7, 1.2][: len(set(thresholds))])
        a0.plot([], [], color=CENSORED_COLORS[name], label=CENSORED_LABELS[name])
    a0.set_xlabel("$\\log_{10}\\,\\tau$ [weeks]")
    a0.set_ylabel("$\\log_{10}\\,\\sigma$ [dex]")
    a0.set_ylim(top=0.1)
    ps.legend(a0, loc="upper right", fontsize=ps.NOTE, handlelength=1.2)
    ps.panel(a0, "(b) real data", "lower right")
    ps.save(fig, FIGURES / "censored_gp")


APPROX = {"exact": (ps.TAB10[0], "-", "o", "exact (tiltax)"), "laplace": (ps.TAB10[1], "--", "s", "Laplace"),
          "ep": (ps.TAB10[4], "-.", "D", "EP"), "mc": (ps.TAB10[5], ":", "x", "argmax counts"),
          "gibbon": (ps.TAB10[4], "--", "D", "GIBBON"), "random": (ps.TAB10[7], ":", "x", "random search")}


def fig_gpc_hyperparameters(m, recs):
    """Kuss & Rasmussen's picture with the exact evidence: three maps on one color scale, with each method's
    gradient-ascent path to its own optimum."""
    e = m["extra"]
    le, ls = np.asarray(e["log_lengthscale"]), np.asarray(e["log_signal_std"])
    maps = {k: np.asarray(e[k]).T for k in ("exact", "laplace", "ep")}  # rows: signal std
    top = 5 * np.ceil(np.nanmax(maps["exact"]) / 5)
    levels = np.arange(top - 60, top + 1, 5)
    fig, axes = plt.subplots(1, 3, figsize=(ps.TEXT - 0.2, 2.15), sharey=True)
    best = np.asarray(e["paths"]["exact"])[-1]
    for ax, (key, Z), tag in zip(axes, maps.items(), "abc"):
        color, lstyle, marker, label = APPROX[key]
        cs = ax.contourf(le, ls, np.clip(Z, levels[0], None), levels=levels, cmap="viridis", extend="min")
        ax.contour(le, ls, maps["exact"], levels=levels[-4:], colors="w", linewidths=0.45, alpha=0.6)
        path = np.asarray(e["paths"][key])
        ax.plot(path[:, 0], path[:, 1], color="w", lw=2.0, alpha=0.7)
        ax.plot(path[:, 0], path[:, 1], color=color, lw=1.1, ls=lstyle)
        ax.plot(path[-1, 0], path[-1, 1], marker=marker, color=color, markeredgecolor="w", markersize=5, ls="none")
        ax.plot(best[0], best[1], marker="*", color="w", markeredgecolor="k", markeredgewidth=0.5, markersize=8,
                ls="none")
        ps.panel(ax, f"({tag}) {label}", "upper left")
        ax.set_xlabel("log length-scale")
        ax.grid(False)
    axes[0].set_ylabel(r"log signal std $\sigma_f$")
    handles = [Line2D([], [], color="0.25", lw=1.1, marker="o", markersize=4, label="ascent to the optimum"),
               Line2D([], [], marker="*", color="w", markeredgecolor="k", markeredgewidth=0.5, markersize=8, ls="none",
                      label="exact optimum")]
    ps.legend(axes[2], handles=handles, loc="lower right", fontsize=ps.NOTE, box=True)
    fig.tight_layout(w_pad=0.5)
    cb = fig.colorbar(cs, ax=axes, fraction=0.03, pad=0.015, aspect=25)
    cb.set_label("log marginal likelihood")
    cb.ax.tick_params(labelsize=ps.TICK, width=0.5, length=2)
    cb.outline.set_linewidth(0.5)
    ps.save(fig, FIGURES / "gpc_hyperparameters", width=ps.TEXT)


def fig_batch_mes(m, recs):
    e = m["extra"]
    fig, axes = plt.subplots(1, 3, figsize=(ps.TEXT, 2.2), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
    ax = axes[0]
    qs = sorted(e["random"], key=int)
    for c, q in zip((ps.TAB10[2], ps.TAB10[0], ps.TAB10[3]), qs):
        r = e["random"][q]
        rho = next(x["spearman"] for x in recs if x["part"] == "random" and x["q"] == int(q))
        ax.plot(r["gibbon"], r["exact"], "o", color=c, markersize=1.8, markeredgewidth=0, alpha=0.65,
                label=f"$q = {q}$: {rho:.2f}")
    ax.set(xlabel="GIBBON", ylabel="exact information gain [nats]", ylim=(-0.05, 1.35))
    ps.legend(ax, loc="upper left", fontsize=ps.NOTE, markerscale=2.2, handletextpad=0.1, borderaxespad=0.2,
              title="Spearman", alignment="left")
    ps.panel(ax, "(a) random batches", "upper right", box=False)
    ax = axes[1]
    for key in ("exact", "gibbon"):
        color, lstyle, marker, label = APPROX[key]
        rs = sorted((r for r in recs if r["part"] == "greedy" and r["method"] == key), key=lambda r: r["q"])
        q = np.array([r["q"] for r in rs])
        # Both use the same samples of f*, so their spread over f* (which is large) cancels in the comparison.
        ax.plot(q, [r["exact_gain"] for r in rs], color=color, ls=lstyle, marker=marker,
                markersize=ps.marker_size(marker, 3.3), lw=1.1, markerfacecolor="white", markeredgewidth=0.8,
                label=f"greedy with {label}")
    ax.set(xlabel="batch size $q$", ylabel="exact information gain [nats]")
    ps.legend(ax, loc="lower right", fontsize=ps.NOTE)
    ps.panel(ax, "(b) greedy batches,\nscored exactly", "upper left", box=False)  # the gains rise with q
    ax = axes[2]
    x, mean, sd = map(np.asarray, (e["x"], e["mean"], e["sd"]))
    ax.fill_between(x, mean - 2 * sd, mean + 2 * sd, color=ps.COLORS["reference"], alpha=0.25, lw=0)
    ax.plot(x, mean, color="k", lw=1.0)
    ax.plot(e["x_obs"], e["y_obs"], "o", color="k", markersize=2.8)
    lo = (mean - 2 * sd).min()
    for i, key in enumerate(("exact", "gibbon")):
        color, _, marker, label = APPROX[key]
        idx = np.asarray(e["greedy"][key])
        ax.plot(x[idx], np.full(len(idx), lo - 0.35 * (i + 1)), marker, color=color,
                markersize=ps.marker_size(marker, 3.6), markerfacecolor="none", markeredgewidth=0.8, ls="none",
                label=f"{label} batch")
    ax.set(xlabel="$x$", ylabel="$f(x)$", ylim=(lo - 1.0, 2.9))
    ps.legend(ax, loc="upper right", bbox_to_anchor=(1.0, 0.88), fontsize=ps.NOTE)
    ps.panel(ax, f"(c) greedy batches, $q = {len(e['greedy']['exact'])}$", "upper right", box=False)
    fig.tight_layout(w_pad=0.8)
    ps.save(fig, FIGURES / "batch_mes")


# Reruns on our hardware are filled; numbers quoted from the papers (other hardware) are grey and hollow.
PAPER_STYLES = {
    "tiltax": (ps.TAB10[0], "o", "tiltax (GPU)"),
    "tn": (ps.TAB10[5], "h", "R TruncatedNormal"),
    "tmg": (ps.TAB10[3], "p", "R tmg (exact HMC)"),
    "vecc": (ps.TAB10[8], "d", "R VeccTMVN"),
    "original": (ps.TAB10[1], "s", "NumPy truncated-mvn-sampler"),
}
PUBLISHED = dict(color=ps.TAB10[7], mfc="white", mew=0.8, lw=0.9, ls=(0, (3, 2)))


def _paper_style(key, **kw):
    color, marker, label = PAPER_STYLES[key]
    return dict(color=color, marker=marker, ms=ps.marker_size(marker), mfc=color, mec=ps.darken(color, 0.25),
                mew=0.5, label=label) | kw


def _paper_line(ax, xs, ys, key, **kw):
    ax.plot(xs, ys, **_paper_style(key, **kw))


def _failures(ax, recs, key, y):
    """Marks the dimension at which a baseline ran out of budget or failed, at height y (offset per method in d, so
    that crosses at the same dimension stay visible)."""
    color = PAPER_STYLES[key][0]
    shift = {"tn": 0.86, "tmg": 0.95, "vecc": 1.05, "original": 1.16}[key]
    for r in recs:
        if r["status"] in ("timeout", "error"):
            ax.plot(r["d"] * shift, y, marker="x", color=color, ms=4.5, mew=1.1, ls="none", zorder=5)


def _baseline_series(ax, recs, key, budget):
    """Correct runs as a line, finished runs with wrong draws (a mean off by > 1 sd) hollow, failures as crosses."""
    ok = [r for r in recs if r["status"] == "ok"]
    good = [r for r in ok if r.get("max_mean_diff_sd", 0) <= 1.0]
    wrong = [r for r in ok if r.get("max_mean_diff_sd", 0) > 1.0]
    if good:
        _paper_line(ax, [r["d"] for r in good], [r["time"] for r in good], key)
    if wrong:
        color, marker, _ = PAPER_STYLES[key]
        ax.plot([r["d"] for r in wrong], [r["time"] for r in wrong], marker=marker, ms=ps.marker_size(marker, 3.8),
                mfc="white", mec=color, mew=1.0, ls="none", zorder=4)
    _failures(ax, recs, key, budget)


def _paper_legend(fig, keys, extra, ncol, y=1.0):
    handles = [Line2D([], [], **_paper_style(k)) for k in keys] + extra
    legend_top(fig, handles, [h.get_label() for h in handles], ncol=ncol, y=y)


def fig_constrained_gp_scaling(m, recs, base):
    fig, axes = plt.subplots(1, 3, figsize=(ps.TEXT, 2.3))
    budget = max([r.get("budget", 0) for r in base] + [1200.0])

    # (a) Maatouk et al. (2026): 20,000 samples, Matern 3/2 with ell = 0.4 on [0, 10]^d.
    ax = axes[0]
    mt = sorted((r for r in recs if r["part"] == "maatouk" and r["ell"] == 0.4), key=lambda r: r["d"])
    _paper_line(ax, [r["d"] for r in mt], [r["total"] for r in mt], "tiltax")
    for key in ("tn", "tmg", "vecc", "original"):
        rs = sorted((r for r in base if r["part"] == "maatouk" and r["method"] == key), key=lambda r: r["d"])
        _baseline_series(ax, rs, key, budget)
    dims, table_ = m["maatouk_dims"], m["maatouk_table"]
    for name, marker, label_ in [("their ESS (approximate)", "^", "published: approximate ESS"),
                                 ("HMC", "p", "published: HMC")]:
        pts = [(d, t) for d, t in zip(dims, table_[name]) if t is not None]
        ax.plot(*zip(*pts), marker=marker, ms=ps.marker_size(marker, 3.4), label=label_, **PUBLISHED)
    ax.set_ylabel("time for 20,000 samples")
    ps.panel(ax, "(a) Maatouk et al. (2026)\n$\\ell = 0.4$", "lower right", box=False)

    # (b) Lopez-Lopera et al. (2022): additive monotone GP, time for the constrained posterior draws.
    ax = axes[1]
    ad = defaultdict(list)
    for r in recs:
        if r["part"] == "additive":
            ad[r["d"]].append(r["total"])
    ds = sorted(ad)
    med = np.array([np.median(ad[d]) for d in ds])
    lo, hi = med - np.array([min(ad[d]) for d in ds]), np.array([max(ad[d]) for d in ds]) - med
    ax.errorbar(ds, med, yerr=[lo, hi], capsize=1.5, elinewidth=0.8, **_paper_style("tiltax"))
    for key in ("tn", "tmg"):
        rs = sorted((r for r in base if r["part"] == "additive" and r["method"] == key), key=lambda r: r["d"])
        _baseline_series(ax, rs, key, budget)
    pub = m["additive_table"]
    Ds = sorted(pub, key=int)
    ax.plot([5 * int(D) for D in Ds], [pub[D]["mean_time"] for D in Ds], marker="p", ms=ps.marker_size("p", 3.4),
            label="published: HMC", **PUBLISHED)
    ax.set_ylabel("time for $10^3$ posterior draws")
    ps.panel(ax, "(b) López-Lopera\net al. (2022)", "upper left", box=False, xy=(0.03, 0.8))
    for ax in axes[:2]:
        ax.axhline(budget, color="0.5", lw=0.6, ls=":")
        log_axes(ax, "dimension $d$")
        ax.set_ylim(4e-3, 3e4)
        every_other_decade(ax.yaxis)
        ax.yaxis.set_major_formatter(FuncFormatter(seconds))
        ax.xaxis.set_major_formatter(FuncFormatter(powers_of_ten))
        ax.text(0.03, budget * 1.4, "time budget", transform=ax.get_yaxis_transform(), fontsize=ps.NOTE,
                color="0.4", ha="left", va="bottom")

    # (c) Where exact accept-reject is feasible: the acceptance probability P / exp(psi*); values below the axis
    # are drawn on its lower edge with their exponent.
    ax = axes[2]
    floor = 1e-20
    series = [("Maatouk ($\\ell = 0.4$)", [(r["d"], r["acceptance"]) for r in mt], ps.TAB10[0], "o"),
              ("additive monotone", [(d, np.median([r["acceptance"] for r in recs if r["part"] == "additive"
                                                    and r["d"] == d])) for d in ds], ps.TAB10[2], "D")]
    single = [("Agrell Ex. 1", [r for r in recs if r["part"] == "agrell"], ps.TAB10[4], "s"),
              ("MCQMC, $\\alpha = 0.5$", [r for r in recs if r["part"] == "mcqmc" and r["alpha"] == 0.5],
               ps.TAB10[9], "^")]
    for name, pts, color, marker in series + [(n, [(rs[0]["d"], rs[0]["acceptance"])] if rs else [], c, mk)
                                              for n, rs, c, mk in single]:
        if not pts:
            continue
        xs, ys = np.array(pts, dtype=float).T
        shown = np.maximum(ys, floor)
        ax.plot(xs, shown, color=color, marker=marker, ms=ps.marker_size(marker), mec=ps.darken(color, 0.25),
                mew=0.5, label=name, ls="-" if len(xs) > 1 else "none")
        for x, y in zip(xs, ys):
            if y < floor:
                ax.annotate(f"$10^{{{int(np.floor(np.log10(y)))}}}$", (x, floor), xytext=(0, 9),
                            textcoords="offset points", ha="center", fontsize=ps.NOTE, color=ps.darken(color, 0.2),
                            arrowprops=dict(arrowstyle="-|>", color=color, lw=0.7, shrinkA=0, shrinkB=2))
    ax.axhspan(floor / 10, 1e-8, color=ps.TAB10[3], alpha=0.07, lw=0)
    ax.text(0.97, 0.04, "exact accept\u2013reject\nout of reach", transform=ax.transAxes, fontsize=ps.NOTE,
            color=ps.darken(ps.TAB10[3], 0.2), va="bottom", ha="right")
    log_axes(ax, "dimension $d$", "acceptance probability")
    ax.set_ylim(floor / 10, 5)
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
    ax.yaxis.set_major_formatter(FuncFormatter(powers_of_ten))
    ax.xaxis.set_major_formatter(FuncFormatter(powers_of_ten))
    ps.legend(ax, loc="upper left", bbox_to_anchor=(0.0, 0.62), fontsize=ps.NOTE, box=True, framealpha=0.7)
    ps.panel(ax, "(c) acceptance", "upper left", box=False, xy=(0.03, 0.77))
    fig.tight_layout(w_pad=0.8)
    extra = [Line2D([], [], marker="^", ms=3.6, label="published: approximate ESS", **PUBLISHED),
             Line2D([], [], marker="p", ms=3.6, label="published: HMC", **PUBLISHED),
             Line2D([], [], marker="o", ms=3.8, mfc="white", mec="0.35", mew=1.0, ls="none",
                    label="wrong draws (> 1 sd off)"),
             Line2D([], [], marker="x", ms=4.5, mew=1.1, color="0.35", ls="none", label="failed / over budget")]
    _paper_legend(fig, ["tiltax", "tn", "tmg", "vecc", "original"], extra, ncol=5)
    ps.save(fig, FIGURES / "constrained_gp_scaling")


def fig_constrained_gp_small(m, recs, base):
    fig, axes = plt.subplots(1, 3, figsize=(ps.TEXT, 2.35), gridspec_kw=dict(width_ratios=[1.45, 1, 1]))
    # (a) Time for 10^4 samples on the small instances; published times are grey diamonds.
    ax = axes[0]
    problems = [("agrell2019_ex1", "Agrell Ex. 1, $d = 19$", [r for r in recs if r["part"] == "agrell"], [11.195])]
    for alpha, pub in sorted(m["mcqmc_table"].items(), key=lambda kv: -float(kv[0])):
        rs = [r for r in recs if r["part"] == "mcqmc" and r["alpha"] == float(alpha)]
        problems.append((f"mcqmc2018_alpha{float(alpha)}_noisefree", f"MCQMC, $\\alpha = {float(alpha):g}$",
                         rs, [pub["ExpT"], pub["HMC"]]))
    keys = ["tiltax", "tn", "tmg", "original"]
    height = 0.8 / len(keys)
    left = 1e-4
    for i, (inst, _, rs, published) in enumerate(problems):
        for k, key in enumerate(keys):
            yy = i + (k - (len(keys) - 1) / 2) * height
            color = PAPER_STYLES[key][0]
            if key == "tiltax":
                t, wrong = (rs[0]["total"] * 1e4 / rs[0]["n"] if rs else None), False
            else:
                b = [r for r in base if r.get("instance") == inst and r["method"] == key]
                t = b[0]["time"] if b and b[0]["status"] == "ok" else None
                wrong = bool(b and b[0]["status"] == "ok" and b[0].get("max_mean_diff_sd", 0) > 1.0)
            if t is not None:
                ax.barh(yy, t - left, height=height * 0.9, left=left, color=ps.lighten(color, 0.55) if wrong else color,
                        edgecolor=ps.darken(color, 0.25), linewidth=0.5, hatch="/////" if wrong else None)
        if published:
            ax.plot(published, [i] * len(published), marker="D", ms=3.4, mfc="white", mec="0.3", mew=0.8,
                    ls="none")
    ax.set_xscale("log")
    ax.set_xlim(left, 2e4)
    every_other_decade(ax.xaxis)
    ax.set_yticks(range(len(problems)), [p[1] for p in problems])
    ax.set_ylim(len(problems) - 0.5, -0.5)
    no_ygrid(ax)
    ax.xaxis.set_major_formatter(FuncFormatter(seconds))
    ax.set_xlabel("time for $10^4$ samples ($d = 100$ for MCQMC)")
    ps.panel(ax, "(a)", "upper right", box=False)

    # (b) The additive reproduction: Q^2 against the published Table 1.
    ax = axes[1]
    pub = m["additive_table"]
    Ds = sorted({r["D"] for r in recs if r["part"] == "additive"})
    for j, (field, pub_field, color) in enumerate([("q2_gp", "q2_gp", ps.TAB10[1]),
                                                   ("q2_cgp_mean", "q2_mean", ps.TAB10[0])]):
        vals = [100 * np.array([r[field] for r in recs if r["part"] == "additive" and r["D"] == D]) for D in Ds]
        x = np.arange(len(Ds)) + (j - 0.5) * 0.36
        ax.errorbar(x - 0.07, [v.mean() for v in vals], yerr=[v.std() for v in vals], color=color, marker="o",
                    ms=3.6, mec=ps.darken(color, 0.25), mew=0.5, ls="none", capsize=1.5, elinewidth=0.8)
        ax.plot(x + 0.07, [pub[str(D)][pub_field] for D in Ds], marker="D", ms=3.2, mfc="white", mec=color,
                ls="none", mew=0.9)
    ax.set_xticks(range(len(Ds)), [str(D) for D in Ds])
    ax.set_xlabel("input dimension $D$")
    ax.set_xlim(-0.6, len(Ds) - 0.4)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylabel("$Q^2$ [%], mean $\\pm$ sd")
    ax.grid(axis="x", visible=False)
    handles = [Patch(color=ps.TAB10[1], label="unconstrained"), Patch(color=ps.TAB10[0], label="constrained"),
               Line2D([], [], marker="o", ms=3.6, color="0.45", ls="none", label="ours (sd)"),
               Line2D([], [], marker="D", ms=3.2, mfc="white", mec="0.45", mew=0.9, ls="none", label="published")]
    ps.legend(ax, handles=handles, loc="lower right", fontsize=ps.NOTE, handlelength=1.0, handletextpad=0.4)
    ps.panel(ax, "(b) Table 1", "upper left", box=False)

    # (c) Agreement with tiltax: the largest difference of a coordinate mean, in standard deviations.
    ax = axes[2]
    ok = [r for r in base if r["status"] == "ok" and "max_mean_diff_sd" in r]
    for key in ["tn", "tmg", "vecc", "original"]:
        rs = [r for r in ok if r["method"] == key]
        if rs:
            ax.plot([r["d"] for r in rs], [r["max_mean_diff_sd"] for r in rs], ls="none", **_paper_style(key))
    ax.axhline(1.0, color="k", lw=0.7, ls=(0, (3, 2)))
    ax.text(0.03, 1.15, "1 sd", transform=ax.get_yaxis_transform(), fontsize=ps.NOTE, ha="left", va="bottom")
    log_axes(ax, "dimension $d$", "largest mean difference [sd]")
    ax.xaxis.set_major_formatter(FuncFormatter(powers_of_ten))
    ax.yaxis.set_major_formatter(FuncFormatter(powers_of_ten))
    ax.set_ylim(top=20)  # room above the 1 sd line for the panel title
    ps.panel(ax, "(c) agreement with tiltax", "upper left", box=False)
    extra = [Patch(facecolor="white", edgecolor="0.3", hatch="/////", label="wrong distribution (> 1 sd off)"),
             Line2D([], [], marker="D", ms=3.4, mfc="white", mec="0.3", mew=0.8, ls="none",
                    label="published (other hardware)")]
    fig.tight_layout(w_pad=0.8)
    _paper_legend(fig, keys[:3] + ["vecc", "original"], extra, ncol=4)
    ps.save(fig, FIGURES / "constrained_gp_small")


def related_records():
    return records("related") + records("baselines_mcmc")


CLIMATE_MODELS = {"empirical": ("Gaussian copula", ps.TAB10[0]), "t": ("$t_6$ copula", ps.TAB10[1]),
                  "matern": ("Gaussian, Matérn GMRF", ps.TAB10[2])}
CLIMATE_METHODS = {"tiltax": ("tiltax", ps.TAB10[0], "o"), "mvtnorm::pmvnorm": ("R mvtnorm", ps.TAB10[6], "P"),
                   "scipy (abseps = P/1000)": ("SciPy (Genz)", ps.TAB10[4], "s"),
                   "excursions::gaussint": ("R excursions", ps.TAB10[3], "v")}


def _climate_grid(data, values):
    """Values on the 963 land cells as a (lat, lon) grid (NaN over the sea), with the grid's axes."""
    lat, lon = np.array(data["lat"]), np.array(data["lon"])
    glat, glon = np.unique(lat), np.unique(lon)
    grid = np.full((len(glat), len(glon)), np.nan)
    grid[np.searchsorted(glat, lat), np.searchsorted(glon, lon)] = values
    return glon, glat, grid


CLIMATE_BORDERS = json.loads((Path(__file__).parent / "data" / "climate_borders.json").read_text())
# (lat, lon) of the state and province labels in panel (a)
CLIMATE_LABELS = {"BC": (54.6, -123.5), "AB": (54.6, -113.0), "WA": (47.4, -118.3), "OR": (42.7, -118.4),
                  "ID": (44.2, -114.6), "MT": (47.0, -111.3)}


def _climate_borders(ax, labels=False):
    """Coastline, the US-Canada border and state and province borders (Natural Earth), thin and behind the contours."""
    for key, lw, color in (("states", 0.35, "0.35"), ("countries", 0.55, "0.2"), ("coastline", 0.55, "0.2")):
        for line in CLIMATE_BORDERS[key]:
            x, y = np.asarray(line).T
            ax.plot(x, y, color=color, lw=lw, alpha=0.8, zorder=1.5, scalex=False, scaley=False)
    if labels:
        for name, (lat, lon) in CLIMATE_LABELS.items():
            ax.text(lon, lat, name, fontsize=ps.NOTE - 1, color="0.15", ha="center", va="center", zorder=3,
                    path_effects=[patheffects.withStroke(linewidth=1.5, foreground="white", alpha=0.7)])


def _climate_map(ax, m, data, values, cmap, vmin, vmax, contour=None, title=None, labels=False):
    glon, glat, grid = _climate_grid(data, values)
    im = ax.pcolormesh(glon, glat, grid, cmap=cmap, vmin=vmin, vmax=vmax, shading="nearest", rasterized=True)
    _climate_borders(ax, labels)
    ax.set(xlim=(glon.min() - 0.25, glon.max() + 0.25), ylim=(glat.min() - 0.25, glat.max() + 0.25))  # cell edges
    if contour is not None:
        _, _, mask = _climate_grid(data, np.asarray(contour, float))
        ax.contour(glon, glat, np.nan_to_num(mask), levels=[0.5], colors="k", linewidths=0.6)
    (la0, la1), (lo0, lo1) = m["core"]
    ax.add_patch(plt.Rectangle((lo0, la0), lo1 - lo0, la1 - la0, fill=False, lw=0.9, color="0.1", ls="--"))
    ax.set_aspect(1 / np.cos(np.deg2rad(np.mean(glat))))
    ax.set_facecolor("0.93")
    ax.grid(False)
    ax.set_xticks([-124, -118, -112])
    ax.set_yticks([42, 48, 54])
    ax.tick_params(labelsize=ps.NOTE)
    if title:
        ax.set_title(title, fontsize=ps.NOTE + 0.5, pad=3)
    return im


def fig_climate_maps(m, recs):
    """Maps of the compound heat extreme: the observed field of 2021-06-28, the mean field given that every cell of the
    core box exceeds its 99th percentile (Gaussian and t_6 copulas), the probability of each cell exceeding its own
    99th percentile given that event, and four exact draws of the field given it (black: cells above their 99th
    percentile; dashed: the core box)."""
    data = next(r for r in recs if r["kind"] == "data")
    cond = {r["model"]: r for r in recs if r["kind"] == "conditional"}
    q99 = np.array(data["q99_K"])
    fig, axes = plt.subplots(2, 4, figsize=(ps.TEXT, 4.75), sharex=True, sharey=True)
    kw = dict(cmap="RdYlBu_r", vmin=-4, vmax=20)
    obs = np.array(cond["empirical"]["observed_anomaly_K"])
    im = _climate_map(axes[0, 0], m, data, obs, contour=obs >= q99, title="(a) observed, 2021-06-28", labels=True,
                      **kw)
    for ax, model, tag in [(axes[0, 1], "empirical", "b"), (axes[0, 2], "t", "c")]:
        _climate_map(ax, m, data, cond[model]["mean_anomaly_K"],
                     title=f"({tag}) mean given event, {'Gaussian' if model == 'empirical' else '$t_6$'}", **kw)
    imp = _climate_map(axes[0, 3], m, data, cond["empirical"]["p_above_99"], "Reds", 0, 1,
                       title="(d) P(cell > 99th pct. | event)")
    draws = [("empirical", 0), ("empirical", 1), ("t", 0), ("t", 1)]
    for k, (ax, (model, i)) in enumerate(zip(axes[1], draws)):
        field = np.array(cond[model]["example_fields_K"][i])
        _climate_map(ax, m, data, field, contour=field >= q99, title=f"({'efgh'[k]}) exact draw, "
                     f"{'Gaussian' if model == 'empirical' else '$t_6$'}", **kw)
    for ax in axes[:, 0]:
        ax.set_ylabel("latitude", fontsize=ps.NOTE + 0.5)
    for ax in axes[1]:
        ax.set_xlabel("longitude", fontsize=ps.NOTE + 0.5)
    fig.subplots_adjust(left=0.07, right=0.9, bottom=0.09, top=0.94, wspace=0.08, hspace=0.22)
    cax = fig.add_axes([0.915, 0.12, 0.014, 0.33])
    cb = fig.colorbar(im, cax=cax, extend="both")
    cb.set_label("$T_{max}$ anomaly (K)", fontsize=ps.NOTE)
    cb.ax.tick_params(labelsize=ps.NOTE)
    caxp = fig.add_axes([0.915, 0.57, 0.014, 0.33])
    cbp = fig.colorbar(imp, cax=caxp)
    cbp.set_label("probability", fontsize=ps.NOTE)
    cbp.ax.tick_params(labelsize=ps.NOTE)
    ps.save(fig, FIGURES / "climate_maps")


def fig_climate_extremes(m, recs):
    """Compound heat extremes in the Pacific Northwest (CPC daily maxima): (a) probability that every cell of a region
    exceeds its 99th percentile against the region's size, per dependence model, with the record's frequencies;
    (b) risk ratios under uniform warming; (c) accuracy of the estimators against the size of P."""
    data = next(r for r in recs if r["kind"] == "data")
    fig, (ax_a, ax_b, ax_d) = plt.subplots(1, 3, figsize=(ps.TEXT, 2.45))
    # (a) footprint probabilities
    for model, (label, color) in CLIMATE_MODELS.items():
        rs = sorted((r for r in recs if r["kind"] == "footprint" and r["model"] == model and r["q"] == 0.99),
                    key=lambda r: r["cells"])
        ax_a.plot([r["cells"] for r in rs], [10.0 ** r["log10_p"] for r in rs], color=color, marker="o",
                  markersize=2.4, label=label)
    obs = sorted({(r["cells"], r["record_days"]) for r in recs if r["kind"] == "footprint" and r["q"] == 0.99
                  and r.get("record_days")})
    ax_a.plot([c for c, _ in obs], [k / data["days"] for _, k in obs], ls="none", marker="*", color="0.15",
              markersize=5.5, label="record days", zorder=5)
    ax_a.axhspan(1e-30, 1.0 / m["mc"], color="0.92", zorder=0)
    ax_a.text(1.3, 4e-7, f"plain MC, $10^{{{int(np.log10(m['mc']))}}}$ draws: no hits", fontsize=ps.NOTE - 0.5,
              va="top", color="0.35")
    log_axes(ax_a, "cells in the region", "P(all cells > 99th pct.)")
    ax_a.set_ylim(1e-13, 0.05)
    ax_a.xaxis.set_major_formatter(FuncFormatter(plain))
    ax_a.yaxis.set_major_formatter(FuncFormatter(powers_of_ten))
    ps.legend(ax_a, loc="lower left", fontsize=ps.NOTE - 0.5)
    ps.panel(ax_a, "(a)", "upper right")
    # (b) warming
    for model in ["empirical", "t"]:
        for region, ls in [("core", "-"), ("all", "--")]:
            rs = sorted((r for r in recs if r["kind"] == "warming" and r["model"] == model and r["region"] == region
                         and r["margins"] == "empirical"), key=lambda r: r["delta"])
            if rs:
                base = rs[0]["log10_p"]
                ax_b.plot([r["delta"] for r in rs], [10.0 ** (r["log10_p"] - base) for r in rs], ls=ls,
                          color=CLIMATE_MODELS[model][1], marker="o", markersize=2.2)
    ax_b.set_yscale("log")
    ax_b.set_xlabel("uniform warming $\\Delta$ (K)")
    ax_b.set_ylabel("risk ratio")
    ax_b.yaxis.set_major_formatter(FuncFormatter(powers_of_ten))
    core = next(r["cells"] for r in recs if r.get("region") == "core")
    handles = [Line2D([], [], color="0.3", ls="-", label=f"core box ({core})"),
               Line2D([], [], color="0.3", ls="--", label=f"all {data['cells']} cells")]
    ps.legend(ax_b, handles=handles, loc="upper left", fontsize=ps.NOTE - 0.5)
    ps.panel(ax_b, "(b)", "lower right")
    # (c) accuracy of the estimators
    for method, (label, color, marker) in CLIMATE_METHODS.items():
        xs, ys = [], []
        for r in recs:
            if r["kind"] != "comparison":
                continue
            vals = [z["log10_p"] for z in r["results"] if z["method"] == method and z.get("log10_p") is not None
                    and np.isfinite(z["log10_p"])]
            if vals:
                xs.append(10.0 ** r["log10_p_ref"])
                ys.append(max(1e-4, max(abs(v - r["log10_p_ref"]) for v in vals)))
        ax_d.plot(xs, ys, ls="none", marker=marker, color=color, markersize=2.8, label=label, alpha=0.85)
    log_axes(ax_d, "reference P", "max $|\\log_{10}$ error$|$")
    ax_d.xaxis.set_major_formatter(FuncFormatter(powers_of_ten))
    ax_d.yaxis.set_major_formatter(FuncFormatter(powers_of_ten))
    ax_d.set_xticks([1e-16, 1e-12, 1e-8, 1e-4])
    ps.legend(ax_d, loc="upper left", fontsize=ps.NOTE - 1)
    ax_d.set_ylim(5e-5, 1e3)
    ps.panel(ax_d, "(c)", "lower right")
    fig.tight_layout(w_pad=0.6)
    ps.save(fig, FIGURES / "climate_extremes")


def fig_liability(m, recs):
    """LT-FH++ posterior liabilities: the error against the float64 reference per time per proband (tiltax lattice
    sizes, Gibbs chain lengths, on the GPU; tiltax and CRAN LTFHPlus on the CPU), and the estimates at the defaults
    against the reference."""
    tiltax_kw = ps.style("tiltax-gpu", "float32")
    gibbs_kw = ps.style("gibbs")
    r_color = ps.TAB10[5]
    tol = next((r["tol"] for r in recs if r.get("kind") == "gibbs"), 0.01)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(ps.TEXT, 2.2), gridspec_kw=dict(width_ratios=[1.1, 1]))
    for kind, size, kw, name in [("sweep_tiltax", "n", tiltax_kw, "tiltax, GPU"),
                                 ("sweep_gibbs", "n_sim", gibbs_kw, "Gibbs (LT-FH++), GPU")]:
        rs = sorted((r for r in recs if r.get("kind") == kind), key=lambda r: r[size])
        ax0.plot([r["per_proband"] for r in rs], [r["rmse"] for r in rs], label=name, lw=1.2,
                 **{**kw, "markersize": 3.5})
    for kind, kw in [("tiltax", tiltax_kw), ("gibbs", gibbs_kw)]:  # the defaults on the largest cohort
        r = max((r for r in recs if r.get("kind") == kind and "ref_rmse" in r), key=lambda r: r["probands"],
                default=None)
        if r is not None:
            ax0.plot(r["per_proband"], r["ref_rmse"], ls="none", **{**kw, "marker": "*", "markersize": 8})
    cpu = records("app_liability_r")  # tiltax and CRAN LTFHPlus on the same families and cores
    r_run = next((r for r in cpu if r.get("kind") == "ltfhplus"), None)
    t_cpu = next((r for r in cpu if r.get("kind") == "tiltax" and "ref_rmse" in r), None)
    if t_cpu is not None and r_run is not None:
        ax0.plot(t_cpu["per_proband"], t_cpu["ref_rmse"], ls="none", marker="*", markersize=8, mfc="white",
                 color=tiltax_kw["color"], mew=0.9, label="tiltax, CPU")
        ax0.plot(r_run["per_proband"], r_run["ref_rmse"], ls="none", marker="*", markersize=8, color=r_color,
                 mec=ps.darken(r_color, 0.25), label="LTFHPlus (R), CPU")
    ax0.axhline(tol, color="0.45", lw=0.8, ls=":")
    ax0.text(0.97, tol * 1.15, f"s.e. target {tol:g}", transform=ax0.get_yaxis_transform(), ha="right", va="bottom",
             fontsize=ps.NOTE, color="0.35")
    log_axes(ax0, "time per proband", "RMSE vs reference")
    ax0.xaxis.set_major_locator(LogLocator(base=10, numticks=4))
    ax0.xaxis.set_major_formatter(FuncFormatter(seconds))
    ax0.yaxis.set_major_formatter(FuncFormatter(powers_of_ten))
    ps.panel(ax0, "(a) error against time", "upper right")
    e = m["extra"]
    ref = np.asarray(e["reference"])
    for key, kw in [("gibbs", gibbs_kw), ("tiltax", tiltax_kw)]:
        est = np.asarray(e[key])
        k = min(len(est), len(ref))
        ax1.plot(ref[:k], est[:k] - ref[:k], "o", color=kw["color"], ms=2.0, alpha=0.7, mew=0, zorder=3)
    ax1.axhline(0.0, color="k", lw=0.6)
    lim = max(map(abs, ax1.get_ylim()))
    ax1.set_ylim(-lim, 1.25 * lim)  # room for the label
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 1e3:g}"))
    ax1.set_xlabel("reference $E[g_o | \\mathrm{family}]$")
    ax1.set_ylabel("estimate $-$ ref. [$10^{-3}$]")
    ps.panel(ax1, "(b) estimates at the defaults", "upper right")
    fig.tight_layout(w_pad=1.5)
    handles, labels = ax0.get_legend_handles_labels()
    handles.append(Line2D([], [], ls="none", marker="*", markersize=8, color="0.45"))
    labels.append("default settings")
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.2,
               handletextpad=0.4, frameon=False)
    ps.save(fig, FIGURES / "liability")


def application(name, draw):
    def run():
        m = meta(name)
        if m is not None:
            draw(m, json.loads((RESULTS / f"{name}.json").read_text())["records"])
    return run


def constrained_gp(draw):
    def run():
        m = meta("constrained_gp_papers")
        if m is not None:
            draw(m, records("constrained_gp_papers"), records("paper_baselines"))
    return run


def _run_figure_module(module_name, func_name="main"):
    import importlib

    getattr(importlib.import_module(f"benchmarks.figures.{module_name}"), func_name)()


FIGURE_FUNCTIONS = {
    "scaling_vs_d": lambda: fig_scaling_vs_d(sampling_records()),
    "batch": lambda: records("batch") and fig_batch(records("batch")),
    "saturation": saturation_figure,
    "energy": lambda: records("sampling_gpu") and fig_energy(records("sampling_gpu"), records("cpu_parallel")),
    "probability": lambda: records("probability") and fig_probability(
        records("probability") + records("baselines_probability"), related_records()),
    "ablation": lambda: fig_ablation(related_records()),
    "ablation_setup": lambda: _run_figure_module("ablation_speed"),
    "related_sampling": lambda: fig_related_sampling(related_records()),
    "profile": lambda: records("profile") and fig_profile(records("profile")),
    "rare_event_efficiency": lambda: _run_figure_module("rare_event"),
    "state_estimation": application("app_state_estimation", lambda m, r: fig_state_estimation(
        m, [x for x in r if x["case"] in SE_CASES and x["method"] in ESTIMATOR_COLORS])),
    "probit": application("app_probit", lambda m, r: fig_probit(m, r)),
    "censored_gp": application("app_censored_gp", lambda m, r: fig_censored_gp(m, r)),
    "liability": application("app_liability", lambda m, r: fig_liability(m, r)),
    "climate_extremes": application("app_climate_extremes", lambda m, r: fig_climate_extremes(m, r)),
    "climate_maps": application("app_climate_extremes", lambda m, r: fig_climate_maps(m, r)),
    "gpc_hyperparameters": application("app_gpc_hyperparameters", lambda m, r: fig_gpc_hyperparameters(m, r)),
    "batch_mes": application("app_batch_mes", lambda m, r: fig_batch_mes(m, r)),
    "chance_squeeze": lambda: _run_figure_module("chance_squeeze"),
    "drone_gates": lambda: _run_figure_module("drone_gates", "fig_drone_gates"),
    "credit_risk": lambda: _run_figure_module("credit_risk", "fig_credit_risk"),
    "truncated_mixture_app": lambda: _run_figure_module("truncated_mixture", "fig_truncated_mixture"),
    "truncated_mixture_examples": lambda: _run_figure_module(
        "truncated_mixture_examples", "fig_truncated_mixture_examples"),
    "constrained_gp_scaling": constrained_gp(lambda m, r, b: fig_constrained_gp_scaling(m, r, b)),
    "constrained_gp_small": constrained_gp(lambda m, r, b: fig_constrained_gp_small(m, r, b)),
}


def main(names):
    ps.apply()
    for name in names or FIGURE_FUNCTIONS:
        FIGURE_FUNCTIONS[name]()


if __name__ == "__main__":
    main(sys.argv[1:])
