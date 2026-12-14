"""Setup speed ablation figure (benchmarks/speed/ablation_setup.py) into docs/figures/ablation_setup.pdf and .png.

    uv run --group bench python -m benchmarks.figures.ablation_speed

`TruncatedMVN.create` from the library before the setup's rewrite to the current one, one change at a time (a), the
slowdown with each change turned off alone (b), and jit(vmap(create)) on a batch (c). The style is that of
benchmarks/plots.py.
"""

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

import benchmarks.plotstyle as ps
from benchmarks.common import RESULTS, ROOT
from benchmarks.plots import legend_top, no_xgrid

FIGURES = Path(os.environ.get("TILTAX_FIGURES", ROOT / "docs" / "figures"))

# The chain of ablation_setup.CHAIN: (config, label, color), from the library before to the current one; each bar has
# the color of the change it adds.
CHAIN = [("legacy", "none of the changes", "0.62"),
         ("+reorder", "+ reordering in place", ps.TAB10[1]),
         ("+kernel", "+ Warp factorization", ps.TAB10[0]),
         ("+schur", "+ Schur-complement Newton", ps.TAB10[2]),
         ("+pilot", "+ pilot on Warp", ps.TAB10[4]),
         ("+linesearch", "+ one-loop line search", ps.TAB10[5]),
         ("current", "+ checks on the device (now)", ps.TAB10[9])]
# Each change off alone: (feature, configuration without it, configuration it is compared with)
ALONE = [("kernel", "no kernel", "current"), ("reorder", "no kernel, no reorder", "no kernel"),
         ("schur", "no schur", "current"), ("pilot", "no pilot", "current"),
         ("linesearch", "no linesearch", "current"), ("checks", "+linesearch", "current")]
MARKERS = {"kernel": "o", "reorder": "s", "schur": "D", "pilot": "^", "linesearch": "v", "checks": "X"}


def load(name):
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def times(recs, config, **match):
    return {r["d"]: r["time"] for r in recs if r["config"] == config and all(r.get(k) == v for k, v in match.items())}


def factor(x, _=None):
    return f"{x:g}" + r"$\times$"


def bars(ax, groups, series, width=0.8):
    """Grouped bars: series = [(label, color, {group: value})], drawn left to right within each group."""
    k = len(series)
    w = width / k
    for i, (_, color, values) in enumerate(series):
        xs = [g for g, key in enumerate(groups) if key in values]
        ax.bar(np.array(xs) + (i - (k - 1) / 2) * w, [values[groups[g]] for g in xs], w, color=color,
               edgecolor=ps.darken(color, 0.3) if color != "0.62" else "0.45", linewidth=0.4)


def fig_setup(run):
    recs = run["records"]
    single = [r for r in recs if r["kind"] == "single"]
    batch = [r for r in recs if r["kind"] == "batch"]
    chain = [c for c in CHAIN if any(r["config"] == c[0] for r in single)]
    if chain[0][0] != "legacy":  # without the legacy run, the chain starts from all changes off
        chain = [("old", "all changes off", "0.62")] + chain
    dims = sorted({r["d"] for r in single})

    fig, axes = plt.subplots(1, 3, figsize=(ps.TEXT, ps.HEIGHT), gridspec_kw=dict(width_ratios=[2.3, 1.55, 1.15]))
    ax = axes[0]
    bars(ax, dims, [(label, color, times(single, config)) for config, label, color in chain])
    ax.set_yscale("log")
    ax.set_xticks(range(len(dims)), [str(d) for d in dims])
    ax.set_xlabel("dimension $d$")
    ax.set_ylabel("time per create (ms)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y * 1e3:g}"))
    no_xgrid(ax)
    ps.panel(ax, "(a) one problem", loc="upper left")
    ax.set_ylim(top=ax.get_ylim()[1] * 2.5)

    ax = axes[1]
    colors = {c[0]: c[2] for c in CHAIN}
    for feature, without, base in ALONE:
        off, on = times(single, without), times(single, base)
        ds = [d for d in dims if d in off and d in on]
        if not ds:
            continue
        color = colors[f"+{feature}" if feature != "checks" else "current"]
        marker = MARKERS[feature]
        ax.plot(ds, [off[d] / on[d] for d in ds], color=color, marker=marker,
                markersize=ps.marker_size(marker), markeredgecolor=ps.darken(color, 0.3), markeredgewidth=0.5)
    ax.axhline(1.0, color="0.45", lw=0.8, ls=(0, (4, 2)))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(dims, [str(d) for d in dims])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(FixedLocator([1, 1.5, 2, 3, 4]))
    ax.yaxis.set_major_formatter(FuncFormatter(factor))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("dimension $d$")
    ax.set_ylabel("slowdown with it off alone")
    ps.panel(ax, "(b) each change off", loc="upper left")
    ax.set_ylim(top=ax.get_ylim()[1] * 1.6)

    ax = axes[2]
    groups = sorted({(r["d"], r["B"]) for r in batch})
    series = [(label, color, {(r["d"], r["B"]): r["time"] for r in batch if r["config"] == config})
              for config, label, color in chain]
    bars(ax, groups, series)
    ax.set_yscale("log")
    ax.set_xticks(range(len(groups)), [f"$d={d}$" for d, _ in groups])
    ax.set_xlabel(f"$B={groups[0][1]}$ problems, vmap" if len({B for _, B in groups}) == 1 else "batch")
    ax.set_ylabel("time per batch (ms)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y * 1e3:g}"))
    no_xgrid(ax)
    ps.panel(ax, "(c) batch", loc="upper left")
    ax.set_ylim(top=ax.get_ylim()[1] * 2.5)

    handles = [Patch(facecolor=color, edgecolor=ps.darken(color, 0.3) if color != "0.62" else "0.45", linewidth=0.4,
                     label=label) for _, label, color in chain]
    fig.tight_layout(w_pad=0.6)
    legend_top(fig, handles, [h.get_label() for h in handles], ncol=4, y=0.99)
    ps.save(fig, FIGURES / "ablation_setup")


def main():
    ps.apply()
    run = load("ablation_setup")
    if run is not None:
        fig_setup(run)


if __name__ == "__main__":
    main()
