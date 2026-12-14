"""The figure of the drone application (benchmarks/applications/drone_gates.py), from
benchmarks/results/app_drone_gates.json into docs/figures/drone_gates.pdf and .png.

    python -m benchmarks.figures.drone_gates

Six panels at the text width of the report: (a)-(c) the hall with 150 closed-loop rollouts of the per-step, Boole and
exact (tiltax) plans at the shown delta, red where a rollout leaves its corridor; (d) the realized corridor risk
against the target delta; (e) the expected cost against the realized risk; (f) the clearance of the planned path
against delta. Only benchmarks/plotstyle.py is shared with the other figure scripts.
"""

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

import benchmarks.plotstyle as ps
from benchmarks.common import RESULTS, ROOT

FIGURES = Path(os.environ.get("TILTAX_FIGURES", ROOT / "docs" / "figures"))
METHODS = {  # name in the results -> (color, marker, label), as in the car study's figure
    "per-step": (ps.TAB10[2], "s", "per-step limits"),
    "boole": (ps.TAB10[4], "D", "Boole's bound"),
    "exact": (ps.TAB10[0], "o", "exact joint (tiltax)"),
}
RED = ps.TAB10[3]
WALL = "0.42"
FLOOR = "0.965"


def percent(x):
    return f"{100 * x:.1f}%" if x < 0.1 else f"{100 * x:.0f}%"


def powers_of_ten(x, _=None):
    return f"$10^{{{round(float(np.log10(x)))}}}$" if x > 0 else ""


def log_axis(axis):
    axis.set_major_locator(LogLocator(base=10, numticks=12))
    axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=12))
    axis.set_minor_formatter(NullFormatter())


def style(method, ms=3.2):
    color, marker, _ = METHODS[method]
    return dict(color=color, marker=marker, markersize=ps.marker_size(marker, ms), markerfacecolor="white",
                markeredgewidth=0.8, lw=1.1)


def hall(ax, e, band=0.0):
    """The hall (floor, ceiling, side walls) and the obstacles; `band` m of free space above it for the label."""
    W, H = e["hall"]
    ax.add_patch(Rectangle((0, 0), W, H, fc=FLOOR, ec="0.25", lw=0.8, zorder=0))
    for ob in e["obstacles"]:
        x0, x1, z0, z1 = ob["box"]
        ax.add_patch(Rectangle((x0, z0), x1 - x0, z1 - z0, fc=WALL, ec="none", lw=0, zorder=1))
    ax.set_xlim(-0.08, W + 0.08)
    ax.set_ylim(-0.08, H + band)
    ax.set_aspect("equal")
    ax.axis("off")


def fig_drone_gates():
    path = RESULTS / "app_drone_gates.json"
    if not path.exists():
        return
    res = json.loads(path.read_text())
    recs, e = res["records"], res["meta"]["extra"]
    shown = e["shown_delta"]
    by = {(r["method"], r["delta"]): r for r in recs}
    W, H = e["hall"]
    start, goal = e["start"], e["goal"]

    # The scenes span the width at equal aspect; their height follows from it, with a band above the hall for the
    # labels (inside the axes, as everywhere in the report)
    band, gap, height = 1.25, 0.012, 4.0
    width = (1 - 2 * gap) / 3
    scene_h = width * ps.TEXT * (H + band + 0.08) / (W + 0.16) / height
    fig = plt.figure(figsize=(ps.TEXT, height))
    scenes = [fig.add_axes((k * (width + gap), 1 - scene_h, width, scene_h)) for k in range(3)]
    bottom = fig.add_gridspec(1, 3, left=0.075, right=0.995, top=1 - scene_h - 0.13, bottom=0.1, wspace=0.45)
    ax_risk, ax_cost, ax_clear = (fig.add_subplot(g) for g in bottom)

    # (a)-(c): the hall and the rollouts at the shown delta
    for k, (ax, method) in enumerate(zip(scenes, METHODS)):
        color, _, name = METHODS[method]
        hall(ax, e, band)
        roll = e["rollouts"][method]
        paths, bad = np.asarray(roll["paths"]), np.asarray(roll["violated"], bool)
        for p, v in zip(paths, bad):
            ax.plot(np.r_[start[0], p[0]], np.r_[start[1], p[1]], color=RED if v else ps.lighten(color, 0.35),
                    lw=0.4 if v else 0.3, alpha=0.85 if v else 0.45, zorder=4 if v else 3, solid_capstyle="round",
                    rasterized=True)
        m = np.asarray(e["nominal"][method][str(shown)])
        T = len(m) // 2
        ax.plot(np.r_[start[0], m[:T]], np.r_[start[1], m[T:]], color="k", lw=0.9, zorder=5)
        ax.plot(*start, "o", ms=2.6, mfc="white", mec="k", mew=0.7, zorder=6)
        ax.plot(*goal, "o", ms=2.6, mfc="k", mec="k", mew=0.7, zorder=6)
        r = by[method, shown]
        ax.text(0.0, H + 0.22, f"({'abc'[k]}) {name}: risk {percent(r['violation_mc'])} (target "
                f"{100 * shown:g}%)\ncost {r['cost']:.1f}, clearance {r['clearance']:.2f} m", ha="left",
                va="bottom", fontsize=ps.LEGEND, linespacing=1.2)
        if k == 0:
            ax.text(start[0], start[1] - 0.28, "start", ha="center", va="top", fontsize=6, color="0.25", zorder=6)
            ax.text(goal[0], goal[1] - 0.28, "goal", ha="center", va="top", fontsize=6, color="0.25", zorder=6)
            for ob in e["obstacles"]:
                if ob["name"] in ("crate", "duct"):
                    x0, x1, z0, z1 = ob["box"]
                    ax.text((x0 + x1) / 2, (z0 + z1) / 2, ob["name"], ha="center", va="center", fontsize=5.5,
                            color="white", zorder=2)

    # (d) realized risk against the target, (e) cost against realized risk, (f) clearance against the target
    deltas = sorted({r["delta"] for r in recs})
    for method in METHODS:
        rs = sorted((r for r in recs if r["method"] == method), key=lambda r: r["delta"])
        d = np.array([r["delta"] for r in rs])
        ax_risk.errorbar(d, [r["violation_mc"] for r in rs], yerr=[2 * r["violation_se"] for r in rs], capsize=1.2,
                         **style(method))
        ax_cost.plot([r["violation_mc"] for r in rs], [r["cost"] for r in rs], **style(method))
        ax_clear.plot(d, [r["clearance"] for r in rs], **style(method))
    # the target as a band across the whole panel: the exact curve lies on it, so a thin line under it would vanish
    ax_risk.set_xscale("log"), ax_risk.set_yscale("log")
    lo, hi = ax_risk.get_xlim()
    ylo, yhi = ax_risk.get_ylim()
    span = np.array([min(lo, ylo) / 10, max(hi, yhi) * 10])
    target, = ax_risk.plot(span, span, color="0.78", lw=5.0, zorder=1, label=r"target $\delta$")
    ax_risk.set(xlim=(lo, hi), ylim=(ylo, yhi))
    for ax in (ax_risk, ax_cost, ax_clear):
        ax.set_xscale("log")
        log_axis(ax.xaxis)
        ax.xaxis.set_major_formatter(FuncFormatter(powers_of_ten))
    ax_risk.set_yscale("log")
    log_axis(ax_risk.yaxis)
    ax_risk.yaxis.set_major_formatter(FuncFormatter(powers_of_ten))
    ax_risk.set_xlabel(r"target $\delta$")
    ax_risk.set_ylabel("realized risk")
    ps.legend(ax_risk, handles=[target], loc="lower right", fontsize=ps.NOTE, handlelength=1.4)
    ps.panel(ax_risk, "(d) realized risk", "upper left", box=False)
    ax_cost.set_xlabel("realized risk")
    ax_cost.set_ylabel("expected cost")
    ps.panel(ax_cost, "(e) cost against risk", "upper right", box=False)
    ax_clear.set_xlabel(r"target $\delta$")
    ax_clear.set_ylabel("clearance [m]")
    ps.panel(ax_clear, "(f) margin kept", "upper right", box=False)
    fig.align_ylabels([ax_risk, ax_cost, ax_clear])

    handles = [Line2D([], [], **style(m)) for m in METHODS]
    labels = [lab for _, _, lab in METHODS.values()]
    handles += [Line2D([], [], color="k", lw=0.9), Line2D([], [], color=RED, lw=0.8)]
    labels += ["planned path", "rollout leaving its corridor"]
    fig.legend(handles, labels, loc="center", bbox_to_anchor=(0.5, 1 - scene_h - 0.05), ncol=5, columnspacing=1.2,
               handletextpad=0.4, handlelength=1.8, frameon=False, fontsize=ps.NOTE)
    ps.save(fig, FIGURES / "drone_gates")


if __name__ == "__main__":
    ps.apply()
    fig_drone_gates()
