"""The figure of the oncoming-traffic chance-constraint study (benchmarks/applications/chance_squeeze.py), from
benchmarks/results/app_chance_squeeze.json into docs/figures/chance_squeeze.pdf and .png (TILTAX_RESULTS and
TILTAX_FIGURES override the directories).

    python -m benchmarks.figures.chance_squeeze

The layout is that of chance_constraints (benchmarks/plots.py), for the scenario with uncertain obstacles: (a)-(c) the
road with the parked truck, the oncoming car where it is when the car is level with it (shaded: the car's positions
while it is alongside), the limits these set for the car's centre and 150 closed-loop rollouts of the per-step, Boole
and exact plans at delta = 5%; (d) realized risk against the target, (e) cost against realized risk, (f) the clearance
kept at the mean to the truck and to the oncoming car against delta. Shaded in (d) and (f): the deltas below the
smallest Boole bound of any plan (Boole infeasible) and below the smallest joint risk of any plan (no plan).
"""

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter, NullLocator

import benchmarks.plotstyle as ps
from benchmarks.common import RESULTS, ROOT

FIGURES = Path(os.environ.get("TILTAX_FIGURES", ROOT / "docs" / "figures"))
METHODS = {"per-step": (ps.TAB10[2], "s", "per-step limits"), "boole": (ps.TAB10[4], "D", "Boole's bound"),
           "exact-fe": (ps.TAB10[0], "o", "exact joint (tiltax)")}
SCENARIO = "uncertain"


def log_axes(ax, xlabel=None, ylabel=None, x=True, y=True):
    for axis, on, scale in ((ax.xaxis, x, ax.set_xscale), (ax.yaxis, y, ax.set_yscale)):
        if on:
            scale("log")
            axis.set_major_locator(LogLocator(base=10, numticks=12))
            axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=12))
            axis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def percent(x, _=None):
    return f"{100 * x:.2g}%"


def road(ax, e, key):
    """The road with the obstacles, the limits they set for the car's centre and the rollouts of one plan."""
    s = np.r_[0.0, np.asarray(e["s"])]
    W, car = e["half_width"], e["car"]
    ax.add_patch(Rectangle((s[0], -W), s[-1] - s[0], 2 * W, color="0.94", lw=0, zorder=0))
    ax.axhline(0.0, color="0.6", lw=0.8, ls=(0, (8, 6)), zorder=1)
    ax.axhline(e["lane"], color="0.75", lw=0.5, ls=":", zorder=1)
    for o in e["obstacles"]:
        a, b = o["window"]
        x0 = o["centre"] - o["length"] / 2
        if o["side"] == "right":
            y0, h, limit = -W - 0.3, o["edge"] + W + 0.3, o["edge"] + car
        else:
            y0, h, limit = o["edge"], o["width"], o["edge"] - car
        ax.plot([a, b], [limit, limit], color="k", lw=0.9, ls=(0, (2, 1.5)), zorder=6)
        ax.add_patch(Rectangle((x0, y0), o["length"], h, color="0.35", lw=0, zorder=2))
        if o["speed"] == 0:
            ax.text(o["centre"], y0 + h / 2, "parked truck", ha="center", va="center", fontsize=ps.NOTE, color="w",
                    zorder=3)
            continue
        # a moving obstacle: the stretch of the car's positions along which it is alongside, and its direction
        ax.add_patch(Rectangle((a, y0), b - a, W - y0, color="0.84", lw=0, zorder=1))
        ax.annotate("", xy=(x0 + 0.6, y0 + h / 2), xytext=(x0 + o["length"] - 0.6, y0 + h / 2), zorder=3,
                    arrowprops=dict(arrowstyle="-|>", color="w", lw=0.8, mutation_scale=5, shrinkA=0, shrinkB=0))
        ax.text(a - 0.8, y0 + h / 2, f"oncoming car, {abs(o['speed']):g} m/s", ha="right", va="center",
                fontsize=ps.NOTE, color="0.3", zorder=3)
    path = e["paths"][SCENARIO][key]
    roll, viol = np.asarray(path["rollouts"])[:150], np.asarray(path["violated"])[:150]
    color = METHODS[key][0]
    for r_, v_ in zip(roll, viol):
        ax.plot(s, np.r_[e["lane"], r_], color=ps.TAB10[3] if v_ else color, lw=0.35 if v_ else 0.3,
                alpha=0.7 if v_ else 0.35, zorder=4 if v_ else 3)
    ax.plot(s, np.r_[e["lane"], path["mean"]], color="k", lw=1.0, zorder=5)
    ax.set_ylim(-W, W)
    ax.set_yticks([-2, 0, 2])
    ax.set_xlim(s[0], s[-1])
    ax.grid(False)


def deltas_axis(ax, deltas, label=r"target $\delta$ [%]"):
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(deltas))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{100 * x:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(label)


def main():
    path = RESULTS / "app_chance_squeeze.json"
    if not path.exists():
        print(f"{path} missing")
        return
    res = json.loads(path.read_text())
    e, recs = res["meta"]["extra"], [r for r in res["records"] if r.get("scenario") == SCENARIO]
    ps.apply()
    fig = plt.figure(figsize=(ps.TEXT, 5.3))
    outer = fig.add_gridspec(2, 1, height_ratios=[3, 1.85], hspace=0.3)
    gs = outer[0].subgridspec(3, 1, hspace=0.12)
    road_axes = []
    shown = e["shown_delta"]
    for row, key in enumerate(METHODS):
        ax = fig.add_subplot(gs[row], sharex=road_axes[0] if road_axes else None)
        road_axes.append(ax)
        road(ax, e, key)
        rec = next(r for r in recs if r["method"] == key and r["delta"] == shown)
        ps.panel(ax, f"({'abc'[row]}) {METHODS[key][2]}: violation {100 * rec['violation_mc']:.1f}% "
                     f"(target {100 * shown:.0f}%), cost {rec['cost']:.0f}", "upper right", box=False,
                 xy=(0.995, 0.97))
        if row < 2:
            ax.tick_params(labelbottom=False)
    road_axes[1].set_ylabel("lateral offset of the car's centre [m]")
    road_axes[-1].set_xlabel("distance along the road [m]", labelpad=1)

    th = e["thresholds"][SCENARIO]
    deltas = sorted({r["delta"] for r in recs})
    xlim = (0.0018, 0.26)
    gs_bottom = outer[1].subgridspec(1, 3, wspace=0.42)
    axes = [fig.add_subplot(gs_bottom[k]) for k in range(3)]
    for key, (color, marker, label) in METHODS.items():
        rs = sorted((r for r in recs if r["method"] == key and r.get("feasible")), key=lambda r: r["delta"])
        d = np.array([r["delta"] for r in rs])
        kw = dict(color=color, marker=marker, markersize=ps.marker_size(marker, 3.2), markerfacecolor="white",
                  markeredgewidth=0.8, lw=1.1)
        axes[0].errorbar(d, [r["violation_mc"] for r in rs], yerr=[2 * r["violation_se"] for r in rs], capsize=1.2,
                         label=label, **kw)
        axes[1].plot([r["violation_mc"] for r in rs], [r["cost"] for r in rs], **kw)
        axes[2].plot(d, [r["clearance_truck"] for r in rs], **kw)
        axes[2].plot(d, [r["clearance_oncoming_car"] for r in rs], **dict(kw, ls=(0, (3, 1.5))))
    target = axes[0].plot(xlim, xlim, color="0.78", lw=5.0, solid_capstyle="round", zorder=1,  # a band under the exact
                      label=r"target $\delta$")  # curve, which lies on it
    for ax in (axes[0], axes[2]):
        ax.axvspan(xlim[0], th["min_joint"], color="0.85", lw=0, zorder=0)
        ax.axvspan(th["min_joint"], th["min_boole"], color=ps.lighten(METHODS["boole"][0], 0.82), lw=0, zorder=0)
        deltas_axis(ax, deltas)
        ax.set_xlim(*xlim)
    axes[0].set_yscale("log")
    axes[0].yaxis.set_major_formatter(FuncFormatter(percent))
    axes[0].set_ylabel("actual violation")
    axes[0].set_ylim(xlim[0], 0.6)
    methods = [(h, lab) for h, lab in zip(*axes[0].get_legend_handles_labels()) if h not in target]
    ps.legend(axes[0], handles=target, loc="lower right", fontsize=ps.NOTE, handlelength=1.4)
    log_axes(axes[1], "actual violation", "cost", y=False)
    axes[1].xaxis.set_major_formatter(FuncFormatter(percent))
    costs = [r["cost"] for r in recs if r.get("feasible")]
    span = max(costs) - min(costs)
    axes[1].set_ylim(min(costs) - 0.42 * span, max(costs) + 0.42 * span)  # room for the legends
    axes[2].set_ylabel("clearance at the mean [m]")
    axes[2].set_ylim(0, 1.55)
    axes[2].text(np.sqrt(xlim[0] * th["min_joint"]), 0.04, "no plan", rotation=90, ha="center", va="bottom",
                 fontsize=ps.NOTE, color="0.35")
    axes[2].text(np.sqrt(th["min_joint"] * th["min_boole"]), 0.04, "Boole\ninfeasible", ha="center", va="bottom",
                 fontsize=ps.NOTE, color=ps.darken(METHODS["boole"][0], 0.2), linespacing=0.95)
    handles = [Line2D([], [], color="k", lw=1.0, label="planned path"),
               Line2D([], [], color=ps.TAB10[3], lw=0.8, label="violating rollout"),
               Line2D([], [], color="k", lw=0.9, ls=(0, (2, 1.5)), label="limit for the centre")]
    leg = ps.legend(axes[1], *zip(*methods), loc="upper right", fontsize=ps.NOTE, bbox_to_anchor=(1.0, 0.88),
                    handlelength=1.4)
    axes[1].add_artist(leg)
    ps.legend(axes[1], handles=handles, loc="lower left", fontsize=ps.NOTE, handlelength=1.3)
    styles = [Line2D([], [], color="0.3", lw=1.1, label="truck"),
              Line2D([], [], color="0.3", lw=1.1, ls=(0, (3, 1.5)), label="oncoming car")]
    ps.legend(axes[2], handles=styles, loc="upper left", fontsize=ps.NOTE, handlelength=1.8, ncol=2,
              columnspacing=0.8, bbox_to_anchor=(0.0, 0.88))
    for ax, (tag, loc) in zip(axes, [("(d) realized risk", "upper left"), ("(e) cost against risk", "upper right"),
                                     ("(f) clearance kept", "upper left")]):
        ps.panel(ax, tag, loc, box=False)
    fig.align_ylabels(axes)
    ps.save(fig, FIGURES / "chance_squeeze")


if __name__ == "__main__":
    main()
