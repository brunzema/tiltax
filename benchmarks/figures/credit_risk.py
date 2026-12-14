"""The figure of the credit-risk application (benchmarks/applications/credit_risk.py), from
benchmarks/results/app_credit_risk.json into docs/figures/credit_risk.pdf and .png.

    python -m benchmarks.figures.credit_risk

Four panels at the text width of the report: (a), (b) the median relative error of the joint default probability of a
10-name basket against the time per estimate, in GKS case B (a factor model) and for a dense correlation without
factor structure; (c) P(at least k of the 10 names default) against k in GKS cases A and B; (d) the exceedance curve of
the loss of the other 990 obligors, unconditionally and given that the basket defaulted, under the Gaussian and the
t_4 copula. Only benchmarks/plotstyle.py is shared with the other figure scripts.
"""

import json
import math
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

import benchmarks.plotstyle as ps
from benchmarks.common import RESULTS, ROOT

FIGURES = Path(os.environ.get("TILTAX_FIGURES", ROOT / "docs" / "figures"))
METHODS = {  # name in the results -> (color, marker, label)
    "tiltax": (ps.TAB10[0], "o", "tiltax"),
    "GL-CMC-QMC": (ps.TAB10[1], "s", "GL shift + conditional, QMC"),
    "GL": (ps.lighten(ps.TAB10[1], 0.45), "D", "Glasserman-Li (as published)"),
    "genz": (ps.TAB10[6], "^", "Genz QMC (SciPy)"),
    "naive": (ps.TAB10[5], "x", "naive Monte Carlo"),
}
CASES = {"A": ("-", "case A ($b=0.2$)"), "B": ((0, (4, 1.5)), "case B ($b=0.66$)")}
FLOOR = 1e-6  # error axis floor in (a), (b); estimates of 0 (error 1) sit on the ceiling


def powers_of_ten(x, _=None):
    return f"$10^{{{round(float(np.log10(x)))}}}$" if x > 0 else ""


def log_axis(axis):
    axis.set_major_locator(LogLocator(base=10, numticks=12))
    axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=12))
    axis.set_minor_formatter(NullFormatter())
    axis.set_major_formatter(FuncFormatter(powers_of_ten))


def style(method, ms=3.2, filled=True):
    color, marker, _ = METHODS[method]
    face = color if filled and marker not in "x+" else "white"
    return dict(color=color, marker=marker, markersize=ps.marker_size(marker, ms), markerfacecolor=face,
                markeredgecolor=ps.darken(color, 0.25) if marker not in "x+" else color, markeredgewidth=0.7)


def accuracy(ax, recs, problem):
    """Median relative error against the time of one estimate (setup included) for each method's budgets."""
    for method in METHODS:
        rs = sorted((r for r in recs if r["kind"] == "joint" and r.get("problem") == problem
                     and r["method"] == method), key=lambda r: r["time"])
        if not rs:
            continue
        t = 1e3 * np.array([r["time"] for r in rs])
        err = np.array([max(r["median_error"], FLOOR) for r in rs])
        ax.plot(t, err, lw=1.0, **style(method), zorder=4 if method == "tiltax" else 3)
    ax.axhline(1.0, color="0.55", lw=0.6, ls=(0, (1, 1.5)), zorder=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(FLOOR * 0.6, 3.0)
    log_axis(ax.xaxis)
    log_axis(ax.yaxis)
    ax.set_xlabel("time per estimate [ms]")


def tails(ax, recs):
    """P(N >= k) for k = 1..10: the exact curve and the estimates (means over seeds) of each method."""
    exact = {r["case"]: np.array(r["tail"]) for r in recs if r["kind"] == "kth_all_problem"}
    joint = {r["problem"][4]: r for r in recs if r["kind"] == "joint_problem" and r["problem"] in ("GKS-A-10",
                                                                                                   "GKS-B-10")}
    offsets = {"tiltax": -0.25, "GL-CMC-QMC": 0.0, "naive": 0.25}
    lo = 1.0
    for case, (ls, _) in CASES.items():
        if case not in exact:
            continue
        p = exact[case]
        ks = np.arange(1, len(p))
        ax.plot(ks, p[1:], color="0.3", lw=0.9, ls=ls, zorder=2)
        lo = min(lo, p[-1])
        for method, off in offsets.items():
            name = {"tiltax": "tiltax-disjoint"}.get(method, method)
            est = {}
            for r in recs:
                if r["kind"] == "kth_all" and r.get("case") == case and r["method"] == name:
                    est[r["k"]] = r["log_p"]
            # k = 10 (all names) is the joint default of the basket: from the joint records of the same basket
            jm = {"tiltax": ("tiltax", 1024), "GL-CMC-QMC": ("GL-CMC-QMC", 65536)}.get(method)
            if jm and case in joint:
                for r in recs:
                    if (r["kind"] == "joint" and r.get("problem") == f"GKS-{case}-10" and r["method"] == jm[0]
                            and r["n"] == jm[1]):
                        est[10] = r["log_p"]
            k = np.array(sorted(est))
            if not len(k):
                continue
            if method == "naive":  # every seed: the spread, and seeds without hits as triangles on the floor
                kk = np.concatenate([np.full(len(est[i]), i) for i in k])
                p_hat = np.exp(np.concatenate([est[i] for i in k]))
                hit = p_hat > 0
                ax.plot(kk[hit] + off, p_hat[hit], ls="none", zorder=4, **style(method, 2.4))
                if np.any(~hit):
                    ax.plot(kk[~hit] + off, np.zeros((~hit).sum()), ls="none", clip_on=False, zorder=6,
                            transform=ax.get_xaxis_transform(),
                            **(style(method, 2.6) | dict(marker="v", markerfacecolor=METHODS[method][0])))
                continue
            mean = np.array([np.mean(np.exp(est[i])) for i in k])
            ax.plot(k + off, mean, ls="none", zorder=5 if method == "tiltax" else 4, **style(method, 2.8))
    ax.set_yscale("log")
    ax.set_ylim(lo / 6, 0.6)
    log_axis(ax.yaxis)
    ax.set_xlim(0.5, 10.5)
    ax.set_xticks([1, 4, 7, 10])
    ax.set_xlabel("$k$")
    ax.set_ylabel(r"$P(N\geq k)$")
    handles = [Line2D([], [], color="0.3", lw=0.9, ls=ls) for ls, _ in CASES.values()]
    ps.legend(ax, handles, [lab.replace("case", "exact,") for _, lab in CASES.values()], loc="lower left",
              fontsize=ps.NOTE, handlelength=1.8)


def stress(ax, recs):
    """P(L_rest > x) of the other obligors: unconditional and given the basket default, Gaussian and t_4 copula."""
    probs = {r["copula"]: r for r in recs if r["kind"] == "scenario_problem"}
    colors = {"gauss": ps.TAB10[0], "t4": ps.TAB10[3]}
    names = {"gauss": "Gauss", "t4": "$t_4$"}
    for cop, r in probs.items():
        e = r["exceedance"]
        x = np.array(e["x"]) / 1e3
        for key, ls, lw in (("unconditional", (0, (3, 1.5)), 0.9), ("conditional", "-", 1.2)):
            y = np.array(e[key])
            keep = y > 0
            ax.plot(x[keep], y[keep], color=colors[cop], ls=ls, lw=lw)
    if "gauss" in probs:
        v = probs["gauss"]["stress_level_v"] / 1e3
        ax.axvline(v, color="0.5", lw=0.6, ls=(0, (1, 1.5)), zorder=1)
    ax.set_yscale("log")
    ax.set_ylim(1e-8, 4)
    ax.set_xlim(0, 60)
    log_axis(ax.yaxis)
    ax.set_xlabel(r"loss $x$ of the other 990 [$10^3$]")
    ax.set_ylabel(r"$P(L_{\mathrm{rest}}>x)$")
    handles = [Line2D([], [], color=colors[c], lw=1.2) for c in probs] + [
        Line2D([], [], color="0.4", lw=1.2), Line2D([], [], color="0.4", lw=0.9, ls=(0, (3, 1.5)))]
    labels = [names[c] for c in probs] + ["given basket", "unconditional"]
    ps.legend(ax, handles, labels, loc="lower right", fontsize=ps.DENSE, handlelength=1.3, ncol=2,
              columnspacing=0.6, handletextpad=0.3)


def fig_credit_risk():
    path = RESULTS / "app_credit_risk.json"
    if not path.exists():
        return
    recs = json.loads(path.read_text())["records"]
    fig = plt.figure(figsize=(ps.TEXT, 2.15))
    outer = fig.add_gridspec(1, 3, width_ratios=[2.15, 1, 1], wspace=0.36)
    inner = outer[0].subgridspec(1, 2, wspace=0.07)
    ax_b = fig.add_subplot(inner[0])
    ax_d = fig.add_subplot(inner[1], sharey=ax_b)
    ax_k, ax_l = fig.add_subplot(outer[1]), fig.add_subplot(outer[2])
    pb = next(r for r in recs if r["kind"] == "joint_problem" and r["problem"] == "GKS-B-10")
    pd = next(r for r in recs if r["kind"] == "joint_problem" and r["problem"] == "dense-10")
    accuracy(ax_b, recs, "GKS-B-10")
    accuracy(ax_d, recs, "dense-10")
    ax_b.set_ylabel("median relative error")
    ax_d.tick_params(labelleft=False)
    def prob(log_p):
        e = math.floor(log_p / math.log(10))
        return f"$P={math.exp(log_p) / 10**e:.1f}\\cdot10^{{{e}}}$"

    ps.panel(ax_b, f"(a) factor model\n{prob(pb['log_ref'])}", "lower left", fontsize=ps.NOTE + 0.5)
    ps.panel(ax_d, f"(b) no factor structure\n{prob(pd['log_ref'])}", "lower left", fontsize=ps.NOTE + 0.5)
    tails(ax_k, recs)
    ps.panel(ax_k, "(c) $k$ of 10 default", "upper right", fontsize=ps.NOTE + 0.5)
    stress(ax_l, recs)
    ps.panel(ax_l, "(d) stress", "upper right", fontsize=ps.NOTE + 0.5)
    handles = [Line2D([], [], **style(m)) for m in METHODS]
    fig.legend(handles, [lab for _, _, lab in METHODS.values()], loc="lower center", bbox_to_anchor=(0.5, 0.885),
               ncol=5, columnspacing=1.1, handletextpad=0.35, handlelength=1.2, frameon=False, fontsize=ps.NOTE)
    ps.save(fig, FIGURES / "credit_risk")


if __name__ == "__main__":
    ps.apply()
    fig_credit_risk()
