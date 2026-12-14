"""The figure of the rare-event efficiency study (benchmarks/checks/rare_event_efficiency.py), from
benchmarks/results/rare_event_efficiency.json into docs/figures/rare_event_efficiency.pdf and .png (TILTAX_RESULTS and
TILTAX_FIGURES override the directories).

    python -m benchmarks.figures.rare_event

(a) The acceptance rate alpha = P exp(-psi*) against -log10 P as the shift gamma grows, one line per family (the
polytopes with their default basis and smoothing 0.01; basis="auto" as open markers on top; dashed: the vertex
polytope with smoothing 0.001). Setups that did not converge (the Student-t at P = 10^-50) are left out. (b) The
relative error of P-hat from n = 10^4 iid points against the reference (root mean square over 32 estimates; markers),
and the bound sqrt((1 / alpha - 1) / n) of the relative variance (eq. relvar; dashed).
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter, ScalarFormatter

import benchmarks.plotstyle as ps
from benchmarks.common import ROOT, load

FIGURES = Path(os.environ.get("TILTAX_FIGURES", ROOT / "docs" / "figures"))
FAMILIES = {  # family -> (color, marker, label)
    "box": (ps.TAB10[0], "o", "box"),
    "polytope (random rows)": (ps.TAB10[1], "s", "polytope, 3 active rows"),
    "polytope (vertex)": (ps.TAB10[2], "D", "polytope, 10 active rows"),
    "order": (ps.TAB10[3], "^", "order"),
    "union": (ps.TAB10[4], "v", "complement of a box"),
    "Student-t": (ps.TAB10[5], "h", r"Student-$t$ box, $\nu=5$"),
}
AUTO = "basis='auto'"
SMOOTH = "smoothing=0.001"
FLOOR = 1e-12  # relative errors below this are those of the references, not of the estimator


def series(records, family, variant=None):
    """The converged setups of one family (and variant), by -log10 P."""
    rs = [r for r in records if r["family"] == family and (variant is None or r["variant"] == variant)
          and r["converged"]]
    return sorted(rs, key=lambda r: r["neg_log10_p"])


def marker_kw(color, marker, filled=True, scale=1.0):
    return dict(marker=marker, markersize=scale * ps.marker_size(marker), markeredgewidth=0.6,
                markerfacecolor=color if filled else "white", markeredgecolor=ps.darken(color, 0.25))


def x_axis(ax):
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50, 100, 200, 500]))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=12))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(1.6, 400)
    ax.set_xlabel(r"$-\log_{10}P$")


def main():
    ps.apply()
    records = load("rare_event_efficiency")["records"]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(ps.TEXT, 2.75))
    for family, (color, marker, label) in FAMILIES.items():
        default = series(records, family, "default basis") or series(records, family)
        x = np.array([r["neg_log10_p"] for r in default])
        alpha = np.array([r["alpha"] for r in default])
        ax_a.plot(x, alpha, color=color, lw=1.0, label=label, **marker_kw(color, marker))
        small = series(records, family, SMOOTH)
        if small:
            ax_a.plot([r["neg_log10_p"] for r in small], [r["alpha"] for r in small], color=color, lw=0.9,
                      ls=(0, (3, 1.5)), **marker_kw(ps.lighten(color, 0.5), marker), zorder=2)
        auto = series(records, family, AUTO)
        if auto:
            ax_a.plot([r["neg_log10_p"] for r in auto], [r["alpha"] for r in auto], ls="none", color=color,
                      **marker_kw(color, marker, filled=False, scale=1.55), zorder=3)
        err = np.array([r["iid"]["rms_rel_err"] for r in default])
        bound = np.array([r["iid"]["bound"] for r in default])
        keep = err > FLOOR
        ax_b.plot(x[keep], err[keep], color=color, lw=1.0, **marker_kw(color, marker))
        keep = np.array([r["one_minus_alpha"] for r in default]) > FLOOR  # else 1 - alpha is the references' rounding
        ax_b.plot(x[keep], bound[keep], color=color, lw=0.8, ls=(0, (3, 2)), alpha=0.9)

    x_axis(ax_a)
    ax_a.set_ylim(0, 1.03)
    ax_a.axhline(1.0, color="0.45", lw=0.7, ls=(0, (4, 2)), zorder=1)
    ax_a.set_ylabel(r"acceptance rate $\alpha=P\,e^{-\psi^*}$")
    ps.panel(ax_a, "(a) acceptance rate", loc="lower left")
    handles = ax_a.get_legend_handles_labels()[0]
    handles.append(Line2D([], [], ls="none", color="0.3", **marker_kw("0.3", "s", filled=False, scale=1.55)))
    handles.append(Line2D([], [], color=FAMILIES["polytope (vertex)"][0], lw=0.9, ls=(0, (3, 1.5)),
                          **marker_kw(ps.lighten(FAMILIES["polytope (vertex)"][0], 0.5), "D")))
    labels = [h.get_label() for h in handles[:-2]] + [r"polytope, basis='auto'", "vertex, smoothing 0.001"]
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), fontsize=ps.LEGEND)

    x_axis(ax_b)
    ax_b.set_yscale("log")
    ax_b.set_ylabel(r"relative error of $\hat P$, $n=10^4$ iid")
    ps.panel(ax_b, "(b) relative error", loc="lower left")
    ps.legend(ax_b, [Line2D([], [], color="0.3", lw=1.0, **marker_kw("0.3", "o")),
                     Line2D([], [], color="0.3", lw=0.8, ls=(0, (3, 2)))],
              ["measured (RMS of 32)", r"bound $\sqrt{(1/\alpha-1)/n}$"], loc="lower right", fontsize=ps.NOTE)
    ax_b.set_ylim(1e-13, 0.1)
    fig.tight_layout(w_pad=1.2, rect=(0, 0, 1, 0.885))
    ps.save(fig, FIGURES / "rare_event_efficiency")


if __name__ == "__main__":
    main()
