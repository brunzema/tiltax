"""The figure of the two higher-dimensional truncated-mixture examples (benchmarks/applications/
truncated_mixture_examples.py), from benchmarks/results/app_truncated_mixture_examples.json into
docs/figures/truncated_mixture_examples.pdf and .png.

    python -m benchmarks.figures.truncated_mixture_examples

One row per example (d = 6, K = 3 and d = 12, K = 4), four coordinate pairs each, fixed in advance: the observed points
of the first data set projected on the pair, the box (its projection is the rectangle), and the 2-sigma ellipses of the
marginals of the true components, of the fit that ignores the box and of the exact fit.
"""

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import benchmarks.plotstyle as ps
from benchmarks.common import RESULTS, ROOT
from benchmarks.figures.truncated_mixture import METHODS, ellipses

FIGURES = Path(os.environ.get("TILTAX_FIGURES", ROOT / "docs" / "figures"))
PAIRS = {"six": [(0, 1), (1, 3), (0, 4), (2, 5)], "twelve": [(0, 1), (2, 3), (4, 5), (6, 7)]}
DRAWN = ("ignore", "tiltax MLE")
TRUTH = dict(color="k", ls=(0, (2.5, 1.5)), lw=0.9)


def limits(lo, up, locs, covs, i, j):
    """The box and the 2-sigma ellipses of the pair, with a margin."""
    locs, covs = np.asarray(locs), np.asarray(covs)
    s = 2 * np.sqrt(np.stack([covs[:, i, i], covs[:, j, j]], 1))
    a = np.minimum(np.array([lo[i], lo[j]]), (locs[:, [i, j]] - s).min(0))
    b = np.maximum(np.array([up[i], up[j]]), (locs[:, [i, j]] + s).max(0))
    pad = 0.05 * (b - a)
    return a - pad, b + pad


def fig_truncated_mixture_examples():
    path = RESULTS / "app_truncated_mixture_examples.json"
    if not path.exists():
        return
    res = json.loads(path.read_text())
    recs, problems = res["records"], res["meta"]["problems"]
    fig, axes = plt.subplots(2, 4, figsize=(ps.TEXT, 3.75), gridspec_kw=dict(left=0.06, right=0.995, top=0.875,
                                                                             bottom=0.085, wspace=0.3, hspace=0.42))
    for row, name in enumerate(("six", "twelve")):
        p = problems[name]
        x, lo, up = np.asarray(p["x"]), np.asarray(p["lower"]), np.asarray(p["upper"])
        locs, covs = np.asarray(p["locs"]), np.asarray(p["covs"])
        fits = {r["method"]: r["params"] for r in recs
                if r["example"] == name and r["rep"] == 0 and r.get("check") is None and r["method"] in DRAWN}
        for col, (i, j) in enumerate(PAIRS[name]):
            ax = axes[row, col]
            ax.scatter(x[:, i], x[:, j], s=0.4, color="0.6", alpha=0.4, lw=0, rasterized=True, zorder=1)
            ax.add_patch(Rectangle((lo[i], lo[j]), up[i] - lo[i], up[j] - lo[j], fill=False, ec="k", lw=0.8,
                                   zorder=4))
            sub = lambda m, S: (np.asarray(m)[:, [i, j]], np.asarray(S)[:, [i, j]][:, :, [i, j]])
            ellipses(ax, *sub(locs, covs), TRUTH["color"], ls=TRUTH["ls"], lw=TRUTH["lw"], zorder=2)
            for method in DRAWN:
                if method in fits:
                    ellipses(ax, *sub(fits[method]["locs"], fits[method]["covs"]), METHODS[method][0])
            shown = [locs] + [np.asarray(f["locs"]) for f in fits.values()], [covs] + [
                np.asarray(f["covs"]) for f in fits.values()]
            a, b = limits(lo, up, np.concatenate(shown[0]), np.concatenate(shown[1]), i, j)
            ax.set_xlim(a[0], b[0])
            ax.set_ylim(a[1], b[1])
            ax.grid(False)
            ax.set_xlabel(f"$x_{{{i + 1}}}$", labelpad=1.0)
            ax.set_ylabel(f"$x_{{{j + 1}}}$", labelpad=1.0)
        n = res["meta"]["settings"]["n_obs"]
        ps.panel(axes[row, 0], f"({'ab'[row]}) $d={p['d']}$, $K={p['K']}$, $P={p['p_true']:.2g}$, $N={n}$",
                 "lower left", box=False, xy=(0.0, 1.03))
    handles = [Line2D([], [], **TRUTH), Line2D([], [], color=METHODS["ignore"][0], lw=1.0),
               Line2D([], [], color=METHODS["tiltax MLE"][0], lw=1.0),
               Line2D([], [], color="k", lw=0.8), Line2D([], [], ls="", marker="o", ms=2.5, color="0.6")]
    labels = ["true components ($2\\sigma$ ellipses of the marginals)", METHODS["ignore"][2], METHODS["tiltax MLE"][2],
              "box $\\mathcal{B}$", "observed points"]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.53, 0.925), ncol=5, columnspacing=1.2,
               handletextpad=0.5, handlelength=2.0, frameon=False)
    ps.save(fig, FIGURES / "truncated_mixture_examples")


if __name__ == "__main__":
    ps.apply()
    fig_truncated_mixture_examples()
