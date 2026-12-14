"""The figure next to tour.py: its exact draws (same keys) in the four sets, with the boundary of each set.

    uv run python docs/report/listings/tour_figure.py

Writes tour.pdf and tour.out (the printed output of tour.py) next to this script. The plotting code is kept out of the
listing on purpose.
"""

import contextlib
import io
import runpy
import sys
from pathlib import Path

import jax
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as st
from matplotlib.patches import Polygon, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
import benchmarks.plotstyle as ps  # noqa: E402


def hexagon_vertices(rows):
    normals = np.concatenate([rows, -rows])
    normals = normals[np.argsort(np.arctan2(normals[:, 1], normals[:, 0]))]
    return np.array([np.linalg.solve(np.stack([normals[i], normals[(i + 1) % 6]]), np.ones(2)) for i in range(6)])


def main():
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        ns = runpy.run_path(str(HERE / "tour.py"))
    (HERE / "tour.out").write_text(out.getvalue())
    print(out.getvalue(), end="")

    ps.apply()
    blue, edge, fill = ps.TAB10[0], "0.25", "0.93"
    fig, axes = plt.subplots(4, 1, figsize=(1.15, 4.0), sharex=True)  # a strip as tall as the code box
    g = np.stack(np.meshgrid(np.linspace(-3, 3, 150), np.linspace(-3, 3, 150)), -1)
    dens = st.multivariate_normal(ns["loc"], ns["cov"]).pdf(g)
    shapes = {
        "box": Rectangle((-0.5, 0.0), 2.0, 2.0),
        "hexagon": Polygon(hexagon_vertices(ns["A"])),
        "order": Polygon([[-2, -2], [-2, 1], [1, 1]]),
        "outside": Rectangle((-1, -1), 2, 2),
    }
    labels = {"box": "box", "hexagon": "hexagon", "order": r"$x_0 \leq x_1$", "outside": "outside"}
    for ax, (name, dist) in zip(axes.flat, ns["dists"].items()):
        x = np.asarray(dist.sample(ns["k1"], 1000))  # the draws of the listing
        patch = shapes[name]
        if name == "outside":
            ax.set_facecolor(fill)
            patch.set(facecolor="white", edgecolor=edge, linewidth=0.7)
        else:
            patch.set(facecolor=fill, edgecolor=edge, linewidth=0.7)
        ax.add_patch(patch)
        ax.contour(g[..., 0], g[..., 1], dens, levels=5, colors="0.7", linewidths=0.4)
        ax.scatter(x[:, 0], x[:, 1], s=0.6, color=blue, alpha=0.5, linewidths=0, rasterized=True)
        ax.text(0.04, 0.95, labels[name], transform=ax.transAxes, va="top", fontsize=7,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85))
        ax.set(xlim=(-3, 3), ylim=(-3, 3), aspect="equal", xticks=[-2, 0, 2], yticks=[-2, 0, 2])
        ax.tick_params(length=2, pad=1.5, labelsize=6)
    fig.subplots_adjust(left=0.2, right=0.975, bottom=0.045, top=0.997, hspace=0.06)
    fig.savefig(HERE / "tour.pdf", dpi=300)


if __name__ == "__main__":
    main()
