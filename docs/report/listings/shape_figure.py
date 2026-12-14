"""The figure next to shape.py: its exact draws (same keys) of the increasing and the convex GP posterior, and the
reference values quoted in the caption.

    uv run python docs/report/listings/shape_figure.py

Writes shape.pdf next to this script and prints two checks of the output of shape.py: the fraction of 10^8 draws of
the unconstrained posterior that satisfy each shape constraint (naive rejection, whose acceptance rate is P), and
central differences (step 2% of ell) of log P(increasing | y) estimated with 2^20 points, against which the slopes of
the listing (autodiff of the estimate with 10^4 points) can be compared. The plotting code is kept out of the listing
on purpose.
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
import benchmarks.plotstyle as ps  # noqa: E402


def naive_rejection(mean, cov, n=10**8, chunk=10**6, seed=0):
    """Fractions of n unconstrained draws that are increasing, resp. convex, with values in [0, 1]."""
    rng = np.random.default_rng(seed)
    chol = np.linalg.cholesky(cov)
    hits = np.zeros(2)
    for _ in range(n // chunk):
        f = mean + rng.standard_normal((chunk, len(mean))) @ chol.T
        inside = ((f >= 0) & (f <= 1)).all(1)
        hits += [(inside & (np.diff(f, 1, axis=1) >= 0).all(1)).sum(),
                 (inside & (np.diff(f, 2, axis=1) >= 0).all(1)).sum()]
    p = hits / n
    return p, np.sqrt(p * (1 - p) / n)


def main():
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        ns = runpy.run_path(str(HERE / "shape.py"))
    print(out.getvalue(), end="")

    mean, cov = (np.asarray(a) for a in ns["gp"](0.3))
    p, se = naive_rejection(mean, cov)
    for name, pi, si in zip(("increasing", "convex"), p, se):
        print(f"naive rejection, 1e8 draws: {name:10} P = {pi:.3e} ± {si:.1e}")
    for ell in (0.2, 0.3, 0.5):
        log_p = [ns["inc"](e).log_normalizer(jax.random.key(1), 2**20)[0] for e in (1.02 * ell, 0.98 * ell)]
        print(f"central difference, 2^20 points, ell = {ell}: {(log_p[0] - log_p[1]) / (0.04 * ell):.2f}")

    ps.apply()
    t = np.asarray(ns["t"])
    blue, orange = ps.TAB10[0], ps.TAB10[1]
    sd = np.sqrt(np.diag(cov))
    dists = {"increasing": ns["inc"](0.3), "convex": ns["cvx"]}
    fig, axes = plt.subplots(2, 1, figsize=(1.6, 4.6), sharex=True)  # a strip as tall as the code box
    for ax, (name, dist) in zip(axes, dists.items()):
        f = np.asarray(dist.sample(jax.random.key(0), 1000))  # the draws of the listing
        for lo, hi in [(-1, 0), (1, 2)]:  # outside the bounds, shaded as the end stops of the state-estimation figure
            ax.axhspan(lo, hi, color="0.86", lw=0, zorder=0)
        ax.fill_between(t, mean - 2 * sd, mean + 2 * sd, color=orange, alpha=0.22, lw=0)
        ax.plot(t, mean, color=orange, lw=1.0)
        ax.plot(t, f[:20].T, color=ps.lighten(blue, 0.3), lw=0.45)
        ax.plot(t, f.mean(0), color=ps.darken(blue, 0.3), lw=1.3)
        ax.plot(ns["s"], ns["y"], "o", color="k", ms=2.6, mfc="white", mew=0.6, zorder=4)
        ax.text(0.05, 0.97, name, transform=ax.transAxes, va="top", fontsize=7,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85))
        ax.set(xlim=(0, 1), ylim=(-0.32, 1.32), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
        ax.tick_params(length=2, pad=1.5, labelsize=6)
    axes[1].text(0.95, 0.095, "exact draws (tiltax)", transform=axes[1].transAxes, ha="right", va="bottom",
                 fontsize=6, color=ps.darken(blue, 0.2))
    axes[1].text(0.95, 0.025, r"unconstrained $\pm2$ sd", transform=axes[1].transAxes, ha="right", va="bottom",
                 fontsize=6, color=ps.darken(orange, 0.2))
    fig.subplots_adjust(left=0.2, right=0.97, bottom=0.05, top=0.995, hspace=0.06)
    fig.savefig(HERE / "shape.pdf", dpi=300)


if __name__ == "__main__":
    main()
