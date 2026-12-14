"""The figure next to compose.py: the labels with the exact predictive probability, and the log evidence over a grid of
lengthscales with the four values and slopes of the listing as tangents.

    uv run python docs/report/listings/compose_figure.py

Writes compose.pdf next to this script. The grid is one more call of the listing's `log_evidence` (vmapped over 61
lengthscales); the predictive probability p(y* = 1 | y, ell) = P(Z >= 0, Z* >= 0) / P(Z >= 0) is a 41-dimensional
orthant probability per test point, vmapped over 121 of them. The plotting code is kept out of the listing on purpose.
"""

import contextlib
import io
import runpy
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
import benchmarks.plotstyle as ps  # noqa: E402
from tiltax import mvn_box_log_prob  # noqa: E402


def predictive(X, y, ell, xs, key):
    """p(y* = 1 | y, ell) at the test inputs xs, for the probit GP of the listing (unit noise, unit signal)."""
    k = lambda a, b: jnp.exp(-0.5 * (a[:, None] - b) ** 2 / ell**2)
    cov = (k(X, X) + jnp.eye(len(X))) * y[:, None] * y
    log_den = mvn_box_log_prob(key, jnp.zeros(len(X)), cov, 0.0, jnp.inf)[0]

    def log_num(x):
        c = y * k(X, x[None])[:, 0]
        joint = jnp.block([[cov, c[:, None]], [c[None], jnp.full((1, 1), 2.0)]])
        return mvn_box_log_prob(key, jnp.zeros(len(X) + 1), joint, 0.0, jnp.inf)[0]

    return jnp.exp(jax.jit(jax.vmap(log_num))(xs) - log_den)


def main():
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        ns = runpy.run_path(str(HERE / "compose.py"))
    print(out.getvalue(), end="")

    X, y = ns["X"], ns["y"]
    grid = np.geomspace(0.05, 5.0, 61)
    val, _ = ns["log_evidence"](jnp.log(grid))  # one more call of the listing's function
    val = np.asarray(val)
    best = grid[np.argmax(val)]
    xs = jnp.linspace(-3.0, 3.0, 121)
    p = np.asarray(predictive(X, y, best, xs, jax.random.key(0)))
    print(f"grid maximum of the evidence: ell = {best:.3f}, log p(y) = {val.max():.3f}")

    ps.apply()
    blue = ps.TAB10[0]
    dark = ps.darken(blue, 0.3)
    box = dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85)
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(1.6, 3.9))  # a strip as tall as the code box
    ax0.plot(xs, p, color=blue, lw=1.2)
    ax0.plot(X, (np.asarray(y) + 1) / 2, "o", color="k", ms=2.0, mew=0)
    ax0.text(0.05, 0.97, rf"$p(y_*{{=}}1\mid\mathbf{{y}})$, $\ell={best:.2f}$", transform=ax0.transAxes, va="top",
             fontsize=7, bbox=box)
    ax0.set(xlim=(-3, 3), ylim=(-0.1, 1.42), xticks=[-2, 0, 2], yticks=[0, 0.5, 1])
    ax0.set_xlabel("$x$", fontsize=7, labelpad=1)

    ax1.plot(grid, val, color=ps.lighten(blue, 0.4), lw=1.0)
    for e, v, g in zip(np.asarray(ns["ells"]), np.asarray(ns["val"]), np.asarray(ns["slope"])):
        h = 0.28  # half-length of the tangent in log ell
        ax1.plot([e * np.exp(-h), e * np.exp(h)], [v - g * h, v + g * h], color=dark, lw=1.3, solid_capstyle="round")
        ax1.plot(e, v, "o", color=dark, ms=3.2, mec="white", mew=0.5, zorder=3)
    ax1.set_xscale("log")
    ax1.set(xlim=(grid[0], grid[-1]), xticks=[0.1, 1], xticklabels=["0.1", "1"])
    ax1.set_xlabel(r"$\ell$", fontsize=7, labelpad=1)
    ax1.text(0.05, 0.97, r"$\log p(\mathbf{y}\mid\ell)$", transform=ax1.transAxes, va="top", fontsize=7, bbox=box)
    for ax in (ax0, ax1):
        ax.tick_params(length=2, pad=1.5, labelsize=6)
        ax.tick_params(which="minor", length=1.2)
    ps.log_minor_ticks(fig, grid=ps.MINOR == "grid")  # as on every log axis of the report
    fig.subplots_adjust(left=0.2, right=0.97, bottom=0.07, top=0.995, hspace=0.3)
    fig.savefig(HERE / "compose.pdf", dpi=300)


if __name__ == "__main__":
    main()
