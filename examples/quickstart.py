# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""A tour of tiltax: one interface on seven sets, then grad, vmap, jit and mixed precision.

The same three calls, `sample` (exact iid draws), `log_normalizer` (log P(X in the set) with a relative error) and
`expectation` (E[X | X in the set] with a standard error), on one correlated normal in the plane truncated to a box,
a hexagon, an order relation, the outside of a box, an ellipse, and on a mixture and a Student-t in the same box. Then
the gradient of log P through `create`, a thousand problems in one `vmap`, a jitted pipeline, and float64 setup with
float32 sampling.

    uv run python examples/quickstart.py           # about 35 s on a CPU, mostly compilation
    uv run python examples/quickstart.py --plot    # also saves quickstart.png with the draws
"""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)  # float64 for the setup; sampling can then run in float32

from tiltax import (
    EllipsoidTruncatedMVN,
    OrderTruncatedMVN,
    PolytopeTruncatedMVN,
    TruncatedMixture,
    TruncatedMVN,
    TruncatedMVT,
    TruncatedUnion,
)

loc = jnp.array([0.3, -0.2])
cov = jnp.array([[1.0, 0.6], [0.6, 1.0]])
lower, upper = jnp.array([-0.5, 0.0]), jnp.array([1.5, 2.0])
hexagon = jnp.stack([jnp.cos(jnp.arange(3) * jnp.pi / 3), jnp.sin(jnp.arange(3) * jnp.pi / 3)], 1)  # -1 <= A x <= 1
ellipse = jnp.diag(jnp.array([1.0, 4.0]))  # (x - c)^T A (x - c) <= r^2


def distributions():
    """The seven truncated distributions of the tour, all with the same methods."""
    return {
        "box": TruncatedMVN.create(loc, cov, lower, upper),
        "hexagon": PolytopeTruncatedMVN.create(loc, cov, hexagon, -1.0, 1.0),
        "order": OrderTruncatedMVN.create(loc, cov, [[0, 1]], -2.0, 1.0),  # -2 <= x_0 <= x_1 <= 1
        "outside": TruncatedUnion.outside(loc, cov, -1.0, 1.0),  # X leaves [-1, 1]^2
        "ellipse": EllipsoidTruncatedMVN.create(loc, cov, jnp.array([1.0, 1.0]), 0.8, A=ellipse),
        "mixture": TruncatedMixture.create(jnp.array([0.6, 0.4]), jnp.stack([loc, -loc]),
                                           jnp.stack([cov, 0.5 * jnp.eye(2)]), lower, upper),
        "student-t": TruncatedMVT.create(loc, cov, lower, upper, df=3.0),
    }


def main(quick=False, plot=False):
    n_draws, n_points = (1_000, 2_000) if quick else (10_000, 10_000)
    results = {}

    # One interface: exact draws, the probability of the set with an error bar, and an expectation.
    print(f"{'set':10} {'P(X in set)':>22}   E[X | X in set]")
    dists, draws = distributions(), {}
    for name, dist in dists.items():
        k1, k2, k3 = jax.random.split(jax.random.key(0), 3)
        x = dist.sample(k1, n_draws)
        log_p, rel_err = dist.log_normalizer(k2, n_points)
        m, se = dist.expectation(k3, lambda z: z, n_points)
        p = jnp.exp(log_p)
        print(f"{name:10} {p:10.5f} +- {p * rel_err:.1e}   ({m[0]:+.3f}, {m[1]:+.3f}) +- {jnp.max(se):.0e}")
        draws[name] = np.asarray(x)
        results[name] = {"P": float(p), "rel_err": float(rel_err), "mean": np.asarray(m),
                         "draw_mean": np.asarray(x.mean(0))}
    box = draws["box"]
    assert np.all((box >= np.asarray(lower)) & (box <= np.asarray(upper)))
    assert np.all(draws["order"][:, 0] <= draws["order"][:, 1])
    assert np.all(np.any(np.abs(draws["outside"]) > 1.0, axis=1))

    # Gradients: d log P / d loc through create and log_normalizer (unbiased for the gradient of P via exp(log_p)).
    def log_prob(m):
        return TruncatedMVN.create(m, cov, lower, upper, pilot=0).log_normalizer(jax.random.key(1), n_points)[0]

    g = jax.grad(log_prob)(loc)
    h = 1e-4
    fd = [(log_prob(loc.at[i].add(h)) - log_prob(loc.at[i].add(-h))) / (2 * h) for i in range(2)]
    print(f"\nd log P(box) / d loc = ({g[0]:+.4f}, {g[1]:+.4f}), central differences ({fd[0]:+.4f}, {fd[1]:+.4f})")
    results["grad"] = np.asarray(g)

    # Many problems at once: vmap over create and the methods gives one batched pytree. Here P(box) for a thousand
    # shifts of the mean along the diagonal.
    B = 100 if quick else 1_000
    shifts = jnp.linspace(-2.0, 2.0, B)
    batch = jax.vmap(lambda s: TruncatedMVN.create(loc + s, cov, lower, upper, pilot=0))(shifts)
    log_ps, _ = jax.vmap(lambda t, k: t.log_normalizer(k, 2_000))(batch, jax.random.split(jax.random.key(2), B))
    best = int(jnp.argmax(log_ps))
    print(f"{B} problems in one vmap: P(box) is largest, {jnp.exp(log_ps[best]):.4f}, at shift {shifts[best]:+.2f}")
    results["vmap_best_shift"] = float(shifts[best])

    # jit: create and sample in one compiled function; recompiles only for new shapes, dtypes or n.
    @jax.jit
    def shifted_mean(shift, key):
        return TruncatedMVN.create(loc + shift, cov, lower, upper).sample(key, n_draws).mean(0)

    means = [shifted_mean(s, jax.random.key(3)) for s in (0.0, 0.5, 1.0)]
    print("jitted create + sample, mean of the draws at shifts 0, 0.5, 1:",
          ", ".join(f"({m[0]:+.3f}, {m[1]:+.3f})" for m in means))
    results["jit_means"] = np.asarray(means)

    # Mixed precision: prepare in float64, sample in float32 (the fast recipe on a GPU).
    box32 = dists["box"].astype(jnp.float32)
    x32 = box32.sample(jax.random.key(4), n_draws)
    inside = bool(jnp.all((x32 >= lower.astype(jnp.float32)) & (x32 <= upper.astype(jnp.float32))))
    print(f"float32 draws from the float64 setup: dtype {x32.dtype}, all in the box: {inside}, "
          f"mean ({x32[:, 0].mean():+.3f}, {x32[:, 1].mean():+.3f})")
    results["float32_mean"] = np.asarray(x32.mean(0), dtype=np.float64)

    if plot:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, len(draws), figsize=(2.2 * len(draws), 2.4), sharex=True, sharey=True)
        for ax, (name, x) in zip(axes, draws.items()):
            ax.scatter(x[:2000, 0], x[:2000, 1], s=1, alpha=0.4)
            ax.set_title(name, fontsize=9)
            ax.set_xlim(-3.5, 3.5)
            ax.set_ylim(-3.5, 3.5)
            ax.set_aspect("equal")
        fig.tight_layout()
        path = Path(__file__).with_suffix(".png")
        fig.savefig(path, dpi=150)
        print(f"saved {path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="fewer draws and points (the smoke test)")
    parser.add_argument("--plot", action="store_true", help="save a figure of the draws next to the script")
    args = parser.parse_args()
    main(quick=args.quick, plot=args.plot)
