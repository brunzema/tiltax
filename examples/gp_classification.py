# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""Exact GP classification with a probit likelihood: the marginal likelihood and its gradient, then posterior draws.

With f ~ GP(0, k) and P(y_i = 1 | f) = Phi(f_i), the posterior of f is the f-marginal of a Gaussian under n linear
constraints (Durante, 2019), so tiltax draws exact iid posterior samples, and the evidence p(y) is the orthant
probability P(Y > 0) of Y = diag(s) (f + eps), s = 2y - 1, with an error bar. Its gradient is unbiased for the
gradient of p(y), so type-II maximum likelihood is plain gradient ascent. No Laplace or EP approximation is involved.

    uv run python examples/gp_classification.py           # about 20 s on a CPU
    uv run python examples/gp_classification.py --plot    # also saves gp_classification.png
"""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
from jax.scipy.stats import norm

from tiltax import LinearTruncatedMVN, TruncatedMVN


def two_moons(n, noise=0.25, seed=0):
    rng = np.random.default_rng(seed)
    a, b = rng.uniform(0, np.pi, n // 2), rng.uniform(0, np.pi, n - n // 2)
    X = np.r_[np.c_[np.cos(a), np.sin(a)], np.c_[1 - np.cos(b), 0.5 - np.sin(b)]] + noise * rng.standard_normal((n, 2))
    return jnp.asarray(X), jnp.asarray(np.r_[np.ones(n // 2), np.zeros(n - n // 2)])


def kernel(A, B, log_ell, log_sf):
    d2 = jnp.sum((A[:, None] - B[None]) ** 2, axis=-1)
    return jnp.exp(2 * log_sf) * jnp.exp(-0.5 * d2 / jnp.exp(2 * log_ell))


def log_evidence(theta, X, y, key, n=4096):
    """log p(y | theta) = log P(Y > 0) for Y = diag(s) (f + eps) ~ N(0, diag(s) (K + I) diag(s)), with its error."""
    s = 2.0 * y - 1.0
    K = kernel(X, X, *theta) + 1e-6 * jnp.eye(len(y))
    cov = s[:, None] * (K + jnp.eye(len(y))) * s[None]
    t = TruncatedMVN.create(jnp.zeros(len(y)), cov, 0.0, jnp.inf, pilot=0)
    return t.log_normalizer(key, n)


def predict(theta, X, F, Xs):
    """P(y* = 1 | data) at the points Xs, averaged over exact posterior draws F (draws, n) of the latent function."""
    K = kernel(X, X, *theta) + 1e-6 * jnp.eye(len(X))
    Ks = kernel(Xs, X, *theta)
    gain = jnp.linalg.solve(K, Ks.T).T
    m = gain @ F.T  # (points, draws): E[f* | f] for every draw
    v = jnp.exp(2 * theta[1]) - jnp.sum(Ks * gain, axis=1)  # Var[f* | f], the same for every draw
    return jnp.mean(norm.cdf(m / jnp.sqrt(1.0 + v)[:, None]), axis=1)


def main(quick=False, plot=False):
    n_train, steps, n_draws = (40, 10, 500) if quick else (100, 60, 2000)
    X, y = two_moons(n_train)
    X_test, y_test = two_moons(500, seed=1)

    # Type-II maximum likelihood by gradient ascent on the exact log evidence (new lattice shifts at every step).
    theta = jnp.zeros(2)  # log lengthscale, log signal sd
    value_and_grad = jax.jit(jax.value_and_grad(lambda th, k: log_evidence(th, X, y, k)[0]))
    start, _ = log_evidence(theta, X, y, jax.random.key(0))
    for step in range(steps):
        value, g = value_and_grad(theta, jax.random.key(step))
        theta = theta + 0.05 * g
    log_ev, rel_err = log_evidence(theta, X, y, jax.random.key(steps), n=2**14)
    print(f"log evidence {start:.3f} at the start, {log_ev:.3f} (relative error of p(y) {rel_err:.0e}) after "
          f"{steps} steps: lengthscale {jnp.exp(theta[0]):.3f}, signal sd {jnp.exp(theta[1]):.3f}")

    # Exact posterior draws of f at the optimum: (f, eps) ~ N(0, blockdiag(K, I)) given s * (f + eps) > 0.
    s = 2.0 * y - 1.0
    K = kernel(X, X, *theta) + 1e-6 * jnp.eye(n_train)
    post = LinearTruncatedMVN.create(jnp.zeros(2 * n_train), jax.scipy.linalg.block_diag(K, jnp.eye(n_train)),
                                     jnp.concatenate([jnp.diag(s), jnp.diag(s)], axis=1), 0.0, jnp.inf)
    F = post.sample(jax.random.key(99), n_draws)[:, :n_train]
    train = predict(theta, X, F, X)
    test = predict(theta, X, F, X_test)
    acc_train = float(jnp.mean((train > 0.5) == (y > 0)))
    acc_test = float(jnp.mean((test > 0.5) == (y_test > 0)))
    print(f"{n_draws} exact posterior draws (acceptance rate {post.acceptance_rate:.2f}); accuracy {acc_train:.3f} "
          f"on the {n_train} training points, {acc_test:.3f} on 500 test points")

    if plot:
        import matplotlib.pyplot as plt

        g0, g1 = np.meshgrid(np.linspace(-1.5, 2.5, 60), np.linspace(-1.0, 1.5, 50))
        p = predict(theta, X, F, jnp.asarray(np.stack([g0, g1], -1).reshape(-1, 2))).reshape(g0.shape)
        fig, ax = plt.subplots(figsize=(5, 3.4))
        cs = ax.contourf(g0, g1, p, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=0.8)
        ax.contour(g0, g1, p, levels=[0.5], colors="k", linewidths=1)
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap="RdBu_r", edgecolors="k", s=18)
        fig.colorbar(cs, label="P(y = 1 | data)")
        fig.tight_layout()
        path = Path(__file__).with_suffix(".png")
        fig.savefig(path, dpi=150)
        print(f"saved {path}")
    return {"log_evidence_start": float(start), "log_evidence": float(log_ev), "rel_err": float(rel_err),
            "lengthscale": float(jnp.exp(theta[0])), "signal_sd": float(jnp.exp(theta[1])),
            "accuracy_train": acc_train, "accuracy_test": acc_test}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="fewer points, steps and draws (the smoke test)")
    parser.add_argument("--plot", action="store_true", help="save the predictive probability next to the script")
    args = parser.parse_args()
    main(quick=args.quick, plot=args.plot)
