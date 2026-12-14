# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""Validation of TruncatedNormalScaleMixture (the numbers of the report's section on normal scale mixtures).

    uv run python -m benchmarks.checks.scale_mixture            # all three parts
    uv run python -m benchmarks.checks.scale_mixture naive      # one part: naive | far | acceptance

naive: probabilities, KS tests, acceptance and bound violations against 2e6 naive draws, d = 3, three boxes, for the
t, NIG, two GH laws and the slash with q = 1 and q = 3. far: convergence and the largest log weight (<= 0 if the bound
holds) for boxes 1e3 to 1e6 scale units away, in 1-d (against quadrature) and 5-d. acceptance: acceptance rates as the
box moves into the tail.
"""

import sys
import time
import warnings
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import scipy.stats as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
from conftest import random_problem
from test_scale_mixture import univariate_log_prob

from tiltax import TruncatedNormalScaleMixture


def naive():
    d = 3
    rho = 0.5
    shape = rho * np.ones((d, d)) + (1 - rho) * np.eye(d)
    loc = np.zeros(d)
    boxes = {"tail": (np.ones(d), np.full(d, np.inf)),
             "central": (np.array([-0.5, -0.5, -0.5]), np.array([0.5, 1.0, 0.3])),
             "offset": (np.array([0.5, -1.0, 0.0]), np.array([2.0, 0.0, 1.0]))}
    rng = np.random.default_rng(0)
    n = 2_000_000
    Zs = rng.multivariate_normal(np.zeros(d), shape, n)

    def naive_S(mixing, params):
        if mixing == "nig":
            lam, chi, psi = -0.5, params["delta"] ** 2, params["alpha"] ** 2
        elif mixing == "gh":
            lam, chi, psi = params["lam"], params["chi"], params["psi"]
        elif mixing == "t":
            return np.sqrt(rng.chisquare(params["df"], n) / params["df"])
        elif mixing == "slash":
            return rng.uniform(size=n) ** (1 / params["q"])
        W = np.sqrt(chi / psi) * st.geninvgauss.rvs(lam, np.sqrt(chi * psi), size=n, random_state=rng)
        return 1 / np.sqrt(W)

    cases = [("t", dict(df=3.0)), ("nig", dict(alpha=1.5, delta=1.0)), ("gh", dict(lam=1.0, chi=1.0, psi=1.5)),
             ("gh", dict(lam=-2.0, chi=2.0, psi=0.5)), ("slash", dict(q=1.0)), ("slash", dict(q=3.0))]
    for mixing, params in cases:
        S = naive_S(mixing, params)
        X = Zs / S[:, None]
        for name, (lo, up) in boxes.items():
            t0 = time.perf_counter()
            t = TruncatedNormalScaleMixture.create(loc, shape, lo, up, mixing=mixing, **params)
            t1 = time.perf_counter()
            lp, err = t.log_normalizer(jax.random.key(0), 100_000)
            inside = np.all((lo <= X) & (up >= X), axis=1)
            pn = inside.mean()
            x, info = t.sample(jax.random.key(1), 20_000, return_info=True)
            ref = X[inside][:20_000]
            ks = min(st.ks_2samp(np.asarray(x)[:, k], ref[:, k]).pvalue for k in range(d))
            p = float(jnp.exp(lp))
            print(f"{mixing:5} {params!s:34} {name:7} conv={bool(t.converged)} psi*={float(t.log_bound):7.3f} "
                  f"P={p:.4e}+-{float(err) * p:.1e} naive={pn:.4e}+-{np.sqrt(pn * (1 - pn) / n):.1e} "
                  f"acc={float(info['acceptance_rate']):.2f} viol={int(info['bound_violations'])} ks={ks:.3f} "
                  f"setup={t1 - t0:.2f}s")


def far():
    laws = [("nig", dict(alpha=1.5, delta=1.0)), ("gh", dict(lam=1.0, chi=1.0, psi=1.5)),
            ("gh", dict(lam=-2.0, chi=2.0, psi=0.5)), ("slash", dict(q=1.0)), ("slash", dict(q=3.0)),
            ("t", dict(df=3.0))]
    for lo in [1e3, 1e4, 1e6]:
        for mixing, params in laws:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                t = TruncatedNormalScaleMixture.create(np.zeros(1), np.eye(1), np.array([lo]), np.array([np.inf]),
                                                 mixing=mixing, **params)
            lp, err = t.log_normalizer(jax.random.key(0), 20_000)
            ref = univariate_log_prob(mixing, params, 0.0, 1.0, lo, np.inf) if mixing != "t" else float("nan")
            _, logw = t.weighted_sample(jax.random.key(1), 20_000)
            print(f"1-d lo={lo:8.0e} {mixing:5} conv={bool(t.converged)} logP={float(lp):.6f} ref={ref:.6f} "
                  f"err={float(err):.1e} maxlogw={float(jnp.max(logw)):.1e}")
        loc, shape, _, _ = random_problem(5, seed=6)
        for mixing, params in laws:
            t = TruncatedNormalScaleMixture.create(loc, shape, lo, np.inf, mixing=mixing, **params)
            _, logw = t.weighted_sample(jax.random.key(1), 20_000)
            print(f"5-d lo={lo:8.0e} {mixing:5} conv={bool(t.converged)} psi*={float(t.log_bound):.4f} "
                  f"maxlogw={float(jnp.max(logw)):.1e} acc={float(t.acceptance_rate):.2f}")


def acceptance():
    for d in [1, 5]:
        corr = 0.5 * np.eye(d) + 0.5
        laws = [("nig", dict(alpha=1.0, delta=1.0)), ("gh", dict(lam=1.0, chi=1.0, psi=1.5)), ("slash", dict(q=3.0)),
                ("t", dict(df=5.0))]
        for mixing, params in laws:
            row = []
            for a in [2, 5, 10, 20, 50, 100, 300, 1000]:
                t = TruncatedNormalScaleMixture.create(np.zeros(d), corr, float(a), np.inf, mixing=mixing, pilot=0,
                                                 **params)
                lp, err = t.log_normalizer(jax.random.key(0), 50_000)
                row.append(f"{float(jnp.exp(lp - t.log_bound)):.2f}")
            print(d, mixing, " ".join(row))


if __name__ == "__main__":
    parts = dict(naive=naive, far=far, acceptance=acceptance)
    for name in sys.argv[1:] or parts:
        print(f"== {name}")
        parts[name]()
