# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""Smoke tests of the scripts in examples/: each `main(quick=True)` runs and returns finite results that make sense."""

import importlib.util
from pathlib import Path

import jax
import numpy as np
import pytest

EXAMPLES = Path(__file__).parent.parent / "examples"


def run(name):
    spec = importlib.util.spec_from_file_location(f"example_{name}", EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    results = module.main(quick=True)
    leaves = jax.tree.leaves(results)
    assert leaves and all(np.all(np.isfinite(np.asarray(leaf, dtype=float))) for leaf in leaves)
    return results


@pytest.mark.slow  # about 35 s, mostly compiling the setups of seven classes
def test_quickstart():
    r = run("quickstart")
    assert abs(r["box"]["P"] - 0.2959) < 0.002  # the value of the paper's tour
    assert 0 < r["ellipse"]["P"] < r["box"]["P"]
    np.testing.assert_allclose(r["float32_mean"], r["box"]["mean"], atol=0.05)


def test_gp_classification():
    r = run("gp_classification")
    assert r["log_evidence"] > r["log_evidence_start"]
    assert r["accuracy_test"] > 0.85


@pytest.mark.slow  # about 20 s, mostly compiling the order and polytope setups
def test_constrained_gp():
    r = run("constrained_gp")
    for shape in ("monotone", "convex"):
        assert r[shape]["constrained_violating"] == 0.0
        assert r[shape]["free_violating"] > 0.5
        assert r[shape]["band_constrained"] < r[shape]["band_free"]


def test_censored_regression():
    r = run("censored_regression")
    assert r["distance_exact"] < r["distance_naive"]
    assert r["log_lik"] > r["log_lik_naive_fit"]
    assert r["rmse_imputed"] < r["rmse_limits"]


def test_chance_constraint():
    r = run("chance_constraint")
    assert abs(r["joint"]["P"] - 0.95) < 1e-3
    assert abs(r["joint"]["P_monte_carlo"] - 0.95) < 4 * r["joint"]["se_monte_carlo"] + 1e-3
    assert r["Boole"]["P"] > 0.95
    assert r["joint"]["total_cost"] < r["Boole"]["total_cost"]


def test_truncated_mixture():
    r = run("truncated_mixture")
    assert r["mean_error_truncated"] < r["mean_error_naive"]
    assert abs(r["P_box"]["truncated"] - r["recorded"]) < abs(r["P_box"]["naive"] - r["recorded"])
