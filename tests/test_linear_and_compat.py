# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
import jax
import numpy as np
import pytest
import scipy.stats as st
from conftest import random_problem

from tiltax import LinearTruncatedMVN, TruncatedMVN
from tiltax.compat import TruncatedMVN as CompatTruncatedMVN


def test_identity_constraints_match_box():
    mean, cov, lower, upper = random_problem(5, seed=1)
    lin = LinearTruncatedMVN.create(mean, cov, np.eye(5), lower, upper)
    box = TruncatedMVN.create(mean, cov, lower, upper)
    np.testing.assert_allclose(float(lin.projected.log_bound), float(box.log_bound), rtol=1e-12)
    x = lin.sample(jax.random.key(0), 2000)
    assert np.all((x >= lower - 1e-9) & (x <= upper + 1e-9))
    np.testing.assert_allclose(np.asarray(lin.noise_factor), 0.0, atol=1e-6)


def test_fewer_constraints_than_dimensions_matches_naive_rejection():
    rng = np.random.default_rng(0)
    d, m = 5, 2
    A = rng.standard_normal((m, d))
    mean = rng.standard_normal(d) * 0.3
    B = rng.standard_normal((d, d))
    cov = B @ B.T / d + 0.5 * np.eye(d)
    lower, upper = np.array([-0.5, 0.0]), np.array([1.0, np.inf])
    z = rng.multivariate_normal(mean, cov, size=300_000)
    ref = z[np.all((z @ A.T >= lower) & (z @ A.T <= upper), axis=1)][:20_000]

    t = LinearTruncatedMVN.create(mean, cov, A, lower, upper)
    x = np.asarray(t.sample(jax.random.key(1), 20_000))
    y = x @ A.T
    assert np.all((y >= lower - 1e-9) & (y <= upper + 1e-9))
    for proj in [*np.eye(d), np.ones(d)]:
        assert st.ks_2samp(x @ proj, ref @ proj).pvalue > 1e-3
    log_p, rel_err = t.log_normalizer(jax.random.key(2), 100_000)
    frac = np.mean(np.all((z @ A.T >= lower) & (z @ A.T <= upper), axis=1))
    assert abs(np.exp(float(log_p)) / frac - 1) < 0.02


def test_rejects_mismatched_constraint_matrix():
    with pytest.raises(ValueError, match="shape"):
        LinearTruncatedMVN.create(np.zeros(2), np.eye(2), np.ones((3, 3)), np.zeros(3), np.ones(3))


def test_compat_api_matches_original():
    mean, cov, lower, upper = random_problem(6, seed=3)
    cov_copy = cov.copy()
    tmvn = CompatTruncatedMVN(mean, cov, lower, upper, seed=0)
    x = tmvn.sample(5000)
    assert isinstance(x, np.ndarray) and x.shape == (6, 5000) and x.dtype == np.float64
    assert np.all((lower <= x.T) & (upper >= x.T))
    np.testing.assert_array_equal(cov, cov_copy)
    # Seeded runs are reproducible, and a reset does not change the distribution.
    np.testing.assert_array_equal(CompatTruncatedMVN(mean, cov, lower, upper, seed=0).sample(5000), x)
    tmvn.reset()
    x2 = tmvn.sample(5000)
    assert all(st.ks_2samp(x[i], x2[i]).pvalue > 1e-3 for i in range(6))


def test_compat_validation_errors():
    with pytest.raises(RuntimeError):
        CompatTruncatedMVN(np.zeros(2), np.eye(2), np.ones(2), np.zeros(2))
    with pytest.raises(RuntimeError):
        CompatTruncatedMVN(np.zeros(2), np.eye(2), np.zeros(2), np.ones(2)).sample(10.0)


def test_linear_warns_when_rounds_run_out():
    d = 40
    A = np.eye(d)
    t = LinearTruncatedMVN.create(np.zeros(d), 0.5 * np.eye(d) + 0.5, A, np.full(d, 2.0), np.full(d, np.inf))
    with pytest.warns(RuntimeWarning, match="samples were accepted within max_rounds"):
        t.sample(jax.random.key(0), 300, batch_size=300, max_rounds=1)
