# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
import jax
import jax.numpy as jnp
import numpy as np
import scipy.stats as st
from conftest import random_problem

from tiltax import LinearTruncatedMVN, TruncatedMVN


def _z(estimate, truth, stderr, extra=0.0):
    return np.abs(np.asarray(estimate) - truth) / np.sqrt(np.asarray(stderr) ** 2 + extra**2)


def test_independent_coordinates_match_closed_form():
    # Diagonal covariance: E[X_i] is the mean of a univariate truncated normal.
    sd = np.array([1.0, 0.5, 2.0])
    lower, upper = np.array([0.5, -1.0, -np.inf]), np.array([2.0, 3.0, -1.0])
    t = TruncatedMVN.create(np.zeros(3), np.diag(sd**2), lower, upper)
    est, se = t.expectation(jax.random.key(0), lambda x: x, 50_000)
    truth = st.truncnorm.mean(lower / sd, upper / sd, scale=sd)
    assert np.all(_z(est, truth, se) < 5) and np.all(np.asarray(se) < 0.01)


def test_matches_exact_samples_and_log_normalizer():
    mean, cov, lower, upper = random_problem(10, seed=4)
    t = TruncatedMVN.create(mean, cov, lower, upper)
    f = lambda x: dict(first=x, second=x[:3] ** 2)
    est, se, info = t.expectation(jax.random.key(1), f, 100_000, return_info=True)
    x = np.asarray(t.sample(jax.random.key(2), 200_000))
    for key, ref in (("first", x), ("second", x[:, :3] ** 2)):
        assert np.all(_z(est[key], ref.mean(0), se[key], ref.std(0) / np.sqrt(len(ref))) < 5)
    log_p, rel_err = t.log_normalizer(jax.random.key(3), 100_000)
    assert abs(float(info["log_normalizer"] - log_p)) < 5 * float(rel_err) + 1e-3
    assert 0 < float(info["effective_sample_size"]) <= 100_000


def test_iid_points_and_weighted_sample_agree():
    mean, cov, lower, upper = random_problem(6, seed=5)
    t = TruncatedMVN.create(mean, cov, lower, upper)
    est, se = t.expectation(jax.random.key(0), lambda x: x, 50_000, qmc=False)
    x, logw = t.weighted_sample(jax.random.key(1), 200_000)
    w = np.exp(np.asarray(logw))
    assert np.all(w <= 1.0 + 1e-6)
    snis = (w[:, None] * np.asarray(x)).sum(0) / w.sum()
    assert np.all(_z(est, snis, se, 0.01) < 5)


def test_linear_constraints_and_no_cross_problem_caching():
    # Two problems with the same f must not share compiled constants.
    d = 5
    A = np.diff(np.eye(d), axis=0)  # x_{i+1} - x_i >= 0
    cov = 0.3 * np.eye(d) + 0.7 * np.exp(-np.subtract.outer(np.arange(d), np.arange(d)) ** 2 / 4)
    f = lambda x: x
    for shift in (0.0, 2.0):
        t = LinearTruncatedMVN.create(np.full(d, shift), cov, A, np.zeros(d - 1), np.full(d - 1, np.inf))
        est, se = t.expectation(jax.random.key(0), f, 50_000)
        x = np.asarray(t.sample(jax.random.key(1), 200_000))
        assert np.all(_z(est, x.mean(0), se, x.std(0) / np.sqrt(len(x))) < 5)


def test_low_acceptance_problem():
    # Equicorrelated orthant far in the tail: expectation needs no accepted draws.
    d = 20
    cov = 0.5 * np.eye(d) + 0.5
    t = TruncatedMVN.create(np.zeros(d), cov, np.full(d, 2.0), np.full(d, np.inf))
    est, se = t.expectation(jax.random.key(0), lambda x: x, 50_000)
    x = np.asarray(t.sample(jax.random.key(1), 20_000))
    assert np.all(_z(est, x.mean(0), se, x.std(0) / np.sqrt(len(x))) < 5)
    assert float(jnp.max(se)) < 0.01
