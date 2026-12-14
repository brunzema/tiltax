# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
import jax
import numpy as np
import pytest

from tiltax import LinearTruncatedMVN, reduce_constraints

pytest.importorskip("scipy")


def bounded_monotone(d):
    # x in [0, 1]^d and non-decreasing: 2d - 1 rows for d unknowns
    A = np.vstack([np.eye(d), np.diff(np.eye(d), axis=0)])
    return A, np.r_[np.zeros(d), np.zeros(d - 1)], np.r_[np.ones(d), np.full(d - 1, np.inf)]


def small_problem(d=4):
    g = np.linspace(0, 1, d)
    cov = 0.1 * np.exp(-0.5 * (g[:, None] - g[None]) ** 2 / 0.4**2) + 1e-6 * np.eye(d)
    return 0.2 + 0.6 * g, cov


def brute_force(mean, cov, A, lower, upper, n=4_000_000, seed=0):
    x = np.random.default_rng(seed).multivariate_normal(mean, cov, n)
    ok = np.all((x @ A.T >= lower) & (x @ A.T <= upper), axis=1)
    return x[ok], ok.mean()


def test_reduce_constraints_keeps_the_set():
    d = 6
    A, lo, up = bounded_monotone(d)
    A2, lo2, up2 = reduce_constraints(A, lo, up)
    assert len(A2) == d + 1  # x_1 >= 0, x_d <= 1 and the d - 1 differences
    x = np.random.default_rng(0).uniform(-0.2, 1.2, (20_000, d))
    inside = lambda A, lo, up: np.all((x @ A.T >= lo) & (x @ A.T <= up), axis=1)
    np.testing.assert_array_equal(inside(A, lo, up), inside(A2, lo2, up2))


@pytest.mark.parametrize("reduce", [False, True])
def test_more_rows_than_dimensions_matches_brute_force(reduce):
    mean, cov = small_problem()
    A, lo, up = bounded_monotone(4)
    ref, p_ref = brute_force(mean, cov, A, lo, up)
    if reduce:
        A, lo, up = reduce_constraints(A, lo, up)
    t = LinearTruncatedMVN.create(mean, cov, A, lo, up)
    assert t.extra_A.shape[0] == len(A) - 4
    x, info = t.sample(jax.random.key(0), 40_000, return_info=True)
    x = np.asarray(x)
    assert x.shape == (40_000, 4) and np.all(np.diff(x, axis=1) >= 0) and np.all((x >= 0) & (x <= 1))
    se = ref.std(0) * np.sqrt(1 / len(ref) + 1 / len(x))
    assert np.all(np.abs(x.mean(0) - ref.mean(0)) < 5 * se)
    log_p, rel_err = t.log_normalizer(jax.random.key(1), 50_000)
    se_p = np.sqrt(p_ref * (1 - p_ref) / 4_000_000) / p_ref
    assert abs(np.exp(float(log_p)) / p_ref - 1) < 5 * np.hypot(float(rel_err), se_p)
    est, se_e = t.expectation(jax.random.key(2), lambda x: x, 50_000)
    se_ref = ref.std(0) / np.sqrt(len(ref))
    assert np.all(np.abs(np.asarray(est) - ref.mean(0)) < 5 * np.hypot(np.asarray(se_e), se_ref))


def test_more_rows_than_dimensions_needs_concrete_arrays():
    mean, cov = small_problem()
    A, lo, up = bounded_monotone(4)
    with pytest.raises(ValueError, match="concrete"):
        jax.jit(lambda m: LinearTruncatedMVN.create(m, cov, A, lo, up).loc)(mean)
