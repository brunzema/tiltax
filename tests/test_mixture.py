# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
import jax
import numpy as np
import pytest
import scipy.stats as st

from tiltax import TruncatedMixture, TruncatedMVN, _composite

# Three components of very different mass in the box: the third lies mostly outside it, so its bound exp(psi*) and its
# share of the proposals differ much from its share of the truncated mixture.
WEIGHTS = np.array([0.5, 0.3, 0.2])
LOCS = np.array([[0.0, 0.0], [1.5, -0.5], [3.5, 2.5]])
COVS = np.array([[[1.0, 0.5], [0.5, 1.0]], [[0.3, -0.1], [-0.1, 0.6]], [[0.8, 0.0], [0.0, 0.4]]])
LOWER, UPPER = np.array([-0.5, -1.0]), np.array([2.0, 1.5])


def naive(rng, size, df=None):
    """Draws of the untruncated mixture, their components and the mask of those in the box."""
    k = rng.choice(len(WEIGHTS), size=size, p=WEIGHTS)
    z = np.einsum("nij,nj->ni", np.linalg.cholesky(COVS)[k], rng.standard_normal((size, 2)))
    if df is not None:
        z *= np.sqrt(df / rng.chisquare(df, size=size))[:, None]
    x = LOCS[k] + z
    return x, k, np.all((x >= LOWER) & (x <= UPPER), axis=1)


@pytest.mark.parametrize("df", [None, 3.0])
def test_matches_naive_rejection(df):
    rng = np.random.default_rng(0)
    x_ref, k_ref, ok = naive(rng, 2_000_000, df)
    mix = TruncatedMixture.create(WEIGHTS, LOCS, COVS, LOWER, UPPER, df=df)
    x, info = mix.sample(jax.random.key(1), 30_000, return_info=True)
    x = np.asarray(x)
    assert int(info["num_accepted"]) == 30_000 and int(info["bound_violations"]) == 0
    assert np.all((x >= LOWER) & (x <= UPPER))
    for proj in [np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([1.0, 1.0]), np.array([1.0, -2.0])]:
        assert st.ks_2samp(x @ proj, x_ref[ok][:30_000] @ proj).pvalue > 1e-3
    log_p, rel_err = mix.log_normalizer(jax.random.key(2), 50_000)
    assert abs(np.exp(float(log_p)) / ok.mean() - 1) < 4 * float(rel_err) + 0.005
    est, se, info = mix.expectation(jax.random.key(3), lambda x: x, 20_000, return_info=True)
    np.testing.assert_allclose(np.asarray(est), x_ref[ok].mean(0), atol=float(5 * np.max(se)) + 0.005)
    pi = np.bincount(k_ref[ok], minlength=3) / ok.sum()
    np.testing.assert_allclose(np.asarray(info["component_weights"]), pi, atol=0.005)


def test_round_cut_keeps_draws_exact():
    # Separated components, so that each draw's component is known from where it lies, and few proposals per component
    # and round, so that nearly every round ends early at a component that ran out. Dropping or not carrying over the
    # slot at the cut biases the component frequencies, which the chi-square test detects.
    weights = np.array([0.5, 0.3, 0.2])
    locs = np.array([[-6.0, 0.0], [0.0, 0.5], [6.0, -0.5]])
    covs = np.stack([np.eye(2), 0.5 * np.eye(2), np.array([[1.0, 0.6], [0.6, 1.0]])])
    lower, upper = np.array([-6.5, -1.0]), np.array([5.0, 3.0])  # cuts each component differently
    mix = TruncatedMixture.create(weights, locs, covs, lower, upper)
    pk = np.array([np.exp(float(TruncatedMVN.create(locs[k], covs[k], lower, upper).log_normalizer(
        jax.random.key(k), 100_000)[0])) for k in range(3)])
    pi = weights * pk / np.sum(weights * pk)
    n = 60_000
    x, info = _composite._sample(jax.random.key(5), mix, n, 256, (2, 2, 2), 100_000)
    assert int(info["num_accepted"]) == n
    assert int(info["rounds"]) > 3 * n / 256  # the rounds were cut: far more than the uncut ~n / (256 alpha)
    labels = np.argmin(np.abs(np.asarray(x)[:, :1] - locs[:, 0]), axis=1)
    counts = np.bincount(labels, minlength=3)
    assert st.chisquare(counts, n * pi).pvalue > 1e-3


def test_one_box_per_component():
    rng = np.random.default_rng(6)
    lowers = np.array([[-0.5, -1.0], [0.0, 0.0], [1.0, 1.0]])
    uppers = np.array([[1.0, 0.5], [2.0, 1.5], [3.0, 3.0]])
    mix = TruncatedMixture.create(WEIGHTS, LOCS, COVS, lowers, uppers)
    assert mix.lower.shape == (3, 2)
    # naive: draw a component, keep the draw if it lies in that component's box
    k = rng.choice(3, size=2_000_000, p=WEIGHTS)
    z = LOCS[k] + np.einsum("nij,nj->ni", np.linalg.cholesky(COVS)[k], rng.standard_normal((len(k), 2)))
    ok = np.all((z >= lowers[k]) & (z <= uppers[k]), axis=1)
    x = np.asarray(mix.sample(jax.random.key(7), 20_000))
    for proj in [np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([1.0, 1.0])]:
        assert st.ks_2samp(x @ proj, z[ok][:20_000] @ proj).pvalue > 1e-3
    log_p, rel_err = mix.log_normalizer(jax.random.key(8), 50_000)
    assert abs(np.exp(float(log_p)) / ok.mean() - 1) < 4 * float(rel_err) + 0.005


def test_density_integrates_to_one():
    mix = TruncatedMixture.create(WEIGHTS, LOCS, COVS, LOWER, UPPER)
    log_p, _ = mix.log_normalizer(jax.random.key(0), 50_000)
    k = 400
    g = [np.linspace(LOWER[i], UPPER[i], k + 1) for i in range(2)]
    mid = np.stack(np.meshgrid(*[(v[1:] + v[:-1]) / 2 for v in g], indexing="ij"), -1)
    cell = np.prod((UPPER - LOWER) / k)
    assert abs(float(np.exp(np.asarray(mix.log_prob(mid, log_p))).sum()) * cell - 1) < 1e-3
    assert np.isneginf(float(mix.log_prob(np.array([3.0, 0.0]), log_p)))


def test_single_component_is_the_truncated_normal():
    mix = TruncatedMixture.create(np.ones(1), LOCS[:1], COVS[:1], LOWER, UPPER)
    t = TruncatedMVN.create(LOCS[0], COVS[0], LOWER, UPPER)
    np.testing.assert_allclose(float(mix.log_bound), float(t.log_bound), rtol=1e-12)
    a, b = np.asarray(mix.sample(jax.random.key(0), 10_000)), np.asarray(t.sample(jax.random.key(1), 10_000))
    assert all(st.ks_2samp(a[:, i], b[:, i]).pvalue > 1e-3 for i in range(2))


@pytest.mark.slow
def test_traces_and_differentiates():
    f = jax.jit(lambda locs: TruncatedMixture.create(WEIGHTS, locs, COVS, LOWER, UPPER, pilot=0).log_normalizer(
        jax.random.key(0), 4096)[0])
    log_p, rel_err = TruncatedMixture.create(WEIGHTS, LOCS, COVS, LOWER, UPPER).log_normalizer(jax.random.key(0), 4096)
    np.testing.assert_allclose(float(f(LOCS)), float(log_p), rtol=1e-8)
    g = jax.grad(f)(LOCS)
    assert g.shape == LOCS.shape and np.all(np.isfinite(np.asarray(g)))
    batch = jax.jit(lambda locs: TruncatedMixture.create(WEIGHTS, locs, COVS, LOWER, UPPER).sample(
        jax.random.key(1), 100))(LOCS)
    assert batch.shape == (100, 2) and np.all(np.isfinite(np.asarray(batch)))


def test_rejects_bad_weights():
    with pytest.raises(ValueError, match="positive"):
        TruncatedMixture.create(np.array([1.0, -1.0, 1.0]), LOCS, COVS, LOWER, UPPER)
    with pytest.raises(ValueError, match="shapes"):
        TruncatedMixture.create(WEIGHTS[:2], LOCS, COVS, LOWER, UPPER)


def test_integer_inputs_are_not_truncated():
    locs, covs = np.array([[0, 0], [1, 1]]), np.stack([np.eye(2, dtype=int)] * 2)
    a = TruncatedMixture.create(np.array([1, 1]), locs, covs, -1.7, 2.7)
    b = TruncatedMixture.create(np.array([1.0, 1.0]), locs.astype(float), covs.astype(float), -1.7, 2.7)
    np.testing.assert_allclose(np.asarray(a.lower), np.asarray(b.lower))
    log_a, log_b = (float(m.log_normalizer(jax.random.key(0))[0]) for m in (a, b))
    np.testing.assert_allclose(log_a, log_b)

