# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""The contracts shared by every class: validation, errors, reprs, the constructor guard, backends, and the composites'
weighted samples."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tiltax import (
    EllipsoidTruncatedMVN,
    LinearTruncatedMVN,
    LinearTruncatedMVT,
    NotPositiveDefiniteError,
    OrderTruncatedMVN,
    TruncatedMixture,
    TruncatedMVN,
    TruncatedMVT,
    TruncatedNormalScaleMixture,
    TruncatedUnion,
    UnifiedSkewNormal,
    UnifiedSkewT,
)

COV = np.array([[1.0, 0.4, 0.1], [0.4, 1.2, 0.3], [0.1, 0.3, 0.9]])
LOC = np.array([0.2, -0.1, 0.3])
LO, UP = np.array([-0.5, -1.0, 0.0]), np.array([1.0, 0.5, 2.0])
A2 = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, -1.0]])


def every_class(c=np.asarray):
    """One small problem of each class, with array arguments converted by c."""
    return {
        "TruncatedMVN": TruncatedMVN.create(c(LOC), c(COV), c(LO), c(UP)),
        "TruncatedMVT": TruncatedMVT.create(c(LOC), c(COV), c(LO), c(UP), df=4.0),
        "TruncatedNormalScaleMixture": TruncatedNormalScaleMixture.create(c(LOC), c(COV), c(LO), c(UP), mixing="nig",
                                                                          alpha=1.0, delta=1.0),
        "LinearTruncatedMVN": LinearTruncatedMVN.create(c(LOC), c(COV), c(A2), -0.5, 1.0),
        "LinearTruncatedMVT": LinearTruncatedMVT.create(c(LOC), c(COV), c(A2), -0.5, 1.0, df=4.0),
        "OrderTruncatedMVN": OrderTruncatedMVN.create(c(LOC), c(COV), c(np.array([[0, 1], [1, 2]])), -2.0, 2.0),
        "EllipsoidTruncatedMVN": EllipsoidTruncatedMVN.create(c(LOC), c(COV), 0.0, 1.0),
        "UnifiedSkewNormal": UnifiedSkewNormal.create(c(LOC), c(COV), c(np.array([0.5, -0.2, 0.3])), 0.0, 1.0),
        "UnifiedSkewT": UnifiedSkewT.create(c(LOC), c(COV), c(np.array([0.5, -0.2, 0.3])), 0.0, 1.0, df=5.0),
        "TruncatedMixture": TruncatedMixture.create(c(np.array([0.3, 0.7])), c(np.stack([LOC, -LOC])),
                                                    c(np.stack([COV, COV])), c(LO), c(UP)),
        "TruncatedUnion": TruncatedUnion.outside(c(LOC), c(COV), c(LO), c(UP)),
    }


@pytest.fixture(scope="module")
def problems():
    return every_class()


def test_nested_lists_are_array_like(problems):
    # TruncatedMixture.create and TruncatedUnion.outside passed their raw arguments to jnp.result_type, which rejects
    # lists (found by the report's listings).
    lists = every_class(lambda a: np.asarray(a).tolist())
    assert {k: repr(v) for k, v in lists.items()} == {k: repr(v) for k, v in problems.items()}


@pytest.mark.slow
def test_reprs_share_one_format(problems):
    for name, t in problems.items():
        r = repr(t)
        assert r.startswith(f"{name}(dim=3") and "dtype=float64" in r and r.endswith("converged=True)"), r
    assert "tilted_rows=2, rejected_rows=0" in repr(problems["LinearTruncatedMVN"])
    assert "num_components=6, components=TruncatedMVN" in repr(problems["TruncatedUnion"])
    batch = jax.vmap(lambda m: TruncatedMVN.create(m, COV, LO, UP))(jnp.stack([LOC, LOC]))
    assert repr(batch) == "TruncatedMVN(dim=3, batch_shape=(2,), dtype=float64)"


def test_constructor_points_to_create():
    with pytest.raises(TypeError, match=r"TruncatedMVN.create\(...\)"):
        TruncatedMVN(LOC, COV, LO, UP)
    with pytest.raises(TypeError, match="missing the fields"):
        TruncatedMVT(loc=LOC)
    t = TruncatedMVN.create(LOC, COV, LO, UP)
    assert jax.tree.map(lambda a: a, t).narrow == t.narrow  # JAX rebuilds the pytree by keyword


@pytest.mark.slow
def test_log_prob_rejects_the_pair(problems):
    key = jax.random.key(0)
    for name, t in problems.items():
        if name == "UnifiedSkewNormal" or name == "UnifiedSkewT":
            continue  # m = 1: exact, but same check
        with pytest.raises(TypeError, match=r"log_normalizer\(key\)\[0\]"):
            t.log_prob(LOC, t.log_normalizer(key, 1000))
    t = problems["UnifiedSkewNormal"]
    with pytest.raises(TypeError, match=r"\[0\]"):
        t.log_prob(LOC, t.log_normalizer(key, 1000))


def test_backends(problems):
    key = jax.random.key(0)
    for name, t in problems.items():
        with pytest.raises(ValueError, match="Unknown backend"):
            t.log_normalizer(key, 1000, backend="bogus")
        if name not in ("TruncatedMVN", "LinearTruncatedMVN", "UnifiedSkewNormal"):
            with pytest.raises(NotImplementedError, match="backend='jax' only"):
                t.weighted_sample(key, 100, backend="warp")


def test_covariance_must_be_positive_definite_for_linear_constraints():
    # eigenvalues 3, -1, 1, but A cov A^T = [[1]] is positive definite: this used to pass, with wrong samples
    cov = np.array([[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    A = np.array([[0.0, 0.0, 1.0]])
    with pytest.raises(NotPositiveDefiniteError, match="cov is not positive definite"):
        LinearTruncatedMVN.create(np.zeros(3), cov, A, -1.0, 1.0)
    with pytest.raises(NotPositiveDefiniteError, match="shape is not positive definite"):
        LinearTruncatedMVT.create(np.zeros(3), cov, A, -1.0, 1.0, df=3.0)
    t = jax.jit(lambda c: LinearTruncatedMVN.create(np.zeros(3), c, A, -1.0, 1.0, pilot=0))(cov)
    assert not bool(t.converged) and np.isnan(float(t.log_normalizer(jax.random.key(0), 1000)[0]))
    with pytest.raises(NotPositiveDefiniteError, match="cov is not positive definite"):
        UnifiedSkewNormal.create(np.zeros(3), cov, np.zeros(3), 0.0, 1.0)
    with pytest.raises(NotPositiveDefiniteError, match="Delta is too large"):
        UnifiedSkewNormal.create(np.zeros(3), np.eye(3), np.array([0.9, 0.9, 0.0]), 0.0, 1.0)


@pytest.mark.slow
def test_invalid_values_under_tracing_give_nan():
    # under jit nothing raises; the results must be NaN, not those of |radius| or of delta^2
    key = jax.random.key(0)
    ball = jax.jit(lambda r: EllipsoidTruncatedMVN.create(np.zeros(2), np.eye(2), 0.0, r, pilot=0))(-1.0)
    assert not bool(ball.converged) and np.isnan(float(ball.log_normalizer(key, 1000)[0]))
    nig = jax.jit(lambda d: TruncatedNormalScaleMixture.create(np.zeros(2), np.eye(2), -1.0, 1.0, mixing="nig",
                                                               alpha=1.0, delta=d, pilot=0))(-1.0)
    assert not bool(nig.converged) and np.isnan(float(nig.log_normalizer(key, 1000)[0]))
    nig = jax.jit(lambda a: TruncatedNormalScaleMixture.create(np.zeros(2), np.eye(2), -1.0, 1.0, mixing="nig",
                                                               alpha=a, delta=1.0, pilot=0))(-1.0)
    assert not bool(nig.converged)


def test_messages_name_the_arguments_given():
    with pytest.raises(ValueError, match="loc and cov must be finite"):
        UnifiedSkewNormal.create(np.array([np.nan, 0.0]), np.eye(2), 0.5, 0.0, 1.0)
    with pytest.raises(ValueError, match="Expected loc of shape \\(d,\\) and shape of shape"):
        UnifiedSkewT.create(np.zeros(2), np.eye(3), 0.5, 0.0, 1.0, df=3.0)
    with pytest.raises(ValueError, match="one box per component"):
        TruncatedMixture.create(np.ones(2), np.zeros((2, 3)), np.stack([np.eye(3)] * 2), np.zeros(2), 1.0)
    with pytest.raises(ValueError, match="component 1: loc and cov must be finite"):
        TruncatedMixture.create(np.ones(2), np.array([[0.0, 0.0], [np.nan, 0.0]]), np.stack([np.eye(2)] * 2), -1.0,
                                1.0)
    with pytest.raises(ValueError, match="one bound per row of A"):
        LinearTruncatedMVN.create(np.zeros(3), np.eye(3), A2, np.zeros(3), 1.0)


def test_warnings_once_and_at_the_call():
    skew = COV + np.triu(np.full((3, 3), 0.1), 1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        TruncatedUnion.outside(LOC, skew, LO, UP)  # six pieces, one warning
        LinearTruncatedMVN.create(LOC, skew, A2, -0.5, 1.0)  # through a decorated create
    assert [str(w.message).startswith("cov is not symmetric") for w in caught] == [True, True]
    assert all(w.filename == __file__ for w in caught)


def test_scalar_location_and_defaults():
    lin = LinearTruncatedMVN.create(0.0, COV, A2, -0.5, 1.0)
    np.testing.assert_array_equal(np.asarray(lin.loc), np.zeros(3))
    assert float(LinearTruncatedMVT.create(LOC, COV, A2, -0.5, 1.0, df=4.0).df) == 4.0
    monotone = OrderTruncatedMVN.create(LOC, COV, np.array([[0, 1], [1, 2]]))  # no bounds
    x = np.asarray(monotone.sample(jax.random.key(0), 500))
    assert np.all(np.diff(x, axis=1) >= -1e-12)


def test_union_needs_disjoint_under_tracing():
    lowers, uppers = np.array([[-1.0, -1.0], [0.5, 0.5]]), np.array([[0.0, 0.0], [1.5, 1.5]])
    with pytest.raises(ValueError, match="pass disjoint=True or disjoint=False"):
        jax.jit(lambda lo: TruncatedUnion.create(np.zeros(2), np.eye(2), lo, uppers))(lowers)
    u = jax.jit(lambda lo: TruncatedUnion.create(np.zeros(2), np.eye(2), lo, uppers, disjoint=True))(lowers)
    assert not u.overlapping


@pytest.mark.parametrize("which", ["mixture", "outside", "overlapping"])
def test_composite_weighted_sample(which):
    key = jax.random.key(1)
    if which == "mixture":
        t = TruncatedMixture.create(np.array([0.3, 0.7]), np.stack([LOC, -LOC]), np.stack([COV, 0.5 * COV]), LO, UP)
    elif which == "outside":
        t = TruncatedUnion.outside(LOC, COV, LO, UP)
    else:
        t = TruncatedUnion.create(LOC, COV, np.array([LO, LO + 0.3]), np.array([UP, UP + 0.3]))
        assert t.overlapping
    log_p, rel = t.log_normalizer(key, 100_000)
    mean, se = t.expectation(key, lambda x: x, 100_000)
    x, logw = t.weighted_sample(jax.random.key(2), 200_000)
    assert x.shape == (200_000, 3) and logw.shape == (200_000,)
    w = np.exp(np.asarray(logw, float))
    p_hat = w.mean() * float(np.exp(t.log_bound))
    assert abs(p_hat / float(np.exp(log_p)) - 1) < 4 * (w.std() / w.mean() / np.sqrt(len(w))) + 4 * float(rel)
    m_hat = (w[:, None] * np.asarray(x)).sum(0) / w.sum()
    np.testing.assert_allclose(m_hat, np.asarray(mean), atol=0.02)
    # under jit the shares are unknown: equal shares, the same estimate
    xj, lwj = jax.jit(lambda t, k: t.weighted_sample(k, 200_000))(t, jax.random.key(3))
    wj = np.exp(np.asarray(lwj, float))
    assert abs(wj.mean() * float(np.exp(t.log_bound)) / float(np.exp(log_p)) - 1) < 0.05


@pytest.mark.slow
def test_composite_weighted_sample_gradient():
    def p_hat(loc):
        t = TruncatedUnion.outside(loc, COV, LO, UP, pilot=0)
        _, logw = t.weighted_sample(jax.random.key(4), 50_000)
        return jnp.mean(jnp.exp(logw)) * jnp.exp(t.log_bound)

    def p_ref(loc):
        t = TruncatedUnion.outside(loc, COV, LO, UP, pilot=0)
        return jnp.exp(t.log_normalizer(jax.random.key(5), 200_000)[0])

    g, g_ref = jax.grad(p_hat)(jnp.asarray(LOC)), jax.grad(p_ref)(jnp.asarray(LOC))
    np.testing.assert_allclose(np.asarray(g), np.asarray(g_ref), rtol=0.05, atol=5e-3)
    def overlapping(loc):
        t = TruncatedUnion.create(loc, COV, np.array([LO, LO + 0.3]), np.array([UP, UP + 0.3]), pilot=0)
        return jnp.sum(jnp.exp(t.weighted_sample(jax.random.key(0), 100)[1]))

    with pytest.raises(TypeError, match="not differentiable"):
        jax.grad(overlapping)(jnp.asarray(LOC))
