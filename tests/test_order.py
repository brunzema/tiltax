# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.stats as st

from tiltax import LinearTruncatedMVN, OrderTruncatedMVN, reduce_constraints


def gp(points, ell=0.3, var=0.3, noise=1e-4):
    D = ((points[:, None] - points[None]) ** 2).sum(-1)
    return var * np.exp(-0.5 * D / ell**2) + noise * np.eye(len(points))


def chain(d):
    return np.stack([np.arange(d - 1), np.arange(1, d)], 1)


def grid_relations(n):
    idx = np.arange(n * n).reshape(n, n)
    return np.concatenate([np.stack([idx[:-1].ravel(), idx[1:].ravel()], 1),
                           np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()], 1)])


def satisfies(x, lower, upper, relations, tol=1e-9):
    return (np.all((x >= lower - tol) & (x <= upper + tol), axis=1)
            & np.all(x[:, relations[:, 0]] <= x[:, relations[:, 1]] + tol, axis=1))


@pytest.mark.slow
def test_monotone_vector_matches_linear_constraints():
    d = 10
    s = np.linspace(0, 1, d)[:, None]
    loc, cov = 0.5 + 0.3 * np.sin(4 * s[:, 0]), gp(s)
    rel = chain(d)
    o = OrderTruncatedMVN.create(loc, cov, rel, 0.0, 1.0)
    x, info = o.sample(jax.random.key(0), 20_000, return_info=True)
    x = np.asarray(x)
    assert int(info["bound_violations"]) == 0 and np.all(satisfies(x, 0.0, 1.0, rel))
    A = np.vstack([np.diff(np.eye(d), axis=0), np.eye(d)])
    A, lo, up = reduce_constraints(A, np.r_[np.zeros(d - 1), np.zeros(d)], np.r_[np.full(d - 1, np.inf), np.ones(d)])
    lin = LinearTruncatedMVN.create(loc, cov, A, lo, up)
    y = np.asarray(lin.sample(jax.random.key(1), 20_000))
    for j in [0, d // 2, d - 1]:
        assert st.ks_2samp(x[:, j], y[:, j]).pvalue > 1e-3
    log_p, rel_err = o.log_normalizer(jax.random.key(2), 100_000)
    log_q, rel_q = lin.log_normalizer(jax.random.key(3), 100_000)
    assert abs(float(log_p) - float(log_q)) < 4 * float(np.hypot(rel_err, rel_q))


@pytest.mark.parametrize("problem", ["grid", "poset"])
@pytest.mark.slow
def test_matches_naive_rejection(problem):
    rng = np.random.default_rng(1)
    if problem == "grid":  # monotone in both inputs on a 3 x 3 grid, values in [0, 1]
        g = np.stack(np.meshgrid(np.linspace(0, 1, 3), np.linspace(0, 1, 3), indexing="ij"), -1).reshape(-1, 2)
        loc, cov, rel = 0.5 + 0.3 * (g[:, 0] + g[:, 1] - 1), gp(g, ell=0.6, var=0.1), grid_relations(3)
        lower, upper = np.zeros(9), np.ones(9)
    else:  # a partial order with two maximal and two minimal elements, and mixed bounds
        loc, cov = rng.normal(size=6) * 0.3, gp(rng.normal(size=(6, 2)), ell=1.0, var=1.0, noise=0.2)
        rel = np.array([[0, 2], [1, 2], [2, 3], [2, 4], [1, 5]])
        lower, upper = np.array([-1.0, -np.inf, -1.5, -np.inf, 0.0, -2.0]), np.array([np.inf, 1.0, 2.0, 1.5, np.inf,
                                                                                     np.inf])
    z = rng.multivariate_normal(loc, cov, size=2_000_000)
    ok = satisfies(z, lower, upper, rel, tol=0.0)
    o = OrderTruncatedMVN.create(loc, cov, rel, lower, upper)
    x, info = o.sample(jax.random.key(4), 20_000, return_info=True)
    x = np.asarray(x)
    assert int(info["bound_violations"]) == 0 and np.all(satisfies(x, lower, upper, rel))
    for proj in [*np.eye(len(loc)), np.ones(len(loc))]:
        assert st.ks_2samp(x @ proj, z[ok][:20_000] @ proj).pvalue > 1e-3
    log_p, rel_err = o.log_normalizer(jax.random.key(5), 100_000)
    assert abs(np.exp(float(log_p)) / ok.mean() - 1) < 4 * float(rel_err) + 4 / np.sqrt(ok.sum())


@pytest.mark.slow
def test_every_order_gives_the_same_probability():
    g = np.stack(np.meshgrid(np.linspace(0, 1, 3), np.linspace(0, 1, 3), indexing="ij"), -1).reshape(-1, 2)
    loc, cov, rel = 0.5 + 0.3 * (g[:, 0] + g[:, 1] - 1), gp(g, ell=0.6, var=0.1), grid_relations(3)
    estimates = []
    for ordering in ["greedy", "topological", "search", np.random.default_rng(2).permutation(9)]:
        o = OrderTruncatedMVN.create(loc, cov, rel, 0.0, 1.0, ordering=ordering)
        assert bool(o.converged)
        estimates.append(o.log_normalizer(jax.random.key(6), 100_000))
    log_p = np.array([float(e[0]) for e in estimates])
    err = np.array([float(e[1]) for e in estimates])
    assert np.ptp(log_p) < 4 * np.max(err) + 1e-6


@pytest.mark.slow
def test_density_integrates_to_one():
    loc, cov = np.array([0.2, 0.0]), np.array([[1.0, 0.5], [0.5, 1.2]])
    o = OrderTruncatedMVN.create(loc, cov, np.array([[0, 1]]), np.array([-1.0, -1.5]), np.array([1.5, 1.0]))
    log_p, _ = o.log_normalizer(jax.random.key(0), 100_000)
    k = 600
    g = [np.linspace(-1.0, 1.5, k + 1), np.linspace(-1.5, 1.0, k + 1)]
    mid = np.stack(np.meshgrid(*[(v[1:] + v[:-1]) / 2 for v in g], indexing="ij"), -1)
    total = float(np.exp(np.asarray(o.log_prob(mid, log_p))).sum()) * (2.5 / k) ** 2
    assert abs(total - 1) < 3e-3
    assert np.isneginf(float(o.log_prob(np.array([0.5, 0.0]), log_p)))  # x_0 > x_1


@pytest.mark.slow
def test_gradient_traces_and_float32():
    d = 6
    s = np.linspace(0, 1, d)[:, None]
    cov, rel = gp(s), chain(d)

    def log_p(loc):
        return OrderTruncatedMVN.create(loc, cov, rel, 0.0, 1.0, pilot=0).log_normalizer(jax.random.key(0), 50_000)[0]

    loc = 0.5 + 0.2 * np.cos(3 * s[:, 0])
    g = jax.grad(log_p)(jnp.asarray(loc))
    h = 1e-4
    fd = np.array([(log_p(loc + h * e) - log_p(loc - h * e)) / (2 * h) for e in np.eye(d)])
    np.testing.assert_allclose(np.asarray(g), fd, rtol=0.02, atol=2e-3)
    np.testing.assert_allclose(float(jax.jit(log_p)(jnp.asarray(loc))), float(log_p(loc)), rtol=1e-8)
    batch = jax.vmap(lambda m: OrderTruncatedMVN.create(m, cov, rel, 0.0, 1.0))(jnp.stack([loc, loc[::-1]]))
    x = jax.vmap(lambda t, k: t.sample(k, 200))(batch, jax.random.split(jax.random.key(1), 2))
    assert x.shape == (2, 200, d) and np.all(np.diff(np.asarray(x), axis=-1) >= -1e-9)
    x32 = np.asarray(OrderTruncatedMVN.create(loc, cov, rel, 0.0, 1.0).astype(jnp.float32).sample(
        jax.random.key(2), 5000))
    assert x32.dtype == np.float32 and np.all(satisfies(x32, 0.0, 1.0, rel, tol=1e-6))


def test_validation():
    with pytest.raises(ValueError, match="cycle"):
        OrderTruncatedMVN.create(np.zeros(3), np.eye(3), np.array([[0, 1], [1, 2], [2, 0]]), -1.0, 1.0)
    with pytest.raises(ValueError, match="infeasible"):
        OrderTruncatedMVN.create(np.zeros(2), np.eye(2), np.array([[0, 1]]), np.array([1.0, -1.0]),
                                 np.array([2.0, 0.5]))
    with pytest.raises(ValueError, match="distinct"):
        OrderTruncatedMVN.create(np.zeros(2), np.eye(2), np.array([[0, 0]]), -1.0, 1.0)
    with pytest.raises(ValueError, match="shape"):  # an edge list (2, r) instead of pairs (r, 2)
        OrderTruncatedMVN.create(np.zeros(6), np.eye(6), np.array([[0, 1, 2, 4], [1, 2, 3, 5]]), -1.0, 1.0)
    with pytest.raises(ValueError, match="smoothing"):
        OrderTruncatedMVN.create(np.zeros(2), np.eye(2), np.array([[0, 1]]), -1.0, 1.0, smoothing=0.0)


@pytest.mark.slow
def test_long_chains():
    # On long monotone chains a draw could leave its interval by a rounding error and empty a later one (NaN weights);
    # near-empty intervals would make gradients NaN; and the path of conditional means drifts onto the upper bound,
    # where the saddle-point solve cannot start.
    d = 60
    s = np.linspace(0, 1, d)[:, None]
    loc, cov = 0.5 + 0.3 * np.sin(4 * s[:, 0]), gp(s)

    def log_p(m, ordering="greedy", n=200_000):
        o = OrderTruncatedMVN.create(m, cov, chain(d), 0.0, 1.0, pilot=0, ordering=ordering)
        return o.log_normalizer(jax.random.key(1), n)

    lp, rel_err = log_p(loc)
    assert np.isfinite(float(lp)) and float(rel_err) < 0.1
    # reverse mode keeps O(d^2 n) intermediate values (4 GB here), so the gradient uses fewer points
    assert np.all(np.isfinite(np.asarray(jax.grad(lambda m: log_p(m, n=50_000)[0])(jnp.asarray(loc)))))
    lp_topo, rel_topo = log_p(loc, "topological")
    assert abs(float(lp_topo) - float(lp)) < 4 * np.hypot(float(rel_err), float(rel_topo))


@pytest.mark.slow
def test_float32_setup():
    d = 20
    s = np.linspace(0, 1, d)[:, None]
    loc, cov = (0.5 + 0.3 * np.sin(4 * s[:, 0])).astype(np.float32), gp(s).astype(np.float32)
    o = OrderTruncatedMVN.create(loc, cov, chain(d), np.float32(0), np.float32(1), ordering="topological")
    assert bool(o.converged) and o.chol.dtype == np.float32
    x = np.asarray(o.sample(jax.random.key(0), 2000))
    assert np.all(satisfies(x, 0.0, 1.0, chain(d), tol=1e-5))
