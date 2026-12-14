# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
import warnings
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.stats as st
from conftest import random_problem, reference_sampler

from tiltax import TruncatedMVN, mvn_box_log_prob


@pytest.mark.parametrize("d,seed", [(2, 0), (5, 1), (10, 2), (25, 3), (60, 6)])
def test_preprocessing_matches_reference(d, seed):
    mean, cov, lower, upper = random_problem(d, seed)
    ref = reference_sampler()(mean, cov, lower, upper, seed=0)
    ref.compute_factors()
    t = TruncatedMVN.create(mean, cov, lower, upper)
    assert bool(t.converged)
    np.testing.assert_array_equal(np.asarray(t.perm), ref.perm)
    np.testing.assert_allclose(np.asarray(t.chol), ref.unscaled_L, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.asarray(t.tilt[:-1]), ref.mu, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(float(t.log_bound), ref.psistar, rtol=1e-10)


def test_independent_coordinates_are_exact_truncnorms(dtype):
    # With a diagonal covariance, each coordinate is an independent univariate truncated normal.
    mean = np.array([0.0, 1.0, -2.0, 0.5])
    sd = np.array([1.0, 0.5, 2.0, 0.1])
    lower = np.array([-1.0, 2.0, -np.inf, 0.0])
    upper = np.array([0.5, np.inf, -8.0, 0.6])
    t = TruncatedMVN.create(*(jnp.asarray(a, dtype) for a in (mean, np.diag(sd**2), lower, upper)))
    x = np.asarray(t.sample(jax.random.key(0), 20_000), np.float64)
    for i in range(4):
        ref = st.truncnorm((lower[i] - mean[i]) / sd[i], (upper[i] - mean[i]) / sd[i], mean[i], sd[i])
        assert st.kstest(x[:, i], ref.cdf).pvalue > 1e-3


def test_matches_naive_rejection_sampling(dtype):
    # A problem with a high acceptance rate for naive rejection, which is then an exact reference.
    rng = np.random.default_rng(5)
    d = 4
    A = rng.standard_normal((d, d))
    cov = A @ A.T / d + 0.3 * np.eye(d)
    mean = np.zeros(d)
    lower, upper = np.full(d, -1.0), np.full(d, 2.0)
    z = rng.multivariate_normal(mean, cov, size=400_000)
    ref = z[np.all((z >= lower) & (z <= upper), axis=1)][:20_000]
    t = TruncatedMVN.create(*(jnp.asarray(a, dtype) for a in (mean, cov, lower, upper)))
    x = np.asarray(t.sample(jax.random.key(1), 20_000), np.float64)
    for proj in [*np.eye(d), np.ones(d), np.array([1.0, -1.0, 0.5, 2.0])]:
        assert st.ks_2samp(x @ proj, ref @ proj).pvalue > 1e-3


@pytest.mark.parametrize("d", [5, 20, 100])
def test_orthant_probability(d):
    # P(X > 0) for equicorrelated X with rho = 1/2 is exactly 1 / (d + 1).
    cov = 0.5 * np.eye(d) + 0.5
    log_p, rel_err = mvn_box_log_prob(jax.random.key(0), np.zeros(d), cov, np.zeros(d), np.full(d, np.inf), 50_000)
    assert abs(np.exp(float(log_p)) * (d + 1) - 1) < 4 * float(rel_err) + 1e-6


@pytest.mark.parametrize("qmc", [True, False])
def test_log_normalizer_matches_scipy(qmc):
    mean, cov, lower, upper = random_problem(6, seed=7)
    lower, upper = np.where(np.isinf(lower), -10.0, lower), np.where(np.isinf(upper), 10.0, upper)
    ref = st.multivariate_normal.cdf(upper, mean, cov, lower_limit=lower, abseps=1e-9, releps=1e-7, maxpts=10**7,
                                     rng=0)
    log_p, rel_err = TruncatedMVN.create(mean, cov, lower, upper).log_normalizer(jax.random.key(3), 200_000, qmc=qmc)
    assert abs(np.exp(float(log_p)) / ref - 1) < 4 * float(rel_err) + 1e-5


def test_float32_agrees_with_float64():
    mean, cov, lower, upper = random_problem(30, seed=11)
    t64 = TruncatedMVN.create(mean, cov, lower, upper)
    t32 = TruncatedMVN.create(*(jnp.asarray(a, jnp.float32) for a in (mean, cov, lower, upper)))
    assert bool(t32.converged)
    np.testing.assert_array_equal(t32.perm, t64.perm)
    np.testing.assert_allclose(float(t32.log_bound), float(t64.log_bound), rtol=1e-4)
    lp32, _ = t32.log_normalizer(jax.random.key(0), 50_000)
    lp64, err = t64.log_normalizer(jax.random.key(0), 50_000)
    assert abs(float(lp32) - float(lp64)) < 3 * float(err) + 1e-4


def test_astype_prepares_in_float64_and_samples_in_float32():
    mean, cov, lower, upper = random_problem(8, seed=2)
    t = TruncatedMVN.create(mean, cov, lower, upper).astype(jnp.float32)
    assert t.chol.dtype == jnp.float32 and t.perm.dtype != jnp.float32
    x = t.sample(jax.random.key(0), 1000)
    assert x.dtype == jnp.float32 and np.all((x >= lower) & (x <= upper))


def test_one_dimensional():
    t = TruncatedMVN.create(np.array([1.0]), np.array([[4.0]]), np.array([2.0]), np.array([np.inf]))
    x = np.asarray(t.sample(jax.random.key(0), 20_000))[:, 0]
    assert st.kstest(x, st.truncnorm(0.5, np.inf, 1.0, 2.0).cdf).pvalue > 1e-3
    log_p, rel_err = t.log_normalizer(jax.random.key(0))
    np.testing.assert_allclose(float(log_p), st.norm.logsf(0.5), rtol=1e-12)
    assert float(rel_err) < 1e-12


def test_vmap_over_problems_matches_single_problems():
    problems = [random_problem(7, seed=s) for s in range(5)]
    stacked = [np.stack(a) for a in zip(*problems)]
    batched = jax.vmap(TruncatedMVN.create)(*stacked)
    keys = jax.random.split(jax.random.key(0), 5)
    xs = jax.vmap(lambda t, k: t.sample(k, 300, batch_size=300))(batched, keys)
    assert xs.shape == (5, 300, 7)
    for i, (mean, cov, lower, upper) in enumerate(problems):
        single = TruncatedMVN.create(mean, cov, lower, upper)
        np.testing.assert_allclose(float(batched.log_bound[i]), float(single.log_bound), rtol=1e-10)
        np.testing.assert_allclose(xs[i], single.sample(keys[i], 300, batch_size=300), rtol=1e-10, atol=1e-10)


def test_sample_info_and_small_batches():
    mean, cov, lower, upper = random_problem(5, seed=4)
    t = TruncatedMVN.create(mean, cov, lower, upper)
    x, info = t.sample(jax.random.key(0), 1000, batch_size=64, return_info=True)
    assert int(info["num_accepted"]) == 1000 and int(info["rounds"]) >= 1000 // 64
    assert np.all((x >= lower) & (x <= upper))
    assert 0 < float(info["acceptance_rate"]) <= 1


def test_out_of_rounds_leaves_nan_rows():
    d = 60
    cov = 0.5 * np.eye(d) + 0.5
    t = TruncatedMVN.create(np.zeros(d), cov, np.full(d, 2.0), np.full(d, np.inf))
    x, info = t.sample(jax.random.key(0), 500, batch_size=500, max_rounds=1, return_info=True)
    k = int(info["num_accepted"])
    assert 0 < k < 500 and x.shape == (500, d)
    x = np.asarray(x)
    assert np.all(x[:k] >= 2.0) and np.all(np.isnan(x[k:]))  # exact draws first, then NaN: never approximate rows
    assert len(np.unique(x[:k], axis=0)) == k
    with pytest.warns(RuntimeWarning, match="of 500 samples were accepted"):
        t.sample(jax.random.key(0), 500, batch_size=500, max_rounds=1)


def test_rejects_invalid_bounds():
    with pytest.raises(ValueError, match="strictly greater"):
        TruncatedMVN.create(np.zeros(2), np.eye(2), np.zeros(2), np.array([1.0, 0.0]))
    with pytest.raises(ValueError, match="shape"):
        TruncatedMVN.create(np.zeros(2), np.eye(3), np.zeros(2), np.ones(2))
    with pytest.raises(ValueError, match="vmap"):
        TruncatedMVN.create(np.zeros((3, 2)), np.eye(2)[None].repeat(3, 0), 0.0, 1.0)
    with pytest.raises(ValueError, match="NaN"):
        TruncatedMVN.create(np.zeros(2), np.eye(2), np.array([0.0, np.nan]), 1.0)
    with pytest.raises(ValueError, match="finite"):
        TruncatedMVN.create(np.array([0.0, np.inf]), np.eye(2), 0.0, 1.0)


def test_create_does_not_mutate_inputs():
    mean, cov, lower, upper = random_problem(6, seed=9)
    cov_copy = cov.copy()
    TruncatedMVN.create(mean, cov, lower, upper)
    np.testing.assert_array_equal(cov, cov_copy)


@pytest.mark.parametrize("scale", [1.0, 1e-4, 1e4])
def test_rejects_indefinite_covariance_at_any_scale(scale):
    cov = scale * np.array([[1.0, 2.0], [2.0, 1.0]])
    with pytest.raises(ValueError, match="not positive definite"):
        TruncatedMVN.create(np.zeros(2), cov, -np.ones(2), np.ones(2))
    # under tracing the problem is NaN instead
    t = jax.jit(lambda c: TruncatedMVN.create(np.zeros(2), c, -np.ones(2), np.ones(2), pilot=0))(cov)
    assert not bool(t.converged) and np.isnan(float(t.log_normalizer(jax.random.key(0), 1000)[0]))
    assert np.all(np.isnan(np.asarray(t.sample(jax.random.key(0), 10, max_rounds=2, return_info=True)[0])))


@pytest.mark.slow
def test_ill_conditioned_float32_is_flagged_and_float64_setup_fixes_it():
    d = 200  # RBF kernel on a dense grid: rounding to float32 breaks the setup (d <= 100 still works)
    x = np.linspace(0, 1, d)
    cov = np.exp(-0.5 * (x[:, None] - x[None]) ** 2 / 0.1**2) + 1e-6 * np.eye(d)
    args = (np.zeros(d), cov, np.ones(d), np.full(d, np.inf))
    t64 = TruncatedMVN.create(*args)
    # In float32 the setup either fails loudly (an error or a warning that points to float64) or is accurate; which
    # depends on rounding, i.e. on the JAX version and the device.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            t = TruncatedMVN.create(*(jnp.asarray(a, jnp.float32) for a in args))
        except ValueError as e:
            assert "float64" in str(e)
        else:
            if caught:
                assert "float64" in str(caught[0].message)
            else:
                lp, err = t.log_normalizer(jax.random.key(0), 50_000)
                lp_ref, err_ref = t64.log_normalizer(jax.random.key(0), 50_000)
                assert abs(float(lp) - float(lp_ref)) < 4 * float(err) + 1e-3
    t32 = t64.astype(jnp.float32)
    lp64, err = t64.log_normalizer(jax.random.key(0), 50_000)
    lp32, _ = t32.log_normalizer(jax.random.key(0), 50_000)
    assert abs(float(lp32) - float(lp64)) < 4 * float(err)
    assert np.all(np.asarray(t32.sample(jax.random.key(1), 2000)) >= 1.0)


@pytest.mark.parametrize("d", [49, 100])
def test_blocked_walk_matches_sequential_walk(d):
    from tiltax._univariate import open_uniforms
    from tiltax._walk import tilted_walk

    mean, cov, lower, upper = random_problem(d, seed=d)
    t = TruncatedMVN.create(mean, cov, lower, upper)
    v = open_uniforms(jax.random.key(0), (d, 500), jnp.float64)
    walk = partial(tilted_walk, t.factor, t.scaled_lower, t.scaled_upper, t.tilt, v)
    z_seq, w_seq = walk(block_size=d)
    for b in [7, 16]:
        z, w = walk(block_size=b)
        np.testing.assert_allclose(z, z_seq, atol=1e-10)
        np.testing.assert_allclose(w, w_seq, atol=1e-9)


@pytest.mark.parametrize("d", [5, 49])
def test_walk_padded_to_an_odd_size(monkeypatch, d):
    # A float64 walk on an even number (>= ODD_FROM) of proposals runs on one more; the extra one must not show.
    from tiltax import _walk
    from tiltax._univariate import open_uniforms

    monkeypatch.setattr(_walk, "ODD_FROM", 2)
    t = TruncatedMVN.create(*random_problem(d, seed=d))
    v = open_uniforms(jax.random.key(0), (d, 501), jnp.float64)
    s = jnp.linspace(0.5, 2.0, 501)
    walk = partial(_walk.tilted_walk, t.factor, t.scaled_lower, t.scaled_upper, t.tilt)
    for scale in (None, s):
        z, w = walk(v[:, :500], scale=None if scale is None else scale[:500])
        z_odd, w_odd = walk(v, scale=scale)
        assert z.shape == (d, 500) and w.shape == (500,)
        np.testing.assert_allclose(z, z_odd[:, :500], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(w, w_odd[:500], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("qmc", [True, False])
@pytest.mark.slow
def test_chunked_log_normalizer(monkeypatch, qmc):
    import tiltax._engine as engine

    d = 10
    t = TruncatedMVN.create(np.zeros(d), 0.5 * np.eye(d) + 0.5, np.full(d, 2.0), np.full(d, np.inf))
    monkeypatch.setattr(engine, "_CHUNK_ELEMENTS", 2**12)  # forces 20+ chunks per lattice shift
    jax.clear_caches()
    log_p, rel_err = t.log_normalizer(jax.random.key(0), 100_000, qmc=qmc)
    jax.clear_caches()
    assert abs(float(log_p) - (-9.779884)) < 4 * float(rel_err)  # exact value from a 1-d integral


def test_acceptance_rate_estimate_sizes_batches():
    from tiltax._engine import default_batch_size

    d = 30
    t = TruncatedMVN.create(np.zeros(d), 0.5 * np.eye(d) + 0.5, np.full(d, 1.0), np.full(d, np.inf))
    log_p, _ = t.log_normalizer(jax.random.key(0), 100_000)
    np.testing.assert_allclose(float(t.acceptance_rate), np.exp(float(log_p - t.log_bound)), rtol=0.25)
    assert default_batch_size(t.acceptance_rate, 1000, d) == 1000
    assert default_batch_size(jnp.float64(0.01), 1000, d) == 128_000  # 1.25 / 0.01 rounds, rounded up to 2^7
    assert default_batch_size(jnp.float64(1e-9), 1000, d) == 2**27 // d
    assert default_batch_size(t.acceptance_rate, 10**8, d) == 2**27 // d  # rounds never exceed the cap
    x, info = t.sample(jax.random.key(1), 1000, return_info=True)
    assert int(info["rounds"]) <= 4 and int(info["num_accepted"]) == 1000


def test_singular_covariance_does_not_produce_nan():
    # Two identical coordinates: the second conditional variance is exactly zero.
    cov = np.array([[1.0, 1.0, 0.3], [1.0, 1.0, 0.3], [0.3, 0.3, 1.0]])
    t = TruncatedMVN.create(np.zeros(3), cov, np.full(3, -1.0), np.full(3, 1.0))
    x = np.asarray(t.sample(jax.random.key(0), 2000))
    assert np.all(np.isfinite(x)) and np.all((x >= -1.0) & (x <= 1.0))
    np.testing.assert_allclose(x[:, 0], x[:, 1], atol=1e-6)


def test_create_without_pilot():
    mean, cov, lower, upper = random_problem(6, seed=8)
    t = TruncatedMVN.create(mean, cov, lower, upper, pilot=0)
    assert np.isnan(float(t.acceptance_rate))
    x, info = t.sample(jax.random.key(0), 500, return_info=True)
    assert int(info["num_accepted"]) == 500 and np.all((x >= lower) & (x <= upper))
    with_pilot = TruncatedMVN.create(mean, cov, lower, upper)
    np.testing.assert_allclose(float(t.log_bound), float(with_pilot.log_bound))


def test_ill_conditioned_high_dimensional_box_converges():
    # Dense Matern-3/2 grid (Maatouk, Rulliere & Bay 2026): the zero-start Newton solve fails for d >= 250.
    d = 300
    t = np.linspace(0, 1, d)
    r = np.abs(t[:, None] - t[None]) / 0.4
    cov = (1 + np.sqrt(3) * r) * np.exp(-np.sqrt(3) * r) + 1e-10 * np.eye(d)
    tm = TruncatedMVN.create(np.full(d, -5.0), cov, np.zeros(d), np.full(d, 10.0))
    assert bool(tm.converged)
    log_p, rel_err = tm.log_normalizer(jax.random.key(0), 20_000)
    assert float(rel_err) < 0.05 and 0.05 < np.exp(float(log_p - tm.log_bound)) <= 1.0


@pytest.mark.parametrize("upper", [1.5, np.inf])
@pytest.mark.slow
def test_log_normalizer_gradient_matches_scipy(upper):
    # Reverse and forward mode agree, and both match central differences of SciPy's Genz algorithm; infinite bounds
    # must not turn the derivative into NaN.
    d = 5
    a = np.random.default_rng(0).standard_normal((d, d))
    cov = a @ a.T / d + np.eye(d)
    mean, lower, upper = np.zeros(d), np.full(d, -0.5), np.full(d, upper)

    def f(lower):
        return mvn_box_log_prob(jax.random.key(1), mean, cov, lower, upper, n=20_000)[0]

    rev, fwd = jax.grad(f)(jnp.asarray(lower)), jax.jacfwd(f)(jnp.asarray(lower))
    np.testing.assert_allclose(rev, fwd, rtol=1e-8)
    mvn = st.multivariate_normal(mean, cov, maxpts=10**7, abseps=1e-10, releps=1e-10)
    h = 1e-3
    ref = [(np.log(mvn.cdf(upper, lower_limit=lower + h * e)) - np.log(mvn.cdf(upper, lower_limit=lower - h * e)))
           / (2 * h) for e in np.eye(d)]
    np.testing.assert_allclose(rev, ref, atol=1e-4)
    assert np.all(np.isfinite(np.asarray(jax.grad(lambda c: mvn_box_log_prob(jax.random.key(1), mean, c, lower, upper,
                                                                          n=20_000)[0])(jnp.asarray(cov)))))


@pytest.mark.slow
def test_log_normalizer_gradient_finite_in_the_tail():
    # Deep in the tail the unused central branch of the univariate formulas rounds to log(0); it must not leak NaN
    # into reverse mode. Forward mode never sees it, so the two must agree.
    mean, cov, _, _ = random_problem(8, seed=3)
    lower, upper = np.full(8, 4.0), np.full(8, np.inf)

    def f(mean):
        return mvn_box_log_prob(jax.random.key(0), mean, cov, lower, upper, n=4096)[0]

    rev = jax.grad(f)(jnp.asarray(mean))
    assert np.all(np.isfinite(np.asarray(rev)))
    np.testing.assert_allclose(rev, jax.jacfwd(f)(jnp.asarray(mean)), rtol=1e-8)


def test_create_under_jit_with_constant_bounds():
    # Bounds closed over as constants are not tracers, but jnp operations on them are staged under jit.
    mean, cov, lower, upper = random_problem(5, seed=2)
    lower, upper = jnp.asarray(lower), jnp.asarray(upper)  # JAX arrays: NumPy constants never failed
    f = jax.jit(lambda m: mvn_box_log_prob(jax.random.key(0), m, cov, lower, upper, n=1024)[0])
    g = jax.jit(jax.grad(lambda m: mvn_box_log_prob(jax.random.key(0), m, cov, lower, upper, n=1024)[0]))
    assert np.isfinite(float(f(jnp.asarray(mean)))) and np.all(np.isfinite(np.asarray(g(jnp.asarray(mean)))))


def test_any_ordering_is_exact():
    # Samples and probabilities do not depend on the variable order; only the acceptance rate does.
    mean, cov, lower, upper = random_problem(6, seed=9)
    reference = TruncatedMVN.create(mean, cov, lower, upper)
    lp_ref, err_ref = reference.log_normalizer(jax.random.key(0), 100_000)
    x_ref = np.asarray(reference.sample(jax.random.key(1), 20_000))
    for perm in [np.arange(6), np.array([5, 3, 1, 0, 2, 4])]:
        t = TruncatedMVN.create(mean, cov, lower, upper, ordering=perm)
        np.testing.assert_array_equal(np.asarray(t.perm), perm)
        lp, err = t.log_normalizer(jax.random.key(0), 100_000)
        assert abs(float(lp - lp_ref)) < 4 * np.hypot(float(err), float(err_ref))
        x = np.asarray(t.sample(jax.random.key(2), 20_000))
        for i in range(6):
            assert st.ks_2samp(x[:, i], x_ref[:, i]).pvalue > 1e-3


@pytest.mark.slow
def test_ordering_search_lowers_the_bound():
    # A probit posterior (50 observations, 10 features), where the greedy order gives a low acceptance rate.
    rng = np.random.default_rng(0)
    X = rng.standard_normal((50, 10))
    y = X @ rng.choice([-2.0, 2.0], 10) + rng.standard_normal(50) > 0
    s = np.where(y, 1.0, -1.0)
    cov = np.outer(s, s) * (25.0 * X @ X.T + np.eye(50))
    args = (np.zeros(50), cov, np.zeros(50), np.full(50, np.inf))
    greedy, searched = TruncatedMVN.create(*args), TruncatedMVN.create(*args, ordering="search")
    assert bool(searched.converged)
    assert float(searched.log_bound) < float(greedy.log_bound) - 1.0  # acceptance rate up by more than e
    lp_g, err_g = greedy.log_normalizer(jax.random.key(0), 50_000)
    lp_s, err_s = searched.log_normalizer(jax.random.key(1), 50_000)
    assert abs(float(lp_g - lp_s)) < 4 * np.hypot(float(err_g), float(err_s))


def test_ordering_search_under_vmap():
    problems = [random_problem(8, seed=s) for s in range(3)]
    stacked = [jnp.asarray(np.stack(p)) for p in zip(*problems)]
    batch = jax.vmap(lambda *a: TruncatedMVN.create(*a, ordering="search", pilot=0))(*stacked)
    for i, p in enumerate(problems):
        greedy = TruncatedMVN.create(*p, pilot=0)
        assert float(batch.log_bound[i]) <= float(greedy.log_bound) + 1e-9
        assert sorted(np.asarray(batch.perm[i]).tolist()) == list(range(8))


def test_invalid_ordering_raises():
    args = random_problem(4)
    with pytest.raises(ValueError, match="permutation"):
        TruncatedMVN.create(*args, ordering=np.array([0, 1, 1, 2]))
    with pytest.raises(ValueError, match="ordering"):
        TruncatedMVN.create(*args, ordering="random")
