# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
# Sampling and estimation split over devices (`devices=`). On a CPU, conftest.py asks XLA for 4 devices.
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.stats as st
from conftest import random_problem

from tiltax import (
    EllipsoidTruncatedMVN,
    OrderTruncatedMVN,
    PolytopeTruncatedMVN,
    TruncatedMVN,
    TruncatedMVT,
    TruncatedNormalScaleMixture,
)

pytestmark = pytest.mark.skipif(len(jax.devices()) < 4, reason="needs 4 devices, e.g. "
                                "XLA_FLAGS=--xla_force_host_platform_device_count=4 on a CPU")


@pytest.fixture(scope="module")
def problem():
    return TruncatedMVN.create(*random_problem(5, seed=3))


@pytest.mark.parametrize("parts", [2, 4])
def test_draws_match_one_device(problem, parts):
    n = 20_000
    x = np.asarray(problem.sample(jax.random.key(0), n, devices=jax.devices()[:parts]))
    ref = np.asarray(problem.sample(jax.random.key(1), n))
    assert np.all(np.isfinite(x)) and np.all((x >= problem.lower) & (x <= problem.upper))
    for proj in [*np.eye(5), np.ones(5), np.array([1.0, -1.0, 0.5, 2.0, -0.3])]:
        assert st.ks_2samp(x @ proj, ref @ proj).pvalue > 1e-3
    # the shares are independent draws, not copies
    m = n // parts
    assert not np.allclose(x[:m].mean(0), x[m : 2 * m].mean(0), rtol=0, atol=1e-6)


def test_shares_are_single_device_samplers(problem):
    # Device i runs the one-device sampler with key split(key, D)[i]: with few rounds some rows stay NaN, at the end of
    # each share, and info adds up the shares.
    devices = jax.devices()[:4]
    key, n = jax.random.key(2), 400
    x, info = problem.sample(key, n, batch_size=40, max_rounds=2, return_info=True, devices=devices)
    shares = [problem.sample(k, n // 4, batch_size=40, max_rounds=2, return_info=True)
              for k in jax.random.split(key, 4)]
    np.testing.assert_array_equal(np.asarray(x), np.concatenate([np.asarray(s[0]) for s in shares]))
    counts = [int(s[1]["num_accepted"]) for s in shares]
    assert 0 < sum(counts) < n
    assert int(info["num_accepted"]) == sum(counts) == int(np.isfinite(np.asarray(x)).all(1).sum())
    assert int(info["rounds"]) == max(int(s[1]["rounds"]) for s in shares) == 2
    assert int(info["bound_violations"]) == 0
    np.testing.assert_allclose(float(info["acceptance_rate"]), np.mean([float(s[1]["acceptance_rate"])
                                                                         for s in shares]), rtol=1e-12)
    for i, c in enumerate(counts):
        share = np.asarray(x)[i * 100 : (i + 1) * 100]
        assert np.all(np.isfinite(share[:c])) and np.all(np.isnan(share[c:]))
    with pytest.warns(RuntimeWarning, match="were accepted"):
        problem.sample(key, n, batch_size=40, max_rounds=2, devices=devices)


def test_reproducible_and_sharded(problem):
    devices = jax.devices()[:4]
    key = jax.random.key(3)
    x = problem.sample(key, 1000, devices=devices)
    np.testing.assert_array_equal(np.asarray(x), np.asarray(problem.sample(key, 1000, devices=devices)))
    # the same under jit, and on other devices (the draws depend on their number only)
    jitted = jax.jit(lambda t, k: t.sample(k, 1000, devices=devices))(problem, key)
    np.testing.assert_array_equal(np.asarray(x), np.asarray(jitted))
    other = problem.sample(key, 1000, devices=jax.devices()[::-1][:4])
    np.testing.assert_array_equal(np.asarray(x), np.asarray(other))
    assert x.sharding.device_set == set(devices)
    assert [s.data.shape for s in x.addressable_shards] == [(250, 5)] * 4
    # one device: the draws without `devices`; two devices: other draws
    one = problem.sample(key, 1000, devices=jax.devices()[1:2])
    np.testing.assert_array_equal(np.asarray(one), np.asarray(problem.sample(key, 1000)))
    assert not np.allclose(np.asarray(problem.sample(key, 1000, devices=devices[:2])), np.asarray(x))
    assert np.all(np.isfinite(np.asarray(problem.sample(jax.random.PRNGKey(3), 1000, devices=devices))))  # raw keys


def test_inputs_committed_to_another_device(problem):
    t, key = jax.device_put((problem, jax.random.key(4)), jax.devices()[0])
    x = t.sample(key, 200, devices=jax.devices()[2:4])
    assert x.sharding.device_set == set(jax.devices()[2:4])
    log_p, _ = t.log_normalizer(key, 2400, devices=jax.devices()[2:4])
    np.testing.assert_allclose(float(log_p), float(problem.log_normalizer(key, 2400)[0]), rtol=1e-12)


@pytest.mark.parametrize("parts", [1, 2, 3, 4])
def test_lattice_estimate_is_the_one_device_estimate(problem, parts):
    # n a multiple of parts * num_shifts: the same lattice points, split over the devices
    key = jax.random.key(5)
    log_p, rel_err = problem.log_normalizer(key, 14_400, devices=jax.devices()[:parts])
    ref_p, ref_err = problem.log_normalizer(key, 14_400)
    np.testing.assert_allclose(float(log_p), float(ref_p), rtol=1e-12)
    np.testing.assert_allclose(float(rel_err), float(ref_err), rtol=1e-9)


@pytest.mark.parametrize("qmc,n", [(True, 10_001), (False, 20_000)])
def test_estimates_agree_with_one_device(problem, qmc, n):
    # More lattice points than on one device (n is not a multiple of 4 * 12), or other iid points: the same estimator.
    key = jax.random.key(6)
    log_p, rel_err = problem.log_normalizer(key, n, qmc=qmc, devices=jax.devices()[:4])
    ref_p, ref_err = problem.log_normalizer(key, n, qmc=qmc)
    assert abs(float(log_p - ref_p)) < 4 * float(jnp.hypot(rel_err, ref_err))
    np.testing.assert_allclose(float(rel_err), float(ref_err), rtol=0.5)
    if not qmc:
        assert float(log_p) != float(ref_p)


def test_gradient_of_the_estimate(problem):
    mean, cov, lower, upper = random_problem(5, seed=3)
    key = jax.random.key(7)

    def p(loc, devices):
        t = TruncatedMVN.create(loc, cov, lower, upper, pilot=0)
        return jnp.exp(t.log_normalizer(key, 4800, devices=devices)[0])

    ref = jax.grad(p)(jnp.asarray(mean), None)
    np.testing.assert_allclose(jax.grad(p)(jnp.asarray(mean), jax.devices()[:4]), ref, rtol=1e-9, atol=1e-14)


def test_under_vmap():
    mean, cov, lower, upper = random_problem(4, seed=4)
    batch = jax.vmap(TruncatedMVN.create)(*(jnp.stack([a, a]) for a in (mean, cov, lower, upper + 0.5)))
    keys = jax.random.split(jax.random.key(8), 2)
    devices = jax.devices()[:4]
    x, info = jax.vmap(lambda t, k: t.sample(k, 400, return_info=True, devices=devices))(batch, keys)
    log_p, _ = jax.vmap(lambda t, k: t.log_normalizer(k, 4800, devices=devices))(batch, keys)
    for i in range(2):
        t = jax.tree.map(lambda a, i=i: a[i], batch)
        # under vmap the rounds hold n / D proposals per device
        np.testing.assert_array_equal(np.asarray(x[i]), np.asarray(t.sample(keys[i], 400, batch_size=100,
                                                                            devices=devices)))
        np.testing.assert_allclose(float(log_p[i]), float(t.log_normalizer(keys[i], 4800)[0]), rtol=1e-12)
    assert np.all(np.asarray(info["num_accepted"]) == 400)


COV = np.array([[1.0, 0.4, 0.1], [0.4, 1.2, 0.3], [0.1, 0.3, 0.9]])
LOC = np.array([0.2, -0.1, 0.3])
LO, UP = np.array([-0.5, -1.0, 0.0]), np.array([1.0, 0.5, 2.0])
OTHERS = {  # the other classes of the shared engine
    "TruncatedMVT": lambda: TruncatedMVT.create(LOC, COV, LO, UP, df=4.0),
    "TruncatedNormalScaleMixture": lambda: TruncatedNormalScaleMixture.create(LOC, COV, LO, UP, mixing="nig",
                                                                              alpha=1.0, delta=1.0),
    "OrderTruncatedMVN": lambda: OrderTruncatedMVN.create(LOC, COV, np.array([[0, 1], [1, 2]]), -2.0, 2.0),
    "EllipsoidTruncatedMVN": lambda: EllipsoidTruncatedMVN.create(LOC, COV, 0.0, 1.0),
    "PolytopeTruncatedMVN": lambda: PolytopeTruncatedMVN.create(LOC, COV, np.array([[1.0, 1.0, 0.0], [0.0, 1.0, -1.0],
                                                                                     [1.0, 0.0, 1.0]]), -0.5, 1.0),
}


@pytest.mark.parametrize("name", OTHERS)
def test_other_classes(name):
    t = OTHERS[name]()
    x = np.asarray(t.sample(jax.random.key(9), 8000, devices=jax.devices()[:4]))
    ref = np.asarray(t.sample(jax.random.key(10), 8000))
    assert np.all(np.isfinite(x))
    for i in range(3):
        assert st.ks_2samp(x[:, i], ref[:, i]).pvalue > 1e-3
    key = jax.random.key(11)
    np.testing.assert_allclose(float(t.log_normalizer(key, 4800, devices=jax.devices()[:4])[0]),
                               float(t.log_normalizer(key, 4800)[0]), rtol=1e-12)


@pytest.mark.skipif(jax.default_backend() != "gpu", reason="the Warp backend runs on GPUs")
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_warp_backend(dtype):
    pytest.importorskip("warp")
    # Each device draws its uniforms in the kernel from its own key: the samples of the JAX backend up to rounding.
    t = TruncatedMVN.create(*random_problem(40, seed=1)).astype(dtype)
    devices, key = jax.devices()[:4], jax.random.key(13)
    x_jax = np.asarray(t.sample(key, 8000, devices=devices))
    x_warp = np.asarray(t.sample(key, 8000, backend="warp", devices=devices))
    same = np.all(np.abs(x_warp - x_jax) <= 1e-4 * (1 + np.abs(x_jax)), axis=1)
    assert same.mean() > 0.99
    log_p = t.log_normalizer(key, 4800, backend="warp", devices=devices)[0]
    np.testing.assert_allclose(log_p, t.log_normalizer(key, 4800)[0], rtol=1e-4 if dtype == jnp.float32 else 1e-10)


def test_invalid_devices(problem):
    key = jax.random.key(0)
    for bad in [4, [], ["cpu"], jax.devices()[0]]:
        with pytest.raises(ValueError, match="sequence of JAX devices"):
            problem.sample(key, 100, devices=bad)
    with pytest.raises(ValueError, match="distinct"):
        problem.log_normalizer(key, 100, devices=[jax.devices()[0]] * 2)
    with pytest.raises(ValueError, match="multiple of the number of devices"):
        problem.sample(key, 101, devices=jax.devices()[:4])
