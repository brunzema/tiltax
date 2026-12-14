# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.special as sp
import scipy.stats as st

from tiltax import normal_box_log_prob, truncated_normal
from tiltax._univariate import ndtri_exp


@pytest.mark.parametrize("dt,rtol", [(np.float64, 1e-14), (np.float32, 1e-5)])
def test_ndtri_exp_matches_scipy(dt, rtol):
    y = -np.logspace(-6, 5, 3000)
    ref = sp.ndtri_exp(y)
    got = np.asarray(ndtri_exp(jnp.asarray(y, dt)), np.float64)
    np.testing.assert_allclose(got, ref, rtol=rtol, atol=10 * np.finfo(dt).eps)


def test_ndtri_exp_edges():
    np.testing.assert_array_equal(ndtri_exp(jnp.array([-jnp.inf, 0.0])), [-np.inf, np.inf])


def _log_mass_reference(a, b):
    # log(Phi(b) - Phi(a)) evaluated on the side where it does not cancel.
    if a > 0:
        la, lb = sp.log_ndtr(-a), sp.log_ndtr(-b)
        return la + np.log1p(-np.exp(lb - la))
    if b < 0:
        la, lb = sp.log_ndtr(a), sp.log_ndtr(b)
        return lb + np.log1p(-np.exp(la - lb))
    return np.log(sp.ndtr(b) - sp.ndtr(a))


@pytest.mark.parametrize("a,b", [(-np.inf, np.inf), (0, np.inf), (-1, 1), (5, 6), (30, 31), (-40, -39),
                                 (-np.inf, -50), (2, np.inf), (-3, 0.5), (8, 8.25), (-1e-6, 1e-6)])
def test_normal_box_log_prob(a, b):
    ref = _log_mass_reference(a, b)
    np.testing.assert_allclose(float(normal_box_log_prob(jnp.float64(a), jnp.float64(b))), ref, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(float(normal_box_log_prob(jnp.float32(a), jnp.float32(b))), ref, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("a,b", [(-1, 2), (3, 4), (8, 9), (-12, -11), (0, np.inf), (-np.inf, -30), (25, np.inf),
                                 (-0.5, 0.5), (-np.inf, np.inf), (1e-3, 2e-3)])
def test_truncated_normal_is_exact(a, b, dtype):
    x = np.asarray(truncated_normal(jax.random.key(42), jnp.asarray(a, dtype), jnp.asarray(b, dtype), (50_000,)))
    assert x.dtype == dtype
    assert np.all((x >= a) & (x <= b))
    # Compare the distribution in its own scale, so intervals far in the tail are tested meaningfully.
    ref = st.truncnorm(a, b)
    assert st.kstest(x.astype(np.float64), ref.cdf).pvalue > 1e-3


def test_truncated_normal_broadcasts_bounds():
    lower = jnp.array([-np.inf, 0.0, 10.0])
    upper = jnp.array([-5.0, 1.0, 11.0])
    x = truncated_normal(jax.random.key(0), lower, upper)
    assert x.shape == (3,)
    assert np.all((x >= lower) & (x <= upper))


def test_zero_uniform_with_infinite_lower_bound_is_finite():
    # v = 0 used to become the smallest normal float, whose product with the mass is a denormal that XLA flushes to
    # zero in float32: the draw was -inf and every later coordinate NaN.
    import jax.numpy as jnp

    from tiltax._univariate import open_uniforms, truncated_normal_icdf
    from tiltax._walk import lattice_uniforms

    for dtype in (jnp.float32, jnp.float64):
        v = jnp.maximum(jnp.zeros(3, dtype), 0.5 * jnp.finfo(dtype).eps)
        x, logm = truncated_normal_icdf(jnp.full(3, -jnp.inf, dtype), jnp.asarray([0.3, -2.0, 5.0], dtype), v)
        assert bool(jnp.all(jnp.isfinite(x))) and bool(jnp.all(jnp.isfinite(logm)))
        assert float(jnp.min(open_uniforms(jax.random.key(0), (10**6,), dtype))) > 0
        # a lattice coordinate exactly at 1/2 (u = 0 after the tent transform)
        u = lattice_uniforms(jnp.asarray([0], jnp.uint32), jnp.asarray([2**31], jnp.uint32), 0, 3, dtype)
        assert float(jnp.min(u)) > 0


def test_empty_intervals_have_mass_zero():
    # log Phic(b) - log Phic(a) could come out an ulp above 0 for b = a when the two were fused differently (FMA on
    # x86), which made the walk's weights NaN for proposals that met a degenerate interval of order constraints.
    a = jnp.array([-3.0, 0.0, 1.96, 8.0, 40.0, -jnp.inf])
    assert np.all(np.isneginf(np.asarray(normal_box_log_prob(a, a))))
    assert np.all(np.isneginf(np.asarray(jax.jit(normal_box_log_prob)(a, a))))
    assert np.isnan(float(normal_box_log_prob(1.0, 0.0)))  # lower > upper is invalid
