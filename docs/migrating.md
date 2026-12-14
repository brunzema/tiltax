# Migrating

## From truncated-mvn-sampler

tiltax replaces the NumPy package [truncated-mvn-sampler](https://github.com/brunzema/truncated-mvn-sampler)
(`minimax_tilting_sampler`). For existing code, `tiltax.compat.TruncatedMVN` is a drop-in replacement with the same
constructor and `sample(n)`, NumPy arrays in and out, and samples of shape `(d, n)`:

```python
import numpy as np

# from minimax_tilting_sampler import TruncatedMVN
from tiltax.compat import TruncatedMVN

d = 10
rng = np.random.default_rng(0)
mu = rng.random(d)
cov = 0.5 - rng.random((d, d))
cov = np.triu(cov)
cov += cov.T - np.diag(cov.diagonal())
cov = cov @ cov
lb = np.full(d, -1.0)
ub = np.full(d, np.inf)

tmvn = TruncatedMVN(mu, cov, lb, ub, seed=0)
samples = tmvn.sample(100_000)
print(type(samples).__name__, samples.shape, samples.dtype)  # ndarray (10, 100000) float64
```

Differences to be aware of:

- Computations run in float64 inside a local 64-bit context, whatever the global JAX configuration.
- The draws are exact iid samples from the same distribution, but not the same numbers: `seed` seeds a JAX key, not
  NumPy's generator. Successive `sample` calls give new draws.
- The setup (`compute_factors`) runs once, lazily, on the first `sample`; `reset()` discards it. Attributes of the
  original class beyond the constructor arguments (the factors, the permutation, $\psi^*$) are not provided; use the
  native API for them.
- If not all `n` draws are accepted within 10,000 rounds, the missing columns are NaN and a `RuntimeWarning` is
  issued.
- Each new `n` compiles the sampler once, so the first call with a given `n` is slower.

## To the native API

The native API gives probabilities, expectations, gradients, batches and float32 sampling as well. The same problem:

```python
import jax

from tiltax import TruncatedMVN as NativeTruncatedMVN

jax.config.update("jax_enable_x64", True)  # usually at program start

t = NativeTruncatedMVN.create(mu, cov, lb, ub)
x = t.sample(jax.random.key(0), 100_000)  # (n, d) JAX array
log_p, rel_err = t.log_normalizer(jax.random.key(1))
print(x.shape, float(log_p))  # (100000, 10) -0.6135...
```

| truncated-mvn-sampler | tiltax |
|---|---|
| `TruncatedMVN(mu, cov, lb, ub, seed)` | `TruncatedMVN.create(loc, cov, lower, upper)`, with a JAX key per call |
| `tmvn.sample(n)`, shape `(d, n)` | `t.sample(key, n)`, shape `(n, d)` |
| (not available) | `t.log_normalizer(key, n)`, `t.expectation(key, f, n)`, `t.weighted_sample(key, n)` |
| (not available) | `jax.grad`, `jax.vmap`, `t.astype(jnp.float32)` |

## From other software

| Elsewhere | tiltax |
|---|---|
| `jax.random.truncated_normal(key, lower, upper, shape, dtype)` | `tiltax.truncated_normal(key, lower, upper, shape, dtype)`: same arguments, exact far in the tails |
| SciPy `multivariate_normal.cdf(upper, mean, cov, lower_limit=lower)` | `mvn_box_log_prob(key, mean, cov, lower, upper, n)`: log P and its relative error |
| R TruncatedNormal `mvrandn(l, u, Sig, n, mu)` (a d x n matrix) | `TruncatedMVN.create(mu, Sig, l, u).sample(key, n)` (n x d) |
| R TruncatedNormal `mvNqmc(l, u, Sig, n)`, `mvNcdf(l, u, Sig, n)`: `prob`, `relErr`, `upbnd` | `mvn_box_log_prob(key, zeros, Sig, l, u, n)`: log of `prob`, `relErr`; `exp(t.log_bound)` is `upbnd` |
| R TruncatedNormal `mvrandt(l, u, Sig, df, n, mu)`, `mvTqmc(l, u, Sig, df, n)` | `TruncatedMVT.create(mu, Sig, l, u, df=df)`, `mvt_box_log_prob(..., df=df)` |

`truncated_normal` matters where `jax.random.truncated_normal` loses accuracy, for intervals several standard deviations
into the tails (here in float32):

```python
import jax.numpy as jnp

from tiltax import truncated_normal

key = jax.random.key(0)
for a, b in [(8.0, 9.0), (25.0, np.inf)]:
    x_jax = jax.random.truncated_normal(key, a, b, (100_000,), jnp.float32)
    x_tiltax = truncated_normal(key, a, b, (100_000,), jnp.float32)
    print(f"[{a}, {b}]: mean {x_jax.mean():.4g} (jax.random), {x_tiltax.mean():.4g} (tiltax)")
# [8.0, 9.0]: mean 9 (jax.random), 8.121 (tiltax)
# [25.0, inf]: mean inf (jax.random), 25.04 (tiltax)
```

For large a, the mean of N(0, 1) truncated to [a, inf) is about a + 1/a; that of [8, 9] is 8.1212. In float64,
`jax.random.truncated_normal` gives 8.145 for [8, 9] and still `inf` for [25, inf).
