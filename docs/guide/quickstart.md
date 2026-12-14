# Quickstart

This page goes through the main methods on one problem: a ten-dimensional normal distribution with equicorrelated
coordinates, truncated to the orthant `X_i >= 1`.

```python
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)  # float64 for the setup, see the precision guide

from tiltax import TruncatedMVN, mvn_box_log_prob

d = 10
loc = np.zeros(d)
cov = 0.5 * np.eye(d) + 0.5          # unit variances, correlation 1/2
lower = np.ones(d)                   # X_i >= 1 ...
upper = np.full(d, np.inf)           # ... with no upper bound
```

## Prepare once

`create` runs the one-off setup: it chooses a variable order, factorizes the covariance, and solves for the tilting
parameter, which fixes the proposal distribution and the bound of the accept-reject test.

```python
t = TruncatedMVN.create(loc, cov, lower, upper)
print(t)  # TruncatedMVN(dim=10, dtype=float64, acceptance_rate=0.763, converged=True)
```

The result is an immutable JAX pytree. `t.converged` says whether the setup succeeded, and `t.acceptance_rate` is a
rough estimate (from a pilot run of 256 proposals) of the fraction of proposals that `sample` accepts. Bounds may be
scalars (`TruncatedMVN.create(loc, cov, 1.0, np.inf)` is the same problem), and `-inf`/`inf` mark unbounded
coordinates.

## Exact samples

```python
key = jax.random.key(0)
x = t.sample(key, 100_000)
print(x.shape, bool(jnp.all(x >= 1.0)))  # (100000, 10) True
```

Every row is an exact draw from the truncated distribution, independent of the others. The same key gives the same
draws; use `jax.random.split` for new ones. The number of samples `n` must be a Python int, because it fixes the
shape of the output; each new value of `n` compiles the sampler once more.

## The probability of the box

`log_normalizer` estimates log P(lower <= X <= upper) for the untruncated X ~ N(loc, cov) and its relative standard
error. For this problem the exact value is P = 0.0047913.

```python
log_p, rel_err = t.log_normalizer(jax.random.key(1), n=100_000)
print(f"P = {jnp.exp(log_p):.6f} +- {rel_err:.1e} (relative)")  # P = 0.004791 +- 8.5e-05 (relative)
print(f"upper bound exp(psi*) = {jnp.exp(t.log_bound):.6f}")  # 0.006309
```

`exp(t.log_bound)` is a deterministic upper bound on P; the ratio P / exp(log_bound) is the acceptance rate of
`sample`. [Probabilities](probabilities.md) explains the error bar and how to choose `n`. For a single probability
without keeping the prepared problem, `mvn_box_log_prob(key, loc, cov, lower, upper, n)` does both steps in one call.

## Expectations

`expectation` estimates E[f(X)] under the truncated distribution by weighting every proposal instead of accepting or
rejecting it, and returns an error bar:

```python
def moments(x):
    return {"mean": x[0], "second_moment": x[0] ** 2}

est, stderr = t.expectation(jax.random.key(2), moments, n=12_000)
print(est["mean"], "+-", stderr["mean"])  # about 2.0197 +- 0.0006
```

The function maps one point of shape `(d,)` to an array or a pytree of arrays. See [Expectations](expectations.md).

## Gradients

The probability estimate is differentiable with respect to `loc`, `cov` and finite bounds:

```python
def log_prob(loc):
    return mvn_box_log_prob(jax.random.key(3), loc, cov, lower, upper, n=12_000)[0]

g = jax.grad(log_prob)(jnp.zeros(d))
print(g[:3])  # d log P / d loc_i, about 0.367 for every i by symmetry
```

`jax.grad` through `exp(log_p)` gives an unbiased estimate of the gradient of P; through `log_p` it gives a consistent
estimate of the gradient of log P. Samples themselves are not differentiable. See [Gradients](gradients.md).

## Under `jit`

`create` and all methods can be traced, so a whole pipeline can be compiled. Shapes, `n` and options are static:

```python
@jax.jit
def sample_shifted(shift, key):
    t = TruncatedMVN.create(loc + shift, cov, lower, upper)
    return t.sample(key, 1_000)

x = sample_shifted(0.5, jax.random.key(4))  # recompiles only for new shapes or dtypes
```

Under tracing, invalid values (such as a covariance that is not positive definite) cannot raise errors; they give NaN
results instead, and `t.converged` is False. See [Failures and NaN](failures.md).

## Next steps

- [Precision](precision.md): set up in float64, sample in float32.
- [Many problems at once](batching.md): `vmap` over `create` and the methods.
- [Variable order](ordering.md): raise low acceptance rates with `ordering="search"`.
- [Linear constraints](linear-constraints.md) and the [Student-t](student-t.md).
