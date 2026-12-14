# Failures and NaN

tiltax never returns an approximate sample in place of an exact one. When something fails, the result says so: outside
of tracing by an exception or a warning, and under `jit` or `vmap` (where values cannot be inspected) by NaN and by
flags you can check. This page lists the cases and what to do about them.

```python
import warnings

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from tiltax import TruncatedMVN
```

## The contract

| Situation | Outside of `jit`/`vmap` | Under `jit`/`vmap` |
|---|---|---|
| Inconsistent shapes; `n` not a positive Python int; an unknown `ordering`; a batched problem used without `vmap` | `ValueError` | `ValueError` (shapes are static) |
| NaN or infinite `loc` or `cov`, NaN bounds, `lower >= upper`, other parameters outside their range (e.g. a radius or a mixing parameter) | `ValueError` | NaN results, `converged` False (infeasible order constraints: log P = -inf) |
| Covariance (or shape matrix) not positive definite at the working precision | `tiltax.NotPositiveDefiniteError` (a `ValueError`) | NaN results, `converged` False |
| The tilting solve did not converge within `max_iter` | `RuntimeWarning`, `converged` False | `converged` False |
| ... then `sample` | all rows NaN | all rows NaN |
| ... then `log_normalizer`, `expectation`, `weighted_sample` | valid estimates, possibly with larger errors | the same |
| Fewer than `n` draws accepted within `max_rounds` | `RuntimeWarning`, the missing rows NaN | the missing rows NaN |
| Proposals above the accept-reject bound | `RuntimeWarning` | reported in `info["bound_violations"]` |

The warnings of `sample` are skipped with `return_info=True`; `info` reports the same. The tilting solve fixes the
proposal, and the probability and expectation estimators are valid for any proposal, so a failed solve only affects
`sample`, whose accept-reject test needs the bound of the exact solution.

## Examples

A covariance that is not positive definite raises outside of tracing and gives NaN under `jit`:

```python
cov = np.array([[1.0, 2.0], [2.0, 1.0]])  # eigenvalues 3 and -1
try:
    TruncatedMVN.create(np.zeros(2), cov, 0.0, np.inf)
except ValueError as err:
    print(err)  # cov is not positive definite in float64: ...

traced = jax.jit(lambda c: TruncatedMVN.create(np.zeros(2), c, 0.0, np.inf, pilot=0))(cov)
print(traced.converged, traced.log_bound)  # False nan
```

A tilting solve that did not converge (forced here with `max_iter=0`) makes `sample` return NaN, while the probability
estimate stays valid:

```python
d = 10
cov = 0.5 * np.eye(d) + 0.5
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)  # the warnings of create and sample
    bad = TruncatedMVN.create(np.zeros(d), cov, 1.0, np.inf, max_iter=0)
    x = bad.sample(jax.random.key(0), 100)
print(bad.converged, bool(jnp.isnan(x).all()))  # False True
print(bad.log_normalizer(jax.random.key(1), n=12_000))  # (-5.3419, 0.0017): valid
```

Rows that were not filled within `max_rounds` are NaN. With `return_info=True` there is no warning, and `info` tells
what happened:

```python
t = TruncatedMVN.create(np.zeros(d), cov, 1.0, np.inf)
x, info = t.sample(jax.random.key(2), 1_000, batch_size=500, max_rounds=1, return_info=True)
print({k: int(v) if v.dtype.kind == "i" else float(v) for k, v in info.items()})
# {'acceptance_rate': 0.744, 'bound_violations': 0, 'num_accepted': 372, 'rounds': 1}
print(int(jnp.isnan(x).any(axis=1).sum()), "rows are NaN")  # 628 rows are NaN
```

`info` holds `num_accepted` (rows filled with exact draws, the first rows of the output), `rounds`, the observed
`acceptance_rate` and `bound_violations`.

## Checking under `jit` and `vmap`

Under tracing there are no exceptions or warnings, so check the flags, for example once per batch:

```python
lowers = jnp.array([[1.0] * d, [0.0] * d, [2.0] * d])
batch = jax.vmap(lambda lo: TruncatedMVN.create(jnp.zeros(d), cov, lo, jnp.inf))(lowers)
keys = jax.random.split(jax.random.key(3), 3)
x, info = jax.vmap(lambda t, k: t.sample(k, 500, return_info=True))(batch, keys)

ok = batch.converged & (info["num_accepted"] == 500) & (info["bound_violations"] == 0)
print(ok)  # one flag per problem
```

A sample without NaN consists of exact draws only, so `jnp.isnan(x).any(axis=-1)` marks the rows to discard.

## What to do

- **Not positive definite.** Enable float64 (see [Precision](precision.md)) and, for kernel matrices, add a small
  jitter to the diagonal. A singular, positive semi-definite covariance works if its singular directions are not
  constrained.
- **Not converged.** Prepare in float64, or raise `max_iter` (default 100). Probabilities and expectations are still
  usable in the meantime.
- **NaN rows from `max_rounds`.** The acceptance rate is low: raise `max_rounds` or `batch_size`, choose the order by
  the bound with `ordering="search"` (see [Variable order](ordering.md)), or use `expectation` instead of samples.
- **Bound violations.** The prepared problem is inconsistent at the working precision, typically after a float32 setup
  or a cast of a nearly failed one; prepare in float64 or with a larger `max_iter`.
- **Linear constraints.** `LinearTruncatedMVN.sample` warns when fewer than 1% of the draws pass the rows checked by
  rejection; [`reduce_constraints`](linear-constraints.md#more-constraints-than-dimensions) often removes most of them.

## Degrees of freedom of the Student-t

`TruncatedMVT` requires `df >= 1`. Outside of tracing a smaller (or infinite) `df` raises a `ValueError`; under `jit`
or `vmap` the problem is marked as failed (`converged` is False), and every result, `log_bound` included, is NaN.
