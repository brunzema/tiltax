# Expectations without accept-reject

`sample` keeps a proposal $Z$ with probability $w = \exp(\psi(Z) - \psi^*) \le 1$ and discards it otherwise. For
expectations E[f(X)] under the truncated distribution, discarding is wasteful: `expectation` keeps every proposal and
weights it by $w$ instead (self-normalized importance sampling):

$$
E[f(X)] \approx \frac{\sum_i w_i f(x_i)}{\sum_i w_i}.
$$

```python
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from tiltax import TruncatedMVN
```

## Estimates with error bars

`expectation(key, f, n)` returns the estimate and its standard error, with the shape of the output of `f`. `f` maps one
point of shape `(d,)` to an array or a pytree of arrays and is vmapped over the points:

```python
d = 10
cov = 0.5 * np.eye(d) + 0.5
t = TruncatedMVN.create(np.zeros(d), cov, 1.0, np.inf)

def moments(x):
    return {"mean": x, "outer": jnp.outer(x, x)}

est, stderr = t.expectation(jax.random.key(0), moments, n=12_000)
truncated_cov = est["outer"] - jnp.outer(est["mean"], est["mean"])
print(est["mean"][:3], stderr["mean"][:3])  # about 2.019 each, standard errors of about 0.0006
print(truncated_cov[0, :3])                 # about [0.401 0.063 0.062]
```

As in `log_normalizer`, the points come from `num_shifts=12` randomly shifted lattices (or iid groups with
`qmc=False`). Each group gives an independent ratio estimate, and the standard error is computed from their spread.
The estimator is a ratio, so it is consistent with a bias of order 1/n, not unbiased.

## Low acceptance rates

The effective sample size of the weights, $n\, E[w]^2 / E[w^2]$, is at least the expected number of accepted draws,
acceptance rate times n, and much larger when all weights are small, which is the case for problems with low
acceptance rates. The probit posterior from [Variable order](ordering.md) accepts fewer than 1% of its proposals:

```python
rng = np.random.default_rng(0)
n_obs, p = 50, 10
X = rng.standard_normal((n_obs, p))
s = np.where(X @ rng.choice([-2.0, 2.0], p) + rng.standard_normal(n_obs) > 0, 1.0, -1.0)
cov = np.outer(s, s) * (25.0 * X @ X.T + np.eye(n_obs))
probit = TruncatedMVN.create(np.zeros(n_obs), cov, 0.0, np.inf)

n = 12_000
est, stderr, info = probit.expectation(jax.random.key(1), lambda z: z[0], n, return_info=True)
print(f"acceptance rate x n = {float(probit.acceptance_rate) * n:.0f}, "
      f"effective sample size = {float(info['effective_sample_size']):.0f}")
# acceptance rate x n = 93, effective sample size = 469
```

Here the weighted estimate is worth several times more than the accepted draws from the same proposals. `info` also
holds `log_normalizer`, the estimate of log P from the same points, and `group_estimates`, the per-group estimates
behind the standard error.

## Compilation

`expectation` compiles once per function object: pass the same `f` to reuse the compilation, and avoid creating a new
`lambda` inside a loop:

```python
def first_coordinate(x):
    return x[0]

for i in range(3):
    est, _ = t.expectation(jax.random.key(i), first_coordinate, n=12_000)  # compiled once
```

`f` may close over other arrays, also over traced values inside `jit` or `grad`; for example,
`jax.grad(lambda c: t.expectation(key, lambda x: c * x[0], n)[0])` differentiates with respect to `c`.

## Weighted proposals for other estimators

`weighted_sample(key, n)` returns the proposals and their log weights for estimators that are not a fixed
expectation, for example a quantile of the truncated marginal:

```python
x, log_w = t.weighted_sample(jax.random.key(3), 50_000)
w = jnp.exp(log_w)
order = jnp.argsort(x[:, 0])
cdf = jnp.cumsum(w[order]) / jnp.sum(w)
median = x[order, 0][jnp.searchsorted(cdf, 0.5)]
print(f"median of X_1: {median:.3f}")  # 1.948

p_estimate = jnp.mean(w) * jnp.exp(t.log_bound)  # also an unbiased estimate of P
print(f"P ~ {p_estimate:.5f}")  # 0.00480 (exact: 0.0047913)
```

The weights are at most 1 when the setup converged. The proposals are iid (not lattice points), and they are
differentiable functions of the problem's parameters with the variable order and the tilting parameter held fixed.
