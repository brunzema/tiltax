# Linear constraints

`LinearTruncatedMVN` is the normal distribution N(loc, cov) conditioned on `lower <= A X <= upper` for a constraint
matrix `A` of shape `(m, d)`: monotonicity, convexity, sums, differences, or any polytope. It has the methods of
`TruncatedMVN` (`sample`, `log_normalizer`, `log_prob`, `expectation`, `weighted_sample`, `astype`).
`LinearTruncatedMVT` is the same for the Student-t (see [Student-t](student-t.md#linear-constraints)).

## How it works

- **At most d linearly independent rows** (`m <= d`, full row rank): `Y = A X` is an m-dimensional normal truncated to
  the box `[lower, upper]`, which `TruncatedMVN` samples exactly, and X given Y is an unconstrained normal, drawn
  directly. Samples stay exact, and P(lower <= A X <= upper) is the normalizing constant of Y. This case works under
  `jit` and `vmap`.
- **More rows than dimensions, or dependent rows** (e.g. bounds and monotonicity on a grid): `create` tilts on a
  maximal set of rows linearly independent under cov (nearly parallel rows count as dependent), choosing those least
  likely to hold first, and checks the remaining rows
  by rejection. Samples are still exact, at an extra acceptance rate of P(remaining rows hold | tilted rows hold).
  Choosing the rows needs concrete arrays; compute them once with `LinearTruncatedMVN.select_rows(...)` and pass
  `rows=` to `create` to use it under `jit` or `vmap`. `sample` then still loops on the host (call it outside of
  `jit`), while `log_normalizer`, `expectation` and `weighted_sample` trace. Results that involve rows checked by
  rejection are not differentiable: they average an indicator, whose derivative autodiff would miss, so
  differentiating them raises an error.
- `reduce_constraints(A, lower, upper)` removes the bounds that the other rows imply, by linear programming on the
  host (with SciPy). The constrained set is unchanged, but fewer rows remain to be checked by rejection.
- When the rows checked by rejection rarely pass (a small `info["extra_acceptance"]` from `sample(...,
  return_info=True)`), [`PolytopeTruncatedMVN`](polytopes.md) walks the exact projections of the polytope instead and
  checks nothing by rejection.

## Example: a monotone Gaussian process

Noisy observations of an increasing function with values in [0, 1], and the GP posterior on a grid of 40 points:

```python
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from tiltax import LinearTruncatedMVN, reduce_constraints

rng = np.random.default_rng(1)
x_obs = rng.uniform(0, 1, 12)
y_obs = 1 / (1 + np.exp(-12 * (x_obs - 0.5))) + 0.1 * rng.standard_normal(12)

def kernel(a, b, lengthscale=0.2, sd=0.5):
    return sd**2 * np.exp(-0.5 * (a[:, None] - b[None, :]) ** 2 / lengthscale**2)

# GP posterior at the grid: prior mean 0.5, noise standard deviation 0.1.
d = 40
grid = np.linspace(0, 1, d)
gain = np.linalg.solve(kernel(x_obs, x_obs) + 0.1**2 * np.eye(12), kernel(x_obs, grid)).T
mean = 0.5 + gain @ (y_obs - 0.5)
cov = kernel(grid, grid) - gain @ kernel(x_obs, grid) + 1e-6 * np.eye(d)
```

Monotonicity on the grid is `f_{i+1} - f_i >= 0`: 39 rows, fewer than the dimension.

```python
A = np.diff(np.eye(d), axis=0)  # row i: f[i + 1] - f[i]
mono = LinearTruncatedMVN.create(mean, cov, A, 0.0, np.inf)
print(mono)  # LinearTruncatedMVN(dim=40, tilted_rows=39, rejected_rows=0, ...)

f = mono.sample(jax.random.key(0), 2_000)  # exact draws from the monotone posterior
print(f.shape, float(jnp.diff(f, axis=1).min()) >= 0)  # (2000, 40) True

log_p, rel_err = mono.log_normalizer(jax.random.key(1))
print(f"P(an unconstrained path is monotone) = {jnp.exp(log_p):.4f}")  # 0.0084
```

The probability shows how strongly the constraint changes the posterior: fewer than one percent of the unconstrained
posterior paths are monotone.

## More constraints than dimensions

Adding the bounds `0 <= f_i <= 1` gives `d + (d - 1) = 79` rows for 40 dimensions. Most of them are implied: a
monotone path is within [0, 1] if its first value is at least 0 and its last at most 1. `reduce_constraints` finds
this:

```python
A_all = np.vstack([np.eye(d), A])
lower_all = np.zeros(2 * d - 1)
upper_all = np.r_[np.ones(d), np.full(d - 1, np.inf)]

A_red, lower_red, upper_red = reduce_constraints(A_all, lower_all, upper_all)
print(A_all.shape, "->", A_red.shape)  # (79, 40) -> (41, 40)

bounded = LinearTruncatedMVN.create(mean, cov, A_red, lower_red, upper_red)
print(bounded.A.shape, bounded.extra_A.shape)  # (40, 40) tilted rows, (1, 40) checked by rejection
f, info = bounded.sample(jax.random.key(2), 2_000, return_info=True)
print(f"{info['extra_acceptance']:.0%} passed the row checked by rejection")  # 100%
print(float(f.min()) >= 0, float(f.max()) <= 1)  # True True
```

Without the reduction, 39 rows would be checked by rejection, and on this problem only about 0.4% of the draws would
pass them; `sample` warns when fewer than 1% pass. The posterior mean and a pointwise 90% band follow from the draws:

```python
f = np.asarray(f)
posterior_mean = f.mean(axis=0)
lower_band, upper_band = np.quantile(f, [0.05, 0.95], axis=0)
i = d // 2  # x = 0.51
print(posterior_mean[i], lower_band[i], upper_band[i])  # about 0.52, 0.44, 0.60
```

## Under `jit` and `vmap`

With at most `d` linearly independent rows, `create` and the methods can be traced like those of `TruncatedMVN`:

```python
@jax.jit
def monotone_draws(mean, key):
    return LinearTruncatedMVN.create(mean, cov, A, 0.0, jnp.inf).sample(key, 500)

print(monotone_draws(jnp.asarray(mean), jax.random.key(3)).shape)  # (500, 40)
```

Under tracing, linear dependence cannot be detected: dependent rows usually make the setup fail (`converged` is False
and the samples are NaN), though rounding can also let it succeed; pass `rows=` for dependent rows. More rows than dimensions need `rows=` under tracing (computed beforehand with
`LinearTruncatedMVN.select_rows`); without it, `create` raises a `ValueError`.

## Notes

- The prepared problem holds the box problem of the tilted rows in `projected` (a `TruncatedMVN`); `log_bound`,
  `converged` and `acceptance_rate` are those of `projected`. The rows checked by rejection are in `extra_A`,
  `extra_lower` and `extra_upper`.
- `astype(jnp.float32)` works as for `TruncatedMVN`. Each draw is corrected so that `A X` equals the tilted draw up
  to rounding, which keeps the constraints satisfied in float32.
- With rows checked by rejection, `log_normalizer` returns log P(tilted rows) + log P(remaining rows | tilted rows),
  the second term estimated by importance sampling with the same number of points; the relative errors are combined.
  `expectation` estimates a ratio and reports `extra_acceptance` in its info.
- Exact posterior draws for GP classification are another instance: with `(f, eps) ~ N(0, diag(K, I))` and
  `A = [diag(s), diag(s)]`, the constraints `s_i (f_i + eps_i) > 0` have `m = N` rows in `d = 2N` dimensions. See
  [`examples/gp_classification.py`](https://github.com/brunzema/tiltax/blob/main/examples/gp_classification.py).
