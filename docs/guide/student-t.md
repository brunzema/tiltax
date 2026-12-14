# The truncated Student-t

`TruncatedMVT` is the multivariate Student-t distribution t_df(loc, shape) truncated to a box, sampled by the minimax
tilting method of Botev and L'Ecuyer (2015). It has the same methods as `TruncatedMVN`, and `mvt_box_log_prob` is the
one-call probability.

The distribution is that of X = loc + sqrt(df) Z / R with Z ~ N(0, shape) and R ~ chi_df independent. The proposal
draws R from a tilted normal truncated to R > 0, then Z by the tilted walk of the normal case with the bounds scaled
by R / sqrt(df). Requirements:

- `df` is a keyword-only scalar with `1 <= df < inf`; for df = inf use `TruncatedMVN`. The accept-reject bound is
  valid for df >= 1 only.
- `shape` is the shape (scale) matrix, not the covariance: the covariance of the untruncated distribution is
  `shape * df / (df - 2)` for df > 2.
- `backend="warp"` is not available for the Student-t.

```python
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from tiltax import TruncatedMVT, mvn_box_log_prob, mvt_box_log_prob

d = 5
loc, shape = np.zeros(d), 0.5 * np.eye(d) + 0.5
lower, upper = np.full(d, 2.0), np.full(d, np.inf)

t = TruncatedMVT.create(loc, shape, lower, upper, df=3.0)
print(t)  # TruncatedMVT(dim=5, dtype=float64, acceptance_rate=0.473, converged=True)
x = t.sample(jax.random.key(0), 10_000)
log_p, rel_err = t.log_normalizer(jax.random.key(1))
```

## Heavier tails

For a box in the tails, as here, the probability under the Student-t exceeds that under the normal with covariance
`shape`, the more so the smaller `df` is:

```python
for df in [1.0, 3.0, 10.0, 100.0]:
    log_p, rel_err = mvt_box_log_prob(jax.random.key(2), loc, shape, lower, upper, df=df)
    print(f"df = {df:5}: P = {jnp.exp(log_p):.3e} (relative error {rel_err:.0e})")
log_p, _ = mvn_box_log_prob(jax.random.key(2), loc, shape, lower, upper)
print(f"normal:     P = {jnp.exp(log_p):.3e}")
# df =   1.0: P = 2.855e-02 (relative error 2e-04)
# df =   3.0: P = 6.966e-03 (relative error 6e-04)
# df =  10.0: P = 1.512e-03 (relative error 5e-04)
# df = 100.0: P = 4.249e-04 (relative error 3e-04)
# normal:     P = 3.480e-04
```

## A check

The probability of the centered orthant, P(X > loc), is the same for every elliptical distribution with the same
correlation matrix. For the equicorrelated shape with correlation 1/2 it is 1 / (d + 1), for any df:

```python
for df in [1.0, 4.0]:
    log_p, rel_err = mvt_box_log_prob(jax.random.key(3), loc, shape, 0.0, np.inf, df=df)
    p = (d + 1) * jnp.exp(log_p)
    print(f"df = {df}: (d + 1) P in [{p * (1 - 2 * rel_err):.4f}, {p * (1 + 2 * rel_err):.4f}]")  # contains 1
```

## Gradients, also with respect to `df`

Gradients follow the rules of the normal case (see [Gradients](gradients.md)), with `df` as an additional
differentiable parameter, for example to fit the degrees of freedom by maximum likelihood:

```python
def log_prob(df):
    return mvt_box_log_prob(jax.random.key(4), loc, shape, lower, upper, df=df)[0]

print(jax.grad(log_prob)(3.0))  # d log P / d df, about -0.46
```

`TruncatedMVT.create` can be batched with `vmap` over `loc`, `shape`, the bounds and `df` like `TruncatedMVN.create`
(see [Many problems at once](batching.md)).

## Linear constraints

`LinearTruncatedMVT` is the Student-t under `lower <= A X <= upper`, the counterpart of
[`LinearTruncatedMVN`](linear-constraints.md). For A with full row rank m <= d, Y = A X is again a t with `df`
degrees of freedom, t_df(A loc, A shape A^T), truncated to a box and sampled exactly by `TruncatedMVT`. Given Y = y, X
is a t without constraints with df + m degrees of freedom, centered at loc + G (y - A loc) and with the conditional
shape scaled by (df + delta(y)) / (df + m), delta(y) being the squared Mahalanobis distance of y. So the draws are exact, and
P(lower <= A X <= upper) is the normalizer of Y, with gradients also with respect to `df`. Rows beyond a linearly
independent subset are checked by rejection, as for the normal.

```python
from tiltax import LinearTruncatedMVT

A = np.diff(np.eye(d), axis=0)  # x_{i+1} - x_i >= 0: monotone vectors
mono = LinearTruncatedMVT.create(loc, shape, A, 0.0, np.inf, df=3.0)
x = mono.sample(jax.random.key(5), 1000)
print(bool(np.all(np.diff(x, axis=1) >= 0)))  # True
log_p, rel_err = mono.log_normalizer(jax.random.key(6))  # log P(X_1 <= ... <= X_d) = -log d!
print(f"{float(log_p):.4f}, exact {-np.log(120):.4f}")
```
