# Order constraints

`OrderTruncatedMVN` is the normal distribution N(loc, cov) conditioned on bounds `lower <= X <= upper` and on order
relations `X[a] <= X[b]`: monotone vectors, functions that increase in several inputs on a grid, isotonic regression on
any partial order. It has the methods of `TruncatedMVN` (`sample`, `log_normalizer`, `log_prob`, `expectation`,
`weighted_sample`, `astype`).

![order constraints](../figures/order.png)

## How it differs from linear constraints

Order relations are linear constraints, so `LinearTruncatedMVN` handles them too: it tilts on at most d linearly
independent rows and checks the rest by rejection, which costs an extra factor in the acceptance rate (bounds and
monotonicity on a grid give more rows than dimensions). `OrderTruncatedMVN` needs no rejection step. After the bounds
are propagated along the order (a lower bound passes to all successors, an upper bound to all predecessors), every
coordinate, given the earlier ones in the walk, is confined to an interval:

    max(lower_v, x_a for the earlier predecessors a)  <=  x_v  <=  min(upper_v, x_b for the earlier successors b),

which is never empty, in any walk order. The tilted proposal draws each coordinate from its interval by an exact
inverse CDF, so every proposal satisfies all constraints, and accept-reject with the minimax bound gives exact draws.
The interval endpoints are a maximum and a minimum of linear functions of the earlier coordinates, convex and concave,
so the log likelihood ratio psi stays concave and a stationary point bounds it (Prekopa). The kinks of the maximum and
minimum are smoothed by log-sum-exp for the computation of the bound only (`smoothing`, in standard deviations): this
moves the endpoints outward, so the smoothed psi is an upper bound of psi, looser by at most smoothing * log(number of
pieces).

How much this gains depends on how often the rows that `LinearTruncatedMVN` checks by rejection fail
(`benchmarks/checks/order_acceptance.py`, panel (c) of the figure). For monotone GPs with values in [0, 1] whose mean
is not monotone (the constraints bind), the acceptance rate is up to 1500 times higher on 1-d grids of 60 points and
140 to 3100 times higher on 2-d grids of 9 to 49 points; with a monotone mean and a smaller variance (mild
constraints), it is 2 to 4 times higher with `ordering="search"` and 1.2 to 2.7 times with the default order.

## A monotone Gaussian process

```python
import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from tiltax import OrderTruncatedMVN

rng = np.random.default_rng(0)
t_obs = np.sort(rng.uniform(0, 1, 12))
y = 0.1 + 0.8 / (1 + np.exp(-12 * (t_obs - 0.55))) + 0.05 * rng.standard_normal(12)
grid = np.linspace(0, 1, 30)


def kernel(a, b):
    return 0.2 * np.exp(-0.5 * (a[:, None] - b[None]) ** 2 / 0.15**2)


K = kernel(t_obs, t_obs) + 0.05**2 * np.eye(12)
mean = 0.5 + kernel(grid, t_obs) @ np.linalg.solve(K, y - 0.5)
cov = kernel(grid, grid) - kernel(grid, t_obs) @ np.linalg.solve(K, kernel(t_obs, grid)) + 1e-6 * np.eye(30)

increasing = np.stack([np.arange(29), np.arange(1, 30)], axis=1)  # x[i] <= x[i + 1]
post = OrderTruncatedMVN.create(mean, cov, increasing, 0.0, 1.0, ordering="search")
f = post.sample(jax.random.key(0), 1000)  # exact posterior draws: increasing, with values in [0, 1]
print(bool(np.all(np.diff(f, axis=1) >= 0)), bool(np.all((f >= 0) & (f <= 1))))  # True True
log_p, rel_err = post.log_normalizer(jax.random.key(1))  # log P(increasing and in [0, 1]) under the GP posterior
```

## Increasing in two inputs

On an n x n grid, the relations are those between horizontal and vertical neighbours; transitivity takes care of the
rest:

```python
n = 5
idx = np.arange(n * n).reshape(n, n)
relations = np.concatenate([np.stack([idx[:-1].ravel(), idx[1:].ravel()], 1),      # increasing in the first input
                            np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()], 1)])  # and in the second
g = np.stack(np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij"), -1).reshape(-1, 2)
K2 = 0.2 * np.exp(-0.5 * ((g[:, None] - g[None]) ** 2).sum(-1) / 0.4**2) + 1e-4 * np.eye(n * n)
surface = OrderTruncatedMVN.create(0.5 + 0.2 * (g[:, 0] + g[:, 1] - 1), K2, relations, 0.0, 1.0)
s = np.asarray(surface.sample(jax.random.key(2), 100)).reshape(-1, n, n)
print(bool(np.all(np.diff(s, axis=1) >= 0) and np.all(np.diff(s, axis=2) >= 0)))  # True
```

## The walk order

Every walk order is valid; the order changes the acceptance rate, often by a large factor. `ordering="greedy"`
(default) places, at each step, the coordinate whose interval is the least likely along the path of conditional means
(the Gibson-Glasbey-Elston heuristic of the box case, with the intervals of order constraints). `ordering="search"`
starts there and searches over transpositions for the smallest bound psi*, which raises the acceptance rate by the same
factor; on the monotone problems of the figure it gains another factor of 2 to 3 for about 1000 extra setups, run in
parallel. An explicit permutation is accepted as well, and `"topological"` uses the natural order. No order wins
everywhere: on a random partial order in d = 6 of the stress checks, the natural order accepted 0.58 of the proposals
and the greedy one 0.34, while on a 2 x 3 grid it was the other way round (0.16 against 0.38; the search reached 0.46).
Since P is the same in every order, the candidate with the smallest `log_bound` has the highest acceptance rate, and
comparing them needs no sampling.

## The simplex and other triangular sets

Sets that become an order polytope after an invertible linear map are handled by mapping the normal: the simplex
{x >= 0, x_1 + ... + x_d <= 1} is {0 <= y_1 <= ... <= y_d <= 1} for the cumulative sums y = C x (C lower-triangular
ones), so Y ~ N(C loc, C cov C^T) under the order relations, and X = C^-1 Y are the differences:

```python
d = 4
C = np.tril(np.ones((d, d)))
loc_x, cov_x = np.full(d, 0.2), 0.05 * np.eye(d)
chain = np.stack([np.arange(d - 1), np.arange(1, d)], 1)
y = OrderTruncatedMVN.create(C @ loc_x, C @ cov_x @ C.T, chain, 0.0, 1.0).sample(jax.random.key(3), 1000)
x = np.diff(np.asarray(y), axis=1, prepend=0.0)  # exact draws of N(loc_x, cov_x) on the simplex
print(bool(np.all(x >= -1e-12) and np.all(x.sum(1) <= 1 + 1e-12)))  # True
```

## Notes

- `relations` must be concrete (they fix the structure); the other arguments can be traced, so `create` works under
  `jit`, `vmap` and `grad`. Probabilities and expectations are differentiable as for `TruncatedMVN`.
- `create` raises for cyclic relations and for constraints that are infeasible after propagation.
- The setup differentiates psi by autodiff (no hand-written Hessian), which compiles in seconds to tens of seconds for
  d up to about 100 on a CPU.
- The Student-t and general triangular sets (several linear pieces per endpoint) are not implemented.
