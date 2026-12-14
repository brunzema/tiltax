# Polytopes

`PolytopeTruncatedMVN` is the normal distribution N(loc, cov) conditioned on `lower <= A X <= upper` for any number of
rows, typically more rows than dimensions: shape constraints such as convexity together with bounds, or any polytope.
`LinearTruncatedMVN` handles the same constraints by tilting on d linearly independent rows and checking the others by
rejection, which is exact but slow when those rows rarely hold. `PolytopeTruncatedMVN` checks nothing by rejection: every
proposal satisfies all rows. It has the methods of `TruncatedMVN` (`sample`, `log_normalizer`, `log_prob`,
`expectation`, `weighted_sample`, `astype`).

![sampling in a polytope](../figures/polytope.png)

## How it works

The walk draws the coordinates W = B X (the rows of a basis B) one after another. The values that keep the remaining
coordinates completable form an interval, the section of the projection of the polytope onto the coordinates drawn so
far: its lower end is a maximum, its upper end a minimum of affine functions of the earlier coordinates (panel a). The
walk draws each coordinate from a tilted normal on that interval, so every proposal lies in the polytope, and the
log likelihood ratio is concave in the proposal (Prekopa), which gives the minimax bound as for boxes; the maxima and
minima are smoothed by log-sum-exp for the bound only, as for [order constraints](order-constraints.md).

The affine pieces come from Fourier-Motzkin elimination on the host (with redundant rows removed by linear programming),
once in `create`. Their number depends on the polytope and on the basis; it grows exponentially in the worst case.
Above `max_rows` rows the elimination stops, the remaining coordinates take their intervals from the rows computed so
far, and a proposal can meet an empty interval (weight 0): still exact, but with a lower acceptance rate; the attribute
`projected` tells.

## Example: a convex function with bounds

A GP posterior of a function on 30 grid points, given five noisy values that are not convex, conditioned on convexity
(second differences >= 0) and on values in [-0.5, 0.5]: 58 rows in 30 dimensions.

```python
import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from tiltax import LinearTruncatedMVN, PolytopeTruncatedMVN, reduce_constraints

d = 30
t = np.linspace(0, 1, d)
x_obs, y_obs = np.array([0.0, 0.2, 0.5, 0.75, 1.0]), np.array([0.0, -0.5, -0.3, 0.5, 0.4])
k = lambda a, b: np.exp(-0.5 * (a[:, None] - b[None]) ** 2 / 0.2**2)
gain = np.linalg.solve(k(x_obs, x_obs) + 0.01 * np.eye(5), k(x_obs, t)).T
loc, cov = gain @ y_obs, k(t, t) - gain @ k(x_obs, t) + 1e-8 * np.eye(d)

D2 = np.diff(np.eye(d), n=2, axis=0)  # second differences
A = np.vstack([D2, np.eye(d)])
lower = np.r_[np.zeros(d - 2), np.full(d, -0.5)]
upper = np.r_[np.full(d - 2, np.inf), np.full(d, 0.5)]

poly = PolytopeTruncatedMVN.create(loc, cov, A, lower, upper)  # a few seconds: the projections, then the bound
print(poly)  # PolytopeTruncatedMVN(dim=30, num_rows=58, projected=True, max_pieces=16, ...)
x = poly.sample(jax.random.key(0), 1000)  # convex, within the bounds
log_p, rel_err = poly.log_normalizer(jax.random.key(1), 2**16)

lin = LinearTruncatedMVN.create(loc, cov, *reduce_constraints(A, lower, upper))
print(f"acceptance: linear {np.exp(log_p - lin.log_bound):.1e}, polytope {np.exp(log_p - poly.log_bound):.1e}")
# acceptance: linear 6.9e-04, polytope 6.0e-03
```

## The basis

Any invertible basis is exact, but the acceptance rate depends on it, by orders of magnitude. The default is the
basis of `LinearTruncatedMVN`: the rows it would tilt on, in the greedy order of their box problem, completed by
directions uncorrelated with them. Only the directions of the rows matter: with concrete `cov`, `create` rescales each
row to unit variance (`t.basis` holds the rescaled rows), and it warns when two rows are nearly parallel under `cov`.
Since P is the same in every basis, the basis with the smallest `log_bound` has the highest acceptance rate, so
candidates can be compared without sampling:

```python
T = np.vstack([np.eye(d)[0], np.eye(d)[1] - np.eye(d)[0], D2])  # x_1, x_2 - x_1, the curvatures
curvatures_first = PolytopeTruncatedMVN.create(loc, cov, A, lower, upper, basis=T[::-1])
print(float(poly.log_bound), float(curvatures_first.log_bound))  # the default wins here by 6 nats
```

Here the default is better; for a hat-basis formulation of a similar problem (`benchmarks/checks/polytope_acceptance.py`)
the curvatures-first basis wins, with acceptance rates of 0.31 against 0.17 for d = 20 and 0.021 against 5e-7 for
d = 100, where `LinearTruncatedMVN` is at 7e-9 and 2e-51.

`basis="auto"` makes this comparison for you: it also runs the setup in the rows along which the normal is most
concentrated (the smallest standard deviation per unit norm, such as the curvatures of a smooth GP), in the same greedy
order, and keeps the basis with the smaller `log_bound`:

```python
auto = PolytopeTruncatedMVN.create(loc, cov, A, lower, upper, basis="auto")
```

On the hat-basis problem it accepts 0.45 for d = 20 and 0.018 for d = 100, as good as the curvatures first or better,
for about twice the setup time (`benchmarks/checks/polytope_basis_auto.py`). Where the default already wins (loose
bounds, monotonicity, random polytopes) it only costs the second setup, usually about as long as the first but much
longer when the second elimination is harder; pass a basis yourself when the setup time matters.

## Under jit, vmap and grad

`A`, the bounds and the basis fix the structure (the projections are computed on the host) and must be concrete; `loc`
and `cov` may be traced. The default basis depends on `loc` and `cov`, so under tracing pass it explicitly, computed
beforehand: `basis=PolytopeTruncatedMVN.default_basis(loc, cov, A, lower, upper)`, or
`PolytopeTruncatedMVN.auto_basis(...)` for the basis that `basis="auto"` chooses. Gradients with respect to `loc` and
`cov` hold the pieces and the tilt fixed, as elsewhere; there are none with respect to `A` or the bounds.

Unions of such polytopes, and the complement of a polytope with more rows than dimensions, are `TruncatedUnion`
pieces (see [unions](unions.md)).

## When to use it

- When `LinearTruncatedMVN` checks rows by rejection that rarely pass (`sample(..., return_info=True)` reports
  `extra_acceptance`): the projection removes that factor. Where the rows almost always pass, both have the same
  acceptance rate, and `LinearTruncatedMVN` is cheaper to set up.
- Not for polytopes whose projections have very many pieces (random polytopes with m >= 2d beyond d ~ 12); the
  setup then falls back to the folded rows (`projected` False).
- The setup takes seconds (Fourier-Motzkin and linear programs on the host: 0.2 s at d = 20, 25 s at d = 100 for the
  convexity example), and a proposal costs about 2 times that of `LinearTruncatedMVN`. Reverse-mode gradients keep
  O(d^2 n) intermediate values, as for order constraints.
