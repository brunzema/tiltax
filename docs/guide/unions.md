# Unions of boxes and failure probabilities

`TruncatedUnion` is a normal (or Student-t) distribution truncated to a union of boxes or polytopes B_1 u ... u B_K,
which covers many non-convex sets (L-shapes, notched regions, polygonal obstacles). Its most important special case is
the **complement of a box or polytope**, X outside [lower, upper]: the failure region of a system whose
safe set is a box, the probability that any of several Gaussian quantities exceeds its threshold, or a joint chance
constraint with a small risk. It has `sample`, `log_normalizer`, `log_prob`, `expectation` and `astype`.

![unions of boxes](../figures/union.png)

## Why not 1 - P(box)?

The estimate of P(box) has a relative error, so 1 - P-hat(box) has an *absolute* error of that size. When the failure
probability 1 - P(box) is 1e-9, an estimate of P(box) with a relative error of 1e-6 says nothing about it. The
complement of a box is the disjoint union of 2d boxes, one for each coordinate k and side: the first coordinate outside
its interval is the k-th, below or above it. So

    P(X outside the box) = sum over k and sides of P(lower_j <= X_j <= upper_j for j < k, X_k beyond its bound),

a sum of box probabilities, each estimated with its own relative error, and the sum keeps the largest of them. Panel
(c) of the figure shows the effect for an equicorrelated normal in d = 10: the union estimator stays at a relative
error of 1e-6 down to probabilities of 1e-14, while 1 - P-hat(box) is off by tens of percent from 1e-8 on. The same
split for a single coordinate per piece was used by Botev, Mandjes and Ridder (2015) for P(max_i X_i > gamma).

```python
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from tiltax import TruncatedMVN, TruncatedUnion

d, rho = 10, 0.5
cov = rho * np.ones((d, d)) + (1 - rho) * np.eye(d)
fail = TruncatedUnion.outside(np.zeros(d), cov, -6.0, 6.0)  # X leaves [-6, 6]^10
log_p, rel_err = fail.log_normalizer(jax.random.key(0))
print(f"P(failure) = {np.exp(float(log_p)):.4e} (relative error {float(rel_err):.0e})")  # 1.9698e-08, 3e-06

box_log_p, box_err = TruncatedMVN.create(np.zeros(d), cov, -6.0, 6.0).log_normalizer(jax.random.key(1))
print(f"1 - P(box) = {-np.expm1(float(box_log_p)):.2e}, absolute error {float(box_err):.0e}")  # 2.27e-08, 1e-08
```

Exact draws of X given failure come from composition-rejection over the pieces, and the gradient of the failure
probability flows through every piece, e.g. with respect to the thresholds:

```python
x = fail.sample(jax.random.key(2), 1000)  # exact draws of X given that it leaves the box
print(bool(np.all(np.any(np.abs(x) > 6.0, axis=1))))  # True

def log_failure(threshold):
    u = TruncatedUnion.outside(np.zeros(d), cov, -threshold, threshold, pilot=0)
    return u.log_normalizer(jax.random.key(0))[0]

print(jax.grad(log_failure)(6.0))  # d log P(failure) / d threshold, about -6.15
```

Pieces whose bound is infinite are empty and get weight 0, so one-sided boxes have fewer pieces, and `outside` also
works under `jit` and `vmap`.

## Overlapping boxes

`TruncatedUnion.create(loc, cov, lower, upper)` takes any K boxes, one row of `lower` and `upper` (shape (K, d)) per
box. If they overlap, a point in N(x) boxes would be counted N(x) times; the Karp-Luby-Madras weight 1 / N(x) corrects this: a proposal from box k is accepted with
probability exp(psi_k - psi*_k) / N(x), and the probability is estimated as sum_k E_k[exp(psi_k) / N(X)]. Both are
exact (unbiased). `create` checks whether the boxes overlap; under `jit` or `vmap` with traced bounds it cannot, so
pass `disjoint=True` or `disjoint=False` there.

```python
lowers = np.array([[-2.0, -1.5], [-0.5, -0.5], [0.5, -2.5]])
uppers = np.array([[0.0, 0.5], [1.5, 2.5], [2.5, -0.2]])
u = TruncatedUnion.create(np.array([0.3, -0.2]), np.array([[1.0, 0.6], [0.6, 1.0]]), lowers, uppers)
print(u.overlapping)  # True
log_p, rel_err = u.log_normalizer(jax.random.key(3))
x = u.sample(jax.random.key(4), 1000)
```

With overlapping boxes, probabilities and expectations are not differentiable: 1 / N(x) is piecewise constant, and
autodiff would miss the boundary terms of its derivative, so differentiating raises. Split such a union into disjoint
boxes to differentiate.

## Polytopes

Both constructors take constraint rows `A`: a piece is then the polytope {lower[k] <= A x <= upper[k]} (`A` of shape
(m, d) shared by all pieces, or (K, m, d)). With at most d linearly independent rows, each piece is the box-truncated
normal of Y_k = M_k X, where M_k completes the rows by d - m directions uncorrelated with them, and draws are mapped
back by M_k^-1. With more rows than dimensions (or dependent rows), the pieces are
[`PolytopeTruncatedMVN`](polytopes.md), walked on the exact projections of their polytope: normal only, with concrete
arguments, and a Fourier-Motzkin elimination per piece in `create`; `outside` drops the pieces that the earlier rows
leave empty. The complement of a polytope splits like that of a box, by the first row violated:

```python
A = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, -1.0]])
loc3, cov3 = np.zeros(3), np.eye(3) + 0.3
leave = TruncatedUnion.outside(loc3, cov3, -5.0, 5.0, A=A)  # X leaves {-5 <= A x <= 5}
log_p, rel_err = leave.log_normalizer(jax.random.key(5))
print(f"P(X leaves the polytope) = {np.exp(float(log_p)):.3e}")
x = leave.sample(jax.random.key(6), 100)  # exact draws of X outside the polytope

# a union of two overlapping parallelograms in 2-d
A2 = np.array([[[1.0, 1.0], [1.0, -1.0]], [[1.0, 0.0], [0.5, 1.0]]])
union = TruncatedUnion.create(np.zeros(2), np.eye(2), np.array([[-1.0, -1.0], [-0.5, -0.5]]),
                              np.array([[1.0, 1.0], [1.5, 1.0]]), A=A2)
y = union.sample(jax.random.key(7), 1000)

# the complement of a hexagon: six rows in two dimensions, so the pieces are PolytopeTruncatedMVN
hexagon = np.stack([np.cos(np.arange(6) * np.pi / 3), np.sin(np.arange(6) * np.pi / 3)], 1)
outside_hexagon = TruncatedUnion.outside(np.zeros(2), np.eye(2), -1.0, 1.0, A=hexagon)
z = outside_hexagon.sample(jax.random.key(8), 1000)
```

Gradients flow through the rows as well, for disjoint pieces with at most d rows. Pieces with more rows than dimensions
need concrete arguments in `create` (their projections are computed on the host), so they have no gradients; for a
single such polytope, `PolytopeTruncatedMVN` with an explicit `basis` has gradients with respect to `loc` and `cov`.

## Student-t and mixtures

Both constructors take `df` for the Student-t. `TruncatedMixture` (see [Mixtures](mixtures.md)) is the same
machinery with different densities on the pieces: there the components' densities add up, without the weight 1 / N(x).
