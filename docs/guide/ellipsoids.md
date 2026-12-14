# Ellipsoids and small balls

`EllipsoidTruncatedMVN` is the normal distribution N(loc, cov) truncated to an ellipsoid,

    (X - center)^T A (X - center) <= radius^2,    A positive semi-definite,

for example a ball around a point (`A=None`), a confidence ellipsoid of another distribution, or the set of positions
at which a robot with an uncertain position touches a round obstacle. It has `sample` (exact iid draws),
`log_normalizer` (log P(X in the ellipsoid) with an error bar, with relative accuracy also for tiny probabilities),
`expectation`, `weighted_sample`, `log_prob` and `astype`, and `create` works under `jit`, `vmap` and `grad`.

![a normal truncated to an ellipse, small-ball probabilities and acceptance rates](../figures/ellipsoid.png)

## How it works

With cov = R R^T and R^T A R = V diag(lambda) V^T, the coordinates Y = V^T R^-1 (X - center) are independent,
Y ~ N(delta, I) with delta = V^T R^-1 (loc - center), and the ellipsoid is sum_k lambda_k Y_k^2 <= radius^2. The
proposal walks through these coordinates one at a time. The k-th must satisfy |Y_k| <= h_k, where

    h_k = sqrt((radius^2 - sum_{j<k} lambda_j Y_j^2) / lambda_k)

is what the earlier coordinates left of the radius, so every proposal lies in the ellipsoid and nothing is rejected
for leaving it. As for a box, each step draws a tilted truncated normal by its exact inverse CDF, and h_k is concave
in the earlier coordinates, so the log likelihood ratio is concave in the proposal and its saddle point gives a
deterministic bound exp(log_bound) >= P. Accept-reject with this bound is exact, and the probability estimate has a
relative standard error of at most sqrt((1 / alpha - 1) / n) at acceptance rate alpha. Directions with lambda_k = 0
(a singular A, whose ellipsoid is a cylinder) are unconstrained and come last. A proposal costs O(d) for the walk and
one d x d product to map it back to X.

**The radial tilt.** The walk on its own has a weak spot. When the ellipsoid is small compared with the spread of X,
the normal density is nearly flat on it, and the walk becomes rejection from the ellipsoid's bounding box (in the
coordinates Y). Its acceptance rate is then V_d / 2^d, the volume of the unit ball over that of the cube [-1, 1]^d:
2.5e-3 in d = 10 and 2e-14 in d = 30. tiltax therefore also tilts the whole proposal by exp(-theta Q / 2) with
Q = sum_k lambda_k Y_k^2, which shrinks the variance of step k to 1 / (1 + theta lambda_k). On the ellipsoid
Q <= radius^2, so the bound only grows by theta radius^2 / 2, and the setup chooses theta >= 0 together with the other
tilts. For small balls the acceptance rate is then about 1 / sqrt(pi d) (0.18 in d = 10, 0.1 in d = 30, 0.06 in
d = 100, panel (c) of the figure). For ellipsoids that hold most of the mass the optimum is theta = 0, the plain walk.
The field `radial_tilt` holds theta. This tilt is the classical exponential twist of the quadratic form (Glasserman,
Heidelberger and Shahabuddin, 2000), and plain rejection from the twisted normal is exact too. tiltax offers it as a
second proposal; see [The walk or the twist](#the-walk-or-the-twist).

```python
import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats

jax.config.update("jax_enable_x64", True)

from tiltax import EllipsoidTruncatedMVN

loc = np.array([0.5, -0.3, 0.2])
cov = np.array([[1.0, 0.5, 0.2], [0.5, 1.2, -0.3], [0.2, -0.3, 0.8]])
A = np.diag([1.0, 2.0, 4.0])  # the ellipsoid x1^2 + 2 x2^2 + 4 x3^2 <= 1, centered at 0
t = EllipsoidTruncatedMVN.create(loc, cov, np.zeros(3), 1.0, A=A)
print(t)  # EllipsoidTruncatedMVN(dim=3, proposal=walk, dtype=float64, acceptance_rate=0.61, converged=True)

x = t.sample(jax.random.key(0), 10_000)
print(bool(jnp.all(t.quadratic_form(x) <= 1.0)))  # True
log_p, rel_err = t.log_normalizer(jax.random.key(1))
print(f"P = {np.exp(float(log_p)):.5f} (relative error {float(rel_err):.0e})")  # P = 0.07894 (relative error 2e-04)
print(t.log_prob(x[:3], log_p))  # the truncated density; -inf outside the ellipsoid
```

`center` may be a scalar, `A=None` is the identity, and `radius` is a scalar. The arguments are checked outside of
`jit` (a covariance that is not positive definite raises `NotPositiveDefiniteError`, an A that is not positive
semi-definite a `ValueError`); under tracing such problems give NaN, as for the other distributions.

## The walk or the twist

`create` takes `proposal="walk"`, `"twist"` or `"auto"` (the default).

- `"walk"` is the walk above.
- `"twist"` is the plain exponential twist of Q (Glasserman, Heidelberger and Shahabuddin, 2000; used for small-ball
  probabilities by Ben Issaid, Alouini and Tempone, 2021). Each coordinate is drawn independently, without truncation,
  Y_k ~ N(delta_k / a_k, 1 / a_k) with a_k = 1 + theta lambda_k, and theta minimizes the Chernoff bound
  B(theta) = exp(theta radius^2 / 2) E[exp(-theta Q / 2)]. The likelihood ratio is
  exp(theta Q / 2) E[exp(-theta Q / 2)] times 1{Q <= radius^2}, and it is at most B(theta), so `sample` accepts a
  proposal inside the ellipsoid with probability exp(theta (Q - radius^2) / 2) and rejects the others. The estimators
  are the same as for the walk: lattice points mapped by the normal inverse CDF, with the same error bars. A proposal
  costs d normal inverse CDFs instead of d truncated ones in a sequential loop, and the setup is a one-dimensional
  root instead of the tilting problem. `ordering` does not apply.
- `"auto"` computes both bounds and takes the twist where its acceptance rate P / B is at least the walk's
  P / exp(log_bound) divided by 1 + `twist_slack` (default 0.1). P is the same for both, so the ratio of the acceptance
  rates is known exactly at setup. For d = 1 it keeps the walk, which is then the exact conditional.

The walk's bound is never larger than the twist's (it falls back to it), so the walk never has the lower acceptance
rate. For small ellipsoids in d >= 10 the two are within 2%, and "auto" takes the twist; in low dimensions and off the
mean the walk's is up to about 2 times higher, and "auto" keeps the walk:

```python
for d, r in [(3, 1.0), (30, 1.0)]:
    walk = EllipsoidTruncatedMVN.create(np.zeros(d), np.eye(d), np.zeros(d), r, proposal="walk")
    twist = EllipsoidTruncatedMVN.create(np.zeros(d), np.eye(d), np.zeros(d), r, proposal="twist")
    auto = EllipsoidTruncatedMVN.create(np.zeros(d), np.eye(d), np.zeros(d), r)
    exact = stats.chi2.logcdf(r**2, d)
    print(f"d = {d}: walk {np.exp(exact - float(walk.log_bound)):.3f}, "
          f"twist {np.exp(exact - float(twist.log_bound)):.3f}, auto: {auto.proposal}")
# d = 3: walk 0.625, twist 0.380, auto: walk
# d = 30: walk 0.106, twist 0.106, auto: twist
```

Six problems of `benchmarks/baselines/ellipsoid.py` on an Apple-silicon laptop CPU (float64; times per exact draw
with the setup included, 10^4 draws per call; the median relative error of P over 10 seeds):

| problem | acceptance walk / twist | per exact draw walk / twist | log P error at n = 1e4, walk / twist |
| --- | --- | --- | --- |
| ball, d = 2, P = 1e-3 | 0.79 / 0.37 | 1.0 / 0.32 us | 8e-5 / 1.4e-3 |
| ball off the mean, d = 5, P = 0.1 | 0.37 / 0.31 | 2.0 / 0.46 us | 6e-4 / 7e-3 |
| ball, d = 10, P = 1e-10 | 0.179 / 0.176 | 8.5 / 1.2 us | 3.9e-3 / 3.5e-3 |
| geometric weights, d = 50, P = 1e-5 | 0.152 / 0.151 | 40 / 10 us | 4.4e-3 / 7.8e-3 |
| moderate, d = 20, P = 0.9 | 0.92 / 0.90 | 9.3 / 0.61 us | 3.9e-4 / 1.1e-3 |
| ball, d = 100, P = 1e-30 | 0.063 / 0.063 | 349 / 44 us | 1.4e-2 / 9.5e-3 |

Which to use:

- **Exact samples:** the twist wherever its acceptance rate is close to the walk's, which "auto" does. Per accepted
  draw it is 3 to 15 times cheaper in the table, so even a twice lower acceptance rate can pay; raise `twist_slack`
  to take it there too.
- **Probabilities and expectations:** the walk's integrand is smooth, and its lattice points reduce the error much
  more than the twist's, whose integrand jumps at the boundary of the ellipsoid. At equal n the walk was 2 to 18 times
  more accurate in the table except for small balls in d >= 10, where the two were alike. Per second the twist is
  ahead for those small balls in higher dimensions. Where the ellipsoid holds nearly all of the mass, theta = 0 and
  the twist is naive Monte Carlo (when no point falls outside, its estimate is 0 with an error bar of 0), so "auto"
  takes the walk there. For the most accurate estimate per point, pass `proposal="walk"`.
- **`weighted_sample`:** the twist's proposals are not confined to the ellipsoid; those outside have log weight -inf.
- **`jit` and `vmap`:** outside of tracing the choice is static (`t.proposal` is "walk" or "twist"). Under `jit` or
  `vmap` of `create` it is made at run time from the bounds, `t.proposal` is "auto", and `t.use_twist` holds the
  choice per problem. A batch under `vmap` that holds both choices runs both proposals and keeps the chosen one, at
  the cost of the two together; pass `proposal="walk"` or `"twist"` to compile only one.

Both proposals have unbiased gradients (see [Gradients](#gradients)).

## Small-ball probabilities

The probability that X falls into a small ball, P(|X - c| <= r), decays like r^d. For a standard normal and c = 0 it
is the chi-square distribution function at r^2, which SciPy evaluates accurately and which serves as a check:

```python
d = 10
for r in [1.0, 0.1, 0.01]:
    ball = EllipsoidTruncatedMVN.create(np.zeros(d), np.eye(d), np.zeros(d), r)
    log_p, rel_err = ball.log_normalizer(jax.random.key(2))
    print(f"r = {r:4}: P = {np.exp(float(log_p)):.4e} (relative error {float(rel_err):.0e}), "
          f"chi2: {stats.chi2.cdf(r**2, d):.4e}")
# r =  1.0: P = 1.7122e-04 (relative error 1e-02), chi2: 1.7212e-04
# r =  0.1: P = 2.5801e-14 (relative error 1e-02), chi2: 2.5933e-14
# r = 0.01: P = 2.5908e-24 (relative error 1e-02), chi2: 2.6041e-24
```

The relative error stays the same as r shrinks, because the tilted proposal shrinks with the ball. (Here "auto" takes
the twist; with `proposal="walk"` the reported errors are about half as large.) With a correlated covariance and a ball off the mean there is no closed form. Plain Monte Carlo finds no point in a million, and methods
that invert the characteristic function of the quadratic form (Imhof, 1961; Davies, 1980) control the absolute error,
which says nothing about a probability of 1e-16. Ruben's (1962) series of chi-square distribution functions and the
importance sampler of Ben Issaid, Alouini and Tempone (2021) do keep relative accuracy in this lower tail; tiltax gives
it together with exact samples, an error bar and gradients:

```python
rng = np.random.default_rng(0)
B = rng.standard_normal((d, d))
cov10, loc10 = B @ B.T / d + 0.1 * np.eye(d), 0.3 * rng.standard_normal(d)
ball = EllipsoidTruncatedMVN.create(loc10, cov10, np.zeros(d), 0.05)
log_p, rel_err = ball.log_normalizer(jax.random.key(3))
print(f"P = {np.exp(float(log_p)):.4e} (relative error {float(rel_err):.0e})")  # P = 9.8486e-17 (relative error 1e-02)
print(f"bound exp(log_bound) = {np.exp(float(ball.log_bound)):.4e}")  # bound exp(log_bound) = 5.6844e-16

xs = np.random.default_rng(1).multivariate_normal(loc10, cov10, 1_000_000)
print(int(np.sum(np.sum(xs**2, axis=1) <= 0.05**2)))  # 0: plain Monte Carlo sees nothing
```

The bound exp(log_bound) is deterministic (no sampling error): it is an upper bound of P whenever the setup converged,
and P / exp(log_bound) is the acceptance rate of `sample`.

## Collision probabilities

A robot at the uncertain position X ~ N(mean, cov) in the plane collides with a round obstacle of radius r (its own
radius included) at c when |X - c| <= r. The collision probability is the normalizer of the normal truncated to that
disk, and its gradient with respect to the planned position tells which way to move:

```python
obstacle, r = np.array([4.0, 1.0]), 1.0
cov2 = np.array([[1.0, 0.3], [0.3, 0.5]])

def log_collision(mean):
    hit = EllipsoidTruncatedMVN.create(mean, cov2, obstacle, r, pilot=0)
    return hit.log_normalizer(jax.random.key(4))[0]

mean = np.array([0.0, 0.0])
print(f"P(collision) = {np.exp(float(log_collision(mean))):.4e}")  # P(collision) = 8.2509e-04
print(jax.grad(log_collision)(mean))  # d log P / d mean: about [3.35 0.02], towards the obstacle
```

Along a planned path the uncertainty and the distance to the obstacle change from waypoint to waypoint; `vmap` over
`create` evaluates all of them at once:

```python
s = np.linspace(0.0, 1.0, 6)
path = np.stack([8 * s, np.full_like(s, 2.2)], axis=1)  # passes the obstacle at a clearance of 0.2
covs = (0.05 + 0.2 * s)[:, None, None] * np.eye(2)  # growing uncertainty
batch = jax.vmap(lambda m, c: EllipsoidTruncatedMVN.create(m, c, obstacle, r, pilot=0))(path, covs)
log_p = jax.vmap(lambda t, k: t.log_normalizer(k)[0])(batch, jax.random.split(jax.random.key(5), len(s)))
print(np.exp(np.asarray(log_p)))  # largest next to the obstacle, about 0.11
```

In three dimensions the obstacle is a ball; an ellipsoidal obstacle or safety region takes its matrix as A.

## Gradients

`log_normalizer` is differentiable with respect to `loc`, `cov`, `center`, `A` and `radius`, with the rules of
[Gradients](gradients.md): the walk order and the tilts are held fixed, `exp(log_p)` has an unbiased gradient and
`log_p` the ratio estimator. For a standard normal and a ball centered at 0, P is the noncentral chi-square
distribution function, which checks the derivative with respect to the radius:

```python
def log_p_ball(loc, radius):
    ball = EllipsoidTruncatedMVN.create(loc, np.eye(3), np.zeros(3), radius, pilot=0)
    return ball.log_normalizer(jax.random.key(6))[0]

g_loc, g_radius = jax.grad(log_p_ball, argnums=(0, 1))(np.array([1.0, 0.5, 0.0]), 1.5)
exact = 2 * 1.5 * stats.ncx2.pdf(1.5**2, 3, 1.25) / stats.ncx2.cdf(1.5**2, 3, 1.25)
print(f"{float(g_radius):.4f} (exact {exact:.4f})")  # 1.4813 (exact 1.4812)
```

Two details matter for these derivatives:

- With equal eigenvalues of R^T A R, e.g. a ball and an isotropic covariance, the eigenvectors are not differentiable,
  but P is. tiltax rotates the basis within each group of equal eigenvalues so that delta has a single nonzero entry
  there, where rotations within the group do not change P to first order, and differentiates the eigenvalues and the
  rotations between groups by first-order perturbation. The test suite checks the full covariance gradient of such a
  case against finite differences. Eigenvalues that are close but not equal to rounding are a weak spot: the
  rotation between them has a derivative of order 1 / gap, which multiplies Monte Carlo noise. In a 3-d test the
  gradient with respect to `cov` was off by 2% for a relative gap of 1e-4, by a factor of 200 for 1e-8 and useless
  for 1e-12. Gradients with respect to `loc`, `center` and `radius` do not involve the eigenvectors' derivative and
  are not affected.
- h_k has an unbounded derivative where the remaining budget vanishes, at the boundary of the ellipsoid, so the
  dominated-derivative condition behind the unbiased gradient is not automatic. Numerically the per-proposal
  derivatives stay bounded: with respect to the radius their largest value is 3.5-6 standard deviations from n = 1e4
  to 1e6 proposals (excess kurtosis near 0), with respect to the mean 12-21 (excess kurtosis 25-47, stable in n), and
  the averages converge to the exact derivatives.

**The twist's gradients.** Differentiated naively, with its draws held fixed in Y, the twist's estimator would be
biased: the indicator 1{Q <= radius^2} is piecewise constant, so the derivative of the boundary is lost (the
derivative with respect to the radius would be exactly 0). tiltax instead holds the draws fixed in
u_k = sqrt(lambda_k) Y_k / radius, where the ellipsoid is the unit ball whatever the parameters, and differentiates the
density of u under the target, N(radius u / sqrt(lambda); delta, I) times the Jacobian, over the fixed proposal. Then
the indicator does not move, and the gradients are unbiased for `exp(log_p)` and consistent for `log_p` and
`expectation`, as for the walk. The test suite checks them against finite differences of closed forms and of Imhof's
integral, for "walk", "twist" and "auto". Their noise differs from the walk's: over 20 seeds at n = 1e4, the standard
deviation of d log P / d loc was 2 to 45 times the walk's, that of d log P / d radius about 30 to 50 times smaller for
small balls (the derivative is then nearly d / radius for every draw) and 7 to 30 times larger for balls in d <= 5
that hold 30% to 90% of the mass. For gradients with respect to the location (or `cov` and `A`), pass
`proposal="walk"`; "auto" takes the twist for small balls in d >= 10.

Derivatives with respect to A in directions that change its rank (into its null space) are not captured: the
unconstrained directions stay unconstrained.

## Walk order

`ordering="greedy"` (default) visits the eigen-directions in the order of a heuristic in the spirit of Gibson, Glasbey
and Elston (1994): at each step the remaining direction most likely to satisfy its constraint, given the expected
squared radius used by the earlier ones, so loosely constrained directions come first. `ordering="search"` minimizes
the bound by transpositions, as for boxes (see [Variable order](ordering.md)), and a permutation of range(d) over the
directions numbered by decreasing eigenvalue fixes the order. The order matters much less than for boxes. With the
radial tilt active (small ellipsoids) the acceptance rates of all orders tried, including random ones, were within 3%
of each other. Where the normal density varies strongly across the ellipsoid and theta is 0 or small, they differed
by up to a factor of 1.8: the greedy order was within 20% of the search in five test problems, and better on average
than visiting the most constrained direction first.

## Notes

- The intersection of an ellipsoid with a box, and the complement of an ellipsoid (X outside it), are not covered:
  their sections are not intervals with concave half-widths.
- `backend="warp"` is not available; the walk is O(d) per proposal anyway.
- Under `jit` and `vmap` the rank of A is unknown, so all d directions are walked, with the unconstrained ones as steps
  without bounds; `num_constrained` is then d.
- `log_prob` counts points outside by no more than a relative sqrt(eps) of radius^2 as inside, so that draws on the
  boundary, after rounding, have a finite density.
