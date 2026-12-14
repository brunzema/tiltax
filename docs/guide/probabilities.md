# Probabilities and their error bars

`TruncatedMVN.log_normalizer` estimates the probability that the untruncated X ~ N(loc, cov) lies in the box,
P = P(lower <= X <= upper), which is also the normalizing constant of the truncated distribution. `mvn_box_log_prob`
does the setup and the estimate in one call, and `TruncatedMVT.log_normalizer` and `mvt_box_log_prob` do the same for
the Student-t.

```python
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from scipy import stats
from scipy.special import log_ndtr

from tiltax import TruncatedMVN, mvn_box_log_prob, normal_box_log_prob


def equicorrelated_log_p(d, a, rho=0.5):
    """Exact log P(X_i >= a for all i), unit variances and correlation rho, by a 1-d integral."""
    w = np.linspace(-40.0, 40.0, 80_001)
    log_f = stats.norm.logpdf(w) + d * log_ndtr((np.sqrt(rho) * w - a) / np.sqrt(1 - rho))
    m = log_f.max()
    return m + np.log(np.sum(np.exp(log_f - m)) * (w[1] - w[0]))
```

The helper gives exact reference values for equicorrelated problems, where `X_i = sqrt(rho) W + sqrt(1 - rho) E_i`
with independent standard normals `W` and `E_i`.

## The estimate and its error bar

```python
d = 10
cov = 0.5 * np.eye(d) + 0.5
t = TruncatedMVN.create(np.zeros(d), cov, 1.0, np.inf)

log_p, rel_err = t.log_normalizer(jax.random.key(0), n=12_000)
q = stats.t.ppf(0.975, df=11)  # 12 lattice shifts: 11 degrees of freedom
print(f"log P = {log_p:.5f} +- {q * rel_err:.5f} (95%), exact {equicorrelated_log_p(d, 1.0):.5f}")
# log P = -5.34106 +- 0.00064 (95%), exact -5.34095
```

- `log_p` is the logarithm of an unbiased estimate of P. Working in log space, it does not underflow for small P.
- `rel_err` is the estimated relative standard error of the estimate of P, which is approximately the standard error
  of `log_p`.
- By default (`qmc=True`) the `n` points come from `num_shifts=12` randomly shifted rank-1 lattices (randomized
  quasi-Monte Carlo). Each shift gives an independent unbiased estimate, and `rel_err` comes from their spread. It
  therefore has `num_shifts - 1 = 11` degrees of freedom: for a 95% interval, multiply it by the t quantile 2.20
  rather than 1.96. The error bar is itself an estimate and varies by about 20% from key to key.
- With `qmc=False` the points are iid and `rel_err` is the usual standard error of the mean of the weights.
- The same key gives the same estimate. Points per shift are `n / num_shifts`, rounded up, so at least `n` points are
  used.

`exp(t.log_bound)` is a deterministic upper bound on P (Botev's $\psi^*$). It needs no sampling, but it is not an
estimate: the gap to P is the inverse acceptance rate of `sample`.

## Choosing `n`

The error shrinks faster than for plain Monte Carlo: about like 1/n for smooth, well-tilted problems and closer to
1/sqrt(n) for hard ones. Run a small `n` first and extrapolate:

```python
for n in [1_200, 12_000, 120_000]:
    log_p, rel_err = t.log_normalizer(jax.random.key(1), n)
    print(f"n = {n:>7}: log P = {log_p:.6f}, relative error {rel_err:.1e}")
```

Here a tenfold `n` reduces the error by a factor of 4 to 6. The error also grows with the gap between P and the
bound: problems with a low acceptance rate need more points for the same accuracy, and choosing the variable order by
the bound (`ordering="search"`, see [Variable order](ordering.md)) reduces it. Each new value of `n` compiles the
estimator once.

## Tiny probabilities

The tilted proposal concentrates its points where the box has mass, so the relative accuracy does not deteriorate as
P becomes small. In 100 dimensions:

```python
d, a = 100, 3.0
cov = 0.5 * np.eye(d) + 0.5
log_p, rel_err = mvn_box_log_prob(jax.random.key(2), np.zeros(d), cov, a, np.inf, n=12_000)
print(f"log P = {log_p:.4f} (relative error {rel_err:.1e}), exact {equicorrelated_log_p(d, a):.4f}")
# log P = -23.0412 (relative error 3.6e-03), exact -23.0445
```

P is about 1e-10 here, so plain Monte Carlo would need about 1e12 samples to see a handful of points in the box.

## Comparison with Genz's method

SciPy's `multivariate_normal.cdf` implements Genz's randomized quasi-Monte Carlo method. It controls the absolute error
(`abseps=1e-5` by default), so it has no relative accuracy for probabilities far below 1e-5, and it returns no error
estimate:

```python
genz = stats.multivariate_normal.cdf(np.full(d, np.inf), np.zeros(d), cov,
                                     lower_limit=np.full(d, a))
print(f"Genz (SciPy): log P = {np.log(genz):.4f}, exact {equicorrelated_log_p(d, a):.4f}")
```

On this problem its estimates are tens of percent too low and vary from call to call, without a warning. For moderate
probabilities in low dimensions both methods work; tiltax adds a relative error bar, gradients, and batching on GPUs.

## Univariate probabilities

For a single coordinate, `normal_box_log_prob(lower, upper)` computes log P(lower < Z < upper) for Z ~ N(0, 1)
exactly, elementwise, and accurately far in the tails, where `log(ndtr(upper) - ndtr(lower))` cancels to `log(0)`:

```python
print(normal_box_log_prob(jnp.array([-1.0, 30.0]), jnp.array([1.0, 31.0])))  # [-0.382, -454.3]
```

## Probabilities close to 1

The error bar is relative to P. If P is close to 1 and the quantity of interest is the small complement 1 - P (the
probability of leaving the box), an estimate of P with a relative error of 1e-4 says little about a complement of
1e-6. Estimate the complement directly: it is a disjoint union of 2d boxes, and
`TruncatedUnion.outside(loc, cov, lower, upper).log_normalizer(key)` estimates it piece by piece, with relative
accuracy and gradients (see [Unions and failure probabilities](unions.md)).

## Densities

The density of a truncated distribution is the untruncated density divided by P inside the box (and 0 outside).
`log_prob(x, log_normalizer)` takes the estimate of log P as an argument, so that one estimate serves any number of
points:

```python
from tiltax import TruncatedMVN

t = TruncatedMVN.create(np.zeros(2), np.array([[1.0, 0.5], [0.5, 1.0]]), -1.0, np.array([1.0, np.inf]))
log_p, rel_err = t.log_normalizer(jax.random.key(0))
print(t.log_prob(np.array([[0.0, 0.0], [0.5, 2.0], [2.0, 0.0]]), log_p))  # the last point is outside: -inf
```

Every value carries the relative error of the estimate of P, which `log_normalizer` reports, and all values share it,
so ratios of densities are exact. `log_prob` is differentiable with respect to the points and to the parameters
(through `log_normalizer` as well). Every distribution in tiltax has the same method; pass the estimate
`log_normalizer(key)[0]`, not the pair.
