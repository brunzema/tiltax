# Many problems at once

A prepared problem is a JAX pytree, and `create` has static shapes, so `jax.vmap` prepares a whole batch of different
problems (different means, covariances, bounds or degrees of freedom of the same dimension) in one call. The methods
are then called under `vmap` as well.

## The pattern

```python
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from tiltax import TruncatedMVN

# Three problems in d = 2 with different means and bounds and a shared covariance.
locs = jnp.array([[0.0, 0.0], [1.0, -1.0], [0.5, 0.5]])
cov = jnp.array([[1.0, 0.8], [0.8, 1.0]])
lowers = jnp.array([[0.0, 0.0], [-1.0, 0.0], [1.0, 1.0]])
uppers = jnp.full((3, 2), jnp.inf)

batch = jax.vmap(TruncatedMVN.create, in_axes=(0, None, 0, 0))(locs, cov, lowers, uppers)
print(batch.log_bound.shape)  # (3,): every field has a leading batch axis

keys = jax.random.split(jax.random.key(0), 3)
x = jax.vmap(lambda t, k: t.sample(k, 500))(batch, keys)                   # (3, 500, 2)
log_p, rel_err = jax.vmap(lambda t, k: t.log_normalizer(k, 1200))(batch, keys)  # (3,), (3,)
print(x.shape, log_p.shape)
```

- `in_axes` shares arguments across the batch (here the covariance). Keyword arguments such as `pilot` or `ordering`
  go into a closure: `jax.vmap(lambda m: TruncatedMVN.create(m, cov, lo, up, pilot=0))(locs)`.
- Calling a method on the batch directly, as in `batch.sample(key, n)`, raises a `ValueError` that points to `vmap`.
- Each problem gets its own key. `n` and the other options are shared and static.
- Wrap the calls in `jax.jit` to compile them once and reuse them for new data of the same shapes.
- Prefer `vmap` over `create` to stacking problems created one by one: some classes carry static fields that are
  part of their tree structure (`narrow` of `TruncatedMVN`, whether its walk needs the inverse CDF's narrow-interval
  branches; `num_constrained` of `EllipsoidTruncatedMVN`; `mixing` of `TruncatedNormalScaleMixture`; `overlapping`
  of `TruncatedUnion`), and problems with different values cannot be stacked. For `TruncatedMVN`, setting the flag on
  all works: `dataclasses.replace(t, narrow=True)`.

## Example: liability-threshold models in genetics

Under the liability-threshold model, a person has a disease once a latent liability `l = g + e` exceeds a threshold;
`g ~ N(0, h2)` is the genetic part and `e ~ N(0, 1 - h2)` the environment. Within a family, liabilities are correlated
through the coefficients of relationship `r_ij` (1/2 between parents and children and between siblings, 0 between the
parents): `Cov(l_i, l_j) = h2 r_ij`. LT-FH (Hujoel et al., 2020, *Nature Genetics*) and LT-FH++ (Pedersen et al.,
2022, *American Journal of Human Genetics*) replace a genotyped person's case-control status by the posterior mean
genetic liability `E[g | statuses of the person and the family]`, which increases the power of association studies.
Each status is a one-sided bound on a liability, and LT-FH++ makes the thresholds depend on age, so every family is a
different truncated normal problem: a natural batch.

The family here is a proband, two parents and up to two siblings. The vector `(g_o, l_o, l_mother, l_father, l_sib1,
l_sib2)` is jointly normal, and only the liabilities are constrained.

```python
from scipy.stats import norm

h2 = 0.5
R = np.array([[1.0, 0.5, 0.5, 0.5, 0.5],   # proband, mother, father, sibling 1, sibling 2
              [0.5, 1.0, 0.0, 0.5, 0.5],
              [0.5, 0.0, 1.0, 0.5, 0.5],
              [0.5, 0.5, 0.5, 1.0, 0.5],
              [0.5, 0.5, 0.5, 0.5, 1.0]])
cov = np.zeros((6, 6))
cov[0, 0] = h2                              # Var(g_o)
cov[0, 1:] = cov[1:, 0] = h2 * R[0]         # Cov(g_o, l_j)
cov[1:, 1:] = h2 * R + (1 - h2) * np.eye(5)

# A simulated cohort: ages, liabilities from the model, and the statuses they imply.
rng = np.random.default_rng(0)
B = 2000
age_o = rng.uniform(20, 60, B)
age = np.stack([age_o, age_o + rng.uniform(20, 35, B), age_o + rng.uniform(20, 35, B),
                age_o + rng.uniform(-5, 5, B), age_o + rng.uniform(-5, 5, B)], axis=1)
incidence = 0.08 / (1 + np.exp(-(age - 60) / 8))  # cumulative incidence by age
threshold = norm.ppf(1 - incidence)
z = rng.multivariate_normal(np.zeros(6), cov, size=B)  # the simulated truth (g_o, liabilities)
case = z[:, 1:] >= threshold

# Bounds: cases above their threshold, controls below; g_o and missing siblings are unbounded.
num_siblings = rng.integers(0, 3, B)
observed = np.c_[np.ones((B, 3), bool), num_siblings[:, None] > np.arange(2)]
lower = np.c_[np.full(B, -np.inf), np.where(observed & case, threshold, -np.inf)]
upper = np.c_[np.full(B, np.inf), np.where(observed & ~case, threshold, np.inf)]
```

Missing relatives are handled by infinite bounds: an unconstrained coordinate leaves the distribution of the others
unchanged, so all families share the static dimension 6. Now prepare all 2000 problems and estimate the posterior
mean of `g_o` for each, with an error bar:

```python
create = jax.jit(jax.vmap(lambda lo, up: TruncatedMVN.create(np.zeros(6), cov, lo, up, pilot=0)))
batch = create(lower, upper)
print(bool(batch.converged.all()))  # True

def genetic_liability(x):
    return x[0]

posterior_mean = jax.jit(jax.vmap(lambda t, k: t.expectation(k, genetic_liability, 1200)))
estimate, stderr = posterior_mean(batch, jax.random.split(jax.random.key(1), B))
print(estimate.shape, float(stderr.max()))  # (2000,) and a largest standard error of about 0.005
```

Since the cohort was simulated from the model, the estimates can be checked against the simulated genetic
liabilities: for posterior means, the regression of the truth on the estimate has slope 1.

```python
slope = np.cov(z[:, 0], estimate)[0, 1] / np.var(estimate, ddof=1)
correlation = np.corrcoef(z[:, 0], estimate)[0, 1]
print(f"slope {slope:.2f}, correlation {correlation:.2f}")  # slope 1.03, correlation 0.31
```

`pilot=0` skips the pilot run that estimates `acceptance_rate`, which only sizes the rounds of `sample` outside of
`vmap` (see below). The probabilities of the observed family statuses, `jax.vmap(lambda t, k: t.log_normalizer(k,
n))`, are the likelihoods of the model, for example to estimate `h2`.

## Sampling under `vmap`

`sample` draws proposals in rounds until `n` are accepted. Outside of `vmap` the round size adapts to the pilot
estimate of the acceptance rate; under `vmap` (or `jit`) it must be static and defaults to `n`. Two consequences:

- All problems of the batch run as many rounds as the slowest one needs.
- For low acceptance rates, pass a larger `batch_size` so that fewer rounds are needed, and `return_info=True` to see
  the outcome per problem:

```python
x, info = jax.vmap(lambda t, k: t.sample(k, 200, batch_size=400, return_info=True))(
    batch, jax.random.split(jax.random.key(2), B))
print(x.shape, int(info["num_accepted"].min()), int(info["rounds"].max()))  # (2000, 200, 6) 200 1
```

Rows that were not filled within `max_rounds` (default 1000) are NaN; under `vmap` there is no warning, so check
`info["num_accepted"]` (see [Failures and NaN](failures.md)).

## Memory

Under `vmap`, the work of all problems happens at once: sampling holds a round of proposals and the `n` output rows
for every problem, and the estimators process their points in chunks of at most 2^24 uniforms per problem. For large
batches times large `n`, process the batch in slices with `jax.lax.map`, which runs `vmap` over `batch_size` problems
at a time:

```python
def log_prob(args):
    t, key = args
    return t.log_normalizer(key, 1200)

keys = jax.random.split(jax.random.key(3), B)
log_p, rel_err = jax.jit(lambda b, k: jax.lax.map(log_prob, (b, k), batch_size=500))(batch, keys)
print(log_p.shape)  # (2000,)
```

## Batches of keys

`vmap` over keys alone gives independent repetitions of one problem, for example to check an error bar empirically:

```python
t = TruncatedMVN.create(np.zeros(6), cov, lower[0], upper[0])
keys = jax.random.split(jax.random.key(4), 50)
log_ps, errs = jax.vmap(lambda k: t.log_normalizer(k, 1200))(keys)
print(f"spread {float(jnp.std(log_ps)):.1e}, reported {float(jnp.mean(errs)):.1e}")
```

## Several GPUs

Exact draws are iid and the points of the estimator independent, so `sample` and `log_normalizer` split their work
over the GPUs of a machine with `devices=`:

```python
devices = jax.devices()  # e.g. the four GPUs of a node; here whatever JAX finds
x = t.sample(jax.random.key(5), 4000, devices=devices)
log_p, rel_err = t.log_normalizer(jax.random.key(6), 12_000, devices=devices)
print(x.shape, x.sharding.device_set == set(devices))  # (4000, 6) True
```

- `sample`: each of the D devices runs the sampler for n / D draws with its own key, `jax.random.split(key, D)[i]`,
  so every share is exact; the result is sharded over the devices along its first axis, where later computations
  can use it in place (`np.asarray(x)` gathers it). `n` must be a multiple of D, and the draws depend on the key and
  on D, not on which devices. `batch_size` and `max_rounds` hold per device, and `info` counts over all of them.
- `log_normalizer`: every lattice is cut into D consecutive ranges of points, one per device, so the shifts, the
  points, the estimate and its error bar are those of one device (exactly so when n is a multiple of D times
  `num_shifts`, up to 2^24 / d points per shift; otherwise a lattice may get more points, as it is rounded up to D
  ranges of whole chunks).
- Both work under `jit` and `vmap`, with `devices` static. Called on a problem that lives on one device, they copy
  it to the others each time; place it on all of them once to avoid that:
  `t = jax.device_put(t, NamedSharding(Mesh(np.array(devices), ("devices",)), PartitionSpec()))`.
- On the four H100s of a node (`benchmarks/speed/multi_gpu.py`, the orthant problem), calls that keep one GPU busy
  for about a second or more run 3.3-3.9x faster on four GPUs, and four GPUs hold four times the draws of
  one; calls of a few milliseconds gain little. `backend="warp"` works for `sample`; for `log_normalizer` on several
  devices it is refused above the fused walk's dimensions (d > 192 in float32, 128 in float64), where it crashed.
- Memory: if one device runs out of memory, the others wait forever in the collective at the end of the call, so the
  call hangs instead of raising; stay below what fits. And a device fits fewer draws through `devices` than a call
  without it in some configurations, for a reason not yet known. The largest n / D that fit on one H100 (with 95% of
  its memory for JAX) were 2e8 draws at d = 10 and 2e7 at d = 100 in float32 (as without `devices`), 1e8 and 1e7 in
  float64 with `backend="jax"` (2e8 and 2e7 without; with Warp, 2e8 and 2e7), and at d = 1000 2.5e6 in float32
  (5e6 failed, which fits without `devices`; with Warp 1e6 fit and 5e6 failed) and 2e6 in float64 (as without).
- The classes built on the truncated normal's engine take `devices`: `TruncatedMVN`, `TruncatedMVT`,
  `TruncatedNormalScaleMixture`, `PolytopeTruncatedMVN`, `OrderTruncatedMVN` and `EllipsoidTruncatedMVN`.

## References

- Hujoel, M. L. A., Gazal, S., Loh, P.-R., Patterson, N. and Price, A. L. (2020). Liability threshold modeling of
  case-control status and family history of disease increases association power. *Nature Genetics*, 52, 541-547.
  [doi:10.1038/s41588-020-0613-6](https://doi.org/10.1038/s41588-020-0613-6)
- Pedersen, E. M. et al. (2022). Accounting for age of onset and family history improves power in genome-wide
  association studies. *The American Journal of Human Genetics*, 109(3), 417-432.
  [doi:10.1016/j.ajhg.2022.01.009](https://doi.org/10.1016/j.ajhg.2022.01.009)

## Pass arrays as arguments under `jit`

Under `jax.jit`, pass the problem's arrays (covariance, bounds) as arguments of the jitted function rather than closing
over them. XLA constant-folds a setup whose inputs are compile-time constants: compiling a `TruncatedUnion` of 252 boxes
took 110 s with the arrays closed over and 2.6 s with them passed as arguments, for the same results and the same time
per call.

```python
@jax.jit  # the arrays are arguments, not constants of the compiled function
def log_p(key, weights, locs, covs, lowers, uppers):
    return TruncatedUnion.create(weights, locs, covs, lowers, uppers).log_normalizer(key, 4096)
```
