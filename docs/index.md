# tiltax { .tx-hidden }

![tiltax: a correlated normal distribution drawn as a grid of dots sized by its density, with a box; inside the box blue dots grow as exact draws of the normal truncated to it come in, round by round. Beside it, the name in dot-matrix letters](banner_compact_light.svg#only-light)
![tiltax: a correlated normal distribution drawn as a grid of dots sized by its density, with a box; inside the box blue dots grow as exact draws of the normal truncated to it come in, round by round. Beside it, the name in dot-matrix letters](banner_compact.svg#only-dark)

tiltax computes exact iid samples, probabilities with error bars, expectations and gradients for multivariate normal
and Student-t distributions truncated to a box `lower <= X <= upper`, under linear constraints `lower <= A X <= upper`
or order constraints, to an ellipsoid or to a union of boxes or polytopes, and for the skew-normal, scale-mixture and
mixture families built on them. It implements the minimax tilting method of
[Botev (2017)](https://doi.org/10.1111/rssb.12162) and its Student-t version
([Botev and L'Ecuyer, 2015](https://doi.org/10.1109/WSC.2015.7408180)) in [JAX](https://docs.jax.dev), with static
shapes throughout, so that everything runs under `jit`, `vmap` and `grad`, on CPUs and GPUs.

!!! note "Built with AI"
    The code, tests, benchmarks, documentation and report were written by AI models, mainly Anthropic's Claude Opus
    5.5 in Claude Code, directed by Paul Brunzema; the [report](https://github.com/brunzema/tiltax/blob/main/docs/report/tiltax.pdf) says in its "Use of AI" statement which models
    wrote and reviewed which parts. Results are checked against independent implementations and references, and the
    benchmarks can be rerun.

```python
import jax
import numpy as np
from tiltax import TruncatedMVN

jax.config.update("jax_enable_x64", True)

d = 10
loc, cov = np.zeros(d), 0.5 * np.eye(d) + 0.5  # equicorrelated, rho = 1/2
lower, upper = np.ones(d), np.full(d, np.inf)  # X_i >= 1 for all i

t = TruncatedMVN.create(loc, cov, lower, upper)        # one-off setup
x = t.sample(jax.random.key(0), 10_000)               # exact iid draws, (10000, 10)
log_p, rel_err = t.log_normalizer(jax.random.key(1))  # log P(X >= 1), relative error
mean, se = t.expectation(jax.random.key(2), lambda x: x)  # E[X], no rejection
```

```pycon
>>> x.shape
(10000, 10)
>>> print(f"P(X >= 1) = {np.exp(log_p):.3g}, relative error {rel_err:.1e}")
P(X >= 1) = 0.00479, relative error 5.0e-04
>>> print(f"acceptance rate {np.exp(log_p - t.log_bound):.2f}, E[X_1 | X >= 1] = {mean[0]:.3f} ± {se[0]:.3f}")
acceptance rate 0.76, E[X_1 | X >= 1] = 2.020 ± 0.001
```

## Which class do I need?

| Your problem | Use |
|---|---|
| Normal in a box `lower <= X <= upper` (orthants, intervals); one-off box probabilities | `TruncatedMVN`; `mvn_box_log_prob` |
| Student-t in a box | `TruncatedMVT` (`df >= 1`); `mvt_box_log_prob` |
| Normal-inverse Gaussian, generalized hyperbolic or slash in a box | `TruncatedNormalScaleMixture(mixing=...)` |
| Normal or t under linear inequalities `lower <= A X <= upper` | `LinearTruncatedMVN`, `LinearTruncatedMVT` (`reduce_constraints` first if A has more rows than columns) |
| Normal on a polytope with more rows than dimensions, where rows checked by rejection rarely pass (convexity with bounds) | `PolytopeTruncatedMVN` (exact projections, no rejection rows) |
| Monotone, isotonic or partial-order constraints `X_a <= X_b`, with bounds | `OrderTruncatedMVN` (no rejection rows: higher acceptance than linear constraints where they bind) |
| Normal in an ellipsoid or ball; small-ball and collision probabilities | `EllipsoidTruncatedMVN` |
| Normal or t outside a box or polytope (failure probabilities); unions of boxes or polytopes | `TruncatedUnion.outside`, `TruncatedUnion.create` |
| Mixture of normals or t, truncated to a box (or one box per component) | `TruncatedMixture` |
| Skew-normal or skew-t; exact probit and GP-classification posteriors | `UnifiedSkewNormal`, `UnifiedSkewT` |
| Probit, ordinal, multinomial or rank-ordered likelihoods; censored (Tobit) data; copulas | `tiltax.models`, with the classes above |
| A univariate truncated normal, also far in the tails | `truncated_normal`, `normal_box_log_prob` |
| Code written for truncated-mvn-sampler | `tiltax.compat.TruncatedMVN` |

Every class has the same methods: `create` prepares the problem once, then `sample` (exact iid draws),
`log_normalizer` (log P with an error bar), `expectation` and `weighted_sample` (no rejection), and `log_prob`.

## Features

- **Exact samples.** Accept-reject with the minimax-tilted proposal returns exact iid draws in any dimension. Rows
  that could not be filled are NaN, never approximate.
- **Probabilities with error bars.** `log_normalizer` and `mvn_box_log_prob` estimate log P(lower <= X <= upper) by
  randomized quasi-Monte Carlo, with a relative standard error from 12 independent lattice shifts. The estimate of P is
  unbiased and keeps its relative accuracy for very small probabilities.
- **Expectations without rejection.** `expectation` and `weighted_sample` use every proposal with its importance
  weight, which helps most where the acceptance rate is low.
- **Gradients.** `jax.grad` through `exp(log_p)` is an unbiased estimate of the gradient of P with respect to the
  mean, the covariance, finite bounds and the degrees of freedom; through `log_p` it is a consistent estimate of the
  gradient of log P.
- **Batches.** `jax.vmap` over `create` and over the methods prepares and samples many different problems in one call.
- **Precision.** Set up in float64, then sample in float32 with `.astype(jnp.float32)`.
- **Densities.** `log_prob(x, log_normalizer)` evaluates the truncated density from one estimate of log P.
- **Beyond the box.** `LinearTruncatedMVN` and `LinearTruncatedMVT` for linear inequality constraints (also more
  constraints than dimensions), `OrderTruncatedMVN` for monotonicity and other order constraints without rejection,
  `EllipsoidTruncatedMVN` for ellipsoids and small-ball probabilities,
  `TruncatedMVT` for the Student-t, `TruncatedNormalScaleMixture` for the normal-inverse Gaussian, generalized hyperbolic
  and slash distributions, `UnifiedSkewNormal` and `UnifiedSkewT` for the unified skew-normal and skew-t
  (skew-normal, probit posteriors), `TruncatedMixture` for truncated mixtures of normals or t (exact without the
  components' probabilities), `TruncatedUnion` for unions of boxes or polytopes and failure probabilities
  P(X outside a box or polytope) with relative accuracy, `tiltax.models` for probit, censored and copula likelihoods, `truncated_normal` for univariate
  draws far in the tails, and `tiltax.compat` as a drop-in replacement for the NumPy package
  [truncated-mvn-sampler](https://github.com/brunzema/truncated-mvn-sampler).

## Where to go next

- [Installation](installation.md): CPU, CUDA and the optional NVIDIA Warp kernel.
- [Quickstart](guide/quickstart.md): the main methods on one problem.
- The guides: [precision](guide/precision.md), [many problems at once](guide/batching.md),
  [probabilities](guide/probabilities.md), [gradients](guide/gradients.md), [variable order](guide/ordering.md),
  [linear constraints](guide/linear-constraints.md), [order constraints](guide/order-constraints.md),
  [ellipsoids](guide/ellipsoids.md),
  [expectations](guide/expectations.md), [Student-t](guide/student-t.md),
  [NIG, GH and slash](guide/scale-mixtures.md), [skew-normal and skew-t](guide/skew-normal.md),
  [mixtures](guide/mixtures.md), [unions and failure probabilities](guide/unions.md),
  [probit, censored and copula models](guide/models.md),
  [failures](guide/failures.md) and [limitations](guide/limitations.md).
- [How it works](how-it-works.md): minimax tilting on one page.
- [API reference](api.md) and [citing tiltax](citing.md).

tiltax is MIT licensed and developed at [github.com/brunzema/tiltax](https://github.com/brunzema/tiltax).
