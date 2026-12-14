# Limitations

## The acceptance-rate wall

An exact draw costs $1/\alpha$ proposals on average, where $\alpha = P\, e^{-\psi^*}$ is the acceptance rate. For most
box problems $\alpha$ is moderate, but it can become astronomically small, for example for dense convexity or
monotonicity constraints on fine grids ($\alpha$ below $10^{-13}$ has been observed). GPUs, batching and
`ordering="search"` move this wall but do not remove it; beyond it, only Markov chain Monte Carlo or approximations
remain for samples. `expectation` still works as long as the importance weights are not too uneven (check
`info["effective_sample_size"]`), and the probability estimate remains unbiased, with an error that grows as $\alpha$
falls.

## What the probability estimator controls

The relative error of P is controlled, not that of a small complement 1 - P: for the probability of leaving a box
that holds almost all of the mass, use `TruncatedUnion.outside` (see [Unions](unions.md)), which estimates it with
relative accuracy. The error bar has 11 degrees of freedom (12 lattice
shifts) and is itself uncertain by about 20%. Two cases where it is less reliable came up in the stress checks
(`benchmarks/checks/stress_*.py`):

- In two dimensions with strong correlation (0.97 in the measured case), lattice errors have heavier tails than the
  t distribution with 11 degrees of freedom: the error bar is right on average, but errors beyond 3 error bars occurred
  in 8% of runs instead of 1%. Pass `qmc=False` (iid points, calibrated there) when single runs must be trustworthy.
- When P is extremely close to 1, the weights' rare shortfalls dominate, and the error bar of P can be far too small:
  for a ball in d = 8 with 1 - P = 1e-9, the error was 9e-10 against a reported 4e-11. For boxes, estimate the
  complement instead, with `TruncatedUnion.outside`.

## Static shapes and compilation

- `n`, `batch_size`, `max_rounds`, `num_shifts`, `qmc`, `backend` and the function passed to `expectation` are static:
  each new value compiles the method again. Reuse a few sample sizes, and pass the same function object to
  `expectation`.
- `sample` keeps all `n` draws and a round of proposals in device memory; a round holds at most 2^27 / d proposals.
- Under `vmap`, a batch of problems runs until its slowest problem has its `n` draws, and the round size is static
  (pass `batch_size` for batches with low acceptance rates). Memory grows with the batch size times `n`; see
  [Many problems at once](batching.md#memory).

## Dense covariance matrices

The setup factorizes a dense `(d, d)` matrix (O(d^3)) and solves a Newton system of size 2(d - 1); each proposal
costs O(d^2). There is no support for sparse, banded or Kronecker-structured covariances; the reordering of the
variables would destroy such structure in any case.

## Linear constraints

With more constraints than dimensions, or linearly dependent rows, the rows beyond a tilted basis are checked by
rejection. Rows that are linearly dependent under cov to rounding count as dependent (a variance given the earlier rows
below the square root of the precision, relative to their own): tilting on nearly parallel rows would square their
condition in the factorization. Choosing the basis needs concrete arrays: compute it once with
`LinearTruncatedMVN.select_rows` and pass `rows=` to `create` under `jit` or `vmap`. `sample` then runs its rejection
loop on the host (outside of `jit`), and results that involve the rows checked by rejection are not differentiable.

## Polytopes

`PolytopeTruncatedMVN` computes its projections on the host, once per problem (the elimination can grow exponentially
with the dimension, see `max_rows`), and its first compilation for a new shape of pieces can take tens of seconds. The basis is exact whatever its scale (`create` rescales its rows), but nearly parallel
rows lose accuracy: `create` warns when a Cholesky pivot of their correlation under cov is below the square root of the
precision, and raises when it is below the precision itself.

## Gradients

Reverse-mode gradients of `log_normalizer` and `expectation` keep the walk's intermediate values for every point and
step, about 8 n d^2 bytes for n points in d dimensions (16 GB at d = 60, n = 200 000): on a GPU, differentiate with
fewer points (n of 1e4 to 1e5 is usually plenty for a gradient) or average gradients over several keys.

Samples are not differentiable; gradients of expectations go through `expectation` or `weighted_sample`. The gradient
of `log_p` is a consistent ratio estimate with a bias of order 1/n, not an unbiased one.

## Student-t

`TruncatedMVT` and `LinearTruncatedMVT` require `df >= 1` (a smaller `df` raises outside of tracing and gives NaN
under it) and do not support `backend="warp"`. In float32, sampling them needs `df` below about 1e10: the radial draw
is the sum of a mode near sqrt(df) and a deviation of order 1, which float32 cannot hold beyond that (at such `df` the
t differs from the normal by about 1/df).

## Densities

`log_prob` needs an estimate of log P, and every density value inherits its relative error. For the unified
skew-normal with m > 1 selection variables, each density value also needs an m-dimensional normal probability,
estimated per point with a tilting setup per point. A singular covariance, which `create` accepts, has no density.

## Mixtures and unions

`TruncatedMixture` and `TruncatedUnion` size each piece's proposals per round by its share of the proposal, rounded up
to a power of 4: for `TruncatedUnion.outside` of a 50-dimensional box (K = 100 pieces) whose mass lies mostly in one
piece, sampling takes about 3 times as long as sampling that piece alone. Under `jit` the shares are unknown, and every
piece draws a full round of proposals (K times the work). Probabilities are not affected (each piece gets its own n
points, so a call costs K times that of one piece). `weighted_sample` stratifies its proposals over the pieces, and
overlapping boxes make probabilities, expectations and weights non-differentiable.

## Order constraints

The setup differentiates psi by autodiff; its Hessian keeps memory of order d^3 (a peak of 0.27 GB at d = 196 and
0.93 GB at d = 300 on a GPU, for a monotone chain), and `ordering="search"` runs about 1000 setups (seconds for a 7 x 7 grid, minutes for 10 x 10). The gain over
`LinearTruncatedMVN` depends on how often its rows checked by rejection fail: two to three orders of magnitude when
the constraints bind (a mean that violates them, prior-like variances), a factor of 1.2 to 4 when they rarely do. The acceptance rate still falls with the
dimension, roughly exponentially on dense grids.

## Scale mixtures and ellipsoids

`TruncatedNormalScaleMixture` certifies its bound only in the parameter ranges of its docstring (variance-gamma and Laplace
mixing are excluded), and for the NIG and generalized hyperbolic laws its acceptance rate falls roughly like a^(-1/2)
as the box moves a scale units into the tail (the t and the slash level off). `EllipsoidTruncatedMVN` gradients with
respect to `cov` and `A` are unreliable when two eigenvalues of the quadratic form in whitened coordinates are close
but not equal (a relative gap below about 1e-4). Where its saddle-point solve fails (tiny ellipsoids far from the
mean, the tiniest balls in low dimension), the setup uses the bound of the exponential twist instead, which holds for
every tilt, so sampling stays exact at about the twist's acceptance rate. Draws are computed as center + offset, so an
ellipsoid whose radius is within a few thousand units of rounding of its center's coordinates (r below about 1e-12 for a
center at distance 1 in float64, 1e-4 in float32) has draws just outside it, from the rounding of X itself: 8 of 5000
draws exceeded r^2 by up to 3e-4 relative at r = 1e-13 in d = 50. Move the origin to the center (pass center 0 and
shift loc) for such ellipsoids. For the
probability alone, the exponential twist of Glasserman, Heidelberger and Shahabuddin (2000) is the cheaper estimator
at equal time in d >= 10 (see the report); tiltax adds calibrated error bars, gradients, `vmap` and exact
samples.

## CPUs

On a single CPU core, the branch-free inverse CDF does more arithmetic per draw than the rejection steps of CPU
implementations, which can therefore be faster there (for example Julia's TruncatedMVN.jl). The design pays off on
accelerators and for batches of problems.

## The Warp backend

`backend="warp"` is experimental: float32 only, the truncated normal only, and without gradients.
