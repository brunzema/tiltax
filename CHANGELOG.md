# Changelog

All notable changes to tiltax. The project follows [semantic versioning](https://semver.org); before 1.0, minor
versions may change the API, and such changes are listed here.

## 0.1.0 (2026-12-14)

First public release.

### Distributions and functions
- `TruncatedMVN`: N(loc, cov) truncated to a box, prepared once by `create` (variable order, Cholesky factor, tilting
  parameter by a warm-started Newton solve). `sample` draws exact iid samples, `log_normalizer` estimates
  log P(lower <= X <= upper) with a relative error from randomly shifted lattices, `expectation` and
  `weighted_sample` give importance-weighted estimates without accept-reject, and `astype` prepares in float64 and
  samples in float32. Everything has static shapes and runs under `jit`, `vmap` and `grad`, on CPUs and GPUs.
- `TruncatedMVT`: the truncated multivariate Student-t of Botev and L'Ecuyer (2015), with the same methods and
  gradients also with respect to the degrees of freedom.
- `LinearTruncatedMVN`: N(loc, cov) under linear constraints lower <= A x <= upper, also with more rows than dimensions
  or linearly dependent rows (checked by rejection); `reduce_constraints` removes rows that the others imply.
- `mvn_box_log_prob`, `mvt_box_log_prob`: one-call probabilities; `normal_box_log_prob`, `truncated_normal`: exact
  univariate building blocks that stay accurate far in the tails.
- `LinearTruncatedMVT`: the Student-t under linear constraints. Y = A X is a box-truncated t with the same degrees of
  freedom, and X given Y is a t with df + m degrees of freedom and a scale that depends on Y, drawn exactly.
- `UnifiedSkewNormal`: the unified skew-normal SUN(loc, cov, Delta, gamma, Gamma) of Arellano-Valle and Azzalini
  (2006), optionally truncated to a box, as a normal under linear constraints in m + d dimensions. It covers the
  skew-normal and the exact posteriors of probit regression and GP classification (Durante, 2019).
- `TruncatedMixture`: mixtures of normal or Student-t distributions truncated to a box, sampled exactly by
  composition-rejection: components are proposed with probabilities proportional to w_k exp(psi*_k), so the
  components' probabilities are never needed; `log_normalizer` and `expectation` combine the components' estimates.
- `log_prob(x, log_normalizer)` for every distribution: the truncated log density from one estimate of log P.
- `TruncatedMixture` takes one box per component, too.
- `TruncatedUnion`: a normal or Student-t truncated to a union of boxes or polytopes (with at most d rows, as boxes
  in a linear frame of their own; with more, normal only, as `PolytopeTruncatedMVN` pieces), by composition-rejection
  with the Karp-Luby weight 1 / N(x) for overlapping pieces; `TruncatedUnion.outside` splits the complement of a box
  or polytope into disjoint pieces, so the probability of leaving it has relative accuracy (and gradients) where
  1 - P(box) has none.
- `PolytopeTruncatedMVN`: the normal on a polytope lower <= A x <= upper with any number of rows, sampled exactly
  without rows checked by rejection: the walk draws each coordinate of a chosen basis from the section of the
  projection of the polytope (Fourier-Motzkin elimination with redundancy removal on the host, a maximum and a minimum
  of affine pieces), and the bound is the saddle point of psi with log-sum-exp-smoothed endpoints. On convexity with
  bounds it lifts acceptance rates from 2e-51 (`LinearTruncatedMVN`) to 0.02 at d = 100. `basis="auto"` (and
  `PolytopeTruncatedMVN.auto_basis` for jit/vmap/grad) also runs the setup in the rows along which the normal is most
  concentrated and keeps the basis with the smaller bound, which ranks bases exactly by acceptance rate; on convexity
  with bounds that is 5e-7 (default basis) against 0.018 at d = 100, for about twice the setup time. Requires SciPy
  (already a dependency of JAX), now a declared dependency.
- `OrderTruncatedMVN`: the normal under bounds and order relations x_a <= x_b (monotone vectors, monotonicity in several
  inputs, partial orders), sampled exactly without rows checked by rejection: with the bounds propagated along the
  order, every coordinate's interval given the earlier ones is never empty, and the bound is the saddle point of psi
  with log-sum-exp-smoothed endpoints. Up to three orders of magnitude higher acceptance rates than `LinearTruncatedMVN`
  where the constraints bind, 1.2 to 4 times where they are mild.
- `TruncatedNormalScaleMixture`: normal scale mixtures X = loc + Z / S truncated to a box, by the radial tilt of the
  Student-t generalized to generalized-hyperbolic mixing (NIG, GH; with the parameter ranges where the bound is
  certified) and to the slash distribution; variance-gamma and Laplace mixing are excluded, as no bounded tilt exists
  for boxes around the location.
- `EllipsoidTruncatedMVN`: the normal truncated to an ellipsoid (X - center)^T A (X - center) <= radius^2, by a walk
  over the eigen-directions of the quadratic form with endpoints from the remaining radius, combined with the
  exponential twist of the quadratic form (Glasserman et al., 2000) that keeps small balls efficient in high
  dimensions; P(Q <= r^2) with relative accuracy. `create(proposal=...)` also offers the plain exponential twist as
  the proposal ("twist": untruncated twisted normal draws, accepted by the Chernoff bound, several times cheaper per
  draw), and by default ("auto", `twist_slack=0.1`) uses it where its acceptance rate is within 10% of the walk's
  (small ellipsoids in d >= 10); the choice is static outside of tracing and per problem at run time under `jit` and
  `vmap`. The twist's estimators are differentiated with the draws held fixed where the ellipsoid is the unit ball, so
  its gradients are unbiased too (the naive pathwise derivative of its indicator would miss the boundary term).
- `UnifiedSkewT`: the unified skew-t (Arellano-Valle and Genton, 2010), with the skew-t of Azzalini and Capitanio.
- `tiltax.models`: constraint builders for multivariate, ordinal, multinomial and rank-ordered probit, conditioning
  and censored (Tobit) likelihoods for the normal and the t, and Gaussian-copula and log-normal bounds.
- `ordering=` in `create`: `"greedy"` (Gibson, Glasbey and Elston 1994), `"search"` (a parallel local search over
  orders that minimizes the bound psi*, which raises the acceptance rate by the same factor), or any permutation.
- `backend="warp"`: optional NVIDIA Warp kernels for the proposal walk, in float32 and float64, with the uniforms
  drawn inside the kernel and one launch for a whole batch under `vmap`.
- A faster setup on GPUs, with the same results to rounding: with Warp installed, the reordered Cholesky factorization
  runs as one Warp kernel per 32 steps (one CUDA block per problem, also under `vmap`) instead of about ten XLA
  launches per step, with a closed-form tangent (three triangular solves instead of the d steps forward and back
  under `grad`), and the pilot walks with the Warp kernel. Everywhere, the JAX factorization no longer permutes the
  covariance at every step (3.7x faster at d = 300 and 8x at d = 1000 on a CPU), the Newton steps of the tilting
  problem solve the Schur complement of the Jacobian's diagonal block from d = 100 (a Cholesky factorization of half
  the size; the LU of the indefinite Jacobian stalled on an AR(1) orthant in time order at d = 500), the line search
  shares the Newton loop, and the input checks run on the device. `create` in float64 on an H100: 9.9 to 3.6 ms at
  d = 100 and 128 to 22 ms at d = 1000 (`benchmarks/speed/ablation_setup.py`).
- `devices=` in `sample` and `log_normalizer` (the truncated normal and t, scale mixtures, polytopes, order
  constraints, ellipsoids): the work split over several GPUs with `shard_map`. Each device draws n / D exact samples
  with a key of its own, and the estimator splits every lattice into D ranges of points, so its shifts and error bar
  are those of one device.
- `tiltax.compat.TruncatedMVN`: a drop-in replacement for the NumPy package truncated-mvn-sampler.

### Behavior worth knowing
- One interface for every class: `create`, then `sample`, `log_normalizer`, `expectation`, `weighted_sample`,
  `log_prob` and `astype`, with the same keywords (`backend`, `qmc`, `num_shifts`, `return_info`) and attributes
  (`dim`, `log_bound`, `acceptance_rate`, `converged`) and one repr format. For mixtures and unions, `weighted_sample`
  stratifies the proposals over the pieces, and `log_normalizer` and `expectation` take `n` points per piece. The
  dataclass constructors take the prepared fields by keyword only; a positional call raises and points to `create`.
- Failures are explicit. A covariance that is not positive definite at the working precision raises
  `NotPositiveDefiniteError` (a `ValueError`) outside of tracing and gives NaN results under `jit`/`vmap` (singular
  covariances, also with zero variances, are accepted when their pivots vanish within rounding); so do the other
  invalid parameters (NaN, `lower >= upper`, a negative radius or mixing parameter). If the tilting problem does not
  converge, `sample` returns NaN (probabilities and expectations remain valid); rows that could not be filled with
  accepted draws within `max_rounds` are NaN. `sample(..., return_info=True)` reports accepted rows, rounds, the
  observed acceptance rate and proposals above the accept-reject bound. Warnings point at the caller's line, and an
  unknown `backend` raises `ValueError`, a known one that a class does not support `NotImplementedError`.
- Gradients: through `exp(log_p)` the gradient is an unbiased estimate of grad P (the variable order and the tilt are
  held fixed); through `log_p` it is a consistent ratio estimate. Samples are not differentiable.
- Very narrow intervals (below eps^(1/3) standard deviations) are sampled by a midpoint linearization of the log
  density, which keeps float32 draws from being quantized.
- Nearly dependent constraints are handled, not tilted on: `LinearTruncatedMVN` (also with m <= d) and the default
  basis of `PolytopeTruncatedMVN` count a row as dependent when its variance given the earlier rows is below the square
  root of the precision, relative to its own, and check it by rejection. `PolytopeTruncatedMVN` rescales the rows of
  its basis to unit variance (with concrete `cov`), and warns or raises for nearly parallel basis rows.
- `PolytopeTruncatedMVN` pads its pieces to 8, 12, 16, 24, 32, ... per endpoint. Their number is a static shape and
  varies with loc and cov through the default basis, so that a refit with new data recompiled the setup and the
  methods (about 5 s on a CPU); now refits with similar numbers reuse them (convex GP regression refitted 11 times at
  d = 30: 8 compilations instead of 51, 18 s instead of 70 s). The padding changes no result beyond rounding and costs
  at most about 10% of the walk's time at d = 60.
- A float64 walk on an even number of at least 2^18 proposals takes one more and drops it: XLA runs the walk's
  elementwise kernel with several elements per thread when its size is a multiple of 2 or 4, which is about 2x slower
  in float64 on an H100. Float64 sampling at d = 10 and 100 with n >= 3e5 is about twice as fast as before; the draws
  are unchanged.
- `EllipsoidTruncatedMVN` falls back to the Chernoff bound of the exponential twist where its saddle-point solve fails
  or gives a looser bound, so its setup converges and samples on tiny ellipsoids far from the mean.
- `EllipsoidTruncatedMVN` with `proposal="twist"` (and "auto" where it picks the twist): `weighted_sample` returns
  proposals outside the ellipsoid with log weight -inf; probability estimates at equal n are less accurate than the
  walk's except for small ellipsoids in higher dimensions, and for P near 1 the twist is naive Monte Carlo. Pass
  `proposal="walk"` for the most accurate estimates and for gradients with respect to the location.
- Adversarial stress checks (`benchmarks/checks/stress_*.py`, results in `benchmarks/results/stress_*.json`) compare
  every class with naive rejection, closed forms and quadrature on random and extreme problems; the defects they found
  have regression tests in `tests/test_regressions.py`.

### Compared with truncated-mvn-sampler (the NumPy implementation it replaces)
- Univariate draws are exact inverse CDFs in log space instead of rejection loops, so a proposal is a fixed function of
  its uniforms (static shapes, quasi-Monte Carlo, gradients).
