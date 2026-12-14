# API reference

Everything below is importable from `tiltax`, except the model helpers (`tiltax.models`) and the drop-in class at the
end (`tiltax.compat`). For the class that fits a problem, see [which class do I need](index.md#which-class-do-i-need).

The classes are frozen dataclasses registered as JAX pytrees, built with their `create`. Their public attributes are
those listed in each class's docstring as such (the parameters, `log_bound`, `acceptance_rate`, `converged`, `dim`);
the other fields, such as scaled factors and tilts, are implementation details that may change before 1.0.

| Object | Purpose |
|---|---|
| [`TruncatedMVN`](#tiltax.TruncatedMVN) | normal distribution truncated to a box |
| [`TruncatedMVT`](#tiltax.TruncatedMVT) | Student-t distribution truncated to a box |
| [`TruncatedNormalScaleMixture`](#tiltax.TruncatedNormalScaleMixture) | normal scale mixtures (NIG, generalized hyperbolic, slash) truncated to a box |
| [`LinearTruncatedMVN`](#tiltax.LinearTruncatedMVN) | normal distribution under linear inequality constraints |
| [`LinearTruncatedMVT`](#tiltax.LinearTruncatedMVT) | Student-t distribution under linear inequality constraints |
| [`PolytopeTruncatedMVN`](#tiltax.PolytopeTruncatedMVN) | normal distribution on a polytope with any number of rows, without rejection |
| [`OrderTruncatedMVN`](#tiltax.OrderTruncatedMVN) | normal distribution under bounds and order constraints, without rejection |
| [`EllipsoidTruncatedMVN`](#tiltax.EllipsoidTruncatedMVN) | normal distribution truncated to an ellipsoid; small-ball probabilities |
| [`UnifiedSkewNormal`](#tiltax.UnifiedSkewNormal), [`UnifiedSkewT`](#tiltax.UnifiedSkewT) | unified skew-normal and skew-t distributions, optionally truncated to a box |
| [`TruncatedMixture`](#tiltax.TruncatedMixture) | mixture of normal or Student-t distributions, each truncated to a box |
| [`TruncatedUnion`](#tiltax.TruncatedUnion) | normal or Student-t distribution truncated to a union of boxes or polytopes, e.g. the complement of a box or polytope |
| [`tiltax.models`](#tiltax.models) | probit, ordinal, multinomial and rank-ordered probit, censoring and copula helpers |
| [`mvn_box_log_prob`](#tiltax.mvn_box_log_prob), [`mvt_box_log_prob`](#tiltax.mvt_box_log_prob) | box probabilities in one call |
| [`normal_box_log_prob`](#tiltax.normal_box_log_prob), [`truncated_normal`](#tiltax.truncated_normal) | univariate building blocks |
| [`reduce_constraints`](#tiltax.reduce_constraints) | removes implied linear constraints |
| [`compat.TruncatedMVN`](#tiltax.compat.TruncatedMVN) | drop-in replacement for truncated-mvn-sampler |

## Distributions

::: tiltax.TruncatedMVN
    options:
      members: [create, sample, log_normalizer, log_prob, expectation, weighted_sample, astype, dim]

::: tiltax.TruncatedMVT
    options:
      members: [create, sample, log_normalizer, log_prob, expectation, weighted_sample, astype, dim]

::: tiltax.TruncatedNormalScaleMixture
    options:
      members: [create, sample, log_normalizer, log_prob, expectation, weighted_sample, astype, dim]

::: tiltax.LinearTruncatedMVN
    options:
      members: [create, select_rows, sample, log_normalizer, log_prob, expectation, weighted_sample, astype, dim]

::: tiltax.LinearTruncatedMVT
    options:
      members: [create, select_rows, sample, log_normalizer, log_prob, expectation, weighted_sample, astype, dim, df]

::: tiltax.PolytopeTruncatedMVN
    options:
      members: [create, default_basis, sample, log_normalizer, log_prob, expectation, weighted_sample, astype, dim]

::: tiltax.OrderTruncatedMVN
    options:
      members: [create, sample, log_normalizer, log_prob, expectation, weighted_sample, astype, dim]

::: tiltax.EllipsoidTruncatedMVN
    options:
      members: [create, sample, log_normalizer, log_prob, expectation, weighted_sample, astype, quadratic_form, dim]

::: tiltax.UnifiedSkewNormal
    options:
      members: [create, sample, log_normalizer, log_prob, expectation, weighted_sample, astype, dim, num_latent,
                log_bound, acceptance_rate, converged]

::: tiltax.UnifiedSkewT
    options:
      members: [create, sample, log_normalizer, log_prob, expectation, weighted_sample, astype, dim, num_latent, df,
                log_bound, acceptance_rate, converged]

::: tiltax.TruncatedMixture
    options:
      members: [create, sample, log_normalizer, log_prob, expectation, weighted_sample, astype, dim, num_components,
                proposal_probs, log_bound, acceptance_rate, converged]

::: tiltax.TruncatedUnion
    options:
      members: [create, outside, sample, log_normalizer, log_prob, expectation, weighted_sample, astype, dim,
                num_components, proposal_probs, log_bound, acceptance_rate, converged]

## Errors

::: tiltax.NotPositiveDefiniteError

## Models

::: tiltax.models

## Probabilities

::: tiltax.mvn_box_log_prob

::: tiltax.mvt_box_log_prob

## Univariate functions

::: tiltax.normal_box_log_prob

::: tiltax.truncated_normal

## Constraints

::: tiltax.reduce_constraints

## Compatibility

::: tiltax.compat.TruncatedMVN
    options:
      merge_init_into_class: true
