# Examples

End-to-end tasks solved with tiltax, one standalone script each. They depend only on tiltax (with NumPy, JAX and
SciPy, which it installs) and run in about 5 to 35 seconds on a laptop CPU, mostly compilation. Each prints its
results; `--plot` also saves a figure next to the script (needs matplotlib). The guide pages in
[`docs/guide/`](../docs/guide) cover each class on its own. Everything that produces a number in the report or the
README lives in [`benchmarks/`](../benchmarks) instead.

```
uv run python examples/<name>.py            # print the results
uv run python examples/<name>.py --plot     # and save examples/<name>.png
```

- [`quickstart.py`](quickstart.py): a tour of the API. `sample`, `log_normalizer` and `expectation` on a box, a
  hexagon, an order relation, the outside of a box, an ellipse, a mixture and a Student-t (`TruncatedMVN`,
  `PolytopeTruncatedMVN`, `OrderTruncatedMVN`, `TruncatedUnion.outside`, `EllipsoidTruncatedMVN`,
  `TruncatedMixture`, `TruncatedMVT`), then `grad` through `create`, `vmap` over a thousand problems, `jit` and
  `astype` (float64 setup, float32 sampling).
- [`gp_classification.py`](gp_classification.py): exact GP classification with a probit likelihood. Type-II maximum
  likelihood by gradient ascent on the exact evidence, then exact posterior draws and the predictive probability
  (`TruncatedMVN`, `LinearTruncatedMVN`).
- [`constrained_gp.py`](constrained_gp.py): GP regression constrained to be monotone (`OrderTruncatedMVN`) or convex
  and bounded (`PolytopeTruncatedMVN`) on a grid. Exact posterior draws, means and bands, against the unconstrained
  posterior, almost all of whose draws break the shape.
- [`censored_regression.py`](censored_regression.py): regression with AR(1) errors and measurements censored at a
  detection limit and an upper limit. Exact maximum likelihood through the box probability of the censored block
  (`tiltax.models.censored_log_likelihood`), against substituting the limits, then imputation by exact draws
  (`condition_on_observed`, `TruncatedMVN`).
- [`chance_constraint.py`](chance_constraint.py): the cheapest reserves that cover correlated demands in all regions
  with probability 1 - delta. SLSQP with the box probability and its gradient as the constraint (`mvn_box_log_prob`),
  against the Boole/Bonferroni design, both checked by Monte Carlo.
- [`truncated_mixture.py`](truncated_mixture.py): a two-component Gaussian mixture fitted to data recorded only inside
  a box, by the exact truncated likelihood (`TruncatedMixture.log_normalizer` and its gradient), against the fit that
  ignores the truncation.

`tests/test_examples.py` runs each script's `main(quick=True)`, a smaller version of the same task.
