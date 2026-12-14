# Truncated mixtures

`TruncatedMixture` is a finite mixture of normal (or Student-t) distributions, sum_k w_k N(loc_k, cov_k), truncated to
a box (or each component to a box of its own). It has `sample`, `log_normalizer`, `log_prob`, `expectation` and `astype`.

![composition-rejection in two dimensions](../figures/mixture.png)

## Why the mixture needs no component probabilities

Truncating a mixture gives the mixture of the truncated components, but with new weights
pi_k = w_k P_k / P, where P_k is the probability of the box under component k and P = sum_k w_k P_k. Picking a
component by pi_k would need the P_k, which are only estimates. tiltax samples exactly without them, by
composition-rejection with the minimax bounds exp(psi*_k) >= P_k that the setup of each component computes anyway:

1. pick component k with probability q_k proportional to w_k exp(psi*_k);
2. draw a proposal from component k's tilted proposal;
3. accept it with probability exp(psi_k - psi*_k), as for a single component.

An accepted draw has density proportional to w_k f_k(x) on the box, because the bounds cancel, so the draws are exact
and iid. The acceptance rate is P / sum_k w_k exp(psi*_k), the q-weighted average of the components' acceptance rates:
the mixture is as easy as its components. In the figure, panel (c) shows that q is close to pi: components that the
box cuts away are rarely proposed.

## Example

```python
import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from tiltax import TruncatedMixture

weights = np.array([0.35, 0.3, 0.35])
locs = np.array([[-1.3, -1.6], [1.0, -0.4], [2.1, 1.5]])
covs = np.array([[[1.0, 0.9], [0.9, 1.0]], [[0.25, -0.12], [-0.12, 0.5]], [[0.4, -0.25], [-0.25, 0.4]]])
lower, upper = np.array([-0.5, -1.0]), np.array([2.0, 1.5])

mix = TruncatedMixture.create(weights, locs, covs, lower, upper)
x, info = mix.sample(jax.random.key(0), 100_000, return_info=True)
print(f"acceptance rate {float(info['acceptance_rate']):.3f}")  # about 0.976

log_p, rel_err = mix.log_normalizer(jax.random.key(1))  # log P = log sum_k w_k P_k
print(f"P = {np.exp(float(log_p)):.4f} (relative error {float(rel_err):.0e})")
print(mix.log_prob(x[:3], log_p))  # the truncated mixture density

mean, stderr, info = mix.expectation(jax.random.key(2), lambda x: x, return_info=True)
print("pi_k =", np.round(info["component_weights"], 3))  # the weights of the truncated components
```

Student-t components take `df`, a scalar or one value per component:

```python
tmix = TruncatedMixture.create(weights, locs, covs, lower, upper, df=np.array([2.0, 5.0, 30.0]))
x = tmix.sample(jax.random.key(3), 1000)
```

## Probabilities, expectations and densities

- `log_normalizer(key, n)` estimates each P_k with `n` points (independently) and returns log sum_k w_k P_k with the
  relative errors combined. It is differentiable like `TruncatedMVN.log_normalizer`, e.g. with respect to the means.
- `expectation(key, f, n)` combines the components' self-normalized estimates with the estimated weights pi_k
  (returned as `info["component_weights"]`), with an error bar from the spread over the lattice groups.
- `log_prob(x, log_normalizer)` is log sum_k w_k f_k(x) - log P inside the box and -inf outside (see
  [Probabilities](probabilities.md#densities)).

## Under `jit` and the cost of a round

All components share the box and are prepared once as a batch (`mix.components` is a `TruncatedMVN` or `TruncatedMVT`
with a leading axis of length K), so one compiled walk serves all of them. A round of `sample` has `batch_size` slots
with iid components; each component draws enough proposals per round for its expected share of the slots plus a
margin, rounded up to a power of 4 (components of the same size share one batched walk). If a component runs out, the round ends before that slot, and the slot moves to the next
round, which keeps the draws exact. The cost per round is about `batch_size` proposals when the q_k are even and up
to K times that when one component dominates. Under `jit` the shares are unknown, and every component draws
`batch_size` proposals per round. `create` can be traced (it then vmaps over the components).

## Notes

- `lower` and `upper` can also be one box per component, shape (K, d): the target is then sum_k w_k f_k(x)
  1{x in B_k} / P. For one distribution on several boxes (a union), use [`TruncatedUnion`](unions.md), which corrects
  for overlaps.
- `weighted_sample(key, n)` stratifies its n proposals over the components, about n q_k from component k (q_k is
  `proposal_probs`; equal shares under `jit`), with weights that keep the estimates of `TruncatedMVN.weighted_sample`:
  sum(w f(x)) / sum(w) estimates E[f(X)] and mean(w) * exp(log_bound) estimates P.
- `log_normalizer` and `expectation` take n points per component, so their cost grows with K.
- Every component must be valid on its own: a covariance that is not positive definite raises in `create`, and a
  component whose tilting problem fails makes `sample` return NaN, as for a single `TruncatedMVN`.
