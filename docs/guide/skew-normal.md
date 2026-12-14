# The unified skew-normal and skew-t

`UnifiedSkewNormal` is the unified skew-normal distribution SUN_{d,m}(loc, cov, Delta, gamma, Gamma) of
Arellano-Valle and Azzalini (2006), optionally truncated to a box. It has the methods of `TruncatedMVN` (`sample`,
`log_normalizer`, `log_prob`, `expectation`, `weighted_sample`, `astype`).

## Definition

Let (U, X0) be jointly normal with U ~ N_m(0, Gamma), X0 ~ N_d(loc, cov) and Cov(X0, U) = omega Delta, where
omega = sqrt(diag(cov)), so that `Delta` (shape `(d, m)`) is the cross-covariance of U with the standardized X0. The
SUN is the law of X = X0 given U + gamma > 0, with density

    phi_d(x - loc; cov) Phi_m(gamma + B (x - loc); Gamma - B omega Delta) / Phi_m(gamma; Gamma),

B = (omega Delta)^T cov^-1, where Phi_m(a; S) is the probability that N(0, S) lies below a. It contains

- the **skew-normal** of Azzalini and Dalla Valle, SN_d(loc, cov, alpha): `Delta = delta[:, None]`, `gamma = 0`,
  `Gamma = 1`, with delta = Omega_bar alpha / sqrt(1 + alpha^T Omega_bar alpha) and Omega_bar the correlation matrix of
  `cov`;
- the **extended skew-normal** (m = 1, gamma != 0);
- the exact **posterior of probit regression and of GP classification** under a Gaussian prior (Durante, 2019).

Since (U, X0) is jointly normal and the selection is a box for U, `create` builds a `LinearTruncatedMVN` of (U, X0) in
m + d dimensions that tilts on the m rows of U and the bounded coordinates of X0 (attribute `latent`). Samples are
exact, and `log_normalizer` estimates P(U + gamma > 0, lower <= X0 <= upper): Phi_m(gamma; Gamma) without truncation,
the marginal likelihood p(y) in the probit model.

## The skew-normal

```python
import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from tiltax import UnifiedSkewNormal

alpha = 4.0
sn = UnifiedSkewNormal.create(np.zeros(1), np.eye(1), alpha / np.sqrt(1 + alpha**2), 0.0, 1.0)
x = sn.sample(jax.random.key(0), 10_000)
print(f"mean {float(x.mean()):.3f}, exact {np.sqrt(2 / np.pi) * alpha / np.sqrt(1 + alpha**2):.3f}")  # 0.780, 0.774
print(sn.log_prob(np.array([[0.0], [1.0]]), np.log(0.5)))  # log 2 phi(x) Phi(alpha x): [-0.919 -0.726]
```

The same distribution truncated to `x <= 0.5`, whose normalizer is no longer 1/2:

```python
trunc = UnifiedSkewNormal.create(np.zeros(1), np.eye(1), alpha / np.sqrt(1 + alpha**2), 0.0, 1.0, upper=0.5)
log_p, rel_err = trunc.log_normalizer(jax.random.key(1))
print(f"P(U > 0, X0 <= 0.5) = {np.exp(float(log_p)):.4f}")  # 0.5 P(X <= 0.5) under the skew-normal = 0.1922
```

## Bayesian probit regression

With prior beta ~ N(xi, Omega) and y_i ~ Bernoulli(Phi(x_i^T beta)), the posterior of beta is the SUN with
U = Xbar (beta - xi) + eps, eps ~ N(0, I) and Xbar = diag(2y - 1) X, so gamma = Xbar xi, Gamma = Xbar Omega Xbar^T + I
and omega Delta = Omega Xbar^T:

```python
rng = np.random.default_rng(0)
n_obs, p, nu2 = 100, 5, 25.0
X = rng.standard_normal((n_obs, p))
y = X @ np.ones(p) + rng.standard_normal(n_obs) > 0
Xs = (2.0 * y - 1.0)[:, None] * X

Omega = nu2 * np.eye(p)
post = UnifiedSkewNormal.create(np.zeros(p), Omega, Omega @ Xs.T / np.sqrt(nu2), np.zeros(n_obs),
                                Xs @ Omega @ Xs.T + np.eye(n_obs))
beta = post.sample(jax.random.key(2), 10_000)  # exact posterior draws
log_evidence, rel_err = post.log_normalizer(jax.random.key(3))  # log p(y), with gradients in the prior
print(np.round(beta.mean(0), 2), f"log p(y) = {float(log_evidence):.3f}")
```

The tilted problem has one row per observation (`post.latent.A.shape[0] == n_obs`); the p coordinates of beta come
from the Gaussian lift.

## The density

`log_prob(x, log_normalizer)` evaluates the density with the normalizer passed in (see
[Probabilities](probabilities.md#densities)). The numerator Phi_m(gamma + B (x - loc); ...) is a univariate normal
probability for m = 1, computed exactly. For m > 1 it is an m-dimensional normal probability per point, estimated by
minimax tilting with `n` points (default 2000) and a tilting setup per point, and `log_prob` needs a `key`:

<!-- snippet: skip -->
```python
log_p, _ = post.log_normalizer(jax.random.key(4))
post.log_prob(beta[:10], log_p, key=jax.random.key(5))  # 10 orthant probabilities in 100 dimensions
```

## Notes

- `Gamma` need not be a correlation matrix; any positive definite `Gamma` gives a valid SUN (rescaling U does not
  change X). The joint covariance of (U, X0) must be positive semi-definite, which `create` checks outside of tracing.
- If the bounds are traced (under `jit`, `vmap` or `grad` with respect to them), which coordinates are bounded is not
  known, so all d coordinates are tilted on, with infinite bounds where there are none: the same distribution, a
  different (larger) tilting problem. Traced `loc`, `cov`, `Delta`, `gamma` or `Gamma` do not change the structure.
- `UnifiedSkewT` is the same with a joint Student-t (below).

## The unified skew-t

`UnifiedSkewT` is the unified skew-t SUT_{d,m}(loc, shape, Delta, gamma, Gamma, df) of Arellano-Valle and Genton
(2010): the same selection X = X0 | U + gamma > 0, with (U, X0) jointly Student-t with `df` degrees of freedom. It
contains the skew-t of Azzalini and Capitanio (m = 1, gamma = 0). Sampling, also truncated to a box, is sampling the t
under linear constraints (`LinearTruncatedMVT`), so the draws are exact, and the normalizer, a t orthant probability,
comes with an error bar and gradients, also with respect to `df`. Given X0 = x, U is a t with df + d degrees of
freedom whose scale grows with the Mahalanobis distance of x, which enters the density:

```python
from tiltax import UnifiedSkewT

st_ = UnifiedSkewT.create(np.zeros(1), np.eye(1), alpha / np.sqrt(1 + alpha**2), 0.0, 1.0, df=3.0)
x = st_.sample(jax.random.key(6), 10_000)
print(st_.log_prob(np.array([[0.0], [1.0]]), np.log(0.5)))  # log 2 t_3(x) T_4(alpha x sqrt(4 / (3 + x^2))): [-1.001 -0.891]
```

For m = 1 the density uses the t distribution function, computed exactly with the incomplete beta function (JAX has no
derivative of it with respect to `df`, so the density is not differentiable in `df` for m = 1); for m > 1, as for the
SUN, each density value needs an m-dimensional t orthant probability and a `key`. Exact sampling of the skew-t by
drawing the selection variables first is not new (e.g. Zhang et al., 2023); the gain here is the batched,
differentiable implementation with truncation and probabilities.

