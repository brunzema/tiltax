# Gradients

The probability estimate, expectations and weighted proposals are differentiable functions of the problem's
parameters, so `jax.grad` gives gradients of probabilities and expectations with respect to the mean, the covariance
(or shape matrix), finite bounds and the degrees of freedom of the Student-t. This page states what these gradients
estimate and shows two uses: a check against a known identity, and type-II maximum likelihood for Gaussian process
classification.

```python
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from tiltax import TruncatedMVN, mvn_box_log_prob
```

## What the gradients estimate

| Output | `jax.grad` with respect to `loc`, `cov`, finite bounds (`df`) |
|---|---|
| `exp(log_p)` from `log_normalizer`, `mvn_box_log_prob`, `mvt_box_log_prob` | an **unbiased** estimate of the gradient of P |
| `log_p` | the ratio (gradient of P-hat) / P-hat: a **consistent** estimate of the gradient of log P, with a bias of order 1/n |
| the estimate of `expectation` | a consistent estimate (the estimator is a ratio) |
| the proposals and log weights of `weighted_sample` | exact derivatives of the proposals for fixed uniforms, for reparameterized estimators of your own |
| `log_bound` | the derivative of the bound $\psi^*$ |
| `rel_err` | no meaningful gradient |
| `sample` | not differentiable: accept-reject is not a smooth function of the parameters, and `jax.grad` raises an error |

How it works: the estimator of P is unbiased for every variable order and every tilting parameter, so tiltax holds
both fixed when differentiating and propagates derivatives through the Cholesky factor, the bounds and the proposal
walk. Derivatives with respect to infinite bounds are 0. The covariance is symmetrized as `(cov + cov.T) / 2`, so its
gradient is symmetric. `jax.grad`, `jax.value_and_grad` and `jax.vjp` work as usual, also under `jit` and `vmap`.

Since the order and the tilt are held fixed, the gradient at a fixed key is not exactly the derivative of the
function `parameters -> log_p` at that key (moving the parameters also moves the tilt, which changes the estimate by
an amount of the order of its Monte Carlo error). Finite differences of `log_normalizer` therefore agree with
`jax.grad` only up to that error.

In an optimizer, fix the key, so that the objective and its gradient are deterministic functions of the parameters
(common random numbers), and give the optimizer a well-scaled objective. A gradient-based solver such as SciPy's SLSQP
with a constraint `log_p >= log(1 - delta)` converges in a few tens of iterations once the objective is of order one
(e.g. a cost divided by its value at the starting point) and its tolerance is not much below the Monte Carlo error of
`log_p`; with a raw objective in the thousands and a tight tolerance it can run to its iteration limit.

## A check: the mean of the truncated distribution

For $X \sim N(m, \Sigma)$ and a box $B$, differentiating $P(m) = \int_B \varphi_\Sigma(x - m)\, dx$ under the integral
gives the identity

$$
\nabla_m \log P = \Sigma^{-1} \big( E[X \mid X \in B] - m \big),
$$

so the gradient of the log-probability and the mean of the truncated distribution must agree:

```python
d = 10
loc, cov = np.zeros(d), 0.5 * np.eye(d) + 0.5
lower, upper = np.ones(d), np.full(d, np.inf)

def log_prob(loc):
    return mvn_box_log_prob(jax.random.key(0), loc, cov, lower, upper, n=24_000)[0]

grad = jax.grad(log_prob)(jnp.asarray(loc))

t = TruncatedMVN.create(loc, cov, lower, upper)
mean, _ = t.expectation(jax.random.key(1), lambda x: x, n=24_000)
print(grad[:3])                               # [0.36707 0.36705 0.36720]
print(jnp.linalg.solve(cov, mean - loc)[:3])  # [0.36705 0.36698 0.36731]
```

## Example: type-II maximum likelihood for GP classification

In Gaussian process classification with a probit likelihood, $f \sim GP(0, k_\theta)$ and
$P(y_i = 1 \mid f) = \Phi(f_i)$. With signs $s_i = 2 y_i - 1$ and independent $\varepsilon \sim N(0, I)$,
$\Phi(s_i f_i) = P(s_i (f_i + \varepsilon_i) > 0 \mid f)$, so the evidence is an orthant probability,

$$
p(y \mid \theta) = P\big(S (f + \varepsilon) > 0\big), \qquad S (f + \varepsilon) \sim N\big(0, S (K_\theta + I) S\big),
\qquad S = \operatorname{diag}(s),
$$

which tiltax estimates without approximation (Laplace and expectation propagation approximate it). Its gradient with
respect to the kernel hyperparameters makes type-II maximum likelihood plain gradient ascent:

```python
rng = np.random.default_rng(0)
N = 50
X = rng.uniform(-3, 3, N)
y = (np.sin(2 * X) + 0.3 * rng.standard_normal(N) > 0).astype(float)
s = 2 * y - 1

def log_evidence(log_theta, key, n=2_400):
    lengthscale, signal_sd = jnp.exp(log_theta)
    K = signal_sd**2 * jnp.exp(-0.5 * (X[:, None] - X[None, :]) ** 2 / lengthscale**2)
    cov = s[:, None] * (K + jnp.eye(N)) * s[None, :]
    t = TruncatedMVN.create(jnp.zeros(N), cov, 0.0, jnp.inf, pilot=0)
    return t.log_normalizer(key, n)

value_and_grad = jax.jit(jax.value_and_grad(lambda th, key: log_evidence(th, key)[0]))

log_theta = jnp.zeros(2)
for step in range(40):
    value, grad = value_and_grad(log_theta, jax.random.key(step))  # a new key at every step
    log_theta = log_theta + 0.1 * grad

log_ev, rel_err = log_evidence(log_theta, jax.random.key(100), n=24_000)
lengthscale, signal_sd = np.exp(log_theta)
print(f"lengthscale {lengthscale:.2f}, signal sd {signal_sd:.2f}")
print(f"log evidence {log_ev:.3f} +- {rel_err:.3f}")
# lengthscale 0.61, signal sd 3.52
# log evidence -15.298 +- 0.003
```

The function is compiled once: the problem is prepared inside the differentiated function, under `jit`, at every step. A
new key at every step makes the iteration stochastic gradient ascent with independent gradient estimates; since the
gradient of `log_p` has a bias of order 1/n, use enough points (here 2,400 for 50 observations). Exact posterior draws
of f for this model are a linear-constraint problem; see [Linear constraints](linear-constraints.md) and the script
[`examples/gp_classification.py`](https://github.com/brunzema/tiltax/blob/main/examples/gp_classification.py).

## Gradients of expectations

`expectation` is differentiable as well. Its estimate is a self-normalized importance sampling ratio, so its gradient
is a consistent estimate of the gradient of E[f(X)]:

```python
def truncated_mean(loc):
    t = TruncatedMVN.create(loc, cov, lower, upper, pilot=0)
    return t.expectation(jax.random.key(2), lambda x: x[0], n=12_000)[0]

print(jax.grad(truncated_mean)(jnp.asarray(loc))[:3])  # d E[X_1] / d loc_j: [0.627 -0.050 -0.050]
```

`weighted_sample` returns proposals that are differentiable functions of the parameters, with their log weights;
`sum(w f(x)) / sum(w)` with `w = exp(log_w)` is the same estimator written out, for cases where the function of the
samples is not a fixed `f`.
