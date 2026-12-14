# Probit, censored and copula models

Many models with latent normal (or Student-t) variables have likelihoods that are probabilities of boxes or polytopes,
and latent variables whose posteriors are truncated normals. `tiltax.models` holds small helpers that build these
problems; the probabilities, gradients and exact draws then come from the rest of tiltax:

| Model | Helper | tiltax problem |
|---|---|---|
| multivariate probit | `probit_bounds(y)` | orthant of N(mu, cov) |
| (multivariate) ordinal probit | `ordinal_bounds(y, cutpoints)` | box |
| multinomial probit | `multinomial_probit_constraints(choice, J)` | orthant of the J - 1 utility differences |
| rank-ordered probit | `rank_ordered_constraints(ranking)` | orthant of the J - 1 successive differences |
| censored (Tobit) data, normal or t | `condition_on_observed`, `censored_log_likelihood` | box, given the observed values |
| Gaussian copula, discrete margins | `gaussian_copula_bounds(F(x-), F(x))` | box |
| truncated log-normal | `lognormal_bounds(lower, upper)` | box |

All helpers work under `jit`, `vmap` and `grad`. Arguments that fix shapes must be static: the number of alternatives
of the multinomial probit, the mask of observed coordinates of censored data, and the number of points `n`.

```python
import itertools

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from tiltax import LinearTruncatedMVN, TruncatedMVN, mvn_box_log_prob
from tiltax.models import (censored_log_likelihood, condition_on_observed, gaussian_copula_bounds, lognormal_bounds,
                           multinomial_probit_constraints, ordinal_bounds, probit_bounds, rank_ordered_constraints)

rng = np.random.default_rng(0)
```

## Multivariate probit

In the multivariate probit model (Chib and Greenberg, 1998), observation i has d binary outcomes
`y_ij = 1{U_ij > 0}` with latent `U_i = B x_i + eps_i`, `eps_i ~ N(0, R)` and R a correlation matrix (the scale of U
is not identified). The likelihood of an observation is the probability of the orthant fixed by the signs of y_i,
`probit_bounds(y_i)`; over many observations it is a `vmap` of box probabilities:

```python
N, d = 500, 3
X = np.c_[np.ones(N), rng.standard_normal(N)]  # an intercept and one covariate
B_true = np.array([[0.5, 1.0], [-0.3, 0.5], [0.0, -0.8]])
R_true = np.array([[1.0, 0.5, 0.3], [0.5, 1.0, 0.4], [0.3, 0.4, 1.0]])
Y = (X @ B_true.T + rng.multivariate_normal(np.zeros(d), R_true, N) > 0).astype(int)  # (N, d)

def correlation(theta):
    """An unconstrained vector of d (d - 1) / 2 entries -> a correlation matrix."""
    L = jnp.eye(d).at[jnp.tril_indices(d, -1)].set(theta)
    S = L @ L.T
    s = jnp.sqrt(jnp.diag(S))
    return S / jnp.outer(s, s)

def log_likelihood(B, theta, key, n=1_000):
    R = correlation(theta)
    one = lambda x, y, k: mvn_box_log_prob(k, B @ x, R, *probit_bounds(y), n)
    log_p, rel_err = jax.vmap(one)(X, Y, jax.random.split(key, N))
    return log_p.sum(), rel_err

value_and_grad = jax.jit(jax.value_and_grad(log_likelihood, argnums=(0, 1), has_aux=True))

L0 = np.linalg.cholesky(R_true)
theta_true = (L0 / np.diag(L0)[:, None])[np.tril_indices(d, -1)]  # correlation(theta_true) == R_true
(log_lik, rel_err), (grad_B, grad_theta) = value_and_grad(jnp.asarray(B_true), jnp.asarray(theta_true),
                                                          jax.random.key(0))
print(f"log-likelihood {log_lik:.2f}, largest relative error {rel_err.max():.1e}")  # -773.02, 1.4e-03
print(grad_B.shape, grad_theta.shape)  # (3, 2) (3,)
```

The function compiles once, and then an evaluation with its gradient takes about 0.6 s for the 500 observations on an
Apple M2 CPU. A new key per step gives stochastic gradient ascent with independent gradient estimates (see
[Gradients](gradients.md)). The latent
utilities of an observation given its outcomes, the data-augmentation step of a Gibbs sampler, are exact draws of
`TruncatedMVN.create(B @ x, R, *probit_bounds(y))`.

## Ordinal probit

With J ordered categories and increasing cutpoints `c_1 < ... < c_(J-1)`, category k is the interval
`c_k < U <= c_(k+1)` (with `c_0 = -inf`, `c_J = inf`), so a multivariate ordinal observation is a box.
`ordinal_bounds(y, cutpoints)` takes one row of cutpoints per outcome, here two survey items with four categories each,
and the probabilities of all 16 pairs of categories sum to one:

```python
cut = jnp.array([[-1.0, 0.0, 1.0], [-0.5, 0.3, 1.2]])  # (items, J - 1)
mu, R2 = jnp.array([0.2, -0.1]), jnp.array([[1.0, 0.6], [0.6, 1.0]])

cells = jnp.array(list(itertools.product(range(4), repeat=2)))
cell_log_prob = lambda y, k: mvn_box_log_prob(k, mu, R2, *ordinal_bounds(y, cut), 4_000)
log_p, rel_err = jax.vmap(cell_log_prob)(cells, jax.random.split(jax.random.key(1), 16))
p = jnp.exp(log_p)
print(f"sum {p.sum():.5f} +- {jnp.sqrt(jnp.sum((p * rel_err) ** 2)):.5f}")  # sum 1.00003 +- 0.00003
```

The cutpoints are finite bounds, so gradients flow to them. To keep them increasing while fitting, parameterize them
by the first cutpoint and the logarithms of the gaps:

```python
def cutpoints(params):  # (items, J - 1) unconstrained -> increasing cutpoints
    gaps = jnp.concatenate([jnp.zeros((params.shape[0], 1)), jnp.exp(params[:, 1:])], axis=1)
    return params[:, :1] + jnp.cumsum(gaps, axis=1)

params = jnp.array([[-1.0, 0.0, 0.0], [-0.5, np.log(0.8), np.log(0.9)]])  # cutpoints(params) == cut
y = jnp.array([1, 2])
grad = jax.grad(lambda p: mvn_box_log_prob(jax.random.key(2), mu, R2, *ordinal_bounds(y, cutpoints(p)))[0])(params)
print(np.round(grad, 3))
# [[ 1.573  1.893  0.   ]
#  [-1.678 -1.343  0.352]]
```

The third cutpoint of the first item does not bound y, so the gradient with respect to its gap is zero.

## Multinomial probit

In the multinomial probit model (McCulloch and Rossi, 1994), the chosen alternative is the one of highest utility,
`choice = argmax_j U_j` with `U ~ N(v, S)`. The choice holds iff `U_choice - U_j > 0` for the J - 1 other alternatives,
so its probability is the orthant probability of the differences `A U ~ N(A v, A S A^T)`. The choice may be traced,
so `vmap` over choices or observations works:

```python
J = 4
v = jnp.array([0.5, 0.2, 0.0, 0.0])                   # mean utilities
S = jnp.eye(J).at[2, 3].set(0.9).at[3, 2].set(0.9)    # alternatives 2 and 3 are close substitutes

def choice_log_prob(choice, key):
    A, lower, upper = multinomial_probit_constraints(choice, J)
    return mvn_box_log_prob(key, A @ v, A @ S @ A.T, lower, upper, 4_000)

log_p, rel_err = jax.vmap(choice_log_prob)(jnp.arange(J), jax.random.split(jax.random.key(3), J))
p = jnp.exp(log_p)
print(np.round(p, 4), f"sum {p.sum():.5f} +- {jnp.sqrt(jnp.sum((p * rel_err) ** 2)):.5f}")
# [0.4256 0.2925 0.1409 0.1409] sum 0.99986 +- 0.00009

u = rng.multivariate_normal(v, S, size=1_000_000)
print(np.bincount(u.argmax(axis=1)) / len(u))  # Monte Carlo: [0.425111 0.292632 0.141423 0.140834]
```

The correlation of 0.9 makes alternatives 2 and 3 close substitutes that split their share: together they take 28% of
the choices, against 38% (0.189 each) with independent errors (S = I) and 24% for a single alternative in their place,
the limit of perfect correlation. Independent errors, as in the multinomial logit, cannot express this (the "red bus,
blue bus" problem). Only differences of utilities are identified, and their covariance only up to scale. Given a
choice, `LinearTruncatedMVN.create(v, S, A, lower, upper)` draws the utilities exactly, for data augmentation.

## Rank-ordered probit

A complete ranking `U_ranking[0] > U_ranking[1] > ... > U_ranking[J - 1]` is again an orthant of J - 1 differences,
and the probabilities of all J! rankings sum to one:

```python
rankings = jnp.array(list(itertools.permutations(range(J))))  # (24, 4), best first

def ranking_log_prob(ranking, key):
    A, lower, upper = rank_ordered_constraints(ranking)
    return mvn_box_log_prob(key, A @ v, A @ S @ A.T, lower, upper, 4_000)

log_p, rel_err = jax.vmap(ranking_log_prob)(rankings, jax.random.split(jax.random.key(4), 24))
print(rankings[jnp.argmax(log_p)], f"{jnp.exp(log_p.max()):.4f}", f"sum {jnp.exp(log_p).sum():.4f}")
# [0 1 2 3] 0.1069 sum 1.0000
```

## Censored data and Tobit models

When some coordinates of Y ~ N(m, Sigma) are observed exactly (O) and the others (C) are only known to lie in
intervals, below a detection limit, say, the likelihood is

    f(y_O) P(lower_C <= Y_C <= upper_C | Y_O = y_O),

the density of the observed values times a box probability of the conditional law of the censored ones (Tobin, 1958,
for d = 1). For the Student-t with shape matrix Sigma and df degrees of freedom, Y_C given y_O is again a t, with
df + p degrees of freedom (p = |O|) and the conditional shape scaled by (df + delta) / (df + p), where delta is the
squared Mahalanobis distance of y_O - m_O under Sigma_OO. `condition_on_observed` returns these conditional parameters
and the log density of y_O; `censored_log_likelihood` adds the log-probability, estimated by minimax tilting.

A regression with AR(1) errors and a detection limit, where 30% of 40 measurements are below the limit and reported as
"< 0":

```python
T = 40
t_obs = np.arange(T)
x = rng.uniform(-1, 1, T)

def ar1(sigma, rho):
    return sigma**2 * rho ** jnp.abs(t_obs[:, None] - t_obs[None, :])

y_latent = 0.2 + 1.0 * x + rng.multivariate_normal(np.zeros(T), np.asarray(ar1(0.8, 0.7)))
limit = 0.0
observed = y_latent > limit                # a static NumPy mask
y_reported = np.where(observed, y_latent, np.nan)  # censored values are not needed
print(f"{1 - observed.mean():.0%} censored")  # 30% censored

def tobit_log_lik(params, key, df=None):
    b0, b1, log_sigma, rho = params
    cov = ar1(jnp.exp(log_sigma), rho)
    return censored_log_likelihood(key, b0 + b1 * x, cov, y_reported, -jnp.inf, limit, observed, df=df, n=4_000)

params = jnp.array([0.2, 1.0, np.log(0.8), 0.7])
f = jax.jit(jax.value_and_grad(tobit_log_lik, has_aux=True), static_argnames="df")
(log_lik, rel_err), grad = f(params, jax.random.key(5))
print(f"normal: {log_lik:.3f} (relative error {rel_err:.0e})", np.round(grad, 2))
(log_lik, rel_err), grad = f(params, jax.random.key(5), df=5.0)
print(f"t_5:    {log_lik:.3f} (relative error {rel_err:.0e})", np.round(grad, 2))
# normal: -34.508 (relative error 2e-04) [ 1.51  2.06  5.58 -9.39]
# t_5:    -35.260 (relative error 7e-04) [ 1.15  2.03  0.73 -2.85]
```

The probability here is that of a 12-dimensional box, one dimension per censored measurement. The mask is static: it
fixes the dimensions of the observed and censored parts. Units with different censoring patterns, as in a panel,
therefore need one call (and one compilation) per pattern, with a `vmap` over the units that share it:

```python
n_units, n_times = 200, 3
X_panel = rng.standard_normal((n_units, n_times))
cov_panel = ar1(0.8, 0.7)[:n_times, :n_times]
Y_panel = 0.2 + X_panel + rng.multivariate_normal(np.zeros(n_times), np.asarray(cov_panel), n_units)
masks = Y_panel > limit

total, bias = 0.0, 0.0
for j, pattern in enumerate(np.unique(masks, axis=0)):
    rows = np.all(masks == pattern, axis=1)
    unit = lambda xi, yi, k: censored_log_likelihood(k, 0.2 + xi, cov_panel, yi, -jnp.inf, limit, pattern, n=2_000)
    log_lik, rel_err = jax.vmap(unit)(X_panel[rows], np.where(pattern, Y_panel[rows], np.nan),
                                      jax.random.split(jax.random.fold_in(jax.random.key(6), j), rows.sum()))
    total, bias = total + log_lik.sum(), bias - 0.5 * jnp.sum(rel_err**2)
print(f"panel log-likelihood {total:.2f}, bias about {bias:.0e}")  # -457.26, -4e-07
```

Given the parameters, the censored values themselves are exact draws of
`TruncatedMVN.create(c.loc, c.cov, lower_C, upper_C)` with `c = condition_on_observed(...)` (or `TruncatedMVT` with
`df=c.df`): the imputation step of data augmentation.

## Gaussian copula with discrete margins

A Gaussian copula couples arbitrary margins F_i through a latent `Y ~ N(0, R)`, R a correlation matrix:
`X_i = F_i^-1(Phi(Y_i))`. For discrete margins, the probability mass function is a box probability,

    P(X = x) = P(Phi^-1(F_i(x_i - 1)) < Y_i <= Phi^-1(F_i(x_i)) for all i),

and `gaussian_copula_bounds(F(x - 1), F(x))` computes these bounds (exactly -inf for F = 0 and inf for F = 1). With
Poisson margins:

```python
from jax.scipy.stats import poisson

def copula_log_pmf(x, rates, rho, key, n=4_000):
    lower, upper = gaussian_copula_bounds(poisson.cdf(x - 1, rates), poisson.cdf(x, rates))
    R = jnp.array([[1.0, rho], [rho, 1.0]])
    return mvn_box_log_prob(key, jnp.zeros(2), R, lower, upper, n)

rates, rho = jnp.array([1.5, 2.5]), 0.6
grid = jnp.array(list(itertools.product(range(21), repeat=2)))  # P(X_i > 20) < 1e-12
log_pmf, rel_err = jax.vmap(lambda x, k: copula_log_pmf(x, rates, rho, k))(
    grid, jax.random.split(jax.random.key(7), len(grid)))
pmf = jnp.exp(log_pmf).reshape(21, 21)
se = jnp.sqrt(jnp.sum((jnp.exp(log_pmf) * rel_err) ** 2))
print(f"sum {pmf.sum():.5f} +- {se:.5f}, P(0, 0) = {pmf[0, 0]:.4f}")  # sum 0.99999 +- 0.00001, P(0, 0) = 0.0541
print(f"independent margins: {poisson.pmf(0, rates).prod():.4f}")  # 0.0183

from scipy import stats

y = rng.multivariate_normal(np.zeros(2), [[1.0, rho], [rho, 1.0]], size=1_000_000)
counts = stats.poisson.ppf(stats.norm.cdf(y), np.asarray(rates))  # X_i = F_i^-1(Phi(Y_i))
print(f"Monte Carlo: P(0, 0) = {np.mean(np.all(counts == 0, axis=1)):.4f}")  # 0.0542
```

The likelihood of count data with rates depending on covariates is a sum of such terms, and the gradient with respect
to the rates (through the finite bounds) and to rho (through the estimate) is available:

```python
data = jnp.array([[0, 1], [2, 3], [1, 1], [4, 2]])
def copula_log_lik(log_rates, rho, key):
    keys = jax.random.split(key, len(data))
    log_p, rel_err = jax.vmap(lambda x, k: copula_log_pmf(x, jnp.exp(log_rates), rho, k))(data, keys)
    return log_p.sum()

grad_log_rates, grad_rho = jax.grad(copula_log_lik, argnums=(0, 1))(jnp.log(rates), rho, jax.random.key(8))
print(np.round(grad_log_rates, 3), f"{grad_rho:.3f}")  # [ 3.416 -5.246] -2.213
```

Cells of probability 0 (F(x - 1) = F(x)) give empty boxes, which tiltax rejects; leave them out. Far in the upper tail,
where F rounds to 1, compute the bounds from the survival function instead (see the docstring of
`gaussian_copula_bounds`). Mixed continuous and discrete margins combine this with the previous section: condition on
the continuous coordinates with `condition_on_observed`, then take the box probability of the discrete ones.

## Truncated multivariate log-normal

For a monotone transform `X_i = g_i(Y_i)`, the box `lower <= X <= upper` is the box
`g^-1(lower) <= Y <= g^-1(upper)`. For the log-normal, `X = exp(Y)`, `lognormal_bounds` takes logarithms (and maps
bounds at or below zero to -inf), so samples are `exp` of exact draws of Y, and the probability is that of Y's box:

```python
mu, cov = np.array([0.0, 0.3]), np.array([[0.5, 0.2], [0.2, 0.4]])
lower_x, upper_x = np.array([1.0, 0.0]), np.array([2.0, 1.2])
t = TruncatedMVN.create(mu, cov, *lognormal_bounds(lower_x, upper_x))
x = jnp.exp(t.sample(jax.random.key(9), 10_000))
log_p, rel_err = t.log_normalizer(jax.random.key(10))

naive = np.exp(rng.multivariate_normal(mu, cov, size=1_000_000))
inside = np.all((naive >= lower_x) & (naive <= upper_x), axis=1)
print(f"P = {jnp.exp(log_p):.4f}, naive {inside.mean():.4f}")  # P = 0.1123, naive 0.1124
print(np.round(x.mean(axis=0), 3), np.round(naive[inside].mean(axis=0), 3))  # [1.363 0.856] [1.362 0.858]
```

The density of the truncated X is `f_Y(log x) / prod(x) / P` inside the box. Linear constraints on X are not linear in
Y, so only boxes carry over.

## Matrix-normal distributions

A random n x p matrix X has the matrix-normal distribution MN(M, U, V), with among-row covariance U (n x n) and
among-column covariance V (p x p), iff its column-stacked vectorization is normal,
`vec(X) ~ N(vec(M), kron(V, U))`. A box on X is a box on `vec(X)`, and since `vec(A X B^T) = kron(B, A) vec(X)`,
constraints `lower <= A X B^T <= upper` are linear constraints on `vec(X)` with the matrix `kron(B, A)`. A 3 x 2 example
whose row sums must be positive (A = I, B = a row of ones):

```python
n_rows, n_cols = 3, 2
M = np.array([[0.5, -0.2], [0.0, 0.3], [-0.4, 0.1]])
U = 0.5 ** np.abs(np.subtract.outer(np.arange(n_rows), np.arange(n_rows)))  # among rows
V = np.array([[1.0, 0.4], [0.4, 0.5]])                                     # among columns
vec = lambda Z: np.swapaxes(Z, -1, -2).reshape(*Z.shape[:-2], -1)          # stacks the columns
unvec = lambda z: np.swapaxes(z.reshape(*z.shape[:-1], n_cols, n_rows), -1, -2)

A, B = np.eye(n_rows), np.ones((1, n_cols))
Z = rng.standard_normal((n_rows, n_cols))
print(np.allclose(vec(A @ Z @ B.T), np.kron(B, A) @ vec(Z)))  # True

t = LinearTruncatedMVN.create(vec(M), np.kron(V, U), np.kron(B, A), 0.0, np.inf)
X = unvec(np.asarray(t.sample(jax.random.key(11), 5_000)))  # (5000, 3, 2)
print(X.shape, bool((X.sum(axis=-1) >= 0).all()))  # (5000, 3, 2) True
```

tiltax treats `kron(V, U)` as a dense (n p) x (n p) matrix: its Cholesky factor is `kron(L_V, L_U)` only in the natural
order, which the variable ordering of minimax tilting changes, so the Kronecker structure is not exploited. This is
fine for n p up to a few hundred.

## Simulated maximum likelihood: mind the bias

Each estimate `log_p` is the logarithm of an unbiased estimate of P, so by the delta method its mean is about
`log P - rel_err**2 / 2`. Summed over N observations, the log-likelihood is biased by about `-0.5 * sum(rel_err**2)`,
while its random error is about `sqrt(sum(rel_err**2))`. For a fixed number of points per observation the bias grows
like N, while the statistical error of the estimates shrinks like 1/sqrt(N); with plain Monte Carlo
(`rel_err**2` proportional to 1/n) the number of points must therefore grow faster than sqrt(N) for simulated maximum
likelihood to match exact maximum likelihood asymptotically (Train, 2009, ch. 10). tiltax reports `rel_err` for every
observation, so the bias can be monitored, or subtracted:

```python
(log_lik, rel_err), _ = value_and_grad(jnp.asarray(B_true), jnp.asarray(theta_true), jax.random.key(0))
print(f"bias about {-0.5 * jnp.sum(rel_err**2):.1e}, random error about {jnp.sqrt(jnp.sum(rel_err**2)):.1e}")
# bias about -4.3e-05, random error about 9.2e-03
```

With quasi-Monte Carlo and minimax tilting the relative errors are small (here at most 1.4e-3 with 1000 points per
observation), so the bias is negligible in this example; it matters for hard problems (low acceptance rates, high
dimensions) with few points per observation. The gradient of `log_p` has a bias of order 1/n as well (see
[Gradients](gradients.md)).
