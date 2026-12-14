# Variable order

The tilted proposal draws the coordinates one after another, each from a univariate truncated normal given the
previous ones. Every order gives exact samples and unbiased probability estimates, but the order changes the bound
$\psi^*$ of the accept-reject test, and with it the cost:

$$
\text{acceptance rate} = P\, e^{-\psi^*}.
$$

P does not depend on the order, so an order with a smaller $\psi^*$ raises the acceptance rate by exactly the factor
$e^{\psi^*_\text{old} - \psi^*_\text{new}}$, and it usually reduces the error of `log_normalizer` and `expectation` as
well. The order is chosen in `create` with `ordering=`:

- `"greedy"` (default): the heuristic of Gibson, Glasbey and Elston (1994), as in Botev's code. While the covariance is
  factorized, the variable with the smallest conditional probability of its interval goes next.
- `"search"`: a local search that starts from the greedy order and minimizes $\psi^*$ directly. Each of 16 rounds sets
  up 64 random transpositions of the current order in parallel and keeps the best if it lowers $\psi^*$. This costs 1024
  extra setups, so it pays off for problems with low acceptance rates.
- An integer permutation of `range(d)`: the variables are taken in that order.

The chosen order is stored in `t.perm`. `EllipsoidTruncatedMVN` orders the eigen-directions of its ellipsoid instead
of the coordinates, so its `perm` is the identity and the order is that of the columns of `t.chol`.

## Example: a probit posterior

In Bayesian probit regression with a normal prior, the posterior of the latent utilities is an orthant-truncated
normal (Durante, 2019). Such problems have low acceptance rates under the greedy order:

```python
import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from tiltax import TruncatedMVN

rng = np.random.default_rng(0)
n_obs, p = 50, 10
X = rng.standard_normal((n_obs, p))
y = X @ rng.choice([-2.0, 2.0], p) + rng.standard_normal(n_obs) > 0
s = np.where(y, 1.0, -1.0)
# z = X beta + eps, beta ~ N(0, 25 I), eps ~ N(0, I); given y, z is restricted to s * z > 0.
cov = np.outer(s, s) * (25.0 * X @ X.T + np.eye(n_obs))
problem = (np.zeros(n_obs), cov, 0.0, np.inf)

for ordering in ["greedy", "search"]:
    t = TruncatedMVN.create(*problem, ordering=ordering)
    _, info = t.sample(jax.random.key(0), 1_000, return_info=True)
    _, rel_err = t.log_normalizer(jax.random.key(1), n=12_000)
    print(f"{ordering:6}: psi* {t.log_bound:.2f}, acceptance rate {info['acceptance_rate']:.4f}, "
          f"relative error of P {rel_err:.3f}")
# greedy: psi* -14.05, acceptance rate 0.0057, relative error of P 0.038
# search: psi* -16.26, acceptance rate 0.0524, relative error of P 0.012
```

The search lowers $\psi^*$ by 2.2, which raises the acceptance rate by a factor of $e^{2.2}$, about 9: exact samples
cost nine times fewer proposals. The relative error of the probability estimate at the same `n` drops by a factor of 3.

## Choosing

- The acceptance rate cannot exceed 1, so a better order saves at most a factor of 1 / acceptance rate in proposals.
  For acceptance rates above about 0.1 the greedy order is usually good enough.
- Use `"search"` when the acceptance rate is low and the problem is used for many samples or estimates, so that the
  extra setup cost is amortized. Check `t.acceptance_rate` (estimated in `create`) or `info["acceptance_rate"]` from
  `sample(..., return_info=True)`.
- The search costs about 1000 extra setups. On a CPU that is seconds at d = 10 and up to a minute at d = 30 to 40
  (against a few seconds for the greedy order), on a GPU much less; reuse the order (below) when the same problem is
  prepared repeatedly.
- The search runs under `jit` and `vmap` like the rest of the setup; it is deterministic (it uses a fixed internal
  key).

## Reusing an order

Any permutation is valid, so an order found once can be reused for related problems, for example the next iterate of
an optimization in which the parameters change slowly, without searching again:

```python
searched = TruncatedMVN.create(*problem, ordering="search")
nearby = TruncatedMVN.create(np.full(n_obs, 0.1), cov, 0.0, np.inf, ordering=searched.perm)
print(nearby.acceptance_rate)
```

An explicit order can also be traced under `jit` and batched under `vmap` (an integer array of shape `(d,)` per
problem). Orders are checked to be permutations outside of tracing only.

## References

- Gibson, G. J., Glasbey, C. A. and Elston, D. A. (1994). Monte Carlo evaluation of multivariate normal integrals and
  sensitivity to variate ordering. In *Advances in Numerical Methods and Applications*, World Scientific.
- Durante, D. (2019). Conjugate Bayes for probit regression via unified skew-normal distributions. *Biometrika*,
  106(4), 765-779. [doi:10.1093/biomet/asz034](https://doi.org/10.1093/biomet/asz034)
