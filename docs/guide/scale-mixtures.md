# Normal scale mixtures: NIG, generalized hyperbolic, slash

`TruncatedNormalScaleMixture` is a normal scale mixture X = loc + Z / S, with Z ~ N(0, shape) and a positive mixing
variable S independent of Z, truncated to a box. It has the methods of `TruncatedMVN` (`sample`, `log_normalizer`,
`log_prob`, `expectation`, `weighted_sample`, `astype`), with gradients also with respect to the mixing parameters.

Given S = s the box becomes s (lower - loc) <= Z <= s (upper - loc), so the minimax-tilting proposal of the
[Student-t](student-t.md) (Botev and L'Ecuyer, 2015) carries over: it draws a radial variable from a tilted proposal,
then Z by the tilted walk of the normal case with the bounds scaled by S. Draws are exact whenever the log likelihood
ratio of the radial variable to its proposal is concave in it, which gives the parameter ranges below.

| `mixing` | Parameters | Law of S | Valid (certified) bound |
|---|---|---|---|
| `"gh"` | `lam`, `chi` > 0, `psi` >= 0 | W = S^-2 ~ GIG(lam, chi, psi), density proportional to w^(lam-1) exp(-(chi/w + psi w)/2); lam < 0 if psi = 0 | lam <= -1/2; or lam > -1/2 and chi psi > (2 lam + 1)^2 / 12 |
| `"nig"` | `alpha` >= 0, `delta` > 0 | GIG(-1/2, delta^2, alpha^2) (symmetric normal inverse Gaussian) | always |
| `"t"` | `df` >= 1 | GIG(-df/2, df, 0) (Student-t, as `TruncatedMVT`) | df >= 1 |
| `"slash"` | `q` >= 1 | S = U^(1/q), U ~ U(0, 1): density q s^(q-1) on (0, 1) | q >= 1 |

Requirements and conventions:

- The mixing law and its parameters are keyword-only, e.g. `mixing="nig", alpha=1.5, delta=1.0`; the parameters are
  scalars (batch them with `vmap`).
- `shape` is the covariance of Z, not of X: Cov(X) = E[S^-2] shape (for the NIG, E[S^-2] = delta / alpha; for the
  slash, q / (q - 2) for q > 2; for the t, df / (df - 2)).
- The multivariate hyperbolic law is `mixing="gh"` with lam = (d + 1) / 2, so it needs chi psi > (d + 2)^2 / 12.
- `mixing="t"` exists as a cross-check: `TruncatedMVT` is the same law, faster to set up and accurate for very large df.
- `backend="warp"` is not available.

```python
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from tiltax import TruncatedNormalScaleMixture, mvn_box_log_prob

d = 5
loc, corr = np.zeros(d), 0.5 * np.eye(d) + 0.5
lower, upper = np.full(d, 2.0), np.full(d, np.inf)

nig = TruncatedNormalScaleMixture.create(loc, corr, lower, upper, mixing="nig", alpha=1.0, delta=1.0)
print(nig)  # TruncatedNormalScaleMixture(dim=5, mixing='nig', dtype=float64, acceptance_rate=0.262, converged=True)
x = nig.sample(jax.random.key(0), 10_000)
log_p, rel_err = nig.log_normalizer(jax.random.key(1))
print(f"P = {jnp.exp(log_p):.4e} (relative error {rel_err:.0e})")  # P = 1.4994e-03 (relative error 2e-03)
```

![scale mixtures with the same covariance](../figures/scale_mixture.png)

## Heavier tails at the same covariance

With the shape matrix divided by E[S^-2], all laws below have the covariance `corr`. Far from the location their
probabilities exceed the normal's, and the more so the further out the box (panel (b) of the figure: at a = 4 in
d = 10 the normal's probability is 6e-11, the others' 7e-6 to 6e-5):

```python
laws = {  # mixing parameters and E[S^-2]
    "t, df = 5": (dict(mixing="t", df=5.0), 5 / 3),
    "NIG": (dict(mixing="nig", alpha=1.0, delta=1.0), 1.0),
    "slash, q = 3": (dict(mixing="slash", q=3.0), 3.0),
}
log_p, _ = mvn_box_log_prob(jax.random.key(2), loc, corr, lower, upper)
print(f"normal:       P = {jnp.exp(log_p):.3e}")
for name, (kw, var) in laws.items():
    t = TruncatedNormalScaleMixture.create(loc, corr / var, lower, upper, **kw)
    log_p, rel_err = t.log_normalizer(jax.random.key(2))
    print(f"{name + ':':13} P = {jnp.exp(log_p):.3e}, acceptance rate {t.acceptance_rate:.2f}")
# normal:       P = 3.480e-04
# t, df = 5:    P = 1.350e-03, acceptance rate 0.40
# NIG:          P = 1.497e-03, acceptance rate 0.26
# slash, q = 3: P = 1.357e-03, acceptance rate 0.42
```

## A check

All these laws are elliptical, so the probability of the centered orthant, P(X > loc), depends only on the correlation
matrix: for the equicorrelated one with correlation 1/2 it is 1 / (d + 1), for every mixing law:

```python
for name, (kw, var) in laws.items():
    t = TruncatedNormalScaleMixture.create(loc, corr, 0.0, np.inf, pilot=0, **kw)
    log_p, rel_err = t.log_normalizer(jax.random.key(3))
    p = (d + 1) * jnp.exp(log_p)
    print(f"{name + ':':13} (d + 1) P in [{p * (1 - 2 * rel_err):.4f}, {p * (1 + 2 * rel_err):.4f}]")  # contains 1
```

## Which parameters have a valid bound, and why not Laplace

The proposal draws the radial variable r = sqrt(chi) S (GIG mixing), whose density is proportional to
r^kappa exp(-r^2 / 2 - omega / (2 r^2)) with kappa = -2 lam - 1 and omega = chi psi, from a normal N(eta, tau^2)
truncated to r > 0. The log likelihood ratio rho(r) of the two has rho'' = -kappa / r^2 - 3 omega / r^4 - 1 + 1 / tau^2.
For kappa >= 0 (lam <= -1/2: the t, the NIG) tau = 1 makes it concave. For kappa < 0 the largest value of
-kappa / r^2 - 3 omega / r^4 is kappa^2 / (12 omega), so a wider proposal, 1 / tau^2 = 1 - kappa^2 / (12 omega),
works if omega > kappa^2 / 12, and no truncated-normal proposal does otherwise. For the slash, the exponential tilt
theta e^(theta s) / expm1(theta) on (0, 1) gives rho = log q + (q - 1) log s - theta s + const, concave for q >= 1.
With a concave rho, the tilted log likelihood ratio psi is concave in (z, r), and its saddle point gives the
accept-reject bound, as for the normal and the t.

Outside these ranges `create` raises (under `jit`/`vmap`, it returns `converged=False` instead, and `sample` returns
NaN, while probabilities and expectations remain valid estimates, since they are unbiased for any proposal):

```python
try:
    TruncatedNormalScaleMixture.create(loc, corr, lower, upper, mixing="gh", lam=1.0, chi=1.0, psi=0.3)
except ValueError as e:
    print(e)  # No certified accept-reject bound for lam = 1.0 > -1/2 with chi * psi = 0.3 <= (2 lam + 1)^2 / 12 ...
```

Far in the tails, the acceptance rate of GIG mixing with psi > 0 (the NIG and GH laws) falls roughly like a^(-1/2) in
the distance a of the box, in scale units: for the univariate NIG with alpha = delta = 1 it is 0.35, 0.15, 0.05 and
0.01 at a = 2, 10, 100 and 1000. Given such a box, the radial variable concentrates on a narrow range near 0, while its
truncated-normal proposal is nearly exponential there, and a narrower proposal (tau < 1) would lose the bound. The t
and the slash level off at acceptance rates of 0.3 to 0.4. Draws stay exact in all cases.

The variance-gamma and Laplace laws (chi = 0, W ~ Gamma) are excluded. There S = W^-1/2 has a polynomial right tail,
E exp(c S) is infinite for every c > 0, and then no radial proposal works for a box that contains `loc`: as S grows,
the box scaled by S covers all of space, and along such a path the log likelihood ratio of a mean-shifted walk to the
untruncated normal grows linearly in S, faster than any proposal for S can compensate. The GH laws with chi > 0 have a
Gaussian right tail of S, and the slash has S <= 1, so they are not affected.

## Gradients, densities and batches

`log_normalizer` is differentiable with respect to `loc`, `shape`, the bounds and the mixing parameters, `lam`
included (through the order of the Bessel function K_lam, computed by quadrature):

```python
def log_prob(alpha, delta):
    t = TruncatedNormalScaleMixture.create(loc, corr, lower, upper, mixing="nig", alpha=alpha, delta=delta, pilot=0)
    return t.log_normalizer(jax.random.key(4))[0]

print(jax.grad(log_prob, argnums=(0, 1))(1.0, 1.0))  # d log P / d(alpha, delta), about (-2.5, 1.6)
```

`log_prob` evaluates the truncated density. For GIG mixing the untruncated density involves K_(lam - d/2), for the
slash a regularized incomplete gamma function (with its limit q / (q + d) times the normal density at `loc`):

```python
slash = TruncatedNormalScaleMixture.create(loc, corr / 3, lower, upper, mixing="slash", q=3.0)
log_p, _ = slash.log_normalizer(jax.random.key(5))
print(slash.log_prob(np.array([[2.5] * d, [1.0] * d]), log_p))  # about -3.207, and -inf outside the box
```

`create` can be batched with `vmap` over `loc`, `shape`, the bounds and the mixing parameters (see
[Many problems at once](batching.md)):

```python
alphas = jnp.array([0.5, 1.0, 2.0, 4.0])
batch = jax.vmap(lambda a: TruncatedNormalScaleMixture.create(loc, corr, lower, upper, mixing="nig", alpha=a, delta=1.0,
                                                        pilot=0))(alphas)
log_p, _ = jax.vmap(lambda t, k: t.log_normalizer(k))(batch, jax.random.split(jax.random.key(6), 4))
for a, p in zip(alphas, jnp.exp(log_p)):
    print(f"alpha = {a}: P = {p:.3e}")  # from 5.564e-03 at alpha = 0.5 down to 1.908e-06 at alpha = 4
```
