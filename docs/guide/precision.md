# Precision: float64 setup, float32 sampling

JAX computes in float32 by default. tiltax works in either precision and computes in the floating dtype of its inputs,
but the two stages of the method have different needs:

- The **setup** (`create`) factorizes the covariance and solves a nonlinear system for the tilting parameter. For
  ill-conditioned covariances, such as kernel matrices of Gaussian processes on dense grids, float32 is not enough:
  the factorization breaks down or the solve does not converge.
- **Sampling** and the estimators evaluate the proposal walk once per point. They are accurate in float32 once the
  setup has been done in float64, and float32 is much faster on GPUs.

The recommended recipe is therefore: enable float64, call `create`, then cast the prepared problem with
`.astype(jnp.float32)`.

## The recipe

```python
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)  # at program start, before creating arrays

from tiltax import TruncatedMVN

# A GP prior on a grid of 200 points: a squared-exponential kernel with a small jitter.
d = 200
s = np.linspace(0.0, 1.0, d)
K = np.exp(-0.5 * (s[:, None] - s[None, :]) ** 2 / 0.1**2) + 1e-6 * np.eye(d)
loc, lower, upper = np.zeros(d), np.ones(d), np.full(d, np.inf)  # f(s) >= 1 on the whole grid

t64 = TruncatedMVN.create(loc, K, lower, upper)  # float64 setup
t32 = t64.astype(jnp.float32)                    # float32 copy for sampling
x = t32.sample(jax.random.key(0), 10_000)
print(t64.converged, x.dtype, bool(jnp.all(x >= 1.0)))  # True float32 True
```

`astype` casts every floating-point field of the prepared problem (bounds, Cholesky factor, tilting parameter, bound
$\psi^*$). The variable order and the tilting parameter found in float64 are kept, so the float32 sampler uses the same
proposal and stays exact up to float32 rounding. `sample(..., return_info=True)` reports `bound_violations`, the
number of proposals whose likelihood ratio exceeded the accept-reject bound; it is 0 when the cast problem is
consistent, and `sample` warns otherwise.

The same kernel matrix in float32 cannot be factorized:

```python
f32 = np.float32
try:
    TruncatedMVN.create(loc.astype(f32), K.astype(f32), f32(1.0), f32(np.inf))
except ValueError as err:
    print(err)  # cov is not positive definite in float32: ...
```

## Probabilities in float32

The estimators work in float32, too; they compute in log space, so small probabilities do not underflow:

```python
log_p64, err64 = t64.log_normalizer(jax.random.key(1), n=12_000)
log_p32, err32 = t32.log_normalizer(jax.random.key(1), n=12_000)
print(float(log_p64), float(log_p32), float(err64))  # -11.4818361 -11.4818363 0.0069
```

With the same key, both use the same lattice points, so the difference is rounding alone, here far below the
Monte Carlo error. `rel_err` measures the Monte Carlo error only; rounding is not part of it.

## Rules of thumb

- Enable float64 with `jax.config.update("jax_enable_x64", True)` or the environment variable `JAX_ENABLE_X64=1`
  before any array is created. Without it, every input is converted to float32.
- The dtype of a prepared problem is the result type of its inputs: NumPy float64 arrays give float64 with x64
  enabled, float32 arrays give float32. `astype` converts afterwards.
- The default tolerance of the tilting solve is `tol=1e-10` in float64 and `1e-4` in float32 (beyond the rounding
  error of the gradient). If the setup does not converge, `create` warns (outside of tracing) and `converged` is
  False; see [Failures and NaN](failures.md).
- tiltax runs its own matrix products at full precision (`jax.default_matmul_precision("highest")`). On NVIDIA GPUs,
  XLA's default precision for float32 matrix products is lower (TF32); if you build covariance matrices with matrix
  products in float32 on a GPU, wrap that code in `with jax.default_matmul_precision("highest"):`.
- For problems prepared under `jit` or `vmap`, the recipe is the same: `jax.vmap(TruncatedMVN.create)(...)` in
  float64, then `.astype(jnp.float32)` on the batch.

## The Warp kernel

On NVIDIA GPUs, float32 sampling and estimation can use a fused NVIDIA Warp kernel for the sequential part of the
proposal walk (install `tiltax[warp]`). It applies to `TruncatedMVN` and `LinearTruncatedMVN` in float32 and has no
gradients; the results agree with `backend="jax"` up to float32 rounding.

<!-- snippet: skip -->
```python
x = t32.sample(jax.random.key(2), 1_000_000, backend="warp")
log_p, rel_err = t32.log_normalizer(jax.random.key(3), n=120_000, backend="warp")
```
