# Installation

tiltax requires Python 3.11 or newer, [JAX](https://docs.jax.dev) 0.6 or newer and NumPy. It is pure Python on top of
JAX, so it runs wherever JAX runs; it is tested on CPUs (Linux and macOS) and NVIDIA GPUs.

## CPU

```bash
pip install tiltax
# or, in a uv project:
uv add tiltax
```

This installs the CPU build of JAX.

## NVIDIA GPUs

The extras `cuda12` and `cuda13` install JAX with the matching CUDA wheels (`jax[cuda12]` or `jax[cuda13]`):

```bash
pip install "tiltax[cuda13]"   # or "tiltax[cuda12]"
```

Pick the extra that matches your NVIDIA driver; see JAX's
[installation guide](https://docs.jax.dev/en/latest/installation.html) for the supported drivers, and for other
accelerators. If JAX is already installed with GPU support, a plain `pip install tiltax` keeps it.

## Optional: the NVIDIA Warp kernel

```bash
pip install "tiltax[cuda13,warp]"
```

The `warp` extra installs [NVIDIA Warp](https://github.com/NVIDIA/warp) (`warp-lang`), which provides a fused kernel
for the sequential part of the proposal walk, selected with `backend="warp"` in `sample`, `log_normalizer`,
`expectation` and `weighted_sample`. It is experimental: float32 only, the truncated normal only (not `TruncatedMVT`),
and without gradients. Without the extra, `backend="jax"` (the default) is used everywhere.

## From source

```bash
pip install git+https://github.com/brunzema/tiltax
```

For development (tests, linting, documentation, benchmarks), see
[DEVELOPING.md](https://github.com/brunzema/tiltax/blob/main/DEVELOPING.md).

## Enabling float64

JAX computes in float32 unless 64-bit mode is enabled. tiltax works in both, but the one-off setup of a problem should
run in float64 for ill-conditioned covariance matrices such as GP kernel matrices (see [Precision](guide/precision.md)).
Enable it at the start of the program, before creating any arrays:

```python
import jax

jax.config.update("jax_enable_x64", True)
```

or set the environment variable `JAX_ENABLE_X64=1`. With 64-bit mode on, tiltax computes in the floating dtype of its
inputs, so float32 inputs still give float32 results.

## Checking the installation

```bash
python -c "import jax, tiltax; print(tiltax.__version__, jax.devices())"
```

lists the devices JAX found, e.g. `[CudaDevice(id=0)]` on a GPU machine or `[CpuDevice(id=0)]` otherwise.
