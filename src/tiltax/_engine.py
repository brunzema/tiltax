# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""Exact accept-reject sampling, probability estimation and expectations from a prepared tilted proposal.

Shared by the truncated normal and the truncated Student-t. A prepared problem `t` is a frozen dataclass registered as a
pytree with the fields `loc`, `lower`, `upper`, `chol`, `perm`, `log_bound`, `acceptance_rate` and `converged`, and it
provides `_walk(v, backend)`, which maps uniforms v (`t._rows`, n) to proposals in whitened, reordered coordinates
(d, n) and their log likelihood ratios psi (n,), and `_weight_rows`, the number of leading rows of v that the weights
depend on (the last coordinate's draw never matters). Everything else here is common to both.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import sys
import warnings
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any, Self

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.scipy.special import logsumexp
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from jax.typing import ArrayLike

from tiltax._univariate import open_uniforms
from tiltax._walk import lattice_generator, lattice_uniforms

# The walks start their loops from values that are the same on every device, which the checks of shard_map reject.
try:
    from jax import shard_map

    _UNCHECKED = dict(check_vma=False)
except ImportError:  # JAX < 0.7
    from jax.experimental.shard_map import shard_map

    _UNCHECKED = dict(check_rep=False)

_MAX_BATCH_ELEMENTS = 2**27  # cap on proposals per round of `sample` times their dimension
_CHUNK_ELEMENTS = 2**24  # uniforms per chunk in the estimators, which bounds their memory for large n * d
_AXIS = "devices"  # the mesh axis of `devices=`


class Prepared:
    """Base of the prepared problems, frozen dataclasses built by their `create`. The fields are set by keyword, as JAX
    does when it rebuilds the pytree and `dataclasses.replace` does; a positional call is the mistake of taking the
    class for its constructor, and raises with a pointer to `create`."""

    def __init__(self, *args, **fields):
        name = type(self).__name__
        if args:
            raise TypeError(f"Build a {name} with {name}.create(...), which prepares the problem; the constructor only "
                            "takes the prepared fields by keyword.")
        names = _field_names(type(self))
        if missing := [f for f in names if f not in fields and not hasattr(type(self), f)]:
            raise TypeError(f"{name} is missing the fields {', '.join(missing)}; build it with {name}.create(...).")
        if unknown := set(fields) - set(names):
            raise TypeError(f"{name} has no fields {', '.join(sorted(unknown))}.")
        for k, v in fields.items():
            object.__setattr__(self, k, v)

    def _describe(self, batch, dtype, **structure):
        """The repr shared by all classes: Name(dim=..., <structure>, dtype=..., acceptance_rate=..., converged=...),
        with the batch shape instead of the last two for a batch of problems."""
        parts = [f"dim={self.dim}", *(f"{k}={v}" for k, v in structure.items())]
        if batch:
            parts.append(f"batch_shape={batch}")
        parts.append(f"dtype={dtype}")
        if not batch and _is_concrete(self.acceptance_rate, self.converged):
            parts += [f"acceptance_rate={float(self.acceptance_rate):.3g}", f"converged={bool(self.converged)}"]
        return f"{type(self).__name__}({', '.join(parts)})"


@functools.cache
def _field_names(cls):
    return tuple(f.name for f in dataclasses.fields(cls))


class Tilted(Prepared):
    """Sampling, probabilities and expectations, shared by `TruncatedMVN` and `TruncatedMVT`."""

    _backends = ("jax",)  # the backends of `_walk`; see `check_backend`

    @property
    def dim(self) -> int:
        """The dimension d."""
        return self.lower.shape[-1]

    def __repr__(self):
        return self._describe(self.chol.shape[:-2], self.chol.dtype)

    def sample(self, key: jax.Array, n: int, *, batch_size: int | None = None, max_rounds: int = 1000,
               return_info: bool = False, backend: str = "jax",
               devices: Sequence[jax.Device] | None = None) -> jax.Array | tuple[jax.Array, dict]:
        """Draws `n` exact iid samples from the truncated distribution.

        Proposals are drawn in rounds of `batch_size` and accepted by the minimax-tilting test until `n` are accepted.
        By default a round holds `n` proposals, or, if the pilot estimate of `acceptance_rate` is below ~0.3, n * 2^k
        with k chosen so that one round usually suffices; rounds hold at most 2^27 / d proposals. Under `jit`/`vmap`
        the round size must be static, so it is `n` (capped likewise); pass `batch_size` there for problems with low
        acceptance rates.

        Rows that could not be filled with accepted draws within `max_rounds` are NaN, and so are all rows if the
        setup did not converge (`converged` is False), so a result without NaN consists of exact draws only. Outside
        of tracing a shortfall warns, which costs one device-to-host read (about 0.1 ms on a GPU); with
        `return_info=True` there is no check and `info` tells.

        Samples are not differentiable (accept-reject is not a smooth function of the parameters); for gradients of
        expectations use `expectation` or `weighted_sample`.

        Args:
            key: a JAX random key.
            n: number of samples, a Python int (static under `jit`).
            batch_size: proposals per round (a Python int), see above.
            max_rounds: maximum number of rounds.
            return_info: also return a dict with `num_accepted` (rows filled with exact draws), `rounds`,
                `acceptance_rate` (observed) and `bound_violations` (proposals whose likelihood ratio exceeded the
                accept-reject bound, which should be 0; if not, the setup is inaccurate and the draws are not exact).
            backend: "jax", or "warp" to run the proposal walk as NVIDIA Warp kernels on GPU (truncated normal in
                float32 or float64, requires `warp-lang`; the same proposals as "jax" up to rounding, and the same
                gradients through `log_normalizer` and `weighted_sample`).
            devices: a sequence of D JAX devices (e.g. `jax.devices()`) to split the draws over (static under `jit`;
                n must be a multiple of D). Device i runs this sampler for n / D draws with a key of its own,
                `jax.random.split(key, D)[i]` (`key` itself if D = 1), so the shares are exact and iid and independent
                of each other; the samples are their concatenation, sharded over the devices along the first axis, and
                depend on the key and on D. `batch_size` and `max_rounds` are per device; `info` counts over all
                devices, with `rounds` the most that one device ran, and unfilled rows are NaN at the end of each
                device's share. Memory: if one device runs out of memory, the others wait forever in the final
                collective (the call hangs), and a device holds fewer draws than without `devices` in some cases,
                for a reason not yet known (on an H100: n / D up to 1e8 at d = 10 and 1e7 at d = 100 in float64 with
                backend "jax", against 2e8 and 2e7 without; 2.5e6 but not 5e6 at d = 1000 in float32, against 5e6;
                see the guide). Default: one device, as without the argument.

        Returns:
            Samples of shape (n, d) in the dtype of the problem; with `return_info=True`, `(samples, info)`.
        """
        self._check_unbatched("sample")
        _check_count(n)
        check_backend(self, backend)
        devices = _check_devices(devices)
        parts = len(devices or (None,))
        if n % parts:
            raise ValueError(f"n must be a multiple of the number of devices ({parts}), so that the samples split "
                             f"evenly over them; got n={n}.")
        if batch_size is None:  # per device
            batch_size = default_batch_size(self.acceptance_rate, n // parts, self.dim)
        _check_count(batch_size, "batch_size")
        key, t = _replicate(devices, key, self)
        x, info = _sample(key, t, n, batch_size, max_rounds, backend, devices)
        if return_info:
            return x, info
        warn_if_incomplete(info, n, self.converged)
        return x

    def log_normalizer(self, key: jax.Array, n: int = 10_000, *, qmc: bool = True, num_shifts: int = 12,
                       backend: str = "jax",
                       devices: Sequence[jax.Device] | None = None) -> tuple[jax.Array, jax.Array]:
        """Estimates log P(lower <= X <= upper) by tilted importance sampling (Botev's estimator).

        With `qmc=True` the n points come from `num_shifts` randomly shifted Richtmyer lattices (n / num_shifts each),
        otherwise they are iid. The estimate of P is unbiased, and the relative standard error is that of P, which is
        approximately the standard error of log P; it comes from the spread of the `num_shifts` independent lattice
        estimates (so it has num_shifts - 1 degrees of freedom), or of the iid weights. The error decreases about
        like 1/n with QMC (1/sqrt(n) iid) and is larger for problems with low acceptance rates.

        Gradients: `jax.grad` through `exp(log_p)` is an unbiased estimate of grad P (the variable order and the tilt
        are held fixed, which is valid because the estimator is unbiased for every tilt); through `log_p` it is the
        ratio grad P-hat / P-hat, a consistent estimate of grad log P with O(1/n) bias. The relative error has no
        meaningful gradient.

        Args:
            key: a JAX random key.
            n: number of points, a Python int (static under `jit`).
            qmc: randomly shifted lattice points (default) or iid points.
            num_shifts: number of independent lattice shifts, at least 2 (unused with `qmc=False`).
            backend: as in `sample`.
            devices: a sequence of D JAX devices to split the points over (static under `jit`). The lattices are
                split, not the shifts: device i walks the i-th of D consecutive ranges of the points of every shift (of
                the iid points with `qmc=False`), and the estimate and its error bar are formed from all of them as on
                one device. Each lattice is rounded up to D ranges of whole chunks (of at most 2^24 / d points), so it
                may hold more points than on one device; if n is a multiple of D * num_shifts and n / num_shifts <=
                2^24 / d, the points are those of one device, and so is the estimate up to rounding (iid points
                differ, as their keys are drawn per chunk). Default: one device.

        Returns:
            `(log_p, rel_err)`: the estimate of log P and the relative standard error of P.
        """
        self._check_unbatched("log_normalizer")
        _check_count(n)
        check_backend(self, backend)
        if qmc:  # iid points form a single group
            _check_shifts(num_shifts)
        devices = _check_devices(devices)
        if backend == "warp" and len(devices or ()) > 1:
            from tiltax import _warp

            if not _warp._plan(self.dim, self.chol.dtype)[1]:
                # On an H100 node, the process crashed on the second GPU (a Warp error in XLA's command-buffer capture)
                # at d = 1000 in float32 and float64; the fused walk (d = 10, 100) and `sample` worked.
                raise NotImplementedError("log_normalizer with backend='warp' on several devices is not supported in "
                                          "this dimension (Warp's per-block walk); use backend='jax'.")
        key, t = _replicate(devices, key, self)
        return _log_normalizer(key, t, n, qmc, num_shifts, backend, devices)

    def expectation(self, key: jax.Array, f: Callable[[jax.Array], Any], n: int = 10_000, *, qmc: bool = True,
                    num_shifts: int = 12, return_info: bool = False, backend: str = "jax") -> tuple:
        """Estimates E[f(X)] for X from the truncated distribution, without accept-reject.

        Self-normalized importance sampling with the tilted proposal: every proposal counts, weighted by its
        likelihood ratio w <= 1 instead of being accepted with probability w. The effective sample size is
        n E[w]^2 / E[w^2], at least acceptance_rate * n and much larger when the bound is loose (all weights small).
        With `qmc=True` the points come from `num_shifts` randomly shifted lattices, otherwise they are iid in
        `num_shifts` groups; each group gives an independent estimate, and their spread is the error bar. The
        estimator is a ratio and so consistent, with a bias of order 1/n; its gradient with respect to the
        problem's parameters is likewise consistent.

        Args:
            key: a JAX random key.
            f: maps one point (d,) to an array or a pytree of arrays. It is vmapped over points, and under `jit` it is
                static: pass the same function object to reuse the compilation.
            n: number of points, a Python int.
            qmc: randomly shifted lattice points (default) or iid points, as in `log_normalizer`.
            num_shifts: number of independent groups (lattice shifts), at least 2.
            return_info: also return a dict with `log_normalizer` (log P, as from `log_normalizer`),
                `effective_sample_size` (of the weights), `group_estimates` (the per-group estimates) and
                `group_log_normalizers` (the per-group estimates of log P).
            backend: as in `sample`.

        Returns:
            `(estimate, stderr)`, pytrees shaped like the output of f; with `return_info=True`, also `info`.
        """
        self._check_unbatched("expectation")
        _check_count(n)
        _check_shifts(num_shifts)
        check_backend(self, backend)
        estimate, stderr, info = _expectation(key, self, _OfX(f), n, qmc, num_shifts, backend)
        return (estimate, stderr, info) if return_info else (estimate, stderr)

    def weighted_sample(self, key: jax.Array, n: int, *, backend: str = "jax") -> tuple[jax.Array, jax.Array]:
        """Draws `n` iid tilted proposals and their log importance weights.

        For any f, sum(w f(x)) / sum(w) estimates E[f(X)] (see `expectation`), and mean(w) * exp(log_bound) estimates
        P(lower <= X <= upper). The weights are normalized to be at most 1 if the setup converged. Proposals are a
        differentiable function of the parameters (the variable order and the tilt held fixed), so weighted
        estimates can be differentiated.

        Args:
            key: a JAX random key.
            n: number of proposals, a Python int.
            backend: as in `sample`.

        Returns:
            `(x, log_w)`: proposals of shape (n, d) and their log weights (n,).
        """
        self._check_unbatched("weighted_sample")
        _check_count(n)
        check_backend(self, backend)
        return _weighted_sample(key, self, n, backend)

    @jax.default_matmul_precision("highest")
    def log_prob(self, x: ArrayLike, log_normalizer: ArrayLike) -> jax.Array:
        """The log density of the truncated distribution at points x (..., d), given its log normalizer.

        The density is the untruncated one divided by P = P(lower <= X <= upper) inside the box and 0 outside (log
        density -inf). P has no closed form: pass `log_normalizer`, the estimate `log_normalizer(key)[0]`, computed
        once and reused for any number of points; its relative error is the relative error of the density.
        Differentiable with respect to x and to the parameters of the problem (also through `log_normalizer`).

        Args:
            x: points of shape (..., d).
            log_normalizer: log P, e.g. from `log_normalizer`.

        Returns:
            The log density, of shape x.shape[:-1].
        """
        self._check_unbatched("log_prob")
        x = _check_points(x, self.dim, self.chol.dtype)
        _check_log_normalizer(log_normalizer)
        inside = jnp.all((x >= self.lower) & (x <= self.upper), axis=-1)
        return jnp.where(inside, self._log_density(x) - log_normalizer, -jnp.inf)

    def astype(self, dtype) -> Self:
        """Casts all floating-point fields, e.g. to prepare in float64 and sample in float32."""
        return jax.tree.map(lambda a: a.astype(dtype) if jnp.issubdtype(a.dtype, jnp.floating) else a, self)

    def _walk_from_key(self, key, n, backend):
        # The walk of open_uniforms(key, (rows, n)); a backend may draw the same uniforms in its kernel.
        return self._walk(open_uniforms(key, (self._rows, n), self.chol.dtype), backend)

    def _check_unbatched(self, method):
        if self.chol.ndim != 2:
            raise ValueError(
                f"This {type(self).__name__} holds a batch of problems (batch shape {self.chol.shape[:-2]}); call "
                f"`{method}` under jax.vmap, e.g. jax.vmap(lambda t, k: t.{method}(k, n))(batch, keys).")

    def _with_pilot(self, pilot):
        # The acceptance rate, roughly estimated from `pilot` iid proposals; it only sizes the rounds of `sample`, so it
        # needs no derivatives. On GPUs the walk is the Warp kernel where the problem has one (the same proposals to
        # rounding, in one launch instead of one per row).
        if not pilot:
            return self
        t = lax.stop_gradient(self)
        return dataclasses.replace(self, acceptance_rate=_pilot_rate(t, pilot, fast_backend(t)))


class NotPositiveDefiniteError(ValueError):
    """The covariance (or shape) matrix is not positive definite at the working precision."""


def _check_count(n, name="n"):
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1:
        raise ValueError(f"{name} must be a positive Python int (it fixes array shapes); got {n!r}.")


def _check_shifts(num_shifts):
    if not isinstance(num_shifts, (int, np.integer)) or num_shifts < 2:
        raise ValueError(f"num_shifts must be an int >= 2 (the error bar comes from their spread); got {num_shifts!r}.")


def _check_devices(devices):
    # a tuple of distinct devices (hashable, for a static argument), or None
    if devices is None:
        return None
    try:
        devices = tuple(devices)
    except TypeError:
        devices = ()
    if not devices or not all(isinstance(d, jax.Device) for d in devices):
        raise ValueError("devices must be a non-empty sequence of JAX devices, e.g. jax.devices() or "
                         "jax.devices()[:2].")
    if len(set(devices)) < len(devices):
        raise ValueError(f"devices must be distinct; got {devices}.")
    return devices


def _mesh(devices):
    return Mesh(np.asarray(devices, dtype=object), (_AXIS,))


def _on_devices(f, devices, in_specs, out_specs):
    # f under shard_map on a one-axis mesh of the devices
    return shard_map(f, mesh=_mesh(devices), in_specs=in_specs, out_specs=out_specs, **_UNCHECKED)


@functools.cache
def _replicated(devices):
    return NamedSharding(_mesh(devices), P())


def _replicate(devices, *args):
    # Outside of tracing, copies the arguments to all of the devices, as `jit` refuses arguments committed to other
    # devices. Checking first is faster than a device_put of arrays that are there already (~20 us against 100-300).
    leaves = jax.tree.leaves(args)
    if devices is None or not _is_concrete(*leaves):
        return args
    s = _replicated(devices)
    if all(getattr(a, "sharding", None) == s for a in leaves):
        return args
    return jax.device_put(args, s)


def _check_pilot(pilot):
    if not isinstance(pilot, (int, np.integer)) or pilot < 0:
        raise ValueError(f"pilot must be a non-negative int; got {pilot!r}.")


def _check_points(x, d, dtype):
    x = jnp.asarray(x, dtype)
    if x.ndim == 0 or x.shape[-1] != d:
        raise ValueError(f"x must have shape (..., {d}); got {x.shape}.")
    return x


# tiltax itself, and the wrappers of the decorators on its functions (JAX's `default_matmul_precision`, contextlib)
_INTERNAL = ("tiltax", "jax", "contextlib")


def warn_user(message, category=RuntimeWarning):
    """Warns at the first frame outside of tiltax and of the wrappers of its decorators, so that the warning points
    at the user's call, however deep in the package it is raised."""
    level, frame = 1, sys._getframe(1)
    while frame is not None and frame.f_globals.get("__name__", "").split(".")[0] in _INTERNAL:
        level, frame = level + 1, frame.f_back
    warnings.warn(message, category, stacklevel=level + 1)


def _check_log_normalizer(log_normalizer):
    if isinstance(log_normalizer, tuple):
        raise TypeError("log_normalizer is the estimate of log P, a scalar: pass `log_normalizer(key)[0]`, not the "
                        "pair (log_p, rel_err).")
    if jnp.ndim(log_normalizer) != 0:
        raise ValueError(f"log_normalizer must be a scalar (log P); got shape {jnp.shape(log_normalizer)}.")


def check_backend(owner, backend):
    """Raises for an unknown backend (ValueError) or one that `owner` does not support (NotImplementedError)."""
    if backend not in ("jax", "warp"):
        raise ValueError(f"Unknown backend {backend!r}; use 'jax' or 'warp'.")
    if backend not in owner._backends:
        raise NotImplementedError(f"{type(owner).__name__} supports backend='jax' only (the Warp backend runs the walk "
                                  "of the truncated normal: TruncatedMVN and the classes built on it).")


def fast_backend(owner):
    """"warp" if the computation runs on a GPU, `owner` supports the Warp walk in its dtype and Warp is installed;
    else "jax"."""
    if "warp" not in owner._backends or jax.default_backend() != "gpu":
        return "jax"
    if jnp.dtype(owner.chol.dtype) not in (jnp.dtype(jnp.float32), jnp.dtype(jnp.float64)):
        return "jax"
    try:
        from tiltax import _warp  # noqa: F401
    except ImportError:
        return "jax"
    return "warp"


def whitened_norm(chol, perm, loc, x):
    """The squared Mahalanobis norm of x (..., d) - loc under the matrix factored as chol chol^T after reordering by
    perm, and the log determinant of that matrix; NaN if the matrix is singular (a pivot at the rounding floor of
    `cholperm`), which has no density."""
    r = (x - loc)[..., perm]
    w = jax.scipy.linalg.solve_triangular(chol, r.reshape(-1, r.shape[-1]).T, lower=True)
    diag = jnp.diagonal(chol)
    singular = jnp.any(diag**2 <= 4.0 * jnp.finfo(chol.dtype).eps * jnp.max(jnp.sum(chol * chol, axis=1)))
    logdet = jnp.where(singular, jnp.nan, 2.0 * jnp.sum(jnp.log(diag)))
    return jnp.sum(w * w, axis=0).reshape(r.shape[:-1]), logdet


def _is_concrete(*arrays):
    return not any(isinstance(a, jax.core.Tracer) for a in arrays)


def standardize_matrix(owner, names, loc, cov, dtype):
    """`loc` (d,) (a scalar is broadcast) and `cov` (d, d) as arrays of `dtype`, checked, with cov symmetrized (and a
    warning if it is not symmetric); finiteness only outside of tracing. `names` are the user's names of the two."""
    loc, cov = jnp.asarray(loc, dtype), jnp.asarray(cov, dtype)
    if loc.ndim == 0 and cov.ndim == 2:  # a scalar location, broadcast like the bounds
        loc = jnp.broadcast_to(loc, cov.shape[:1])
    if loc.ndim != 1 or cov.shape != loc.shape * 2:
        raise ValueError(
            f"Expected {names[0]} of shape (d,) and {names[1]} of shape (d, d); got {loc.shape} and {cov.shape}. For a "
            f"batch of problems, vmap over create: jax.vmap({owner}.create)(...).")
    if loc.shape[0] == 0:
        raise ValueError("The dimension must be at least 1.")
    if not _is_concrete(cov):
        return loc, 0.5 * (cov + cov.T)
    # The checks run where the arrays are, and only their outcome is copied to the host (also when cov is a constant
    # of a traced function).
    with jax.ensure_compile_time_eval():
        cov, (asymmetric, finite) = _matrix_checks(loc if _is_concrete(loc) else jnp.zeros(loc.shape, dtype), cov)
        asymmetric, finite = np.asarray(asymmetric), np.asarray(finite)
    if asymmetric:
        warn_user(f"{names[1]} is not symmetric; its symmetric part ({names[1]} + {names[1]}.T) / 2 is used.")
    if _is_concrete(loc) and not finite:
        raise ValueError(f"{names[0]} and {names[1]} must be finite.")
    return loc, cov


@jax.jit
def _matrix_checks(loc, cov):
    # The symmetric part of cov, whether cov is asymmetric beyond rounding, and whether loc and cov are finite.
    eps = float(jnp.finfo(cov.dtype).eps)
    asymmetric = jnp.max(jnp.abs(cov - cov.T), initial=0.0) > math.sqrt(eps) * jnp.max(jnp.abs(cov), initial=0.0)
    cov = 0.5 * (cov + cov.T)
    return cov, jnp.stack([asymmetric, jnp.all(jnp.isfinite(loc)) & jnp.all(jnp.isfinite(cov))])


def check_bounds(lower, upper, rows="dimension"):
    """Outside of tracing, raises for NaN bounds or lower >= upper (`rows` names what the bounds are of)."""
    if not _is_concrete(lower, upper):
        return
    if isinstance(lower, jax.Array) or isinstance(upper, jax.Array):  # checked where they are
        with jax.ensure_compile_time_eval():
            nan, unordered = np.asarray(_bound_checks(lower, upper))
    else:
        lo, up = np.asarray(lower), np.asarray(upper)
        nan, unordered = np.isnan(lo).any() or np.isnan(up).any(), (up <= lo).any()
    if nan:
        raise ValueError("lower and upper must not be NaN.")
    if unordered:
        raise ValueError(f"upper must be strictly greater than lower in every {rows}.")


@jax.jit
def _bound_checks(lower, upper):
    return jnp.stack([jnp.any(jnp.isnan(lower)) | jnp.any(jnp.isnan(upper)), jnp.any(upper <= lower)])


def standardize(owner, names, loc, cov, lower, upper):
    """The problem as arrays of one floating dtype, checked: `loc` (d,), `cov` (d, d) symmetrized, and the bounds
    broadcast to (d,). Values (NaN, non-finite, lower < upper) are checked only outside of tracing."""
    dtype = jnp.result_type(*(jnp.asarray(a) for a in (loc, cov, lower, upper)), float)
    loc, cov = standardize_matrix(owner, names, loc, cov, dtype)
    d = loc.shape[0]
    lower, upper = jnp.asarray(lower, dtype), jnp.asarray(upper, dtype)
    try:
        lower, upper = jnp.broadcast_to(lower, (d,)), jnp.broadcast_to(upper, (d,))
    except ValueError:
        raise ValueError(f"lower and upper must be scalars or have shape ({d},); got {lower.shape} and "
                         f"{upper.shape}.") from None
    check_bounds(lower, upper)
    return dtype, loc, cov, lower, upper


def precision_hint(dtype):
    """The advice for ill-conditioned matrices in `dtype` (empty in float64)."""
    if jnp.dtype(dtype) == jnp.float64:
        return ""
    if jax.config.jax_enable_x64:
        return (" For ill-conditioned matrices, pass float64 arrays to `create`, then use `.astype(jnp.float32)` to "
                "sample fast in float32.")
    return (" For ill-conditioned matrices, enable float64 (jax.config.update('jax_enable_x64', True)) for `create`, "
            "then use `.astype(jnp.float32)` to sample fast in float32.")


def run_setup(greedy, searched, ordering, args, tol, max_iter):
    """Runs the setup `greedy(*args, tol, max_iter, perm)` or `searched(...)` for the requested variable ordering."""
    if isinstance(ordering, str):
        if ordering == "greedy":
            return greedy(*args, tol, max_iter)
        if ordering == "search":
            return searched(*args, tol=tol, max_iter=max_iter, key=jax.random.key(0))
        raise ValueError(f"Unknown ordering {ordering!r}; use 'greedy', 'search' or a permutation.")
    perm = jnp.asarray(ordering)
    d = args[0].shape[-1]
    if not jnp.issubdtype(perm.dtype, jnp.integer) or perm.shape[-1:] != (d,):
        raise ValueError(f"ordering must be 'greedy', 'search' or an integer permutation of range({d}).")
    if _is_concrete(perm) and perm.ndim == 1 and sorted(np.asarray(perm).tolist()) != list(range(d)):
        raise ValueError(f"ordering is not a permutation of range({d}).")
    return greedy(*args, tol, max_iter, perm)


def check_setup(parts, dtype, names, max_iter):
    """Outside of tracing: raises if the covariance is not positive definite, warns if the tilting solve failed.
    Removes the `positive_definite` flag from the prepared parts (under tracing, the parts are NaN instead)."""
    positive = parts.pop("positive_definite")
    converged = parts["converged"]
    if not _is_concrete(positive, converged):
        return parts
    precision = precision_hint(dtype)
    if not np.all(np.asarray(positive)):
        raise NotPositiveDefiniteError(f"{names[1]} is not positive definite in {jnp.dtype(dtype)}: a pivot of its "
                                       f"Cholesky factorization is negative beyond rounding.{precision}")
    if not np.all(np.asarray(converged)):
        warn_user(
            f"The tilting problem of minimax tilting did not converge in {jnp.dtype(dtype)} within max_iter="
            f"{max_iter} Newton steps. `sample` returns NaN for this problem; probabilities and expectations remain "
            f"valid estimates, but may have larger errors.{precision}")
    return parts


def warn_if_incomplete(info, n, converged=True):
    """Warns, outside of tracing, when some rows are NaN (out of rounds, or the setup failed) or the bound was
    exceeded."""
    count, violations = info["num_accepted"], info["bound_violations"]
    if not _is_concrete(count, violations, converged):
        return
    if not np.all(np.asarray(converged)):
        warn_user("The setup of this problem failed (converged is False), so all samples are NaN; see the warning of "
                  "`create`.")
    elif np.any(np.asarray(count) < n):
        warn_user(
            f"Only {int(np.min(np.asarray(count)))} of {n} samples were accepted within max_rounds; the remaining rows "
            "are NaN. Pass a larger max_rounds or batch_size, or return_info=True to check info['num_accepted'].")
    if np.any(np.asarray(violations) > 0):
        warn_user(
            f"{int(np.max(np.asarray(violations)))} proposals exceeded the accept-reject bound, so the setup is "
            "inaccurate and the samples are not exact. Prepare the problem in float64 or with a larger max_iter.")


def default_batch_size(acceptance_rate, n, d):
    """Proposals per round: `n` (a few rounds) for acceptance rates above ~0.3, else n * 2^k to need about one; at
    most 2^27 / d."""
    cap = max(1, _MAX_BATCH_ELEMENTS // d)
    if not _is_concrete(acceptance_rate) or np.ndim(acceptance_rate) != 0:
        return min(n, cap)
    if not math.isfinite(float(acceptance_rate)):  # no pilot estimate
        return min(n, cap)
    rounds = 1.25 / max(float(acceptance_rate), 1e-12)  # expected rounds of n, with a 25% margin
    if rounds <= 4:
        return min(n, cap)
    return min(n * 2 ** math.ceil(math.log2(rounds)), cap)


def _to_original(t, Z):
    # Z (n, d) in whitened, reordered coordinates -> X (n, d) in the original coordinates. Permuting the rows of the
    # factor, (Z @ chol.T)[:, inv] = Z @ chol[inv].T, avoids a gather over the n proposals. A problem may map its walk's
    # coordinates itself (`_to_x`).
    if hasattr(type(t), "_to_x"):
        return t._to_x(Z)
    x = Z @ t.chol[jnp.argsort(t.perm)].T + t.loc
    return jnp.clip(x, t.lower, t.upper)  # against rounding at the bounds


@jax.custom_jvp
def _not_differentiable(x):
    return x


@_not_differentiable.defjvp
def _not_differentiable_jvp(primals, tangents):
    raise TypeError("tiltax samples are not differentiable (accept-reject is not a smooth function of the "
                    "parameters). For gradients of expectations, use `expectation` or `weighted_sample`; to sample "
                    "inside a differentiated function without a gradient, sample from lax.stop_gradient(problem).")


@partial(jax.jit, static_argnames=("n", "batch_size", "max_rounds", "backend", "devices"))
@jax.default_matmul_precision("highest")
def _sample(key, t, n, batch_size, max_rounds, backend="jax", devices=None):
    # On one device, or on each of D `devices` for n / D draws with a key of its own; `info` from the counts of all.
    t = jax.tree.map(lambda a: _not_differentiable(a) if jnp.issubdtype(a.dtype, jnp.floating) else a, t)
    dtype = t.chol.dtype
    if devices is None:
        x, c = _accept_reject(key, t, n, batch_size, max_rounds, backend)
        c = jax.tree.map(lambda a: a[None], c)
    else:
        parts = len(devices)
        keys = key[None] if parts == 1 else jax.random.split(key, parts)

        def share(t, keys):
            x, c = _accept_reject(keys[0], t, n // parts, batch_size, max_rounds, backend)
            return x, jax.tree.map(lambda a: a[None], c)

        x, c = _on_devices(share, devices, (P(), P(_AXIS)), P(_AXIS))(t, keys)
    proposed = jnp.maximum(jnp.sum(c["rounds"]), 1).astype(dtype) * batch_size
    info = dict(num_accepted=jnp.sum(c["count"]), rounds=jnp.max(c["rounds"]),
                acceptance_rate=jnp.sum(c["total"]).astype(dtype) / proposed, bound_violations=jnp.sum(c["violations"]))
    return x, info


def _accept_reject(key, t, n, batch_size, max_rounds, backend):
    # The rounds of `sample` on one device: n draws (n, d), NaN where not filled, and the counts of the rounds.
    d = t.dim
    dtype = t.chol.dtype
    # A proposal violates the bound if its log likelihood ratio exceeds psi* by more than rounding.
    slack = math.sqrt(jnp.finfo(dtype).eps) * (1.0 + jnp.abs(t.log_bound))

    def cond(c):  # a problem whose setup failed draws nothing
        return (c["count"] < n) & (c["rounds"] < max_rounds) & t.converged

    def body(c):
        key, kp, ka = jax.random.split(c["key"], 3)
        Z, logw = t._walk_from_key(kp, batch_size, backend)
        excess = logw - t.log_bound
        accept = jnp.log(open_uniforms(ka, (batch_size,), dtype)) < excess
        pos = jnp.where(accept, c["count"] + jnp.cumsum(accept) - 1, n)
        n_acc = jnp.sum(accept)
        return dict(key=key, buf=c["buf"].at[pos].set(Z.T, mode="drop"), count=jnp.minimum(c["count"] + n_acc, n),
                    total=c["total"] + n_acc, rounds=c["rounds"] + 1,
                    violations=c["violations"] + jnp.sum(excess > slack))

    zero = jnp.asarray(0)
    init = dict(key=key, buf=jnp.full((n, d), jnp.nan, dtype), count=zero, total=zero, rounds=zero, violations=zero)
    c = lax.while_loop(cond, body, init)
    Z = jnp.where(t.converged, c["buf"], jnp.nan)  # rows not filled within max_rounds are still NaN
    counts = dict(count=jnp.where(t.converged, c["count"], 0), total=c["total"], rounds=c["rounds"],
                  violations=c["violations"])
    return _to_original(t, Z), counts


@partial(jax.jit, static_argnames=("n", "backend"))
@jax.default_matmul_precision("highest")
def _weighted_sample(key, t, n, backend):
    Z, logw = t._walk_from_key(key, n, backend)
    return _to_original(t, Z.T), logw - t.log_bound


def _chunking(per, d):
    chunk = max(1, min(per, _CHUNK_ELEMENTS // d))
    chunks = -(-per // chunk)
    return chunk, chunks, chunks * chunk, max(1, _CHUNK_ELEMENTS // (chunk * d))


@partial(jax.jit, static_argnames=("n", "qmc", "num_shifts", "backend", "devices"))
@jax.default_matmul_precision("highest")
def _log_normalizer(key, t, n, qmc, num_shifts, backend="jax", devices=None):
    if devices is None:
        logw = _log_weights(key, t, n, qmc, num_shifts, backend)
    else:  # the log weights (groups, points per group), sharded along the points and reduced as on one device
        share = lambda t, key: _log_weights(key, t, n, qmc, num_shifts, backend, lax.axis_index(_AXIS), len(devices))
        logw = _on_devices(share, devices, (P(), P()), P(None, _AXIS))(t, key)
    groups, per = logw.shape
    est = logsumexp(logw, axis=1) - jnp.log(per)
    log_p = logsumexp(est) - jnp.log(groups)
    if qmc:
        rel_err = jnp.std(jnp.exp(est - log_p), ddof=1) / jnp.sqrt(groups)
    else:
        rel_err = jnp.std(jnp.exp(logw - log_p), ddof=1) / jnp.sqrt(per)
    return log_p, rel_err


@partial(jax.jit, static_argnames=("pilot", "backend"))
def _pilot_rate(t, pilot, backend):
    # The acceptance rate of `_with_pilot`: P / exp(psi*) from `pilot` iid proposals, at most 1.
    log_p, _ = _log_normalizer(jax.random.key(0), t, pilot, False, 1, backend)
    return jnp.minimum(jnp.exp(log_p - t.log_bound), 1.0)


def _log_weights(key, t, n, qmc, num_shifts, backend, part=0, parts=1):
    # The log weights (groups, chunks * chunk) of part `part` of `parts`: for every lattice shift, the points of the
    # part-th of `parts` consecutive ranges of whole chunks (iid points: those chunks, with a key per chunk).
    rows, k = t._rows, t._weight_rows
    dtype = t.chol.dtype
    groups = num_shifts if qmc else 1  # independent estimates: one per lattice shift, or a single iid group
    chunk, chunks, per, batch = _chunking(-(-n // (groups * parts)), rows)  # chunks of one range
    alpha = lattice_generator(k)
    shifts = jax.random.bits(key, (groups, k), jnp.uint32)

    def chunk_logw(item):
        c = part * chunks + item % chunks  # the chunk's place in its lattice
        if qmc:
            v = lattice_uniforms(alpha, shifts[item // chunks], (c * chunk).astype(jnp.uint32), chunk, dtype,
                                 pad=rows - k)
        else:
            v = open_uniforms(jax.random.fold_in(key, c), (rows, chunk), dtype)
        return t._walk(v, backend)[1]

    return lax.map(chunk_logw, jnp.arange(groups * chunks), batch_size=batch).reshape(groups, per)


class StaticFunction:
    """Wraps a user function as a static argument of a jitted estimator: hashes and compares like the function, so
    the compilation is reused for the same function object. Subclasses define `__call__(x, eps, aux)`."""

    def __init__(self, f):
        self.f = f

    def __hash__(self):
        return hash(self.f)

    def __eq__(self, other):
        return type(other) is type(self) and other.f == self.f


class _OfX(StaticFunction):
    def __call__(self, x, eps, aux):
        return self.f(x)


@partial(jax.jit, static_argnames=("g", "n", "qmc", "num_shifts", "backend", "noise"))
@jax.default_matmul_precision("highest")
def _expectation(key, t, g, n, qmc, num_shifts, backend="jax", noise=None, aux=None):
    # Self-normalized importance sampling with the tilted proposal: E[f(X)] = E_g[f w] / E_g[w], w = e^(psi - psi*)
    # <= 1. Each of `num_shifts` groups (one lattice shift, or iid points) gives an independent ratio estimate, whose
    # spread is the error bar. g(x, eps, aux) gets the iid random variables eps = noise(key, chunk, dtype, aux)
    # (chunk, k) of each point and the traced `aux` (used by the linear constraints, whose points are functions of a
    # box-truncated proposal and of random noise).
    rows = t._rows
    dtype = t.chol.dtype
    groups = num_shifts
    chunk, chunks, per, batch = _chunking(-(-n // groups), rows)
    k_shift, k_iid, k_noise = jax.random.split(key, 3)
    alpha = lattice_generator(rows)  # every coordinate matters now, the last one included
    shifts = jax.random.bits(k_shift, (groups, rows), jnp.uint32)

    def chunk_sums(item):
        if qmc:
            start = (item % chunks * chunk).astype(jnp.uint32)
            v = lattice_uniforms(alpha, shifts[item // chunks], start, chunk, dtype)
        else:
            v = open_uniforms(jax.random.fold_in(k_iid, item), (rows, chunk), dtype)
        Z, logw = t._walk(v, backend)
        X = _to_original(t, Z.T)
        w = jnp.exp(logw - t.log_bound)
        k = jax.random.fold_in(k_noise, item)
        eps = jnp.zeros((chunk, 0), dtype) if noise is None else noise(k, chunk, dtype, aux)
        F = jax.vmap(g, in_axes=(0, 0, None))(X, eps, aux)
        # proposals of weight 0 may lie outside the support (rows checked by rejection, folded walks): f may be NaN
        keep = lambda a: jnp.where((w > 0).reshape((-1,) + (1,) * (a.ndim - 1)), a, 0)
        return jnp.sum(w), jnp.sum(w * w), jax.tree.map(lambda a: jnp.tensordot(w, keep(a), axes=1), F)

    sw, sw2, swf = lax.map(chunk_sums, jnp.arange(groups * chunks), batch_size=batch)
    by_group = lambda a: a.reshape((groups, chunks) + a.shape[1:]).sum(1)
    sw_g, swf_g = by_group(sw), jax.tree.map(by_group, swf)
    per_group = jax.tree.map(lambda a: a / sw_g.reshape((groups,) + (1,) * (a.ndim - 1)), swf_g)
    total = jnp.sum(sw_g)
    estimate = jax.tree.map(lambda a: jnp.sum(a, 0) / total, swf_g)
    stderr = jax.tree.map(lambda a: jnp.std(a, axis=0, ddof=1) / jnp.sqrt(groups), per_group)
    info = dict(log_normalizer=jnp.log(total / (groups * per)) + t.log_bound,
                effective_sample_size=total**2 / jnp.sum(sw2), group_estimates=per_group,
                group_log_normalizers=jnp.log(sw_g / per) + t.log_bound)
    return estimate, stderr, info
