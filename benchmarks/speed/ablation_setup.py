"""Ablation of the setup's speed-ups on GPUs (sec:setup-gpu, commit b2e3880): `TruncatedMVN.create` in float64 with
each change turned off alone, and the changes turned on one after the other from the library before them to now.

    python -m benchmarks.speed.ablation_setup [dims]      # dims: comma-separated, default 10,30,100,300,1000

The changes, in the order in which the chain turns them on, and what replaces each when it is off (module attributes
swapped for the duration of a configuration, then jax.clear_caches() so that the setup is traced again):

    reorder     the JAX reordering keeps the permutation    `cholperm` of ae5af61, which permutes cov at every step
    kernel      the Warp kernel for the reordering          _tilting.SETUP_KERNEL = "never" (the JAX reordering)
    schur       Newton steps by the Schur complement        _tilting.SCHUR_FROM above every d (the LU of the Jacobian)
    pilot       the pilot on the Warp walk                  `Tilted._with_pilot` of ae5af61 (the JAX walk)
    linesearch  the line search inside the Newton loop      `_newton` of ae5af61 (a nested while loop)
    checks      the input checks on the device              `standardize_matrix`, `check_bounds` and
                                                            `TruncatedMVN.create` of ae5af61 (NumPy checks on the host)

The replacements are the functions of ae5af61 (b2e3880's parent), copied below; `_newton` gains only the `solve`
argument of the current one, so that it combines with `schur`. With `kernel` on, `reorder` has no effect on GPUs, so
it is turned off alone with the kernel off too. The end points are also measured with the library itself: ae5af61,
extracted by `benchmarks.common.legacy_source` and run in a subprocess with it first on the path ("legacy"), before
this process touches the GPU.

Per configuration and d (Botev's orthant, as benchmarks/speed/setup.py): the median time of `create` (default pilot
of 256), the kernels per call and the time the GPU is busy with them (a profiler trace), the bound psi* and a hash of
the order (the same for every configuration, to rounding); and, for the chain, `jax.jit(jax.vmap(create))` on B
random problems.
"""

import contextlib
import dataclasses
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import lax

from benchmarks.common import ROOT, legacy_source, median_time, orthant_problem, random_problem, save
from benchmarks.speed.setup import device_trace
from tiltax import _engine, _tilting, _tmvn
from tiltax._tmvn import TruncatedMVN
from tiltax._univariate import NARROW, normal_box_log_prob

LEGACY = "ae5af6184e110d079ee59f78db51f88b5f9bd8f2"  # b2e3880~1, the library before the setup's rewrite
DIMS = [10, 30, 100, 300, 1000]
BATCHES = [(10, 1000), (50, 1000)]  # (d, B)
CHAIN = ["reorder", "kernel", "schur", "pilot", "linesearch", "checks"]


# ------------------------------------------------------------------------------- the functions of ae5af61, verbatim


def cholperm_permuting(cov, lower, upper, reorder=True):
    """ae5af61's `_tilting.cholperm`: swaps rows and columns of cov (and rows of L) at every step."""
    d = cov.shape[-1]
    eps = float(jnp.finfo(cov.dtype).eps)
    idx = jnp.arange(d)
    top = lax.stop_gradient(jnp.max(jnp.diag(cov)))

    def floor(var):  # the smallest pivot used
        return eps * jnp.maximum(var, eps * top)

    def tolerance(var):  # how negative a pivot may be from rounding
        return jnp.maximum(math.sqrt(eps) * var + 64.0 * d * eps * top, jnp.finfo(cov.dtype).tiny)

    def body(j, carry):
        cov, L, lower, upper, perm, z, min_pivot = carry
        if reorder:
            cov_, L_, lower_, upper_ = lax.stop_gradient((cov, L, lower, upper))
            var = jnp.diag(cov_)
            s = var - jnp.sum(L_ * L_, axis=1)
            s = jnp.sqrt(jnp.maximum(s, floor(var)))
            shift = L_ @ z
            pr = normal_box_log_prob((lower_ - shift) / s, (upper_ - shift) / s)
            k = jnp.argmin(jnp.where(idx >= j, pr, jnp.inf))

            swap = idx.at[j].set(k).at[k].set(j)
            cov = cov[swap][:, swap]
            L = L[swap]
            lower, upper, perm = lower[swap], upper[swap], perm[swap]

        var = cov[j, j]
        pivot = var - jnp.sum(L[j] * L[j])
        tol, low = lax.stop_gradient((tolerance(var), floor(var)))
        min_pivot = jnp.minimum(min_pivot, jnp.where(var >= -tol, pivot / tol, -jnp.inf))
        Ljj = jnp.sqrt(jnp.where(pivot <= low, low, pivot))
        col = (cov[:, j] - L @ L[j]) / Ljj
        L = L.at[:, j].set(jnp.where(idx > j, col, jnp.where(idx == j, Ljj, 0.0)))

        Lj, Ljj_, lj, uj = lax.stop_gradient((L[j], Ljj, lower[j], upper[j]))
        shift = Lj @ z
        tl, tu = (lj - shift) / Ljj_, (uj - shift) / Ljj_
        pl, pu = _tilting._density_terms(tl, tu)
        z = z.at[j].set(pl - pu)
        return cov, L, lower, upper, perm, z, min_pivot

    init = (cov, jnp.zeros_like(cov), lower, upper, idx, jnp.zeros_like(lower), jnp.asarray(jnp.inf, cov.dtype))
    _, L, lower, upper, perm, z, min_pivot = lax.fori_loop(0, d, body, init)
    return L, lower, upper, perm, jnp.where(top > 0, min_pivot, -jnp.inf), z


def newton_nested(fun, y0, tol, max_iter, admissible=None, floor=None, solve=jnp.linalg.solve):
    """ae5af61's `_tilting._newton`: the line search in a while loop nested in that of the Newton steps."""
    if floor is None:
        floor = lambda y: 0.0

    def small(g, y):
        return jnp.all(jnp.abs(g) <= tol + floor(y))

    def merit(y):
        g = fun(y)
        f = 0.5 * jnp.sum(g * g)
        ok = ~jnp.isnan(f) if admissible is None else ~jnp.isnan(f) & admissible(y)
        return jnp.where(ok, f, jnp.inf)

    def cond(carry):
        _, it, done = carry
        return (~done) & (it < max_iter)

    def body(carry):
        y, it, _ = carry
        g, jac = fun(y, True)
        converged = small(g, y)
        step = solve(jac, -g)
        step = jnp.where(jnp.all(jnp.isfinite(step)), step, -g)
        f0 = 0.5 * jnp.sum(g * g)

        def ls_cond(state):
            t, f = state
            return (f > (1.0 - 1e-4 * t) * f0) & (t > 1e-8)

        def ls_body(state):
            t, _ = state
            return t * 0.5, merit(y + 0.5 * t * step)

        t, f = lax.while_loop(ls_cond, ls_body, (jnp.ones((), y.dtype), merit(y + step)))
        stalled = ~(f < f0)
        y = jnp.where(converged | stalled, y, y + t * step)
        return y, it + 1, converged | stalled

    y, it, _ = lax.while_loop(cond, body, (y0, 0, jnp.asarray(False)))
    return y, small(fun(y), y), it


def with_pilot_jax(self, pilot):
    """ae5af61's `Tilted._with_pilot`: the pilot on the JAX walk."""
    if not pilot:
        return self
    log_p, _ = _engine._log_normalizer(jax.random.key(0), self, pilot, False, 1)
    return dataclasses.replace(self, acceptance_rate=jnp.minimum(jnp.exp(log_p - self.log_bound), 1.0))


def standardize_matrix_host(owner, names, loc, cov, dtype):
    """ae5af61's `_engine.standardize_matrix`: symmetry and finiteness checked with NumPy on the host."""
    loc, cov = jnp.asarray(loc, dtype), jnp.asarray(cov, dtype)
    if loc.ndim == 0 and cov.ndim == 2:
        loc = jnp.broadcast_to(loc, cov.shape[:1])
    if loc.ndim != 1 or cov.shape != loc.shape * 2:
        raise ValueError(f"Expected {names[0]} of shape (d,) and {names[1]} of shape (d, d).")
    if loc.shape[0] == 0:
        raise ValueError("The dimension must be at least 1.")
    if _engine._is_concrete(cov):
        c = np.asarray(cov)
        if np.max(np.abs(c - c.T), initial=0.0) > math.sqrt(np.finfo(c.dtype).eps) * np.max(np.abs(c), initial=0.0):
            _engine.warn_user(f"{names[1]} is not symmetric; its symmetric part ({names[1]} + {names[1]}.T) / 2 is "
                              "used.")
    cov = 0.5 * (cov + cov.T)
    if _engine._is_concrete(loc, cov) and not (np.isfinite(np.asarray(loc)).all()
                                               and np.isfinite(np.asarray(cov)).all()):
        raise ValueError(f"{names[0]} and {names[1]} must be finite.")
    return loc, cov


def check_bounds_host(lower, upper, rows="dimension"):
    """ae5af61's `_engine.check_bounds`: with NumPy on the host."""
    if not _engine._is_concrete(lower, upper):
        return
    lo, up = np.asarray(lower), np.asarray(upper)
    if np.isnan(lo).any() or np.isnan(up).any():
        raise ValueError("lower and upper must not be NaN.")
    if (up <= lo).any():
        raise ValueError(f"upper must be strictly greater than lower in every {rows}.")


def create_host_checks(cls, loc, cov, lower, upper, *, tol=None, max_iter=100, pilot=256, ordering="greedy"):
    """ae5af61's `TruncatedMVN.create`: the flags of the setup and the narrow intervals read one at a time."""
    dtype, loc, cov, lower, upper = _engine.standardize("TruncatedMVN", ("loc", "cov"), loc, cov, lower, upper)
    _engine._check_pilot(pilot)
    if tol is None:
        tol = _tilting.default_tol(dtype)
    parts = _engine.run_setup(_tilting.prepare_jit, _tilting.prepare_searched, ordering, (loc, cov, lower, upper), tol,
                              max_iter)
    parts = _engine.check_setup(parts, dtype, ("loc", "cov"), max_iter)
    width = parts["scaled_upper"] - parts["scaled_lower"]
    narrow = not _engine._is_concrete(width) or bool(np.any(np.asarray(width) < NARROW))
    t = cls(loc=loc, lower=lower, upper=upper, acceptance_rate=jnp.full((), jnp.nan, dtype), narrow=narrow, **parts)
    return t._with_pilot(pilot)


# ------------------------------------------------------------------------------------------------- configurations


def _swaps(features):
    # (owner, attribute, replacement) for every change that is off
    off = set(CHAIN) - set(features)
    out = []
    if "reorder" in off:
        out.append((_tilting, "cholperm", cholperm_permuting))
    if "kernel" in off:
        out.append((_tilting, "SETUP_KERNEL", "never"))
    if "schur" in off:
        out.append((_tilting, "SCHUR_FROM", 1 << 30))
    if "pilot" in off:
        out.append((_engine.Tilted, "_with_pilot", with_pilot_jax))
    if "linesearch" in off:
        out.append((_tilting, "_newton", newton_nested))
    if "checks" in off:
        out += [(_engine, "standardize_matrix", standardize_matrix_host), (_engine, "check_bounds", check_bounds_host),
                (_tmvn.TruncatedMVN, "create", classmethod(create_host_checks))]
    return out


@contextlib.contextmanager
def configured(features):
    """The library with only `features` (names from CHAIN) on."""
    saved = []
    for owner, name, value in _swaps(features):
        saved.append((owner, name, vars(owner)[name]))
        setattr(owner, name, value)
    jax.clear_caches()
    try:
        yield
    finally:
        for owner, name, value in reversed(saved):
            setattr(owner, name, value)
        jax.clear_caches()


def configurations():
    """(name, features): the chain from all off ("old") to all on ("current"), then each change off alone."""
    out = [("old" if i == 0 else "current" if i == len(CHAIN) else f"+{CHAIN[i - 1]}", CHAIN[:i])
           for i in range(len(CHAIN) + 1)]
    for f in CHAIN:
        if f == "reorder":  # without effect while the kernel is on
            out.append(("no kernel", [g for g in CHAIN if g != "kernel"]))
            out.append(("no kernel, no reorder", [g for g in CHAIN if g not in ("kernel", "reorder")]))
        elif f != "kernel" and f != CHAIN[-1]:  # the chain's last step already has the last change off alone
            out.append((f"no {f}", [g for g in CHAIN if g != f]))
    return out


# ------------------------------------------------------------------------------------------------------ measurements


def single(d):
    mean, cov, lower, upper = (jnp.asarray(a) for a in orthant_problem(d))
    create = lambda: TruncatedMVN.create(mean, cov, lower, upper)
    t = create()
    rec = dict(kind="single", d=d, time=median_time(create), log_bound=float(t.log_bound),
               converged=bool(t.converged), order=hashlib.sha1(np.asarray(t.perm, np.int64).tobytes()).hexdigest()[:12])
    trace = device_trace(create)
    if trace is not None:
        rec.update(kernels=trace["kernels"], busy=trace["busy"])
    return rec


def batch(d, B):
    rng = np.random.default_rng(0)
    args = [jnp.asarray(np.stack(a)) for a in zip(*(random_problem(d, rng) for _ in range(B)))]
    create = jax.jit(jax.vmap(TruncatedMVN.create))
    t = create(*args)
    return dict(kind="batch", d=d, B=B, time=median_time(lambda: create(*args)),
                converged=float(np.mean(np.asarray(t.converged))))


def measure(dims, label, batches=True):
    recs = []
    for d in dims:
        recs.append(single(d))
        print(label, {k: (f"{v * 1e3:.3f} ms" if k in ("time", "busy") else v) for k, v in recs[-1].items()},
              flush=True)
    for d, B in BATCHES if batches else []:
        recs.append(batch(d, B))
        print(label, {k: (f"{v * 1e3:.3f} ms" if k == "time" else v) for k, v in recs[-1].items()}, flush=True)
    return recs


def legacy(dims):
    """The records of the library at LEGACY, measured in a subprocess (None if it cannot be extracted)."""
    try:
        src = legacy_source(LEGACY)
    except RuntimeError as e:
        print(f"skipping the legacy library: {e}", flush=True)
        return None
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "legacy.json")
        path = [str(src), str(ROOT)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
        env = os.environ | {"PYTHONPATH": os.pathsep.join(path), "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
        dims_arg = ",".join(map(str, dims))
        subprocess.run([sys.executable, "-m", "benchmarks.speed.ablation_setup", "--legacy", dims_arg, out], env=env,
                       cwd=ROOT, check=True)
        with open(out) as f:
            return json.load(f)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--legacy"]:  # the worker of legacy(): this module with the old library imported
        import tiltax

        assert LEGACY in tiltax.__file__, f"expected the legacy library, imported {tiltax.__file__}"
        recs = measure([int(a) for a in sys.argv[2].split(",")], "legacy")
        with open(sys.argv[3], "w") as f:
            json.dump(recs, f)
        sys.exit()
    dims = [int(a) for a in sys.argv[1].split(",")] if len(sys.argv) > 1 else DIMS
    records = [dict(r, config="legacy", features=None) for r in legacy(dims) or []]  # first: before the GPU is in use
    for i, (name, features) in enumerate(configurations()):
        with configured(features):  # the batches for the chain only
            records += [dict(r, config=name, features=features) for r in measure(dims, name, i <= len(CHAIN))]
    save("ablation_setup", records, dims=dims, batches=BATCHES, chain=CHAIN, legacy=LEGACY,
         device=str(jax.devices()[0].device_kind))
