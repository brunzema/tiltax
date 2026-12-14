# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""Optional GPU kernel for the reordered Cholesky factorization of the setup (`tiltax._tilting.cholperm`), in NVIDIA
Warp (float32 and float64).

`cholperm` takes d dependent steps: choose the next variable (the one least likely to satisfy its bounds given the
previous ones), then compute its column of the factor. In XLA each step is a dozen small kernels, so on GPUs the
factorization is bound by their launches rather than by its arithmetic. Here one CUDA block takes one problem through
a panel of steps in a single launch: each thread owns the rows lane, lane + T, ... of the factor, the choice of the
variable is a block-wide reduction, and the new column is a dot product per row. The variables are never moved:
`pos` holds their positions in the order, the factor is built in the original row order and permuted once at the end.

For large d the steps run in panels of `PANEL`: within a panel the dot products only span the panel's columns, and
between panels one XLA matrix product subtracts the panel's contribution from the Schur complement (as LAPACK's pivoted
Cholesky does). Under `vmap` one launch takes the whole batch, one block per problem.

The math is that of `cholperm`, with the same tie-breaking (the first position among equal probabilities), so the order
is the same and the factor, the bounds, the smallest pivot and the path of conditional means agree to rounding; only
sums are taken in a different order. The kernel has no derivatives: `tiltax._tilting` wraps it in a `custom_jvp` whose
tangents are those of `cholperm` in the order found, which is what `cholperm` differentiates too (the order is
piecewise constant).
"""

import functools
import math

import jax.numpy as jnp
import numpy as np
import warp as wp
from jax import lax

from tiltax._warp import _SQRT_HALF, _check_dtype, _scalars

# One launch for all d steps up to this dimension, panels of PANEL steps above. On an RTX 5090 in float32, panels of
# 16 to 48 are within 10% of each other and 1.3x (d = 300) to 7x (d = 1000) faster than one launch; up to d = 128 one
# launch is as fast. A step costs about 2 us plus 1 us per row that each thread owns.
SINGLE_UP_TO = 128
PANEL = 32
MAX_THREADS = 256  # threads per problem, each owning ceil(d / threads) rows (any register count fits 256)

_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


@functools.cache
def _univariate(F):
    """`tiltax._univariate.normal_box_log_prob` and the mean of N(0, 1) truncated to [l, u] (`_tilting._density_terms`:
    (phi(l) - phi(u)) / P) in the Warp type F."""
    eps = float(np.finfo(np.float64 if F is wp.float64 else np.float32).eps)
    narrow_mass = eps**0.25
    _, _, log1mexp_, log_phic, narrow_log_mass = _scalars(F)

    @wp.func
    def box_log_prob(l: F, u: F):
        if u == l:
            return -F(wp.inf)
        h = u - l
        if h > F(0.0) and h < F(narrow_mass):
            return narrow_log_mass(F(0.5) * (l + u), h)
        a = l
        b = u
        if u < F(0.0):  # reflected to the upper tail
            a = -u
            b = -l
        if a >= F(0.0):
            la = log_phic(a)
            return la + log1mexp_(log_phic(b) - la)
        return wp.log(F(0.5) * (wp.erf(-a * F(_SQRT_HALF)) + wp.erf(b * F(_SQRT_HALF))))

    @wp.func
    def truncated_mean(l: F, u: F):
        w = box_log_prob(l, u)
        return wp.exp(F(-0.5) * l * l - w) * F(_INV_SQRT_2PI) - wp.exp(F(-0.5) * u * u - w) * F(_INV_SQRT_2PI)

    return box_log_prob, truncated_mean


@functools.cache
def _panel_call(F, T, R, reorder):
    """The kernel for a panel of steps of `cholperm`, T threads per problem (one CUDA block) owning R rows each; with
    `reorder=False` the variables are taken in the given order."""
    f64 = F is wp.float64
    eps = float(np.finfo(np.float64 if f64 else np.float32).eps)
    tiny = float(np.finfo(np.float64 if f64 else np.float32).tiny)
    sqrt_eps = math.sqrt(eps)
    box_log_prob, truncated_mean = _univariate(F)
    fvec = wp.types.vector(length=R, dtype=F)
    ivec = wp.types.vector(length=R, dtype=wp.int32)

    def panel(
        S: wp.array2d[F],  # (d, d) per problem: the Schur complement after the steps before this panel
        var: wp.array[F],  # (d,) per problem: the variances, diag(cov)
        lower: wp.array[F],  # (d,) per problem, as upper: the bounds of the centered variables
        upper: wp.array[F],
        top: wp.array[F],  # (1,) per problem: the largest variance
        first: wp.array[wp.int32],  # (1,) per problem: the first step of this panel
        steps: int,  # steps per panel
        d: int,
        slack: F,  # 64 d eps: the rounding allowance of a pivot per unit of the largest variance
        shift_in: wp.array[F],  # the state after the earlier panels, as the outputs below
        pos_in: wp.array[wp.int32],
        z_in: wp.array[F],
        mp_in: wp.array[F],
        # Outputs, written in full (the state is copied from the inputs first): inputs aliased to outputs come back
        # unchanged from inside XLA's loops on GPUs.
        Lp: wp.array2d[F],  # (steps, d) per problem: the panel's columns of the factor, as rows, by variable
        sumsq: wp.array[F],  # (d,): each row's sum of squares over the panel's columns
        shift: wp.array[F],  # (d,): each row of the factor times the path z
        pos: wp.array[wp.int32],  # (d,): the position of each variable in the order
        z: wp.array[F],  # (d,): the path of conditional means, by position
        mp: wp.array[F],  # (1,): the smallest pivot relative to its tolerance
    ):
        t = wp.tid()
        p = t // T  # the problem
        lane = t - p * T
        o = p * d
        po = p * steps
        j0 = first[p]
        tp = top[p]
        mpv = mp_in[p]
        none = d * d  # a key above every candidate's
        # Each thread's rows i = lane + r T stay in registers: their positions (-1 past d), variances, entries of the
        # Schur diagonal, bounds, sums of squares and shifts. Only the last two change, and they are also written out
        # for the threads that need them when their row is chosen (after the barriers of the reductions below).
        qs = ivec()
        vs = fvec()
        ds = fvec()
        los = fvec()
        ups = fvec()
        ss = fvec()
        shs = fvec()
        for r in range(wp.static(R)):
            i = lane + r * T
            qs[r] = -1
            if i < d:
                qs[r] = pos_in[o + i]
                vs[r] = var[o + i]
                ds[r] = S[o + i, i]
                los[r] = lower[o + i]
                ups[r] = upper[o + i]
                shs[r] = shift_in[o + i]
                sumsq[o + i] = F(0.0)
                shift[o + i] = shs[r]
                z[o + i] = z_in[o + i]
        for jj in range(steps):
            j = j0 + jj
            if j >= d:  # padding steps of the last panel
                for r in range(wp.static(R)):
                    i = lane + r * T
                    if i < d:
                        Lp[po + jj, i] = F(0.0)
            else:
                # The variable k at position kp >= j with the smallest probability, the first position among equal
                # ones (as argmin in cholperm); key = position * d + variable. Without reordering, the next one.
                k = j
                kp = j
                if wp.static(reorder):
                    best = F(wp.inf)
                    key = none
                    for r in range(wp.static(R)):
                        q = qs[r]
                        if q >= j:
                            s = wp.sqrt(wp.max(ds[r] - ss[r], F(eps) * wp.max(vs[r], F(eps) * tp)))
                            pr = box_log_prob((los[r] - shs[r]) / s, (ups[r] - shs[r]) / s)
                            if wp.isnan(pr):  # only from NaN inputs, whose results are NaN anyway
                                pr = F(wp.inf)
                            if pr < best or (pr == best and q * d + lane + r * T < key):
                                best = pr
                                key = q * d + lane + r * T
                    smallest = wp.tile_extract(wp.tile_min(wp.tile(best)), 0)
                    if best != smallest:
                        key = none
                    key = wp.tile_extract(wp.tile_min(wp.tile(key)), 0)
                    kp = key // d
                    k = key - kp * d
                else:
                    # a barrier (the reductions above are one too): row k was written by another thread
                    k = wp.tile_extract(wp.tile_min(wp.tile(j)), 0)

                vk = var[o + k]
                pivot = S[o + k, k] - sumsq[o + k]
                tol = wp.max(F(sqrt_eps) * vk + slack * tp, F(tiny))
                low = F(eps) * wp.max(vk, F(eps) * tp)
                ratio = -F(wp.inf)
                if vk >= -tol:
                    ratio = pivot / tol
                if wp.isnan(ratio) or ratio < mpv:  # NaN propagates, as in jnp.minimum
                    mpv = ratio
                Ljj = wp.sqrt(pivot)
                if pivot <= low:
                    Ljj = wp.sqrt(low)
                sk = shift[o + k]
                zj = truncated_mean((lower[o + k] - sk) / Ljj, (upper[o + k] - sk) / Ljj)

                for r in range(wp.static(R)):
                    i = lane + r * T
                    if i < d:
                        q = qs[r]
                        col = F(0.0)  # rows placed before j stay zero
                        if i == k:
                            col = Ljj
                            qs[r] = j
                        elif q >= j:
                            dot = F(0.0)
                            for m in range(jj):
                                dot += Lp[po + m, i] * Lp[po + m, k]
                            col = (S[o + k, i] - dot) / Ljj
                            ss[r] = ss[r] + col * col
                            shs[r] = shs[r] + col * zj
                            sumsq[o + i] = ss[r]
                            shift[o + i] = shs[r]
                            if q == j:  # the variable at position j takes k's place
                                qs[r] = kp
                        Lp[po + jj, i] = col
                if lane == 0:
                    z[o + j] = zj
        for r in range(wp.static(R)):
            i = lane + r * T
            if i < d:
                pos[o + i] = qs[r]
        if lane == 0:
            mp[p] = mpv

    kernel = wp.kernel(enable_backward=False, module="unique", module_options={"max_unroll": R})(panel)
    return wp.jax_kernel(kernel, num_outputs=6, block_dim=T)


def _threads(d):
    return min(MAX_THREADS, max(32, 1 << (d - 1).bit_length()))


def cholperm(cov, lower, upper, reorder=True, panel=None):
    """`tiltax._tilting.cholperm(cov, lower, upper, reorder)` by the kernel above, on float32 or float64 GPU arrays (no
    derivatives). `panel` (steps per launch) overrides the choice by dimension (for the benchmarks)."""
    dtype = cov.dtype
    F = _check_dtype(dtype)
    d = cov.shape[-1]
    if panel is None:
        panel = d if d <= SINGLE_UP_TO else PANEL
    b = min(panel, d)
    T = _threads(d)
    call = _panel_call(F, T, -(-d // T), reorder)
    var = jnp.diag(cov)
    top = jnp.max(var)
    slack = 64.0 * d * float(jnp.finfo(dtype).eps)

    def run(S, first, shift, pos, z, mp):
        Lp, _, shift, pos, z, mp = call(S, var, lower, upper, top[None], first, b, d, slack, shift, pos, z, mp,
                                        launch_dims=(T,), output_dims={"Lp": (b, d), "sumsq": (d,), "shift": (d,),
                                                                       "pos": (d,), "z": (d,), "mp": (1,)})
        return Lp, shift, pos, z, mp

    state = (jnp.zeros((d,), dtype), jnp.arange(d, dtype=jnp.int32), jnp.zeros((d,), dtype),
             jnp.full((1,), jnp.inf, dtype))
    if b == d:
        Lt, *state = run(cov, jnp.zeros((1,), jnp.int32), *state)
    else:
        def step(carry, _):
            S, first, *state = carry
            # The barrier keeps XLA from fusing the call with the copy of Lp into the stacked output, which it does by
            # duplicating the call (two launches per panel, for that copy and for the product below).
            Lp, *state = lax.optimization_barrier(run(S, first, *state))
            # The Schur complement after the panel. The precision is explicit: under `grad` the primal of the
            # custom_jvp is traced outside the callers' default_matmul_precision("highest").
            S = S - jnp.matmul(Lp.T, Lp, precision=lax.Precision.HIGHEST)
            return (S, first + b, *state), Lp

        nb = -(-d // b)
        (_, _, *state), Lps = lax.scan(step, (cov, jnp.zeros((1,), jnp.int32), *state), length=nb)
        Lt = Lps.reshape(nb * b, d)[:d]
    _, pos, z, mp = state
    perm = jnp.zeros((d,), int).at[pos].set(jnp.arange(d))
    return Lt.T[perm], lower[perm], upper[perm], perm, jnp.where(top > 0, mp[0], -jnp.inf), z
