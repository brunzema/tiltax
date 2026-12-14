# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""Optional GPU kernels for the tilted walk of the truncated normal, written in NVIDIA Warp (float32 and float64).

Inside a block of B rows the walk is sequential for each proposal but independent across proposals, so one thread
takes one proposal through all B rows: its z values stay in registers (the loops are unrolled for the static B), the
truncated-normal inverse CDF runs with real branches instead of evaluating every case as the JAX version must, and the
factor entries are warp-uniform loads. The math mirrors `tiltax._univariate` in either precision (same uniforms give
the same proposals up to rounding), the narrow-interval branches included (compiled in only if the problem may need
them).

The earlier blocks enter in one of two ways, chosen by dimension and dtype (`_plan`): the fused walk is one kernel per
call, in which each thread accumulates them from the rows of Z it has already written; the per-block walk adds them
with one XLA matrix product per block and launches one kernel per block. The first saves the launches and the round
trips of Z through memory, the second reads Z in tiles, which wins once the walk has many blocks. `sample` draws the
uniforms in the kernel (`tilted_walk_from_key`): the Threefry-2x32 counter stream of `jax.random.uniform` followed by
`open_uniforms`, so the proposals are those of `tilted_walk(..., open_uniforms(key, (d, n), dtype))`, without
materializing the (d, n) uniforms. Under `vmap` (a batch of problems, or the chunks of the estimators) one launch walks
the whole batch.

Gradients: the kernels have no adjoint; the walks are `jax.custom_vjp`s whose backward pass differentiates the JAX
walk (recomputing the forward pass in JAX), so `grad` through `log_normalizer` costs about what it does with
backend="jax" and gives the same gradient up to rounding.
"""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import warp as wp
from jax import lax

# Keep Warp's per-module build and load messages out of the user's output (warnings still show).
if hasattr(wp, "LOG_WARNING"):
    wp.config.log_level = max(wp.config.log_level, wp.LOG_WARNING)
else:  # older Warp
    wp.config.quiet = True

# Which walk, by dimension and dtype; measured on an H100 on the orthant problem, with tuning scripts removed from the
# repository after commit 29d92e4 (benchmarks/speed/ablation_walk.py re-measures one point of each choice):
#
#   d             dtype     walk                      rows per block   rows of Z loaded at a time
#   <= 32         either    fused (a single block)    d                -
#   33 .. 192     float32   fused                     16               4
#   33 .. 128     float64   fused                     16               1
#   up to 1000    either    per block                 16               -
#   1000 and up   either    per block                 32               -
#
# In float32 the fused walk is ahead up to d = 192 (9.3 ms against 10.8 ms per block at n = 7e5) and behind from 256
# (11.4 ms against 10.6), and 2x slower than JAX at d = 1000, where the per-block walk is 1.2-1.3x faster than JAX.
# Blocks of 32 rows spill and lose to 16 up to d = 512, but need half the passes over Z and win at d = 1000 (21.8 ms
# against 23.8 in float32, 41 against 49 in float64). Loading four rows of Z at a time hides the latency of the fused
# loop over the earlier blocks in float32 (1.5x at d = 256) and does not help in float64.
SINGLE_UP_TO = 32
FUSED_UP_TO = {jnp.dtype(jnp.float32): 192, jnp.dtype(jnp.float64): 128}
FUSED_BLOCK = 16
PER_BLOCK_BLOCK = ((1000, 32), (0, 16))  # (from d, rows per block), largest first
FUSED_UNROLL = {jnp.dtype(jnp.float32): 4, jnp.dtype(jnp.float64): 1}
BLOCK_DIM = 256  # threads per CUDA block
VMAP_METHOD = "broadcast_all"  # one launch for a vmapped batch ("sequential": one per element, for comparison)

_SQRT_HALF = 0.7071067811865476
_SQRT2 = 1.4142135623730951
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
_LOG_HALF = math.log(0.5)
# Cephes' ndtri for p < exp(-32) (z >= 8), highest degree last
_P2 = (3.23774891776946035970, 6.91522889068984211695, 3.93881025292474443415, 1.33303460815807542389,
       2.01485389549179081538e-1, 1.23716634817820021358e-2, 3.01581553508235416007e-4, 2.65806974686737550832e-6,
       6.23974539184983293730e-9)
_Q2 = (1.0, 6.02427039364742014255, 3.67983563856160859403, 1.37702099489081330271, 2.16236993594496635890e-1,
       1.34204006088543189037e-2, 3.28014464682127739104e-4, 2.89247864745380683936e-6, 6.79019408009981274425e-9)

_WP = {jnp.dtype(jnp.float32): wp.float32, jnp.dtype(jnp.float64): wp.float64}


@functools.cache
def _scalars(F):
    """Scalar helpers for the Warp type F, shared by the walk and the setup's kernel: log1p, expm1, log(1 - exp(x)),
    log P(Z > a) for a >= 0, and the log mass of a narrow interval (`tiltax._univariate._narrow_log_mass`)."""
    f64 = F is wp.float64
    # erfc of a / sqrt(2) is representable down to a ~ 13 in float32 and ~ 37 in float64; beyond, the Mills series
    # (four terms in float32, six in float64, as in tiltax._univariate.log_ndtr)
    erfc_up_to = 36.0 if f64 else 12.0

    @wp.func
    def log1p_(x: F):
        u = F(1.0) + x
        if u == F(1.0):
            return x
        return wp.log(u) * x / (u - F(1.0))

    @wp.func
    def expm1_(x: F):
        u = wp.exp(x)
        if u == F(1.0):
            return x
        if u - F(1.0) == F(-1.0):
            return F(-1.0)
        return (u - F(1.0)) * x / wp.log(u)

    @wp.func
    def log1mexp_(x: F):
        # log(1 - exp(x)) for x <= 0.
        if x > F(_LOG_HALF):
            return wp.log(-expm1_(x))
        return log1p_(-wp.exp(x))

    @wp.func
    def log_phic(a: F):
        # log P(Z > a) for a >= 0: erfc while it is representable, then the asymptotic series.
        if a < F(erfc_up_to):
            return wp.log(F(0.5) * wp.erfc(a * F(_SQRT_HALF)))
        r = F(1.0) / (a * a)
        s = F(-15.0) + r * F(105.0)
        if wp.static(f64):
            s = F(-15.0) + r * (F(105.0) + r * (F(-945.0) + r * F(10395.0)))
        return -F(0.5) * a * a - wp.log(a) - F(_HALF_LOG_2PI) + log1p_(r * (F(-1.0) + r * (F(3.0) + r * s)))

    @wp.func
    def narrow_log_mass(c: F, h: F):
        # tiltax._univariate._narrow_log_mass: log P(c - h/2 < Z < c + h/2) to O(h^4).
        y = F(0.5) * c * h
        yy = y * y
        log_sinhc = F(0.0)
        g = F(0.0)
        if wp.abs(y) < F(1e-2):
            log_sinhc = yy * (F(1.0) / F(6.0) - yy * (F(1.0) / F(180.0) - yy / F(2835.0)))
            g = F(1.0) / F(3.0) + yy * (F(2.0) / F(45.0) - yy * F(4.0) / F(945.0))
        else:
            ys = wp.abs(y)
            log_sinhc = ys + log1p_(-wp.exp(F(-2.0) * ys)) - wp.log(F(2.0) * ys)
            g = F(1.0) + F(2.0) / (ys * ys) - F(2.0) / (wp.tanh(ys) * ys)
        return (-F(0.5) * c * c - F(_HALF_LOG_2PI) + wp.log(h) + log_sinhc + log1p_(-F(0.125) * h * h * g))

    return log1p_, expm1_, log1mexp_, log_phic, narrow_log_mass


@functools.cache
def _icdf(F, narrow):
    """The truncated-normal inverse CDF for the Warp scalar type F: (l, u, v) -> (x, log P(l < Z < u)); with `narrow`,
    the narrow-interval branches of `tiltax._univariate.truncated_normal_icdf` (as there, for widths below eps^(1/3)
    for the draw and eps^(1/4) for the log mass)."""
    f64 = F is wp.float64
    eps = float(np.finfo(np.float64 if f64 else np.float32).eps)
    narrow_draw, narrow_mass, flat = eps ** (1.0 / 3.0), eps**0.25, eps**0.25
    erfcinv_down_to = -700.0 if f64 else -80.0  # log of the smallest normal number, with a margin
    V2 = wp.types.vector(length=2, dtype=F)
    p0, p1, p2, p3, p4, p5, p6, p7, p8 = _P2
    q0, q1, q2, q3, q4, q5, q6, q7, q8 = _Q2
    log1p_, expm1_, log1mexp_, log_phic, narrow_log_mass = _scalars(F)

    @wp.func
    def phic_inv_log(y: F):
        # x >= 0 with log P(Z > x) = y, for y <= log(1/2); Cephes' small-p approximation once exp(y) underflows.
        if y > F(erfcinv_down_to):
            return F(_SQRT2) * wp.erfcinv(F(2.0) * wp.exp(y))
        z = wp.sqrt(F(-2.0) * y)
        w = F(1.0) / z
        p = F(p0) + w * (F(p1) + w * (F(p2) + w * (F(p3) + w * (F(p4) + w * (F(p5) + w * (F(p6) + w * (
            F(p7) + w * F(p8))))))))
        q = F(q0) + w * (F(q1) + w * (F(q2) + w * (F(q3) + w * (F(q4) + w * (F(q5) + w * (F(q6) + w * (
            F(q7) + w * F(q8))))))))
        return z - wp.log(z) / z - w * p / q

    @wp.func
    def icdf_wide(l: F, u: F, v: F):
        flip = u < F(0.0)
        a = l
        b = u
        if flip:
            a = -u
            b = -l
        x = F(0.0)
        log_mass = F(0.0)
        if a >= F(0.0):
            la = log_phic(a)
            log1mr = log1mexp_(log_phic(b) - la)
            log_mass = la + log1mr
            x = phic_inv_log(la + log1p_(-v * wp.exp(log1mr)))
            if flip:
                x = -x
        else:
            mass = F(0.5) * (wp.erf(-a * F(_SQRT_HALF)) + wp.erf(b * F(_SQRT_HALF)))
            log_mass = wp.log(mass)
            p = F(0.5) * wp.erfc(-a * F(_SQRT_HALF)) + v * mass
            if p < F(0.5):
                x = -F(_SQRT2) * wp.erfcinv(F(2.0) * p)
            else:
                x = F(_SQRT2) * wp.erfcinv(F(2.0) * (F(0.5) * wp.erfc(b * F(_SQRT_HALF)) + (F(1.0) - v) * mass))
        return V2(wp.clamp(x, l, u), log_mass)

    @wp.func
    def narrow_offset(c: F, h: F, vn: F):
        # tiltax._univariate._narrow_offset: the draw's offset from the midpoint c of an interval of width h.
        k = c * h
        if wp.abs(k) < F(flat):
            w = vn * (vn - F(1.0))
            return h * ((vn - F(0.5)) + k * (F(0.5) * w + k * (w * (F(2.0) * vn - F(1.0)) / F(6.0) + k * vn * (
                ((F(6.0) * vn - F(12.0)) * vn + F(7.0)) * vn - F(1.0)) / F(24.0))))
        return -F(0.5) * h - log1p_(vn * expm1_(-c * h)) / c

    @wp.func
    def icdf(l: F, u: F, v: F):
        h = u - l
        if wp.static(narrow):  # noqa: SIM102 (a static guard: without it the branch is not compiled in)
            if h > F(0.0) and h < F(narrow_mass):
                c = F(0.5) * (l + u)
                vn = v
                if u < F(0.0):  # the orientation of the inverse CDF below, decreasing for reflected intervals
                    vn = F(1.0) - v
                x = c + narrow_offset(c, h, vn)
                if h >= F(narrow_draw):  # the draw from the inverse CDF below, the log mass from the expansion
                    x = icdf_wide(l, u, v)[0]
                return V2(wp.clamp(x, l, u), narrow_log_mass(c, h))
        return icdf_wide(l, u, v)

    return icdf


@wp.func
def _mix(x0: wp.uint32, x1: wp.uint32, r: wp.uint32):
    # One Threefry round: (x0 + x1, rotl(x1, r) ^ (x0 + x1)).
    y0 = x0 + x1
    return wp.vec2ui(y0, ((x1 << r) | (x1 >> (wp.uint32(32) - r))) ^ y0)


@wp.func
def _rounds(x: wp.vec2ui, r0: wp.uint32, r1: wp.uint32, r2: wp.uint32, r3: wp.uint32):
    x = _mix(x[0], x[1], r0)
    x = _mix(x[0], x[1], r1)
    x = _mix(x[0], x[1], r2)
    return _mix(x[0], x[1], r3)


@wp.func
def _threefry2x32(k0: wp.uint32, k1: wp.uint32, c0: wp.uint32, c1: wp.uint32):
    # jax._src.random.threefry2x32._threefry2x32_lowering, unrolled: 5 groups of 4 rounds, key injection after each.
    k2 = k0 ^ k1 ^ wp.uint32(0x1BD11BDA)
    x = wp.vec2ui(c0 + k0, c1 + k1)
    x = _rounds(x, wp.uint32(13), wp.uint32(15), wp.uint32(26), wp.uint32(6))
    x = wp.vec2ui(x[0] + k1, x[1] + k2 + wp.uint32(1))
    x = _rounds(x, wp.uint32(17), wp.uint32(29), wp.uint32(16), wp.uint32(24))
    x = wp.vec2ui(x[0] + k2, x[1] + k0 + wp.uint32(2))
    x = _rounds(x, wp.uint32(13), wp.uint32(15), wp.uint32(26), wp.uint32(6))
    x = wp.vec2ui(x[0] + k0, x[1] + k1 + wp.uint32(3))
    x = _rounds(x, wp.uint32(17), wp.uint32(29), wp.uint32(16), wp.uint32(24))
    x = wp.vec2ui(x[0] + k1, x[1] + k2 + wp.uint32(4))
    x = _rounds(x, wp.uint32(13), wp.uint32(15), wp.uint32(26), wp.uint32(6))
    return wp.vec2ui(x[0] + k2, x[1] + k0 + wp.uint32(5))


@functools.cache
def _uniform(F):
    """open_uniforms(key, shape, dtype)[flat index]: the uniform of `jax.random.uniform` at a row-major flat index."""
    f64 = F is wp.float64
    floor = 0.5 * float(np.finfo(np.float64 if f64 else np.float32).eps)
    ulp = 2.0**-52 if f64 else 2.0**-23  # the spacing of the mantissas of jax.random.uniform

    @wp.func
    def uniform(k0: wp.uint32, k1: wp.uint32, idx: wp.int64):
        bits = _threefry2x32(k0, k1, wp.uint32(idx >> wp.int64(32)), wp.uint32(idx & wp.int64(0xFFFFFFFF)))
        u = F(0.0)
        if wp.static(f64):
            m = ((wp.uint64(bits[0]) << wp.uint64(32)) | wp.uint64(bits[1])) >> wp.uint64(12)
            u = F(m) * F(ulp)
        else:
            u = F((bits[0] ^ bits[1]) >> wp.uint32(9)) * F(ulp)
        return wp.max(u, F(floor))

    return uniform


@functools.cache
def _walk_call(B, F, rng, fused, narrow, block_dim, vmap_method, U=1):
    """The kernel for blocks of B rows: the whole walk (fused) or one block, with uniforms from v or from a key.

    Under `vmap` (problems, or the chunks of the estimators), Warp's FFI folds the batch into the first dimension of
    every array and of the launch (vmap_method="broadcast_all"), so one launch walks the whole batch: thread t takes
    proposal t % n of problem t // n, whose rows of L and Z start at (t // n) * D and (t // n) * zrows.
    """
    vec = wp.types.vector(length=B, dtype=F)
    uvec = wp.types.vector(length=U, dtype=F)
    icdf = _icdf(F, narrow)
    uniform = _uniform(F)

    def walk(
        L: wp.array2d[F],  # (D, D) per problem
        Lt: wp.array2d[vec],  # Lt[j, i] = L[i B : (i + 1) B, j], the columns of the panels as vectors
        offset: wp.array2d[F],  # contributions of earlier blocks (not fused), (B, n) per problem; unused when fused
        v: wp.array2d[F],  # uniforms (not rng), (zrows, n) per problem; unused with rng
        key: wp.array[wp.uint32],  # raw key data (rng), 2 per problem; unused otherwise
        lower: wp.array[F],  # D per problem, as tilt and upper
        upper: wp.array[F],
        tilt: wp.array[F],
        logw_in: wp.array[F],
        first: wp.array[wp.int32],  # the first row of this block (not fused)
        nb: int,  # blocks walked by this call
        rows: int,  # the dimension d; rows beyond are padding of the last block (with z = 0)
        n: int,
        D: int,  # rows of L per problem (padded to whole blocks)
        zrows: int,  # rows of v and Z per problem: D when fused, else B
        Z: wp.array2d[F],
        logw: wp.array[F],
    ):
        t = wp.tid()
        p = t // n  # the problem
        i = t - p * n  # the proposal
        lw = logw_in[t]
        s0 = first[p]
        for blk in range(nb):
            s = s0 + blk * B
            c = vec()
            if wp.static(fused):
                # The rows of Z come from global memory: U loads at a time are in flight before they are used.
                for jj in range(s // U):
                    j0 = jj * U
                    zu = uvec()
                    for u in range(wp.static(U)):
                        zu[u] = Z[p * zrows + j0 + u, i]
                    for u in range(wp.static(U)):
                        c = c + Lt[p * D + j0 + u, blk] * zu[u]
                for j in range(s - s % U, s):
                    c = c + Lt[p * D + j, blk] * Z[p * zrows + j, i]
            else:
                for k in range(wp.static(B)):
                    c[k] = offset[p * B + k, i]
            z = vec()
            for k in range(wp.static(B)):
                r = s + k
                ck = c[k]
                for j in range(wp.static(B)):  # L is strictly lower triangular and z[j >= k] is still zero
                    ck += L[p * D + r, s + j] * z[j]
                # Padding rows (r >= rows) walk too, with v = 1/2, bounds +-inf and tilt 0: z = 0 and no log weight,
                # exactly. Skipping them with a branch here made the unrolled kernel slower (more registers).
                mu = tilt[p * D + r]
                vk = F(0.5)
                if wp.static(rng):
                    if r < rows:
                        vk = uniform(key[2 * p], key[2 * p + 1], wp.int64(r) * wp.int64(n) + wp.int64(i))
                else:
                    vk = v[p * zrows + r - s0, i]
                res = icdf(lower[p * D + r] - mu - ck, upper[p * D + r] - mu - ck, vk)
                zk = mu + res[0]
                z[k] = zk
                Z[p * zrows + r - s0, i] = zk
                lw += res[1] + F(0.5) * mu * mu - mu * zk
        logw[t] = lw

    kernel = wp.kernel(enable_backward=False, module="unique", module_options={"max_unroll": B})(walk)
    return wp.jax_kernel(kernel, num_outputs=2, vmap_method=vmap_method, block_dim=block_dim)


def _plan(d, dtype, block_size=None, fused=None, unroll=None):
    """(rows per block, fused, rows of Z loaded at a time) for dimension d, from the table above; the arguments other
    than d and dtype override it (for the benchmarks)."""
    dtype = jnp.dtype(dtype)
    if fused is None:
        fused = d <= FUSED_UP_TO[dtype]
    if block_size is None:
        per_block = next(b for start, b in PER_BLOCK_BLOCK if d >= start)
        block_size = d if d <= SINGLE_UP_TO else FUSED_BLOCK if fused else per_block
    return min(block_size, d), fused, FUSED_UNROLL[dtype] if unroll is None else unroll


def _padded(factor, lower, upper, tilt, d, b):
    nb = -(-d // b)
    pad = nb * b - d
    L = jnp.pad(factor, ((0, pad), (0, pad)))
    lower = jnp.pad(lower, (0, pad), constant_values=-jnp.inf)
    upper = jnp.pad(upper, (0, pad), constant_values=jnp.inf)
    tilt = jnp.pad(tilt, (0, pad))
    Lt = L.T.reshape(nb * b, nb, b)  # Lt[j, i] = L[i b : (i + 1) b, j]
    return nb, L, Lt, lower, upper, tilt


def _check_dtype(dtype):
    if jnp.dtype(dtype) not in _WP:
        raise TypeError(f"The Warp walk supports float32 and float64; got {jnp.dtype(dtype)}.")
    return _WP[jnp.dtype(dtype)]


def _forward(factor, lower, upper, tilt, v, key, n, block_size, narrow, fused, unroll):
    dtype = factor.dtype
    F = _check_dtype(dtype)
    d = factor.shape[0]
    rng = key is not None
    b, fused, unroll = _plan(d, dtype, block_size, fused, unroll)
    nb, L, Lt, lower, upper, tilt = _padded(factor, lower, upper, tilt, d, b)
    D = nb * b
    if rng:
        v = jnp.zeros((1, 1), dtype)
        key = jax.random.key_data(key).astype(jnp.uint32).reshape(2)
    else:
        v = jnp.pad(v, ((0, D - d), (0, 0)), constant_values=0.5)
        key = jnp.zeros((2,), jnp.uint32)
    zeros = jnp.zeros((n,), dtype)
    if fused or nb == 1:
        call = _walk_call(b, F, rng, True, narrow, BLOCK_DIM, VMAP_METHOD, unroll)
        Z, logw = call(L, Lt, jnp.zeros((1, 1), dtype), v, key, lower, upper, tilt, zeros, jnp.zeros((1,), jnp.int32),
                       nb, d, n, D, D, launch_dims=(n,), output_dims={"Z": (D, n), "logw": (n,)})
        return Z[:d], logw

    call = _walk_call(b, F, rng, False, narrow, BLOCK_DIM, VMAP_METHOD)
    panels = L.reshape(nb, b, D)
    v = v.reshape(nb, b, n) if not rng else jnp.zeros((nb, 1, 1), dtype)

    def block_step(carry, inp):
        Z, logw = carry
        i, panel, vi = inp
        # Blocks >= i of Z are still zero. The precision is explicit: under `grad`, JAX traces this forward pass of the
        # custom_vjp outside the callers' default_matmul_precision("highest"), and float32 would get TF32 products.
        offset = jnp.matmul(panel, Z.reshape(D, n), precision=lax.Precision.HIGHEST)
        first = (i * b).astype(jnp.int32).reshape(1)
        Zi, logw = call(L, Lt, offset, vi, key, lower, upper, tilt, logw, first, 1, d, n, D, b, launch_dims=(n,),
                        output_dims={"Z": (b, n), "logw": (n,)})
        return (Z.at[i].set(Zi), logw), None

    (Z, logw), _ = lax.scan(block_step, (jnp.zeros((nb, b, n), dtype), zeros), (jnp.arange(nb), panels, v))
    return Z.reshape(D, n)[:d], logw


def _jax_walk(narrow, factor, lower, upper, tilt, v):
    from tiltax._walk import tilted_walk as jax_walk

    with jax.default_matmul_precision("highest"):
        return jax_walk(factor, lower, upper, tilt, v, narrow=narrow)


@functools.partial(jax.custom_vjp, nondiff_argnums=(5, 6, 7, 8))
def tilted_walk(factor, lower, upper, tilt, v, block_size=None, narrow=True, fused=None, unroll=None):
    """Drop-in for `tiltax._walk.tilted_walk` on float32 or float64 GPU arrays: (Z (d, n), log weights (n,)). `fused`
    and `unroll` override the choice of `_plan` (for the benchmarks)."""
    return _forward(factor, lower, upper, tilt, v, None, v.shape[1], block_size, narrow, fused, unroll)


def _fwd(factor, lower, upper, tilt, v, block_size, narrow, fused, unroll):
    out = _forward(factor, lower, upper, tilt, v, None, v.shape[1], block_size, narrow, fused, unroll)
    return out, (factor, lower, upper, tilt, v)


def _bwd(block_size, narrow, fused, unroll, res, cotangents):
    _, vjp = jax.vjp(functools.partial(_jax_walk, narrow), *res)
    return vjp(tuple(cotangents))


tilted_walk.defvjp(_fwd, _bwd)


@functools.partial(jax.custom_vjp, nondiff_argnums=(5, 6, 7, 8, 9))
def tilted_walk_from_key(factor, lower, upper, tilt, key, n, block_size=None, narrow=True, fused=None, unroll=None):
    """`tilted_walk(factor, lower, upper, tilt, open_uniforms(key, (d, n), dtype))` with the uniforms drawn in the
    kernel (the same values; `key` a typed threefry key)."""
    return _forward(factor, lower, upper, tilt, None, key, n, block_size, narrow, fused, unroll)


def _fwd_key(factor, lower, upper, tilt, key, n, block_size, narrow, fused, unroll):
    out = _forward(factor, lower, upper, tilt, None, key, n, block_size, narrow, fused, unroll)
    return out, (factor, lower, upper, tilt, key)


def _bwd_key(n, block_size, narrow, fused, unroll, res, cotangents):
    from tiltax._univariate import open_uniforms

    factor, lower, upper, tilt, key = res
    v = open_uniforms(key, (factor.shape[0], n), factor.dtype)
    _, vjp = jax.vjp(functools.partial(_jax_walk, narrow), factor, lower, upper, tilt, v)
    return vjp(tuple(cotangents))[:4] + (None,)


tilted_walk_from_key.defvjp(_fwd_key, _bwd_key)
