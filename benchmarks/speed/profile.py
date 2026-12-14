"""Where the time goes: stage timings of tiltax (setup and sampling) and a cProfile of the original sampler.

    python -m benchmarks.speed.profile
"""

import cProfile
import pstats
import sys

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from benchmarks.common import median_time, orthant_problem, save, timed
from tiltax import TruncatedMVN, _tilting
from tiltax._engine import _log_normalizer, _to_original
from tiltax._univariate import open_uniforms as uniforms

_PILOT_SIZE = 256  # the default `pilot` of TruncatedMVN.create

N = 10**5
DIMS = [10, 100, 1000]


def tiltax_stages(d, backend):
    mean, cov, lower, upper = orthant_problem(d)
    m, c, l, u = (jnp.asarray(a) for a in (mean, cov, lower, upper))
    rec = dict(method="tiltax-gpu" if jax.devices()[0].platform == "gpu" else "tiltax-cpu", backend=backend, d=d,
               n=N)
    rec["compile_create"], t64 = timed(lambda: TruncatedMVN.create(m, c, l, u))
    rec["compile_create"] -= median_time(lambda: TruncatedMVN.create(m, c, l, u))
    with jax.default_matmul_precision("highest"):
        cholperm = jax.jit(_tilting.cholperm)
        rec["cholperm"] = median_time(lambda: cholperm(c, l - m, u - m), warmup=True)
        chol, lt, ut, perm, _, z = cholperm(c, l - m, u - m)
        diag = jnp.diag(chol)
        L = chol / diag[:, None] - jnp.eye(d)
        solve = jax.jit(_tilting.solve_tilting, static_argnames="max_iter")
        y0 = jnp.concatenate([z[: d - 1], jnp.zeros(d - 1)])
        rec["tilting_solve"] = median_time(lambda: solve(L, lt / diag, ut / diag, 1e-10, 100, y0), warmup=True)
    rec["acceptance_pilot"] = median_time(lambda: _log_normalizer(jax.random.key(0), t64, _PILOT_SIZE, False, 1),
                                          warmup=True)
    rec["setup_total"] = median_time(lambda: TruncatedMVN.create(m, c, l, u))

    t = t64.astype(jnp.float32)
    compile_sample, (_, info) = timed(lambda: t.sample(jax.random.key(1), N, return_info=True, backend=backend))
    rec["sample_total"] = median_time(lambda: t.sample(jax.random.key(1), N, backend=backend))
    rec["compile_sample"] = compile_sample - rec["sample_total"]
    rec["rounds"] = int(info["rounds"])
    with jax.default_matmul_precision("highest"):
        draw = jax.jit(lambda k: uniforms(k, (d, N), jnp.float32))
        walk = jax.jit(lambda v: t._walk(v, backend))
        transform = jax.jit(lambda z: _to_original(t, z))
        v = draw(jax.random.key(2))
        rec["uniforms"] = median_time(lambda: draw(jax.random.key(2)), warmup=True) * rec["rounds"]
        rec["walk"] = median_time(lambda: walk(v), warmup=True) * rec["rounds"]
        z = walk(v)[0].T
        rec["transform"] = median_time(lambda: transform(z), warmup=True)
    rec["accept_and_other"] = rec["sample_total"] - rec["uniforms"] - rec["walk"] - rec["transform"]
    # Inference besides sampling: the probability estimate with n quasi-random points.
    compile_prob, _ = timed(lambda: t.log_normalizer(jax.random.key(3), N, backend=backend))
    rec["log_normalizer"] = median_time(lambda: t.log_normalizer(jax.random.key(3), N, backend=backend))
    rec["compile_log_normalizer"] = compile_prob - rec["log_normalizer"]
    print(rec, flush=True)
    return rec


def original_profile(d):
    from minimax_tilting_sampler import TruncatedMVN as Reference

    mean, cov, lower, upper = orthant_problem(d)
    ref = Reference(mean, cov.copy(), lower, upper, seed=0)
    prof = cProfile.Profile()
    prof.enable()
    ref.sample(N)
    prof.disable()
    stats = pstats.Stats(prof).stats
    cum = {f"{fn}": ct for (_, _, fn), (_, _, _, ct, _) in stats.items()}
    rec = dict(method="original", d=d, n=N, total=cum.get("sample", np.nan),
               colperm=cum.get("colperm", 0.0), tilting_solve=cum.get("root", 0.0),
               mvnrnd=cum.get("mvnrnd", 0.0), trandn=cum.get("trandn", 0.0), lnNormalProb=cum.get("lnNormalProb", 0.0))
    rec["mvnrnd_other"] = rec["mvnrnd"] - rec["trandn"]  # the walk without its univariate samplers
    rec["accept_and_other"] = rec["total"] - rec["colperm"] - rec["tilting_solve"] - rec["mvnrnd"]
    print(rec, flush=True)
    return rec


if __name__ == "__main__":
    records = []
    if "original" in sys.argv[1:]:
        records += [original_profile(d) for d in DIMS]
        save("profile_original", records)
    else:
        platform = jax.devices()[0].platform
        for d in DIMS:
            records.append(tiltax_stages(d, "jax"))
            if platform == "gpu":
                records.append(tiltax_stages(d, "warp"))
        save(f"profile_{platform}", records)
