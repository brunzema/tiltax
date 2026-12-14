"""Ablations of tiltax's fixed design choices and default hyperparameters, on basic problems only.

    python -m benchmarks.speed.ablations block        # block size of the walk (GPU timing)
    python -m benchmarks.speed.ablations shifts       # number of lattice shifts, QMC vs. iid: error and error bars
    python -m benchmarks.speed.ablations newton       # warm vs. zero start, tolerance: iterations, psi*, bound
    python -m benchmarks.speed.ablations pilot        # pilot size and round sizing: acceptance estimate, total time
    python -m benchmarks.speed.ablations ordering     # greedy order vs. search budget: psi*, acceptance, setup time

The problems are Botev's equicorrelated orthants (common.orthant_problem), random correlated boxes
(common.random_problem) and Matern-3/2 GP boxes on a 1-d grid (papers.instances.maatouk2026); the applications are
not used. Each part saves its own result file, ablation_<part>.json.
"""

import sys

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from benchmarks.common import exact_log_prob, median_time, orthant_problem, random_problem, save, timed
from benchmarks.papers.instances import maatouk2026
from tiltax import TruncatedMVN, _tilting
from tiltax._univariate import open_uniforms as uniforms
from tiltax._univariate import scale_bound
from tiltax._walk import tilted_walk


def problems(dims=(10, 50, 100), seeds=3, matern=(100, 250)):
    """Named basic problems: orthants, random boxes (several seeds) and Matern GP boxes."""
    out = [(f"orthant d={d}", orthant_problem(d)) for d in dims]
    for d in dims:
        for s in range(seeds):
            out.append((f"random d={d} seed={s}", random_problem(d, np.random.default_rng(s))))
    for d in matern:
        inst = maatouk2026(d)
        out.append((f"matern d={d}", tuple(inst[k] for k in ("mean", "cov", "lower", "upper"))))
    return out


def block():
    """Walk time (uniforms + walk, float32) against the block size b; b = d is the plain sequential walk."""
    records = []
    for d in [20, 50, 100, 200, 500, 1000]:
        t = TruncatedMVN.create(*orthant_problem(d)).astype(jnp.float32)
        for n in [10**4, 10**5, 10**6]:
            if d * n > 2 * 10**8:
                continue
            for b in sorted({4, 8, 16, 32, 64, 128, d} & set(range(1, d + 1))):
                f = jax.jit(lambda k, b=b: tilted_walk(t.factor, t.scaled_lower, t.scaled_upper, t.tilt,
                                                       uniforms(k, (d, n), jnp.float32), block_size=b)[1])
                compile_time, _ = timed(lambda: f(jax.random.key(0)))
                rec = dict(d=d, n=n, b=b, default=b == (d if d <= 48 else 16),
                           time=median_time(lambda: f(jax.random.key(1))), compile=compile_time)
                print(rec, flush=True)
                records.append(rec)
    save("ablation_block", records, device=str(jax.devices()[0].device_kind))


def shifts(seeds=50):
    """Relative error of log P and reliability of the reported error bar against the number of lattice shifts K at a
    fixed total number of points, for QMC and iid points (orthants, where P is exact)."""
    records = []
    for d, a in [(10, 2.0), (100, 3.0)]:
        truth = exact_log_prob(d, a)
        t = TruncatedMVN.create(*orthant_problem(d, a), pilot=0)
        for n in [10**4, 10**5]:
            for qmc in (True, False):
                for K in ([2, 4, 8, 12, 16, 32, 64] if qmc else [1]):
                    errs, reported = [], []
                    for s in range(seeds):
                        lp, rel = t.log_normalizer(jax.random.fold_in(jax.random.key(s), n), n, qmc=qmc, num_shifts=K)
                        errs.append(float(np.expm1(float(lp) - truth)))
                        reported.append(float(rel))
                    errs, reported = np.abs(np.array(errs)), np.array(reported)
                    rec = dict(d=d, a=a, n=n, qmc=qmc, shifts=K, median_rel_err=float(np.median(errs)),
                               rmse_rel=float(np.sqrt(np.mean(errs**2))), median_reported=float(np.median(reported)),
                               coverage_2se=float(np.mean(errs <= 2 * reported)), default=qmc and K == 12)
                    print(rec, flush=True)
                    records.append(rec)
    save("ablation_shifts", records, seeds=seeds)


def newton():
    """Newton steps, convergence and the bound for the warm start (conditional means) against the zero start, over
    gradient tolerances; plus the largest psi(Z) - psi* over proposals, which must stay <= 0 for exactness."""
    records = []
    for name, (mean, cov, lower, upper) in problems(dims=(10, 100, 500, 1000), seeds=2, matern=(100, 250, 500)):
        mean, cov, lower, upper = (jnp.asarray(x) for x in (mean, cov, lower, upper))
        d = mean.shape[0]
        chol, lt, ut, perm, _, z = _tilting.cholperm(cov, lower - mean, upper - mean)
        diag = jnp.diag(chol)
        lt, ut = scale_bound(lt, 1.0 / diag), scale_bound(ut, 1.0 / diag)
        L = chol / diag[:, None] - jnp.eye(d)
        starts = dict(warm=jnp.concatenate([z[: d - 1], jnp.zeros(d - 1)]), zero=jnp.zeros(2 * (d - 1)))
        for start, y0 in starts.items():
            for tol in [1e-6, 1e-8, 1e-10, 1e-12]:
                solve = jax.jit(lambda y0, tol=tol: _tilting.solve_tilting(L, lt, ut, tol, 100, y0))
                y, converged, iters = solve(y0)
                psi_star = float(_tilting.psi(y, L, lt, ut))
                tilt = _tilting._split(y, d)[1]
                _, logw = tilted_walk(L, lt, ut, tilt, uniforms(jax.random.key(0), (d, 20_000), jnp.float64))
                rec = dict(problem=name, d=d, start=start, tol=tol, converged=bool(converged), iterations=int(iters),
                           log_bound=psi_star, max_excess=float(jnp.max(logw) - psi_star),
                           log_acceptance=float(jnp.log(jnp.mean(jnp.exp(logw - psi_star)))),
                           time=median_time(lambda: solve(y0)), default=start == "warm" and tol == 1e-10)
                print(rec, flush=True)
                records.append(rec)
    save("ablation_newton", records, device=str(jax.devices()[0].device_kind))


def pilot(n=10**4):
    """The pilot's acceptance estimate against a 10^6-point estimate, and the total time of create + sample with the
    round size it implies, against fixed rounds of n proposals and rounds sized by the true rate."""
    records = []
    probs = problems(dims=(10, 50, 100, 200), seeds=2)
    for name, (mean, cov, lower, upper) in probs:
        ref = TruncatedMVN.create(mean, cov, lower, upper, pilot=0)
        lp, _ = ref.log_normalizer(jax.random.key(99), 10**6)
        alpha = float(np.exp(float(lp) - float(ref.log_bound)))
        d = len(mean)
        for size in [0, 64, 256, 1024, 4096]:
            t = TruncatedMVN.create(mean, cov, lower, upper, pilot=size)
            t32 = t.astype(jnp.float32)
            total = median_time(lambda: TruncatedMVN.create(mean, cov, lower, upper, pilot=size).astype(
                jnp.float32).sample(jax.random.key(1), n))
            _, info = t32.sample(jax.random.key(1), n, return_info=True)
            rec = dict(problem=name, d=d, alpha=alpha, pilot=size, alpha_hat=float(t.acceptance_rate), total=total,
                       rounds=int(info["rounds"]), default=size == 256)
            print(rec, flush=True)
            records.append(rec)
        oracle = int(min(2**26 // d, max(n, np.ceil(1.25 * n / max(alpha, 1e-12)))))
        t32 = ref.astype(jnp.float32)
        rec = dict(problem=name, d=d, alpha=alpha, pilot="oracle", total=median_time(lambda: t32.sample(
            jax.random.key(1), n, batch_size=oracle)) + median_time(lambda: TruncatedMVN.create(
                mean, cov, lower, upper, pilot=0)), batch=oracle)
        print(rec, flush=True)
        records.append(rec)
    save("ablation_pilot", records, n=n, device=str(jax.devices()[0].device_kind))


def ordering():
    """psi* and the acceptance rate for the greedy order, the natural order and the search at several budgets."""
    records = []
    for name, (mean, cov, lower, upper) in problems(dims=(10, 50, 100, 200), seeds=3):
        greedy = TruncatedMVN.create(mean, cov, lower, upper, pilot=0)
        lp, _ = greedy.log_normalizer(jax.random.key(7), 10**5)
        d = len(mean)
        variants = [("greedy", None), ("natural", np.arange(d))]
        variants += [(f"search {r}x{c}", (r, c)) for r, c in [(4, 64), (16, 64), (64, 64), (16, 256)]]
        for label, how in variants:
            if label == "greedy":
                run = lambda: _tilting.prepare_jit(*(jnp.asarray(x) for x in (mean, cov, lower, upper)), 1e-10, 100)
            elif label == "natural":
                run = lambda: _tilting.prepare_jit(*(jnp.asarray(x) for x in (mean, cov, lower, upper)), 1e-10, 100,
                                                   jnp.asarray(how))
            else:
                run = lambda how=how: _tilting.prepare_searched(*(jnp.asarray(x) for x in (mean, cov, lower, upper)),
                                                                tol=1e-10, max_iter=100, key=jax.random.key(0),
                                                                rounds=how[0], candidates=how[1])
            compile_time, parts = timed(run)
            setup = median_time(run, reps=3)
            rec = dict(problem=name, d=d, ordering=label, log_bound=float(parts["log_bound"]),
                       log_acceptance=float(lp) - float(parts["log_bound"]), gain=float(np.exp(float(
                           greedy.log_bound) - float(parts["log_bound"]))), setup=setup, compile=compile_time - setup,
                       converged=bool(parts["converged"]))
            print(rec, flush=True)
            records.append(rec)
    save("ablation_ordering", records, device=str(jax.devices()[0].device_kind))


if __name__ == "__main__":
    for part in sys.argv[1:] or ["shifts", "newton", "pilot", "ordering", "block"]:
        dict(block=block, shifts=shifts, newton=newton, pilot=pilot, ordering=ordering)[part]()
