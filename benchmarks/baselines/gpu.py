"""Head-to-head with related software, plus an ablation of the tilting itself.

1. Sampling: tiltax (exact iid) vs BoTorch's LinearEllipticalSliceSampler (MCMC with parallel chains, GPU) and the
   original NumPy sampler, compared by effective samples per second and by agreement of the means.
2. Probabilities: tiltax vs BoTorch's MVNXPB (bivariate conditioning, deterministic, batched on GPU), against exact
   orthant probabilities and on a batch of 100 "is candidate i the maximum" problems.
3. Ablation: the same QMC estimator with the tilting switched off (mu = 0), i.e. Genz's separation-of-variables
   estimator with the same variable ordering and lattice points; isolates what minimax tilting buys.

Requires torch and botorch in the environment (`uv pip install botorch`).

    python -m benchmarks.baselines.gpu
"""

import dataclasses
import json
import subprocess
import sys
import time

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import torch
from botorch.utils.probability import MVNXPB, LinearEllipticalSliceSampler

from benchmarks.applications.prob_best import difference_problems, gp_posterior
from benchmarks.common import ess, exact_log_prob, exact_marginal, median_time, orthant_problem, save, timed
from tiltax import TruncatedMVN

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def torch_timed(f):
    sync()
    t0 = time.perf_counter()
    out = f()
    sync()
    return time.perf_counter() - t0, out


def liness_worker(cfg):
    """One LinESS configuration, run in a process of its own (see `sampling`); prints its summary as JSON."""
    d, chains, burnin, per_chain = cfg["d"], cfg["chains"], cfg["burnin"], cfg["per_chain"]
    torch.manual_seed(cfg["seed"])
    _, cov, _, _ = orthant_problem(d, a=1.0)
    kw = dict(device=DEVICE, dtype=getattr(torch, cfg["dtype"]))

    def run():
        sampler = LinearEllipticalSliceSampler(
            inequality_constraints=(-torch.eye(d, **kw), -torch.ones(d, 1, **kw)), mean=torch.zeros(d, 1, **kw),
            covariance_matrix=torch.as_tensor(cov, **kw), burnin=burnin, num_chains=chains)
        return sampler.draw(n=per_chain)

    torch_timed(run)  # warm-up
    wall, draws = torch_timed(run)  # a single timed run: tens of seconds
    draws = draws.double().cpu().numpy().reshape(per_chain, chains, d).transpose(1, 0, 2)
    pooled = draws.reshape(-1, d)
    print(json.dumps(dict(wall=wall, ess=[float(ess(draws[:, :, j])) for j in range(d)], mean=pooled.mean(0).tolist(),
                          in_bounds=bool(np.all(pooled >= 1.0 - 1e-6)))))


def liness(d, dtype, chains, burnin, per_chain, attempts=3):
    """Runs `liness_worker` in a fresh process, with up to `attempts` seeds; returns (summary or None, attempts)."""
    for seed in range(attempts):
        cfg = dict(d=d, dtype=dtype, chains=chains, burnin=burnin, per_chain=per_chain, seed=seed)
        out = subprocess.run([sys.executable, "-m", "benchmarks.baselines.gpu", "liness-worker", json.dumps(cfg)],
                             capture_output=True, text=True)
        if out.returncode == 0:
            return json.loads(out.stdout.strip().splitlines()[-1]), seed + 1
        print(f"LinESS d={d} {dtype} {chains} chains failed (attempt {seed + 1}): "
              f"{(out.stderr.strip().splitlines() or [''])[-1][:200]}", flush=True)
    return None, attempts


def sampling(records):
    from minimax_tilting_sampler import TruncatedMVN as Reference

    # MCMC chains of 4000 draws after 1000 of burn-in: the ESS estimator needs chains much longer than their
    # autocorrelation time; 256 and 1024 parallel chains, since a few hundred chains leave the GPU latency-bound.
    burnin, per_chain = 1000, 4000
    for d in [10, 50, 100, 200]:
        mean, cov, lower, upper = orthant_problem(d, a=1.0)
        ref_mean, ref_var, _ = exact_marginal(d, 1.0)  # exact, the same for every coordinate
        ref_sd = np.sqrt(ref_var)

        for n_iid in [10**4, 10**6]:
            def tiltax_run():
                t = TruncatedMVN.create(mean, cov, lower, upper).astype(jnp.float32)
                return t.sample(jax.random.key(0), n_iid)

            wall = median_time(tiltax_run)
            x = np.asarray(tiltax_run(), np.float64)
            z = (x.mean(0) - ref_mean) / (ref_sd / np.sqrt(n_iid))
            records.append(dict(part="sampling", method="tiltax-gpu", d=d, draws=n_iid, wall=wall, ess_min=n_iid,
                                ess_median=n_iid, ess_per_s_min=n_iid / wall, max_abs_z=float(np.abs(z).max())))
            print(records[-1], flush=True)

        # BoTorch recommends float64; its float32 path hit a device-side assert in LinESS's angle sampling at d = 50
        # on an RTX 5090, so float32 runs only at d = 10. The assert also hits float64 now and then (seen at d = 100,
        # with 256 and 1024 chains) and kills the CUDA context, so every configuration runs in a process of its own
        # and is retried with another seed; a configuration that fails every time is recorded as failed.
        configs = [("float64", 256), ("float64", 1024)] + ([("float32", 256)] if d <= 10 else [])
        for dtype, chains in configs:
            res, attempts = liness(d, dtype, chains, burnin, per_chain)
            base = dict(part="sampling", method=f"botorch-liness-{dtype}", d=d, draws=chains * per_chain,
                        burnin=burnin, chains=chains, attempts=attempts)
            if res is None:
                records.append(dict(base, failed=True))
            else:
                e = np.asarray(res["ess"])
                z = (np.asarray(res["mean"]) - ref_mean) / (ref_sd / np.sqrt(e))
                records.append(dict(base, wall=res["wall"], ess_min=float(e.min()), ess_median=float(np.median(e)),
                                    ess_per_s_min=float(e.min() / res["wall"]), max_abs_z=float(np.abs(z).max()),
                                    in_bounds=res["in_bounds"]))
            print(records[-1], flush=True)

        if d <= 100:
            n_iid = 10**4
            wall = median_time(lambda: Reference(mean, cov.copy(), lower, upper, seed=0).sample(n_iid))
            records.append(dict(part="sampling", method="original", d=d, draws=n_iid, wall=wall, ess_min=n_iid,
                                ess_median=n_iid, ess_per_s_min=n_iid / wall))
            print(records[-1], flush=True)


def mvnxpb(cov, lower, upper, mean):
    kw = dict(device=DEVICE, dtype=torch.float64)
    bounds = torch.stack([torch.as_tensor(lower - mean, **kw), torch.as_tensor(upper - mean, **kw)], dim=-1)
    solver = MVNXPB(covariance_matrix=torch.as_tensor(cov, **kw), bounds=bounds)
    solver.solve()
    return solver.log_prob


def probabilities(records):
    for d, a in [(10, 2.0), (50, 2.0), (100, 3.0), (200, 2.0)]:
        mean, cov, lower, upper = orthant_problem(d, a)
        truth = exact_log_prob(d, a)
        for n in [10**4, 10**5]:
            def run():
                t = TruncatedMVN.create(mean, cov, lower, upper).astype(jnp.float32)
                return t.log_normalizer(jax.random.key(0), n)

            timed(run)
            log_p, rel_err = run()
            records.append(dict(part="probability", method="tiltax-gpu", d=d, a=a, n=n, time=median_time(run),
                                rel_err=float(abs(np.expm1(float(log_p) - truth))), reported=float(rel_err)))
            print(records[-1], flush=True)
        upper_finite = np.full(d, 1e3)  # MVNXPB wants finite bounds; 1e3 sd is infinite in practice
        torch_timed(lambda: mvnxpb(cov, lower, upper_finite, mean))
        wall, log_p = torch_timed(lambda: mvnxpb(cov, lower, upper_finite, mean))
        records.append(dict(part="probability", method="botorch-mvnxpb", d=d, a=a, time=wall,
                            rel_err=float(abs(np.expm1(float(log_p) - truth)))))
        print(records[-1], flush=True)

    # A batch: P(candidate i is the maximum) for N = 100 GP-posterior candidates (100 problems in 99 dimensions).
    _, m, K, _, _ = gp_posterior(100)
    means, covs = difference_problems(m, K)
    B, d = means.shape
    zeros, infs = np.zeros((B, d)), np.full((B, d), np.inf)

    @jax.jit
    def tiltax_batch(key, n=10**4):
        t = jax.vmap(TruncatedMVN.create)(means, covs, zeros, infs)
        return jax.vmap(lambda ti, k: ti.log_normalizer(k, n))(t, jax.random.split(key, B))

    # The reference uses 10^6 points per problem; map over problems in small batches to bound GPU memory.
    @jax.jit
    def reference_batch(key):
        t = jax.vmap(TruncatedMVN.create)(means, covs, zeros, infs)
        return jax.lax.map(lambda a: a[0].log_normalizer(a[1], 10**6), (t, jax.random.split(key, B)), batch_size=4)

    reference, ref_err = reference_batch(jax.random.key(9))
    reference = np.asarray(reference)
    timed(lambda: tiltax_batch(jax.random.key(0)))
    wall, (log_p, _) = timed(lambda: tiltax_batch(jax.random.key(1)))
    records.append(dict(part="probability-batch", method="tiltax-gpu", B=B, d=d, time=wall,
                        median_rel_dev=float(np.median(np.abs(np.expm1(np.asarray(log_p) - reference)))),
                        max_rel_dev=float(np.max(np.abs(np.expm1(np.asarray(log_p) - reference)))),
                        sum_p=float(np.exp(np.asarray(log_p)).sum())))
    print(records[-1], flush=True)
    torch_timed(lambda: mvnxpb(covs, zeros, np.full((B, d), 1e3), means))
    wall, log_p = torch_timed(lambda: mvnxpb(covs, zeros, np.full((B, d), 1e3), means))
    log_p = log_p.cpu().numpy()
    dev = np.abs(np.expm1(log_p - reference))
    records.append(dict(part="probability-batch", method="botorch-mvnxpb", B=B, d=d, time=wall,
                        median_rel_dev=float(np.median(dev)), max_rel_dev=float(np.max(dev)),
                        sum_p=float(np.exp(log_p).sum()), reference_max_rel_err=float(np.max(ref_err))))
    print(records[-1], flush=True)


def ablation(records):
    for d, a in [(10, 2.0), (50, 2.0), (100, 3.0)]:
        mean, cov, lower, upper = orthant_problem(d, a)
        truth = exact_log_prob(d, a)
        tilted = TruncatedMVN.create(mean, cov, lower, upper)
        plain = dataclasses.replace(tilted, tilt=jnp.zeros_like(tilted.tilt))
        for n in [10**3, 10**4, 10**5, 10**6]:
            for name, t in [("tilted", tilted), ("no tilting (Genz SOV)", plain)]:
                errs, reported = [], []
                for seed in range(10):  # independent lattice shifts at every n
                    log_p, rel_err = t.log_normalizer(jax.random.fold_in(jax.random.key(seed), n), n)
                    errs.append(abs(np.expm1(float(log_p) - truth)))
                    reported.append(float(rel_err))
                records.append(dict(part="ablation", method=name, d=d, a=a, n=n, rel_err=float(np.median(errs)),
                                    reported=float(np.median(reported))))
                print(records[-1], flush=True)


if __name__ == "__main__":
    from benchmarks.common import RESULTS

    if sys.argv[1:2] == ["liness-worker"]:
        liness_worker(json.loads(sys.argv[2]))
        sys.exit(0)

    parts = {"ablation": ablation, "probability": probabilities, "sampling": sampling}
    chosen = sys.argv[1:] or list(parts)
    # Keep the saved records of parts that are not rerun.
    path = RESULTS / "related.json"
    old = json.loads(path.read_text())["records"] if path.exists() else []
    records = [r for r in old if r.get("part", "").split("-")[0] not in chosen]
    for name in chosen:  # save after each part, so one failure keeps the others
        parts[name](records)
        save("related", records, device=DEVICE, torch=torch.__version__)
