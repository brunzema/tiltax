"""Published constrained-GP samplers rerun on the frozen instances of `constrained_gp_papers.py`, on this machine.

R TruncatedNormal (minimax tilting, the sampler the papers call ET/ExpT/MET), tmg (exact HMC), VeccTMVN, and the
original NumPy sampler, each in its own process with a time budget; within a family of growing dimension, a method
that runs out of budget or fails is not tried at larger dimensions. Every run is compared with tiltax's iid draws on
the same instance: the largest difference of a coordinate's mean, in units of its standard deviation.

    python -m benchmarks.baselines.constrained_gp [family ...]
    TILTAX_PAPER_METHODS=original python -m benchmarks.baselines.constrained_gp agrell mcqmc maatouk   # one method only
"""

import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import benchmarks.papers.instances as papers
from benchmarks.common import RESULTS, save
from tiltax import TruncatedMVN

HERE = Path(__file__).resolve().parent
RSCRIPT = os.environ.get("TILTAX_RSCRIPT", str(Path.home() / "micromamba/envs/rbench/bin/Rscript"))
BUDGET = float(os.environ.get("TILTAX_PAPER_BUDGET", 1200.0))
METHODS = os.environ.get("TILTAX_PAPER_METHODS", "").split(",") if os.environ.get("TILTAX_PAPER_METHODS") else None


def family_instances(family):
    """(instance, n, methods) in order of growing dimension."""
    if family == "maatouk":
        return [(papers.maatouk2026(d), 20_000, ["tn", "tmg", "vecc", "original"]) for d in [50, 100, 250, 500, 1000,
                                                                                          2000, 5000]]
    if family == "maatouk-ell4e-5":
        return [(dict(papers.maatouk2026(d, 4e-5), name=f"maatouk2026_ell4e-5_d{d}"), 20_000, ["tn"])
                for d in [50, 100, 250, 500, 1000, 2000, 5000]]
    if family == "additive":
        return [(papers.additive2022(D, 0), 1000 if D < 500 else 50, ["tn", "tmg"]) for D in [10, 100, 250, 500, 1000]]
    if family == "agrell":
        from benchmarks.papers import agrell_examples as ae

        return [(papers.agrell2019_ex1(), 10_000, ["tn", "tmg", "original"]),
                (ae.instance("pipeline"), 10_000, ["tn", "tmg", "original"]),
                (ae.instance("robot"), 1000, ["tn", "tmg", "original"])]
    if family == "mcqmc":
        ell, nv = papers.mcqmc2018_ml()
        return [(papers.mcqmc2018(a, False, ell, nv), 10_000, ["tn", "tmg", "original"]) for a in [1.0, 0.75, 0.6, 0.5]]
    raise ValueError(family)


def call(method, inst, n, tmp):
    papers.export(inst)
    stem = papers.INSTANCES / inst["name"]
    out = tmp / f"{method}.json"
    if method == "original":
        cmd = [sys.executable, HERE / "papers_original.py"]
    else:
        cmd = [RSCRIPT, HERE / "papers.R", method]
    proc = subprocess.Popen([*map(str, cmd), f"{stem}.bin", f"{stem}.json", str(n), str(out)], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        log, _ = proc.communicate(timeout=BUDGET)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        return dict(status="timeout", budget=BUDGET)
    if proc.returncode != 0 or not out.exists():
        return dict(status="error", log=log.strip()[-1500:])
    return dict(status="ok", **json.loads(out.read_text()))


def tiltax_reference(inst, n=20_000):
    t = TruncatedMVN.create(*(jnp.asarray(inst[k]) for k in ("mean", "cov", "lower", "upper")))
    log_p, _ = t.log_normalizer(jax.random.key(0), 4096)
    acceptance = float(np.exp(float(log_p) - float(t.log_bound)))
    if acceptance < 1e-3:  # a mean difference of 1 sd is still resolved: the reference's own error is ~0.02 sd
        n = 2000
    d = len(inst["mean"])
    batch = int(min(max(1, 2**26 // d), max(n, np.ceil(1.25 * n / acceptance))))
    x = t.astype(jnp.float32).sample(jax.random.key(1), n, batch_size=batch,
                                     max_rounds=int(max(1000, 10 * np.ceil(n / (acceptance * batch)))))
    x = np.asarray(x, np.float64)
    return x.mean(0), x.std(0, ddof=1), len(x)


def run_family(family, records):
    dead = set()
    for inst, n, methods in family_instances(family):
        methods = [m for m in methods if METHODS is None or m in METHODS]
        if not methods:
            continue
        ref_mean, ref_sd, ref_n = tiltax_reference(inst)
        for method in methods:
            rec = dict(part=family, instance=inst["name"], method=method, d=len(inst["mean"]), n=n)
            if method in dead:
                rec["status"] = "skipped (failed at a smaller dimension)"
            else:
                with tempfile.TemporaryDirectory() as tmp:
                    rec.update(call(method, inst, n, Path(tmp)))
                if rec["status"] != "ok":
                    dead.add(method)
                else:
                    means = np.asarray(rec.pop("means"), float)
                    rec.pop("sds")
                    rec["max_mean_diff_sd"] = float(np.max(np.abs(means - ref_mean) / ref_sd))
                    # z-scores of the mean differences: batch-means standard errors of the baseline (also valid for
                    # MCMC) and the iid standard errors of the reference
                    ses = np.asarray(rec.pop("ses", np.full_like(means, np.nan)), float)
                    rec["max_mean_diff_z"] = float(np.max(np.abs(means - ref_mean) /
                                                          np.sqrt(ses**2 + ref_sd**2 / ref_n)))
            records.append(rec)
            print({k: v for k, v in rec.items() if k != "log"}, flush=True)
            save("paper_baselines", records, budget=BUDGET)


if __name__ == "__main__":
    families = sys.argv[1:] or ["agrell", "mcqmc", "maatouk", "maatouk-ell4e-5", "additive"]
    path = RESULTS / "paper_baselines.json"
    # Keep the records of the families, or with TILTAX_PAPER_METHODS of the methods, that are not rerun.
    old = json.loads(path.read_text())["records"] if path.exists() else []
    records = [r for r in old if r["part"] not in families or (METHODS is not None and r["method"] not in METHODS)]
    for family in families:
        run_family(family, records)
