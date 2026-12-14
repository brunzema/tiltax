"""Reproductions of published constrained-GP sampling experiments, timed with tiltax on the same problems.

Instances come from `constrained_gp_papers.py`. Every run records the setup (create, float64), the acceptance
probability, and the sampling time (float32 walk); compilation is excluded by a warm-up call and reported apart.
The acceptance probability of the exact accept-reject step is P / exp(psi*), estimated from the QMC normalizer,
which stays accurate where a sampling pilot would see no acceptances at all; it sizes the proposal batches.

    python -m benchmarks.papers.run [maatouk additive]
"""

import json
import sys

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import benchmarks.papers.instances as papers
from benchmarks.common import RESULTS, save, timed
from tiltax import TruncatedMVN


def run_instance(inst, key, n=None, reps=3):
    """Times create / normalizer / sample on one box instance; returns (record, draws as float64 NumPy).

    `total` is the warm time (medians of repeated calls with compiled code, as in repeated use); `cold` the first
    calls, compilation included, comparable with a single cold run of a baseline.
    """
    n = n or inst["samples"]
    mean, cov, lower, upper = (jnp.asarray(inst[k]) for k in ("mean", "cov", "lower", "upper"))
    d = mean.shape[0]

    def create():
        return TruncatedMVN.create(mean, cov, lower, upper, pilot=0)

    t_create_first, tm = timed(create)
    t_create = float(np.median([timed(create)[0] for _ in range(reps)]))
    t_norm_first, (log_p, rel_err) = timed(lambda: tm.log_normalizer(jax.random.key(1), 4096))
    t_norm = float(np.median([timed(lambda: tm.log_normalizer(jax.random.key(1), 4096))[0] for _ in range(reps)]))
    acceptance = float(np.exp(float(log_p) - float(tm.log_bound)))
    cap = max(1, 2**26 // d)
    batch = int(min(cap, max(n, np.ceil(1.25 * n / acceptance))))
    max_rounds = int(max(1000, 10 * np.ceil(n / (acceptance * batch))))  # an upper limit only
    tm32 = tm.astype(jnp.float32)

    def sample(k):
        return tm32.sample(k, n, batch_size=batch, max_rounds=max_rounds, return_info=True)

    t_sample_first, first = timed(lambda: sample(key))
    if t_sample_first > 60.0:  # compilation (~1 s) is negligible: keep this run instead of sampling twice
        t_sample, (x, info) = t_sample_first, first
    else:
        t_sample, (x, info) = timed(lambda: sample(key))
        if t_sample < 1.0:
            t_sample = float(np.median([t_sample] + [timed(lambda: sample(jax.random.key(3 + r)))[0]
                                                     for r in range(reps - 1)]))
    x = np.asarray(x, np.float64)
    feasible = bool(np.all((x >= np.asarray(lower) - 1e-5) & (x <= np.asarray(upper) + 1e-5)))
    record = dict(d=d, n=n, converged=bool(tm.converged), log_p=float(log_p), log_p_rel_err=float(rel_err),
                  log_bound=float(tm.log_bound), acceptance=acceptance,
                  measured_acceptance=float(info["acceptance_rate"]), num_accepted=int(info["num_accepted"]),
                  complete=int(info["num_accepted"]) >= n,
                  rounds=int(info["rounds"]), batch=batch,
                  create=t_create, normalizer=t_norm, sample=t_sample, total=t_create + t_norm + t_sample,
                  compile=(t_create_first - t_create) + (t_norm_first - t_norm) + (t_sample_first - t_sample),
                  cold=t_create_first + t_norm_first + t_sample_first,  # first calls, compilation included
                  feasible=feasible)
    return record, x


# Seconds for 20,000 samples in Maatouk et al. (2026), Table 1 (hardware not stated); None = not reported.
MAATOUK_TABLE = {
    "their ESS (approximate)": [0.90, 1.17, 2.09, 4.50, 10.90, 35.70, 183.20],
    "HMC": [1.51, 3.82, 12.90, 61.60, 210.93, None, None],
    "TruncatedNormal (ell = 0.4)": [0.45, None, None, None, None, None, None],
    "TruncatedNormal (ell = 4e-5)": [0.22, 0.74, 3.35, 12.56, 53.87, 238.98, None],
    "VeccTMVN (ell = 0.4)": [0.27, 0.70, 21.70, None, None, None, None],
}
MAATOUK_DIMS = [50, 100, 250, 500, 1000, 2000, 5000]


def maatouk(records):
    for ell in [0.4, 4e-5]:
        for d in MAATOUK_DIMS:
            inst = papers.maatouk2026(d, ell)
            rec, x = run_instance(inst, jax.random.key(d))
            records.append(dict(part="maatouk", ell=ell, **rec, mean_first=float(x[:, 0].mean()),
                                mean_middle=float(x[:, d // 2].mean())))
            print(records[-1], flush=True)


# López-Lopera, Bachoc & Roustant (2022), Table 1: mean +- sd over 10 replicates; times are 10^3 HMC draws
# (50 draws where marked), i5-1145G7.
ADDITIVE_TABLE = {
    10: dict(mode=0.1, mean_time=0.1, q2_gp=82.3, q2_mode=83.8, q2_mean=88.1, draws=1000),
    100: dict(mode=0.4, mean_time=5.2, q2_gp=89.8, q2_mode=90.7, q2_mean=91.5, draws=1000),
    250: dict(mode=4.2, mean_time=132.3, q2_gp=91.7, q2_mode=92.9, q2_mean=93.4, draws=1000),
    500: dict(mode=37.0, mean_time=156.9, q2_gp=92.5, q2_mode=93.8, q2_mean=94.3, draws=50),
    1000: dict(mode=262.4, mean_time=10454.3, q2_gp=92.6, q2_mode=94.6, q2_mean=95.1, draws=50),
}


def additive(records, dims=(10, 100, 250, 500, 1000), reps=10, checkpoint=None):
    for D in dims:
        Xt, yt = papers.additive_test_set(D)
        Xt = jnp.asarray(Xt)
        for rep in range(reps if D < 1000 else 5):  # D = 1000: ~10 min per replicate
            inst = papers.additive2022(D, rep)
            rec, eta = run_instance(inst, jax.random.key(rep), n=1000)
            xi = np.asarray(papers.eta_to_xi(jnp.asarray(eta), D, inst["m"]))
            q2_gp = papers.q2(yt, np.asarray(papers.additive_predict(jnp.asarray(inst["xi_mean"]), Xt, D, inst["m"])))
            q2_mean = papers.q2(yt, np.asarray(papers.additive_predict(jnp.asarray(xi.mean(0)), Xt, D, inst["m"])))
            records.append(dict(part="additive", D=D, rep=rep, q2_gp=q2_gp, q2_cgp_mean=q2_mean, **rec))
            print(records[-1], flush=True)
        if checkpoint:
            checkpoint(records)


# Agrell (2019) Examples 3 and 2 as run in the gp_constr notebooks (laptop CPU, R TruncatedNormal via rpy2): virtual
# points found, search time, sampling time of the final truncated normal, and test scores (unconstrained, constrained).
AGRELL_PUBLISHED = {
    "pipeline": dict(num_virtual=20, p_min=0.705, search=40.85, samples=10_000, sample_time=0.534,
                     q2=(0.939, 0.920), awoci=(19.72, 10.83)),
    "robot": dict(num_virtual=80, p_min=0.349, search=84.2, samples=1000, sample_time=0.968, log10_p=-41.2,
                  q2=(0.713, 0.829), awoci=(1.071, 0.605)),
}


def agrell(records):
    from benchmarks.papers import agrell_examples as ae

    rec, x = run_instance(papers.agrell2019_ex1(), jax.random.key(0))
    records.append(dict(part="agrell", published_time=11.195, published_d=19, **rec))
    print(records[-1], flush=True)
    for name in ("pipeline", "robot"):
        X, y, X_test, y_test = ae.data(name)
        t_fit, hyper = timed(lambda: ae.fit(name, X, y))
        model = ae.Model(name, X, y, hyper)
        t_first, _ = timed(lambda: ae.search(name, model, jax.random.key(0)))       # includes compilation
        t_search, (V, vidx, log) = timed(lambda: ae.search(name, model, jax.random.key(0)))
        (ae.DATA / f"agrell_{name}_xv.json").write_text(json.dumps(dict(
            hyper=hyper, V=V.tolist(), op_index=vidx, seed=0, candidates_seed=1, p_min=log[-1]["p_min"]), indent=1))
        rec, _ = run_instance(ae.instance(name), jax.random.key(0))
        pred = ae.predict(name, model, V, vidx, X_test, jax.random.key(5))
        records.append(dict(part=f"agrell-{name}", hyper=hyper, fit=t_fit, search=t_search, search_first=t_first,
                            iterations=len(log), num_virtual=len(V), op_counts=np.bincount(vidx, minlength=len(
                                ae.EXAMPLES[name]["ops"])).tolist(), p_min=log[-1]["p_min"],
                            unconstrained=ae.scores(pred["unconstrained"], y_test),
                            constrained=ae.scores(pred["constrained"], y_test),
                            published=AGRELL_PUBLISHED[name], **rec))
        print(records[-1], flush=True)


def agrellfull(records, max_iter=1000):
    """The robot-arm search run until it reaches its target (the notebook stopped at its limit of 80 points)."""
    from benchmarks.papers import agrell_examples as ae

    name = "robot"
    X, y, X_test, y_test = ae.data(name)
    saved = json.loads((ae.DATA / f"agrell_{name}_xv.json").read_text())
    model = ae.Model(name, X, y, saved["hyper"])
    ae.EXAMPLES[name]["max_iter"] = max_iter
    t_first, _ = timed(lambda: ae.search(name, model, jax.random.key(0)))
    t_search, (V, vidx, log) = timed(lambda: ae.search(name, model, jax.random.key(0)))
    ops = ae.EXAMPLES[name]["ops"]
    lo = np.array([ae.bounds(name, i, V[j][None])[0][0] for j, i in enumerate(vidx)])
    up = np.array([ae.bounds(name, i, V[j][None])[1][0] for j, i in enumerate(vidx)])
    mean, cov, lower, upper = ae.virtual_problem(model, V, [ops[i] for i in vidx], lo, up)
    inst = dict(name="agrell2019_robot_full", mean=mean, cov=cov, lower=lower, upper=upper, samples=1000)
    rec, _ = run_instance(inst, jax.random.key(0))
    pred = ae.predict(name, model, V, vidx, X_test, jax.random.key(5))
    records.append(dict(part="agrellfull-robot", search=t_search, search_first=t_first, iterations=len(log),
                        num_virtual=len(V), p_min=log[-1]["p_min"], reached_target=log[-1]["p_min"] >= 0.7,
                        p_min_path=[l["p_min"] for l in log], constrained=ae.scores(pred["constrained"], y_test),
                        **rec))
    print(records[-1], flush=True)


# López-Lopera et al. (MCQMC 2018), Table 2, noise-free column: seconds for 10^4 samples, one core of an i7-6700HQ.
MCQMC_TABLE = {1.0: dict(ExpT=2.30, HMC=1.89), 0.75: dict(ExpT=3.22, HMC=1.46), 0.6: dict(ExpT=2.94, HMC=1.72),
               0.5: dict(ExpT=2.50, HMC=6.20)}


def mcqmc(records):
    ell, noise_var = papers.mcqmc2018_ml()
    for alpha in MCQMC_TABLE:
        rec, x = run_instance(papers.mcqmc2018(alpha, noisy=False, ell=ell, noise_var=noise_var), jax.random.key(0))
        records.append(dict(part="mcqmc", alpha=alpha, ell=ell, noise_var=noise_var, **rec))
        print(records[-1], flush=True)


PARTS = {"maatouk": maatouk, "additive": additive, "agrell": agrell, "agrellfull": agrellfull, "mcqmc": mcqmc}

if __name__ == "__main__":
    chosen = sys.argv[1:] or list(PARTS)
    path = RESULTS / "constrained_gp_papers.json"
    old = json.loads(path.read_text())["records"] if path.exists() else []
    records = [r for r in old if r["part"].split("-")[0] not in chosen]  # e.g. "maatouk-ell" belongs to "maatouk"
    def checkpoint(records):
        save("constrained_gp_papers", records, maatouk_table=MAATOUK_TABLE, maatouk_dims=MAATOUK_DIMS,
             additive_table=ADDITIVE_TABLE, mcqmc_table={str(k): v for k, v in MCQMC_TABLE.items()})

    for name in chosen:
        if name == "additive":
            additive(records, checkpoint=checkpoint)
        else:
            PARTS[name](records)
        checkpoint(records)
