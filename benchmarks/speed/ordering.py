"""Variable orders chosen by the bound psi*: acceptance rates and the time to exact samples on hard problems.

The acceptance rate of minimax tilting is P / exp(psi*), and only psi* depends on the variable order, so the order
search of `create(..., ordering="search")` raises it by exp(psi*_greedy - psi*_search). This script measures that
factor, the cost of the search, and the total time to 10^4 exact draws (setup, search and sampling) on problems where
the greedy order of Gibson et al. leaves the acceptance rate low: probit posteriors, GP-classification posteriors and
constrained GPs from the literature; and checks on two of them that the draws do not depend on the order.

    python -m benchmarks.speed.ordering
"""

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import scipy.stats as st

from benchmarks.applications.gp_classification import kernel, two_moons
from benchmarks.applications.gpc_hyperparameters import N_TRAIN, gram, ionosphere
from benchmarks.applications.probit import make_data
from benchmarks.common import median_time, save, timed
from benchmarks.papers.instances import additive2022, agrell2019_ex1, mcqmc2018
from tiltax import TruncatedMVN, _tilting

N_SAMPLES = 10**4
BUDGETS = {"greedy": None, "search": (16, 64), "search-large": (64, 256)}


def orthant(cov):
    n = len(cov)
    return np.zeros(n), np.asarray(cov), np.zeros(n), np.full(n, np.inf)


def problems():
    out = []
    for n, p in [(50, 10), (50, 20), (100, 20), (100, 50), (200, 100)]:
        X, y = make_data(n, p)
        s = 2 * y - 1
        out.append((f"probit {n}x{p}", "probit", orthant(np.outer(s, s) * (25.0 * X @ X.T + np.eye(n)))))
    for n in [100, 200]:
        X, y = two_moons(n)
        s = 2 * y - 1
        K = np.asarray(kernel(jnp.asarray(X), jnp.asarray(X), 0.5, 4.0)) + 1e-6 * np.eye(n)
        out.append((f"GP classification, moons n={n}", "gpc", orthant(np.outer(s, s) * (K + np.eye(n)))))
    X, y = ionosphere()
    idx = np.random.default_rng(0).permutation(len(y))[:N_TRAIN]
    s = 2 * y[idx] - 1
    for theta in [(1.0, 1.0), (1.0, 2.0), (2.0, 3.0)]:
        K = np.asarray(gram(jnp.asarray(X[idx]), jnp.asarray(theta)))
        out.append((f"GP classification, Ionosphere log(l, sf)={theta}", "gpc",
                    orthant(np.outer(s, s) * (K + np.eye(len(idx))))))
    for inst, family in [(agrell2019_ex1(), "constrained GP"), (mcqmc2018(0.5, noisy=False), "constrained GP"),
                         (additive2022(10), "constrained GP"), (additive2022(100), "constrained GP")]:
        out.append((inst["name"], family, tuple(inst[k] for k in ("mean", "cov", "lower", "upper"))))
    return out


def prepare(args, budget):
    args = tuple(jnp.asarray(a) for a in args)
    if budget is None:
        return _tilting.prepare_jit(*args, 1e-10, 100)
    return _tilting.prepare_searched(*args, tol=1e-10, max_iter=100, key=jax.random.key(0), rounds=budget[0],
                                     candidates=budget[1])


def run():
    records = []
    for name, family, args in problems():
        d = len(args[0])
        base = TruncatedMVN.create(*args, pilot=0)
        log_p, rel = base.log_normalizer(jax.random.key(1), 10**5)
        for label, budget in BUDGETS.items():
            compile_time, parts = timed(lambda: prepare(args, budget))
            setup = median_time(lambda: prepare(args, budget), reps=3)
            t = TruncatedMVN.create(*args, pilot=0, ordering="greedy" if budget is None else
                                    np.asarray(parts["perm"]))
            alpha = float(np.exp(float(log_p) - float(t.log_bound)))
            batch = int(min(2**26 // d, max(N_SAMPLES, np.ceil(1.25 * N_SAMPLES / max(alpha, 1e-12)))))
            t32 = t.astype(jnp.float32)
            sample_time = median_time(lambda: t32.sample(jax.random.key(2), N_SAMPLES, batch_size=batch,
                                                         max_rounds=10**4), reps=3)
            rec = dict(problem=name, family=family, d=d, ordering=label, budget=budget, log_p=float(log_p),
                       log_p_rel_err=float(rel), log_bound=float(t.log_bound), acceptance=alpha,
                       gain=float(np.exp(float(base.log_bound) - float(t.log_bound))), setup=setup,
                       compile=compile_time - setup, sample=sample_time, total=setup + sample_time,
                       converged=bool(t.converged))
            print(rec, flush=True)
            records.append(rec)
    return records


def check_exactness():
    """Two-sample KS tests between draws in the greedy and the searched order (the target is the same)."""
    out = []
    for name, _, args in problems()[:2] + problems()[5:6]:
        greedy = TruncatedMVN.create(*args)
        search = TruncatedMVN.create(*args, ordering="search")
        x = np.asarray(greedy.sample(jax.random.key(3), 20_000, batch_size=2**20 // len(args[0]) * 8))
        y = np.asarray(search.sample(jax.random.key(4), 20_000, batch_size=2**20 // len(args[0]) * 8))
        p = np.array([st.ks_2samp(x[:, j], y[:, j]).pvalue for j in range(x.shape[1])])
        out.append(dict(problem=name, d=x.shape[1], ks_min_p_bonferroni=float(min(1.0, p.min() * len(p))),
                        ks_median_p=float(np.median(p))))
        print(out[-1], flush=True)
    return out


if __name__ == "__main__":
    save("ordering", run(), checks=check_exactness(), samples=N_SAMPLES, budgets=BUDGETS,
         device=str(jax.devices()[0].device_kind))
