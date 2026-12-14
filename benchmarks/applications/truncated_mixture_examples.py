"""Two illustrative examples beyond d = 2 for the truncated-mixture application (benchmarks/applications/
truncated_mixture.py, whose functions this module reuses): does the exact fit recover the mixture behind data seen only
inside a box?

- `six`: d = 6, K = 3, a hand-made box that cuts every component differently: one keeps 84% of its mass, one about a
  third, and one only 13% (the tail of a component that lies mostly outside the box). The observed mass is P = 0.48.
- `twelve`: d = 12, K = 4, strongly correlated components (three-factor covariances, correlations up to 0.9) in a box
  whose sides each cut a random split of the mixture's marginal so that P = 0.07. The mixture is drawn at random; the
  seed is the first one at which every component has at least 8% of the observed points, w~_k = w_k P_k / P >= 0.08
  (at smaller shares, e.g. 1% of 5000 points for a 12-d component with 90 parameters, no method can find it).

For each example, `reps` data sets of N = 5000 points inside the box (rejection from the mixture), and on each three
fits: EM that ignores the box (the best of three k-means++ starts; the start of the exact fit), the exact maximum-
likelihood fit (Adam on the truncated log-likelihood through `TruncatedMixture.log_normalizer`, as in the application),
and the oracle EM on the N draws before truncation. The fitted components are matched to the true ones (Hungarian
assignment on KL(true_k || fit_j)) and scored by the errors of the weights w_k, of the truncated weights
w~_k = w_k P_k / P, of the means (Mahalanobis distance in the true covariance), of the covariances (relative Frobenius
error) and the KL divergence of each component; by the held-out log-likelihood per point on 2^14 exact draws of the
truncated truth (`TruncatedMixture.sample`), against that of the truth; and by the error of the fitted log P. Two
checks on the first data set separate optimization from statistics: the exact fit started at the truth, and the exact
fit with 4N points.

    python -m benchmarks.applications.truncated_mixture_examples [cpu|gpu] [--reps 5] [--steps 1500]

Writes benchmarks/results/app_truncated_mixture_examples.json (_cpu for cpu).
"""

import argparse
import contextlib
import sys
import time

import jax

jax.config.update("jax_enable_x64", True)
if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "cpu":
    jax.config.update("jax_platforms", "cpu")
import jax.numpy as jnp
import numpy as np
import scipy.optimize as so
import scipy.stats as st

import benchmarks.applications.truncated_mixture as tm
from benchmarks.common import save

N_OBS = tm.N_OBS
SEED_SEARCH = 50  # seeds tried for `twelve`
MIN_SHARE = 0.08  # the smallest share w~_k of the observed points that `twelve` allows


# ---------------------------------------------------------------------------------------------------------------------
# Problems
# ---------------------------------------------------------------------------------------------------------------------

def factor_cov(rng, scale, factors, load, lo, hi):
    """A covariance with the given standard deviations and the correlation of B B^T + diag(u), B of N(0, load^2)
    entries with `factors` columns and u uniform in [lo, hi]."""
    d = len(scale)
    B = load * rng.standard_normal((d, factors))
    S = B @ B.T + np.diag(rng.uniform(lo, hi, d))
    s = np.sqrt(np.diag(S))
    return S / np.outer(s, s) * np.outer(scale, scale)


def component_probs(problem):
    return np.exp(np.asarray(tm.component_log_probs(problem["locs"], problem["covs"], problem["lower"],
                                                    problem["upper"], jax.random.key(0))))


def six_problem():
    """d = 6, K = 3. Component 1 is near the center of the box, component 2 is cut in x1 and x5, and component 3
    lies mostly below the box in x2 and above it in x4."""
    rng = np.random.default_rng(1)
    weights = np.array([0.4, 0.3, 0.3])
    locs = np.array([[-0.6, 0.3, -0.4, 0.5, 0.0, -0.3],
                     [1.9, 1.2, 0.5, -1.0, 1.6, 0.6],
                     [-0.8, -1.9, 1.0, 2.0, -0.5, 0.2]])
    covs = np.stack([factor_cov(rng, rng.uniform(0.7, 1.0, 6), 2, 0.7, 0.2, 0.5) for _ in range(3)])
    return dict(name="six", d=6, K=3, keep=None, seed=1, weights=weights, locs=locs, covs=covs,
                lower=np.array([-2.0, -1.6, -2.4, -2.0, -1.8, -2.2]), upper=np.array([2.2, 2.6, 1.8, 2.1, 2.4, 1.7]))


def random_problem(d, K, seed, target):
    """K components with means at distance 2 from the origin and three-factor covariances (standard deviations in
    [0.6, 1.1]); the j-th side of the box cuts the fraction 1 - keep of the mixture's j-th marginal, a random share
    (uniform in [0.3, 0.7]) of it below, with keep chosen so that P = target."""
    rng = np.random.default_rng(seed)
    weights = np.array([0.35, 0.3, 0.2, 0.15])[:K]
    weights = weights / weights.sum()
    dirs = rng.standard_normal((K, d))
    locs = 2.0 * dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    covs = np.stack([factor_cov(rng, rng.uniform(0.6, 1.1, d), 3, 0.8, 0.2, 0.5) for _ in range(K)])
    below = rng.uniform(0.3, 0.7, d)

    def problem(keep):
        lower, upper = np.empty(d), np.empty(d)
        for j in range(d):
            s = np.sqrt(covs[:, j, j])
            cdf = lambda a: float(weights @ st.norm.cdf((a - locs[:, j]) / s))
            a0, a1 = locs[:, j].min() - 12 * s.max(), locs[:, j].max() + 12 * s.max()
            lower[j] = so.brentq(lambda a: cdf(a) - below[j] * (1 - keep), a0, a1)
            upper[j] = so.brentq(lambda a: cdf(a) - (1 - (1 - below[j]) * (1 - keep)), a0, a1)
        return dict(d=d, K=K, keep=keep, seed=seed, weights=weights, locs=locs, covs=covs, lower=lower, upper=upper)

    gap = lambda keep: np.log(weights @ component_probs(problem(keep))) - np.log(target)
    return problem(so.brentq(gap, 0.3, 0.99, xtol=1e-5))


def twelve_problem(d=12, K=4, target=0.07):
    """The first seed whose components each have at least MIN_SHARE of the observed points."""
    for seed in range(SEED_SEARCH):
        p = random_problem(d, K, seed, target)
        pk = component_probs(p)
        if np.min(p["weights"] * pk / (p["weights"] @ pk)) >= MIN_SHARE:
            return dict(p, name="twelve")
    raise RuntimeError("no seed found")


# ---------------------------------------------------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------------------------------------------------

def gauss_kl(m0, S0, m1, S1):
    """KL(N(m0, S0) || N(m1, S1))."""
    d = len(m0)
    L1 = np.linalg.cholesky(S1)
    A = np.linalg.solve(L1, np.linalg.cholesky(S0))
    z = np.linalg.solve(L1, m1 - m0)
    return 0.5 * (np.sum(A**2) + z @ z - d + 2 * (np.sum(np.log(np.diag(L1))) -
                                                   np.sum(np.log(np.diag(np.linalg.cholesky(S0))))))


def component_errors(problem, pk_true, fit, pk_fit):
    """Errors of each true component against the fitted one it is matched to."""
    w, m, S = (np.asarray(a, float) for a in fit)
    K = len(problem["weights"])
    cost = np.array([[gauss_kl(problem["locs"][i], problem["covs"][i], m[j], S[j]) for j in range(K)]
                     for i in range(K)])
    _, match = so.linear_sum_assignment(cost)
    wt_true = problem["weights"] * pk_true / (problem["weights"] @ pk_true)
    wt_fit = w * pk_fit / (w @ pk_fit)
    out = dict(match=match.tolist(), comp_kl=[], mean_err=[], cov_err=[], weight_err=[], wt_err=[])
    for i, j in enumerate(match):
        S0, dm = problem["covs"][i], m[j] - problem["locs"][i]
        out["comp_kl"].append(float(cost[i, j]))
        out["mean_err"].append(float(np.sqrt(dm @ np.linalg.solve(S0, dm))))
        out["cov_err"].append(float(np.linalg.norm(S[j] - S0) / np.linalg.norm(S0)))
        out["weight_err"].append(float(w[j] - problem["weights"][i]))
        out["wt_err"].append(float(wt_fit[j] - wt_true[i]))
    for k in ("comp_kl", "mean_err", "cov_err"):
        out[k + "_max"] = max(out[k])
    out["weight_err_max"] = float(np.max(np.abs(out["weight_err"])))
    out["wt_err_max"] = float(np.max(np.abs(out["wt_err"])))
    return out


def score(problem, pk_true, ev, fit):
    w, m, S = (np.asarray(a, float) for a in fit)
    S = 0.5 * (S + np.swapaxes(S, 1, 2))
    r = ev(w, m, S)  # kl_full, kl_box, log_p_fit, log_p_error, loglik_train
    if r["kl_box"] is None:
        return r
    pk_fit = component_probs(dict(problem, locs=m, covs=S))
    r["heldout"] = ev.heldout_truth - r["kl_box"]  # mean log-likelihood of held-out truncated draws
    return dict(r, **component_errors(problem, pk_true, (w, m, S), pk_fit), params=tm.params_record(w, m, S))


@contextlib.contextmanager
def components(K):
    """truncated_mixture's k-means++ start uses its module constant K."""
    old, tm.K = tm.K, K
    try:
        yield
    finally:
        tm.K = old


# ---------------------------------------------------------------------------------------------------------------------
# Fits
# ---------------------------------------------------------------------------------------------------------------------

def show(r):
    keys = ("example", "rep", "method", "check", "n_obs", "kl_box", "kl_full", "heldout", "log_p_error", "loglik_train",
            "weight_err_max", "wt_err_max", "mean_err_max", "cov_err_max", "comp_kl_max", "wall")
    print({k: (round(r[k], 4) if isinstance(r.get(k), float) else r.get(k)) for k in keys if k in r}, flush=True)


def run_example(problem, reps, steps, records):
    pk = component_probs(problem)
    lp_true, lp_err = tm.true_log_p(problem)
    lo, up = jnp.asarray(problem["lower"]), jnp.asarray(problem["upper"])
    mle = tm.jitted(f"mle{steps}", lambda: tm.make_tiltax_mle(steps=steps))
    head = dict(example=problem["name"], d=problem["d"], K=problem["K"], log_p_true=lp_true, log_p_true_rel_err=lp_err,
                p_true=float(np.exp(lp_true)), p_k=pk.tolist(),
                shares=(problem["weights"] * pk / (problem["weights"] @ pk)).tolist())
    print(head, flush=True)

    def exact_fit(x, theta0, key):
        t_c, wall, (theta, skipped, (vals, _)) = tm.run_timed(mle, theta0, jnp.asarray(x), lo, up, key)
        w, m, L = tm.unpack(theta)
        ll, rel = tm.truncated_loglik(theta, jnp.asarray(x), lo, up, jax.random.key(5), 2**14)
        return (w, m, tm.covs_of(L)), dict(wall=wall, compile=t_c, steps=steps, skipped=int(skipped), loglik=float(ll),
                                           loglik_rel_err=float(rel), trace=np.asarray(-vals[::10]).tolist())

    data = {}
    for rep in range(reps):
        x, x_full, p_rej = tm.simulate(problem, N_OBS, rep)
        ev = tm.Evaluator(dict(problem, seed=rep), lp_true, x)
        ev.heldout_truth = float(jnp.mean(ev.lt_box)) - lp_true
        base = dict(head, rep=rep, n_obs=N_OBS, p_rejection=p_rej, loglik_truth=ev.loglik_truth,
                    heldout_truth=ev.heldout_truth)
        add = lambda method, fit, **extra: (records.append(dict(base, method=method, **score(problem, pk, ev, fit),
                                                               **extra)), show(records[-1]))
        with components(problem["K"]):
            t0 = time.perf_counter()
            init = tm.fit_untruncated(x)
            add("ignore", init, wall=time.perf_counter() - t0)
            t0 = time.perf_counter()
            add("oracle", tm.fit_untruncated(x_full), wall=time.perf_counter() - t0)
        fit, extra = exact_fit(x, tm.pack(*(jnp.asarray(a) for a in init)), jax.random.key(1000 + rep))
        add("tiltax MLE", fit, **extra)
        data[rep] = (x, ev, base, add)

    # checks on the first data set: the exact fit from the truth, and with 4N points
    x, ev, base, add = data[0]
    truth = tuple(jnp.asarray(problem[k]) for k in ("weights", "locs", "covs"))
    fit, extra = exact_fit(x, tm.pack(*truth), jax.random.key(1000))
    add("tiltax MLE", fit, check="from the truth", **extra)
    x4, _, _ = tm.simulate(problem, 4 * N_OBS, 0)
    ev4 = tm.Evaluator(dict(problem, seed=0), lp_true, x4)  # the same held-out draws as ev
    ev4.heldout_truth = ev.heldout_truth
    base4 = dict(base, n_obs=4 * N_OBS, loglik_truth=ev4.loglik_truth)
    with components(problem["K"]):
        init4 = tm.fit_untruncated(x4)
    fit4, extra4 = exact_fit(x4, tm.pack(*(jnp.asarray(a) for a in init4)), jax.random.key(1000))
    for method, fit, extra in (("ignore", init4, {}), ("tiltax MLE", fit4, extra4)):
        records.append(dict(base4, method=method, check="4N", **score(problem, pk, ev4, fit), **extra))
        show(records[-1])
    return dict(name=problem["name"], x=np.asarray(data[0][0][:2500]).tolist(), p_true=float(np.exp(lp_true)),
                **{k: np.asarray(problem[k]).tolist() for k in ("weights", "locs", "covs", "lower", "upper")},
                **{k: problem[k] for k in ("d", "K", "keep", "seed")})


def main(args):
    print(jax.devices(), flush=True)
    name = "app_truncated_mixture_examples" + ("_cpu" if args.backend == "cpu" else "")
    records, problems = [], {}
    t0 = time.perf_counter()
    for problem in (six_problem(), twelve_problem()):
        problems[problem["name"]] = run_example(problem, args.reps, args.steps, records)
    save(name, records, total_seconds=time.perf_counter() - t0, problems=problems,
         settings=dict(n_obs=N_OBS, steps=args.steps, n_qmc=tm.N_QMC, lr=[0.03, 0.001], reps=args.reps,
                       min_share=MIN_SHARE, n_heldout=2**14))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", nargs="?", default="gpu", choices=["cpu", "gpu"])
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--steps", type=int, default=tm.STEPS)
    main(parser.parse_args())
