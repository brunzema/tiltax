"""Maximum-likelihood Gaussian mixtures from truncated samples: data seen only inside a box (a detection window, the
selection function of a survey, the range of a sensor).

Draws x ~ sum_k w_k N(m_k, S_k) are observed only when lower <= x <= upper. The log-likelihood of N observations is

    l(theta) = sum_i log sum_k w_k N(x_i; m_k, S_k) - N log P(theta),    P = sum_k w_k P_k(box),

and log P is `TruncatedMixture.log_normalizer`, in log space and differentiable in the weights, means and
covariances, so plain gradient ascent (Adam) maximizes the exact likelihood. The same tiltax problems give the
truncated moments that the EM of Lee & Scott (2012) needs (`TruncatedMVN.expectation`). All methods start from the
same fit, the one that ignores the truncation:

- ignore: EM that ignores the truncation;
- tiltax MLE: Adam on the exact log-likelihood, gradients through `TruncatedMixture.log_normalizer`;
- tiltax Lee-Scott EM: the EM update of TruncatedGaussianMixtures.jl with the truncated moments from tiltax;
- rejection SGD: the stochastic gradient of Daskalakis et al. (2018), grad log P = E[grad log f(X) | X in box] from
  the proposals of the current fit that land in the box (2^18 proposals per step on the GPU, about the time of a
  tiltax step);
- pygmmis (Melchior & Goulding, 2018): EM that imputes the unobserved samples from the current fit
  (benchmarks/baselines/truncated_mixture_pygmmis.py, CPU);
- TruncatedGaussianMixtures.jl (Hussain): Lee-Scott EM with truncated moments from Genz's algorithm
  (benchmarks/baselines/truncated_mixture.jl, CPU);
- oracle: EM on N draws before truncation (what N points would give without the box).

Parts: `illustration` (d = 2), `dims` (d = 2 ... 32 at the observed mass P = 0.2), `mass` (d = 8, the same mixtures
in a shrinking box, P from about 0.7 down to 3e-6), `em_points` (the tiltax EM at d = 32 with more points for its
moments), `moments` (the truncated mean and covariance of one component, each coordinate cut by 20%: tiltax against R
tmvtnorm::mtmvnorm). The CPU baselines run in background threads pinned to the other CCD (cores 8-15, 24-31 on the
benchmark machine) while the GPU methods run; launch this script on cores 0-7, 16-23. Data sets are simulated by
rejection from the untruncated mixture; the evaluation uses exact draws of the truncated truth
(`TruncatedMixture.sample`).

    taskset -c 0-7,16-23 python -m benchmarks.applications.truncated_mixture [cpu|gpu]
        [--part all|illustration|dims|mass|em_points|moments] [--keeps 0.3,0.2] [--reps 5] [--baseline-reps 3]
        [--no-baselines] [--merge-from other.json]

`--merge-from` adds the records of a supplementary run (e.g. `--part mass --keeps 0.2` written elsewhere with
TILTAX_RESULTS) to the result file, replacing the records of the same parts (and fractions `keep`). The result file of
the write-up is one full run (2026-10-20, keep 0.95 ... 0.3) plus two such supplements (`mass` at keep 0.2 and
`em_points`, run with this version), recorded in `meta["supplements"]`.

Third-party environments (paths overridable by environment variables, see below): pygmmis 1.2.3 in a venv of its own;
Julia with TruncatedGaussianMixtures.jl (commit c043fd9) and JSON (PDMats pinned to 0.11.31, as the package's
`FullNormal` methods do not match the 3-parameter PDMat of newer PDMats); R with tmvtnorm (`rbench` of
benchmarks/baselines/setup_envs.sh). Writes benchmarks/results/app_truncated_mixture.json (_cpu for cpu).
"""

import argparse
import json
import os
import queue
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "cpu":
    jax.config.update("jax_platforms", "cpu")
import jax.numpy as jnp
import numpy as np
import scipy.optimize as so
import scipy.stats as st
from jax import lax
from jax.scipy.special import logsumexp

from benchmarks.common import RESULTS, ROOT, load, save
from tiltax import TruncatedMixture, TruncatedMVN

K = 3
N_OBS = 5000
LOG_2PI = float(np.log(2 * np.pi))
HOME = Path.home()
JULIA = os.environ.get("TILTAX_JULIA", str(HOME / ".juliaup" / "bin" / "julia"))
TGMM_PROJECT = os.environ.get("TILTAX_TGMM_PROJECT", str(HOME / "venvs" / "tgmm-julia"))
PYGMMIS_PYTHON = os.environ.get("TILTAX_PYGMMIS_PYTHON", str(HOME / "venvs" / "tiltax-pygmmis" / "bin" / "python"))
RSCRIPT = os.environ.get("TILTAX_RSCRIPT", str(HOME / "micromamba" / "envs" / "rbench" / "bin" / "Rscript"))
# taskset CPU lists of the baselines ("" for no pinning): the other CCD than the GPU process (cores 0-7, 16-23). In a
# Slurm job with at least 24 cores (no SMT) the same split of the job's own cores: this process on the first 8 (set in
# main), pygmmis on the next 10, then two each for the Julia jobs and R.
SLURM_CPUS = (sorted(os.sched_getaffinity(0)) if "SLURM_JOB_ID" in os.environ and hasattr(os, "sched_getaffinity")
              else [])
SLURM_CPUS = SLURM_CPUS if len(SLURM_CPUS) >= 24 else []
_cpus = lambda i, j, default: ",".join(map(str, SLURM_CPUS[i:j])) if SLURM_CPUS else default
PIN_PYGMMIS = os.environ.get("TILTAX_PIN_PYGMMIS", _cpus(8, 18, "8-12,24-28"))
PIN_JULIA = os.environ.get("TILTAX_PIN_JULIA", _cpus(18, 20, "15,31"))  # single-threaded
PIN_JULIA_LONG = os.environ.get("TILTAX_PIN_JULIA_LONG", _cpus(20, 22, "13,29"))  # the one long Julia job (d = 16)
PIN_R = os.environ.get("TILTAX_PIN_R", _cpus(22, 24, "14,30"))  # single-threaded
BASELINES = ROOT / "benchmarks" / "baselines"

STEPS, N_QMC, EM_ITERS, BUDGET = 1500, 2048, 300, 2**18  # Adam steps, QMC points per component, EM iterations
PYGMMIS = dict(tol=1e-5, oversampling=10, maxiter=1000, timeout=600.0)  # tol 1e-5: its default 1e-3 stops early
MAX_IMPUTED = 10**8  # pygmmis is not run where it would impute more samples than this per EM step
TGMM_TIME_LIMIT = 1200.0  # seconds per fit (iterations stop after the first one past it)
TGMM_LONG_TIMEOUT = 3600.0  # seconds for the Julia process of the d >= 16 jobs (one iteration each)


# ---------------------------------------------------------------------------------------------------------------------
# Problems and data
# ---------------------------------------------------------------------------------------------------------------------

def make_problem(d, keep, seed):
    """A K-component mixture in d dimensions with correlated components (a two-factor covariance each), and the box
    whose j-th side keeps the fraction `keep` of the mixture's j-th marginal, cutting 70% of the rest below and 30%
    above (asymmetric, so the truncation moves the means)."""
    rng = np.random.default_rng(seed)
    weights = np.array([0.5, 0.3, 0.2])
    dirs = rng.standard_normal((K, d))
    locs = 1.6 * np.sqrt(min(d, 4)) * dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    covs = []
    for _ in range(K):
        B = 0.6 * rng.standard_normal((d, 2))
        covs.append(B @ B.T + np.diag(rng.uniform(0.3, 0.8, d)))
    covs = np.stack(covs)
    lower, upper = np.empty(d), np.empty(d)
    cut = 1.0 - keep
    for j in range(d):
        s = np.sqrt(covs[:, j, j])
        cdf = lambda a: float(weights @ st.norm.cdf((a - locs[:, j]) / s))
        lo, hi = locs[:, j].min() - 12 * s.max(), locs[:, j].max() + 12 * s.max()
        lower[j] = so.brentq(lambda a: cdf(a) - 0.7 * cut, lo, hi)
        upper[j] = so.brentq(lambda a: cdf(a) - (1 - 0.3 * cut), lo, hi)
    return dict(d=d, keep=keep, seed=seed, weights=weights, locs=locs, covs=covs, lower=lower, upper=upper)


def problem_with_mass(d, target, seed):
    """`make_problem` with the fraction `keep` per coordinate chosen so that the observed mass P is `target`."""
    gap = lambda keep: true_log_p(make_problem(d, keep, seed), 2**13)[0] - np.log(target)
    return make_problem(d, so.brentq(gap, 0.02, 0.9999, xtol=1e-5), seed)


def illustration_problem():
    """Two dimensions, three components; the box cuts one component nearly in half and keeps only the tail of
    another."""
    weights = np.array([0.4, 0.35, 0.25])
    locs = np.array([[-0.6, -0.4], [1.3, 1.4], [2.6, -0.9]])
    covs = np.array([[[0.8, 0.45], [0.45, 0.6]], [[0.5, -0.2], [-0.2, 0.7]], [[0.35, 0.1], [0.1, 0.5]]])
    return dict(d=2, keep=None, seed=0, weights=weights, locs=locs, covs=covs, lower=np.array([0.0, -0.8]),
                upper=np.array([3.0, 2.5]))


def sample_mixture(key, weights, locs, covs, n):
    k1, k2 = jax.random.split(key)
    comp = jax.random.categorical(k1, jnp.log(weights), shape=(n,))
    z = jax.random.normal(k2, (n, locs.shape[1]), locs.dtype)
    x = jnp.zeros_like(z)
    for j in range(weights.shape[0]):  # without gathering an (n, d, d) array of factors
        x = jnp.where((comp == j)[:, None], locs[j] + z @ jnp.linalg.cholesky(covs[j]).T, x)
    return x


def inside(x, lower, upper):
    return jnp.all((x >= lower) & (x <= upper), axis=-1)


def simulate(problem, n_obs, seed):
    """n_obs draws of the mixture inside the box, by rejection (what the detector does), the first n_obs draws before
    truncation (for the oracle), and the fraction of draws in the box."""
    w, m, S = (jnp.asarray(problem[k]) for k in ("weights", "locs", "covs"))
    lo, up = jnp.asarray(problem["lower"]), jnp.asarray(problem["upper"])
    chunk = int(min(2**20, 2**26 // problem["d"]))
    draw = jax.jit(lambda k: (lambda x: (x, inside(x, lo, up)))(sample_mixture(k, w, m, S, chunk)))
    kept, accepted, drawn, full = [], 0, 0, None
    key = jax.random.key(10_000 + seed)
    while accepted < n_obs:
        key, sub = jax.random.split(key)
        x, mask = draw(sub)
        if full is None:
            full = np.asarray(x[:n_obs])
        mask = np.asarray(mask)
        if mask.any():
            kept.append(np.asarray(x)[mask])
        accepted += int(mask.sum())
        drawn += chunk
    return np.concatenate(kept)[:n_obs], full, accepted / drawn


def true_log_p(problem, n=2**16):
    mix = TruncatedMixture.create(problem["weights"], problem["locs"], problem["covs"], problem["lower"],
                                  problem["upper"])
    lp, err = mix.log_normalizer(jax.random.key(7), n)
    return float(lp), float(err)


# ---------------------------------------------------------------------------------------------------------------------
# Densities and parameterization
# ---------------------------------------------------------------------------------------------------------------------

def log_normals(x, locs, L):
    """log N(x_i; m_k, L_k L_k^T), shape (K, N)."""
    diff = x[None] - locs[:, None]  # (K, N, d)
    z = jax.vmap(lambda Lk, dk: jax.scipy.linalg.solve_triangular(Lk, dk.T, lower=True))(L, diff)  # (K, d, N)
    log_det = jnp.sum(jnp.log(jnp.diagonal(L, axis1=1, axis2=2)), axis=1)
    return -0.5 * jnp.sum(z**2, axis=1) - log_det[:, None] - 0.5 * x.shape[1] * LOG_2PI


def log_mixture(x, weights, locs, covs):
    L = jnp.linalg.cholesky(covs)
    return logsumexp(jnp.log(weights)[:, None] + log_normals(x, locs, L), axis=0)


def pack(weights, locs, covs):
    L = jnp.linalg.cholesky(covs)
    raw = jnp.tril(L, -1) + jax.vmap(jnp.diag)(jnp.log(jnp.diagonal(L, axis1=1, axis2=2)))
    return dict(logits=jnp.log(weights), locs=jnp.asarray(locs), chol=raw)


def unpack(theta):
    raw = theta["chol"]
    L = jnp.tril(raw, -1) + jax.vmap(jnp.diag)(jnp.exp(jnp.diagonal(raw, axis1=1, axis2=2)))
    return jax.nn.softmax(theta["logits"]), theta["locs"], L


def covs_of(L):
    return L @ jnp.swapaxes(L, 1, 2)


# ---------------------------------------------------------------------------------------------------------------------
# EM without truncation (the start of every method, and the oracle)
# ---------------------------------------------------------------------------------------------------------------------

def kmeans_init(x, seed, iters=20):
    rng = np.random.default_rng(seed)
    centers = [x[rng.integers(len(x))]]
    for _ in range(K - 1):  # k-means++
        d2 = np.min(((x[:, None] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
        centers.append(x[rng.choice(len(x), p=d2 / d2.sum())])
    c = np.array(centers)
    for _ in range(iters):
        lab = np.argmin(((x[:, None] - c[None]) ** 2).sum(-1), axis=1)
        c = np.array([x[lab == k].mean(0) if np.any(lab == k) else c[k] for k in range(K)])
    lab = np.argmin(((x[:, None] - c[None]) ** 2).sum(-1), axis=1)
    d = x.shape[1]
    covs = np.stack([np.cov(x[lab == k].T) + 1e-3 * np.eye(d) if np.sum(lab == k) > d else np.cov(x.T)
                     for k in range(K)])
    w = np.array([max(np.mean(lab == k), 1e-3) for k in range(K)])
    return w / w.sum(), c, covs


@jax.jit
def em_untruncated(x, weights, locs, covs, iters=300):
    d = x.shape[1]

    def step(params, _):
        w, m, S = params
        log_r = jnp.log(w)[:, None] + log_normals(x, m, jnp.linalg.cholesky(S))
        ll = logsumexp(log_r, axis=0)
        r = jnp.exp(log_r - ll)
        nk = r.sum(1) + 1e-12
        m = (r @ x) / nk[:, None]
        diff = x[None] - m[:, None]
        S = jnp.einsum("kn,kni,knj->kij", r, diff, diff) / nk[:, None, None] + 1e-6 * jnp.eye(d)
        return (nk / nk.sum(), m, S), jnp.mean(ll)

    params, ll = lax.scan(step, (weights, locs, covs), None, length=iters)
    return params, ll[-1]


def fit_untruncated(x, restarts=3, seed=0):
    """EM ignoring any truncation, the best of `restarts` k-means++ starts."""
    best = None
    for r in range(restarts):
        init = kmeans_init(x, seed + r)
        params, ll = em_untruncated(jnp.asarray(x), *(jnp.asarray(a) for a in init))
        if best is None or float(ll) > best[1]:
            best = (params, float(ll))
    return tuple(np.asarray(a) for a in best[0])


# ---------------------------------------------------------------------------------------------------------------------
# tiltax: the exact likelihood by gradient ascent, and Lee-Scott EM with tiltax moments; rejection SGD
# ---------------------------------------------------------------------------------------------------------------------

def log_p_box(weights, locs, covs, lower, upper, key, n):
    mix = TruncatedMixture.create(weights, locs, covs, lower, upper, pilot=0)
    return mix.log_normalizer(key, n)


def truncated_loglik(theta, x, lower, upper, key, n):
    """The exact log-likelihood per observation (with the estimated log P) and the relative error of P."""
    w, m, L = unpack(theta)
    log_f = logsumexp(jnp.log(w)[:, None] + log_normals(x, m, L), axis=0)
    log_p, rel = log_p_box(w, m, covs_of(L), lower, upper, key, n)
    return jnp.mean(log_f) - log_p, rel


def adam(loss, theta, keys, lr0, lr1, b1=0.9, b2=0.999, eps=1e-8):
    """Adam with a cosine-decayed step size and a new key per step; steps with a non-finite loss or gradient are
    skipped (and counted)."""
    steps = keys.shape[0]
    zeros = jax.tree.map(jnp.zeros_like, theta)

    def step(carry, inp):
        theta, m, v, skipped = carry
        t, key = inp
        (val, aux), g = jax.value_and_grad(loss, has_aux=True)(theta, key)
        ok = jnp.isfinite(val) & jnp.all(jnp.stack([jnp.all(jnp.isfinite(a)) for a in jax.tree.leaves(g)]))
        g = jax.tree.map(lambda a: jnp.where(ok, a, 0.0), g)
        lr = lr1 + 0.5 * (lr0 - lr1) * (1 + jnp.cos(jnp.pi * t / steps))
        m_new = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g, m, g)
        v_new = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * g * g, v, g)
        tt = (t + 1).astype(lr.dtype)
        upd = jax.tree.map(lambda m, v: lr * (m / (1 - b1**tt)) / (jnp.sqrt(v / (1 - b2**tt)) + eps), m_new, v_new)
        theta_new = jax.tree.map(lambda p, u: p - u, theta, upd)
        keep = lambda new, old: jax.tree.map(lambda a, b: jnp.where(ok, a, b), new, old)
        return (keep(theta_new, theta), keep(m_new, m), keep(v_new, v), skipped + (~ok)), (val, aux)

    (theta, _, _, skipped), trace = lax.scan(step, (theta, zeros, zeros, jnp.zeros((), int)),
                                             (jnp.arange(steps), keys))
    return theta, skipped, trace


def make_tiltax_mle(steps=STEPS, n=N_QMC, lr0=0.03, lr1=0.001):
    def run(theta, x, lower, upper, key):
        def loss(th, k):
            ll, rel = truncated_loglik(th, x, lower, upper, k, n)
            return -ll, rel
        return adam(loss, theta, jax.random.split(key, steps), lr0, lr1)
    return jax.jit(run)


def make_rejection_sgd(steps=STEPS, budget=BUDGET, lr0=0.03, lr1=0.001):
    """Daskalakis et al. (2018): grad log P = E[grad log f(X) | X in box], estimated from the `budget` proposals of the
    current (untruncated) fit per step that land in the box; with none accepted, the term is 0."""
    def run(theta, x, lower, upper, key):
        def loss(th, k):
            w, m, L = unpack(th)
            log_f = logsumexp(jnp.log(w)[:, None] + log_normals(x, m, L), axis=0)
            z = jax.lax.stop_gradient(sample_mixture(k, w, m, covs_of(L), budget))
            acc = inside(z, lower, upper)
            log_fz = logsumexp(jnp.log(w)[:, None] + log_normals(z, m, L), axis=0)
            n_acc = jnp.sum(acc)
            model = jnp.sum(jnp.where(acc, log_fz, 0.0)) / jnp.maximum(n_acc, 1)
            return -(jnp.mean(log_f) - model), n_acc
        return adam(loss, theta, jax.random.split(key, steps), lr0, lr1)
    return jax.jit(run)


def truncated_moments(loc, cov, lower, upper, key, n):
    """log P_k, E[X | box] and E[X X^T | box] of one component, by tiltax's importance sampler."""
    t = TruncatedMVN.create(loc, cov, lower, upper, pilot=0)
    (m1, m2), _, info = t.expectation(key, lambda x: (x, jnp.outer(x, x)), n, return_info=True)
    return info["log_normalizer"], m1, m2


def make_tiltax_em(iters=EM_ITERS, n=N_QMC):
    """The EM update of Lee & Scott (2012), as TruncatedGaussianMixtures.jl implements it, with the truncated moments
    from tiltax. The fit is a mixture of truncated components with weights eta_k (pi_k in the docs)."""
    def run(eta, locs, covs, x, lower, upper, key):
        def step(params, k):
            eta, m, S = params
            log_pk, e1, e2 = jax.vmap(lambda mk, Sk, kk: truncated_moments(mk, Sk, lower, upper, kk, n))(
                m, S, jax.random.split(k, K))
            log_r = jnp.log(eta)[:, None] + log_normals(x, m, jnp.linalg.cholesky(S)) - log_pk[:, None]
            ll = logsumexp(log_r, axis=0)
            r = jnp.exp(log_r - ll)
            nk = r.sum(1)
            xbar = (r @ x) / nk[:, None]
            diff = x[None] - xbar[:, None]
            C = jnp.einsum("kn,kni,knj->kij", r, diff, diff) / nk[:, None, None]
            outer = lambda a, b: jnp.einsum("ki,kj->kij", a, b)
            M1 = e1 - m  # E[X - m | box]
            M2 = e2 - outer(m, e1) - outer(e1, m) + outer(m, m)  # E[(X - m)(X - m)^T | box]
            S_new = C + outer(M1, M1) + S - M2  # = C + S - Cov[X | box]
            return (nk / nk.sum(), xbar - M1, 0.5 * (S_new + jnp.swapaxes(S_new, 1, 2))), jnp.mean(ll)

        return lax.scan(step, (eta, locs, covs), jax.random.split(key, iters))
    return jax.jit(run)


def component_log_probs(locs, covs, lower, upper, key, n=2**14):
    comps = TruncatedMixture.create(np.ones(len(locs)), locs, covs, lower, upper).components
    return jax.vmap(lambda c, k: c.log_normalizer(k, n)[0])(comps, jax.random.split(key, len(locs)))


def eta_from_weights(weights, locs, covs, lower, upper, key):
    """pi_k = w_k P_k / P, the weights of the truncated components."""
    return np.asarray(jax.nn.softmax(jnp.log(weights) + component_log_probs(locs, covs, lower, upper, key)))


def weights_from_eta(eta, locs, covs, lower, upper, key):
    """w_k proportional to pi_k / P_k: the untruncated mixture whose truncation is the given mixture of truncated
    components."""
    return np.asarray(jax.nn.softmax(jnp.log(eta) - component_log_probs(locs, covs, lower, upper, key)))


# ---------------------------------------------------------------------------------------------------------------------
# Third-party baselines: separate processes, run by background workers on the other CCD
# ---------------------------------------------------------------------------------------------------------------------

def pinned(cmd, cpus):
    return (["taskset", "-c", cpus] if cpus else []) + cmd


class Worker(threading.Thread):
    """Runs (tag, function) jobs one after the other and keeps their results."""

    def __init__(self, name):
        super().__init__(name=name, daemon=True)
        self.jobs, self.results = queue.Queue(), []

    def submit(self, tag, fn):
        self.jobs.put((tag, fn))

    def run(self):
        while True:
            item = self.jobs.get()
            if item is None:
                return
            tag, fn = item
            try:
                self.results.append((tag, fn()))
            except Exception as e:  # keep going; the record says what failed
                self.results.append((tag, dict(status="error", error=repr(e)[:500])))
            print(f"[{self.name}] {tag}: {self.results[-1][1].get('status')}", flush=True)

    def finish(self):
        self.jobs.put(None)
        self.join()
        return self.results


def run_pygmmis(x, init, lower, upper, seed, tol, oversampling, maxiter, timeout):
    job = dict(x=x.tolist(), weights=init[0].tolist(), locs=init[1].tolist(), covs=init[2].tolist(),
               lower=lower.tolist(), upper=upper.tolist(), seed=seed, oversampling=oversampling, tol=tol,
               maxiter=maxiter)
    with tempfile.TemporaryDirectory() as tmp:
        inp, out = Path(tmp) / "job.json", Path(tmp) / "out.json"
        inp.write_text(json.dumps(job))
        cmd = pinned([PYGMMIS_PYTHON, "-I", str(BASELINES / "truncated_mixture_pygmmis.py"), str(inp), str(out)],
                     PIN_PYGMMIS)
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return dict(status="timeout", wall=time.perf_counter() - t0, timeout=timeout)
        if proc.returncode != 0 or not out.exists():
            return dict(status="error", wall=time.perf_counter() - t0, error=proc.stderr[-1500:])
        res = json.loads(out.read_text())
    return dict(res, status="ok")


def run_tgmm(jobs, timeout, pin=PIN_JULIA):
    """Lee-Scott EM of TruncatedGaussianMixtures.jl for a list of jobs in one Julia process (compiled on a warm-up
    iteration of the first job)."""
    with tempfile.TemporaryDirectory() as tmp:
        inp, out = Path(tmp) / "jobs.json", Path(tmp) / "out.json"
        inp.write_text(json.dumps(jobs))
        cmd = pinned([JULIA, f"--project={TGMM_PROJECT}", str(BASELINES / "truncated_mixture.jl"), str(inp),
                      str(out)], pin)
        status, err = "ok", ""
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                                  env=dict(os.environ, JULIA_NUM_THREADS="1"))
            if proc.returncode != 0:
                status, err = "error", proc.stderr[-1500:]
        except subprocess.TimeoutExpired:
            status, err = "timeout", f"no result within {timeout} s"
        results = json.loads(out.read_text()) if out.exists() else []
    results += [dict(status=status, error=err, tag=j["tag"]) for j in jobs[len(results):]]
    return dict(status=status, results=results)


def tgmm_job(x, eta, locs, covs, lower, upper, max_iter, time_limit, tag):
    return dict(x=x.tolist(), eta=np.asarray(eta).tolist(), locs=np.asarray(locs).tolist(),
                covs=np.asarray(covs).tolist(), lower=np.asarray(lower).tolist(), upper=np.asarray(upper).tolist(),
                max_iter=max_iter, time_limit=time_limit, tag=tag)


# ---------------------------------------------------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------------------------------------------------

class Evaluator:
    """KL(true || fit) of the untruncated mixtures (the population) and of the truncated ones (the observed window),
    by Monte Carlo with draws of the truth (exact draws of the truncated truth from `TruncatedMixture.sample`), and
    the error of the fitted log P, i.e. of the estimated fraction of the population that was observed."""

    def __init__(self, problem, log_p_true, x, n_full=2**16, n_box=2**14):
        self.lo, self.up = problem["lower"], problem["upper"]
        self.x = jnp.asarray(x)  # the training data: the log-likelihood each fit reaches on them
        key = jax.random.key(20_000 + problem["seed"])
        self.truth = tuple(jnp.asarray(problem[k]) for k in ("weights", "locs", "covs"))
        self.xs = sample_mixture(key, *self.truth, n_full)
        self.xb = TruncatedMixture.create(*self.truth, self.lo, self.up).sample(jax.random.fold_in(key, 1), n_box)
        self.lt_full = log_mixture(self.xs, *self.truth)
        self.lt_box = log_mixture(self.xb, *self.truth)
        self.log_p_true = log_p_true
        self.loglik_truth = float(jnp.mean(log_mixture(self.x, *self.truth)) - log_p_true)

    def __call__(self, weights, locs, covs):
        w, m, S = (jnp.asarray(np.asarray(a, float)) for a in (weights, locs, covs))
        S = 0.5 * (S + jnp.swapaxes(S, 1, 2))
        bad = dict(kl_full=None, kl_box=None, log_p_fit=None, log_p_error=None, loglik_train=None)
        if not (np.all(np.isfinite(np.asarray(m))) and np.all(np.isfinite(np.asarray(S)))
                and np.all(np.linalg.eigvalsh(np.asarray(S)) > 0)):
            return bad
        d_full = np.asarray(self.lt_full - log_mixture(self.xs, w, m, S))
        log_p_fit = float(log_p_box(w, m, S, self.lo, self.up, jax.random.key(3), 2**14)[0])
        d_box = np.asarray(self.lt_box - log_mixture(self.xb, w, m, S)) - self.log_p_true + log_p_fit
        return dict(kl_full=float(d_full.mean()), kl_full_se=float(d_full.std() / np.sqrt(len(d_full))),
                    kl_box=float(d_box.mean()), kl_box_se=float(d_box.std() / np.sqrt(len(d_box))),
                    log_p_fit=log_p_fit, log_p_error=log_p_fit - self.log_p_true,
                    loglik_train=float(jnp.mean(log_mixture(self.x, w, m, S))) - log_p_fit)


# ---------------------------------------------------------------------------------------------------------------------
# One data set: the GPU methods now, the CPU baselines queued
# ---------------------------------------------------------------------------------------------------------------------

_jits, _compiled = {}, set()


def jitted(name, make):
    if name not in _jits:
        _jits[name] = make()
    return _jits[name]


def run_timed(f, *args):
    """(compile time or 0 if compiled before, wall time of the call, output)."""
    sig = (id(f), tuple((np.shape(a), str(getattr(a, "dtype", type(a)))) for a in jax.tree.leaves(args)))
    t_compile = 0.0
    if sig not in _compiled:
        t0 = time.perf_counter()
        f.lower(*args).compile()
        t_compile = time.perf_counter() - t0
        jax.block_until_ready(f(*args))  # fills the dispatch cache, so that the timed call does not trace again
        _compiled.add(sig)
    t0 = time.perf_counter()
    out = jax.block_until_ready(f(*args))
    return t_compile, time.perf_counter() - t0, out


def show(r):
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ("trace", "params")},
          flush=True)


def params_record(w, m, S):
    return dict(weights=np.asarray(w).tolist(), locs=np.asarray(m).tolist(), covs=np.asarray(S).tolist())


class Experiment:
    def __init__(self, baselines, baseline_reps, keep_params=False):
        self.records, self.pending = [], []  # pending: (base record, evaluator, method, worker result tag)
        self.baselines, self.baseline_reps, self.keep_params = baselines, baseline_reps, keep_params
        self.pyg, self.serial, self.long = Worker("pygmmis"), Worker("serial"), Worker("long")
        for w in (self.pyg, self.serial, self.long):
            w.start()
        self.timed_out = set()
        self.tgmm_jobs = []

    def record(self, base, ev, method, fit, **extra):
        r = dict(base, method=method, **(ev(*fit) if fit is not None else {}), **extra)
        if (self.keep_params or base.get("part") == "illustration") and fit is not None:
            r["params"] = params_record(*fit)
        self.records.append(r)
        show(r)

    def run_dataset(self, part, problem, rep, tgmm=None, long_pygmmis=None, config=None):
        d = problem["d"]
        lp_true, lp_err = true_log_p(problem)
        x, x_full, p_rej = simulate(problem, N_OBS, rep)
        ev = Evaluator(problem, lp_true, x)
        lo, up, xj = jnp.asarray(problem["lower"]), jnp.asarray(problem["upper"]), jnp.asarray(x)
        base = dict(part=part, d=d, keep=problem["keep"], rep=rep, seed=problem["seed"], log_p_true=lp_true,
                    log_p_true_rel_err=lp_err, p_true=float(np.exp(lp_true)), p_rejection=p_rej, n_obs=N_OBS,
                    loglik_truth=ev.loglik_truth)

        t0 = time.perf_counter()
        init = fit_untruncated(x)
        self.record(base, ev, "ignore", init, wall=time.perf_counter() - t0)
        t0 = time.perf_counter()
        self.record(base, ev, "oracle", fit_untruncated(x_full), wall=time.perf_counter() - t0)
        theta0 = pack(*(jnp.asarray(a) for a in init))
        key = jax.random.key(1000 + rep)

        t_c, wall, (theta, skipped, (vals, _)) = run_timed(jitted("mle", make_tiltax_mle), theta0, xj, lo, up, key)
        w, m, L = unpack(theta)
        ll, rel = truncated_loglik(theta, xj, lo, up, jax.random.key(5), 2**14)
        self.record(base, ev, "tiltax MLE", (w, m, covs_of(L)), wall=wall, compile=t_c, steps=STEPS, n_qmc=N_QMC,
                    skipped=int(skipped), loglik=float(ll), loglik_rel_err=float(rel),
                    trace=np.asarray(-vals[::10]).tolist())

        eta0 = eta_from_weights(*init, lo, up, jax.random.key(11))
        args = (jnp.asarray(eta0), jnp.asarray(init[1]), jnp.asarray(init[2]), xj, lo, up, key)
        t_c, wall, ((eta, m, S), ll_trace) = run_timed(jitted("em", make_tiltax_em), *args)
        w = weights_from_eta(eta, m, S, lo, up, jax.random.key(12))
        self.record(base, ev, "tiltax Lee-Scott EM", (w, m, S), wall=wall, compile=t_c, iters=EM_ITERS, n_qmc=N_QMC,
                    trace=np.asarray(ll_trace[::3]).tolist())

        t_c, wall, (theta, skipped, (vals, n_acc)) = run_timed(jitted("rej", make_rejection_sgd), theta0, xj, lo, up,
                                                               key)
        w, m, L = unpack(theta)
        n_acc = np.asarray(n_acc)
        self.record(base, ev, "rejection SGD", (w, m, covs_of(L)), wall=wall, compile=t_c, steps=STEPS, budget=BUDGET,
                    skipped=int(skipped), accepted_median=float(np.median(n_acc)), accepted_min=int(n_acc.min()),
                    steps_without_acceptance=int(np.sum(n_acc == 0)))

        if not self.baselines:
            return
        config = config or (part, d, problem["keep"])
        if rep < self.baseline_reps:
            imputed = PYGMMIS["oversampling"] * N_OBS / np.exp(lp_true)
            if imputed > MAX_IMPUTED:
                self.records.append(dict(base, method="pygmmis", status="not run",
                                         reason=f"would impute about {imputed:.1e} samples per EM step"))
            else:
                tag = f"{part}-{d}-{problem['keep']}-{rep}"

                def job(x=x, init=init, problem=problem, rep=rep, config=config):
                    if config in self.timed_out:
                        return dict(status="not run", reason="the first data set of this configuration timed out")
                    res = run_pygmmis(x, init, problem["lower"], problem["upper"], rep, PYGMMIS["tol"],
                                      PYGMMIS["oversampling"], PYGMMIS["maxiter"], PYGMMIS["timeout"])
                    if res["status"] == "timeout":
                        self.timed_out.add(config)
                    return res

                self.pyg.submit(tag, job)
                self.pending.append((base, ev, "pygmmis", ("pygmmis", tag)))
                if long_pygmmis:  # the same with a fixed, longer run (tol 0), to see where its EM goes
                    self.pyg.submit(tag + "-long", lambda x=x, init=init, problem=problem: run_pygmmis(
                        x, init, problem["lower"], problem["upper"], 0, 0.0, PYGMMIS["oversampling"], long_pygmmis,
                        PYGMMIS["timeout"]))
                    self.pending.append((base, ev, "pygmmis", ("pygmmis", tag + "-long",
                                                               f"pygmmis ({long_pygmmis} iterations)")))
        if tgmm is not None and rep < tgmm.get("reps", self.baseline_reps):
            tag = f"{part}-{d}-{rep}"
            self.tgmm_jobs.append((base, ev, tgmm_job(x, eta0, init[1], init[2], problem["lower"], problem["upper"],
                                                      tgmm.get("max_iter", EM_ITERS),
                                                      tgmm.get("time_limit", TGMM_TIME_LIMIT), tag)))

    def flush_tgmm(self, timeout, long_from=16, long_timeout=TGMM_LONG_TIMEOUT):
        """Queues the collected TruncatedGaussianMixtures.jl jobs as one Julia process, and those with d >= long_from
        as another one in parallel."""
        jobs, self.tgmm_jobs = self.tgmm_jobs, []
        for worker, name, group, t, pin in [
                (self.serial, "serial", [j for j in jobs if j[0]["d"] < long_from], timeout, PIN_JULIA),
                (self.long, "long", [j for j in jobs if j[0]["d"] >= long_from], long_timeout, PIN_JULIA_LONG)]:
            if not group:
                continue
            tag = "tgmm-" + group[0][2]["tag"]
            worker.submit(tag, lambda g=[j for _, _, j in group], t=t, pin=pin: run_tgmm(g, t, pin))
            for base, ev, job in group:
                self.pending.append((base, ev, "TruncatedGaussianMixtures.jl", (name, tag, job)))

    def finish(self):
        results = {"pygmmis": dict(self.pyg.finish()), "serial": dict(self.serial.finish()),
                   "long": dict(self.long.finish())}
        for base, ev, method, ref in self.pending:
            res = results[ref[0]].get(ref[1], dict(status="missing"))
            if method == "pygmmis":
                if res.get("status") == "ok":
                    fit = tuple(np.asarray(res[k]) for k in ("weights", "locs", "covs"))
                    self.record(base, ev, ref[2] if len(ref) > 2 else method, fit, wall=res["time"],
                                iterations=res.get("iterations"), oversampling=res["oversampling"],
                                tol=res.get("tol"), maxiter=res.get("maxiter"), status="ok")
                else:
                    self.records.append(dict(base, method=method, **{k: v for k, v in res.items()}))
                    show(self.records[-1])
                continue
            job = ref[2]
            r = next((r for r in res.get("results", []) if r.get("tag") == job["tag"]), dict(status="missing"))
            extra = dict(iterations=len(r.get("iter_times", [])), status=r.get("status"),
                         wall=float(sum(r.get("iter_times", []))), max_iter=job["max_iter"],
                         time_limit=job["time_limit"], process_timeout=TGMM_LONG_TIMEOUT if base["d"] >= 16 else None)
            if r.get("error"):
                extra["error"] = r["error"]
            if r.get("iter_times"):
                extra["iter_time_median"] = float(np.median(r["iter_times"]))
            fit = None
            if r.get("locs"):
                m, S = np.asarray(r["locs"]), np.asarray(r["covs"])
                S = 0.5 * (S + np.swapaxes(S, 1, 2))
                try:
                    fit = (weights_from_eta(np.asarray(r["eta"]), m, S, np.asarray(job["lower"]),
                                            np.asarray(job["upper"]), jax.random.key(13)), m, S)
                except Exception as e:  # e.g. a covariance that is not positive definite
                    extra["error"] = repr(e)[:300]
            self.record(base, ev, method, fit, **extra)
        return self.records


# ---------------------------------------------------------------------------------------------------------------------
# Truncated moments of one component: tiltax against R tmvtnorm::mtmvnorm
# ---------------------------------------------------------------------------------------------------------------------

def part_moments(dims, keep, timeout=1800.0):
    """Time and accuracy of E[X | box] and Cov[X | box] for the first component of the `dims` problems. The reference
    is tiltax with 2^20 points; tiltax at the EM's 2048 points on the GPU; R tmvtnorm::mtmvnorm (Manjunath &
    Wilhelm's formulas, with mvtnorm's Genz algorithm) on one CPU core."""
    records, jobs = [], []
    for d in dims:
        p = make_problem(d, keep, seed=100 * d)
        loc, cov, lo, up = p["locs"][0], p["covs"][0], p["lower"], p["upper"]

        def moments(key, n, loc=loc, cov=cov, lo=lo, up=up):
            lp, e1, e2 = truncated_moments(jnp.asarray(loc), jnp.asarray(cov), jnp.asarray(lo), jnp.asarray(up), key,
                                           n)
            return lp, e1, e2 - jnp.outer(e1, e1)

        lp_ref, m_ref, c_ref = (np.asarray(a) for a in jax.jit(moments, static_argnums=1)(jax.random.key(0), 2**20))
        f = jax.jit(lambda k, moments=moments: moments(k, N_QMC))
        t_c, wall, (lp, m, c) = run_timed(f, jax.random.key(1))
        walls = [run_timed(f, jax.random.key(2 + i))[1] for i in range(5)]
        records.append(dict(part="moments", method="tiltax (GPU)", d=d, keep=keep, n=N_QMC, log_p=float(lp),
                            log_p_ref=float(lp_ref), time=float(np.median(walls)), compile=t_c,
                            mean_err=float(np.abs(np.asarray(m) - m_ref).max()),
                            cov_err=float(np.abs(np.asarray(c) - c_ref).max())))
        show(records[-1])
        jobs.append(dict(d=d, mean=loc.tolist(), sigma=cov.tolist(), lower=lo.tolist(), upper=up.tolist(),
                         mean_ref=m_ref.tolist(), cov_ref=c_ref.tolist(), log_p_ref=float(lp_ref)))
    with tempfile.TemporaryDirectory() as tmp:
        inp, out = Path(tmp) / "jobs.json", Path(tmp) / "out.json"
        inp.write_text(json.dumps(jobs))
        cmd = pinned(shlex.split(RSCRIPT) + [str(BASELINES / "truncated_mixture.R"), str(inp), str(out)], PIN_R)
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            if proc.returncode != 0:
                print(proc.stderr[-2000:], flush=True)
        except subprocess.TimeoutExpired:
            print("tmvtnorm timed out", flush=True)
        r_out = json.loads(out.read_text()) if out.exists() else []
    for job, r in zip(jobs, r_out):
        m, c = np.asarray(r["mean"], float), np.asarray(r["cov"], float)
        records.append(dict(part="moments", method="R tmvtnorm::mtmvnorm (CPU)", d=job["d"], keep=keep,
                            time=r["time"], log_p_ref=job["log_p_ref"],
                            mean_err=float(np.abs(m - np.asarray(job["mean_ref"])).max()),
                            cov_err=float(np.abs(c - np.asarray(job["cov_ref"])).max())))
        show(records[-1])
    return records


# ---------------------------------------------------------------------------------------------------------------------
# Parts
# ---------------------------------------------------------------------------------------------------------------------

DIMS = [2, 4, 8, 16, 32]
P_DIMS = 0.2  # the observed mass of every problem of the `dims` part (the box is fitted to it)
KEEP_MOMENTS = 0.8
KEEPS = [0.95, 0.85, 0.7, 0.55, 0.4, 0.3, 0.2]
EM_POINTS = [2048, 8192, 32768]  # points per component of tiltax's moments in the `em_points` check (d = 32)
D_MASS = 8
TGMM_PLAN = {2: dict(reps=5), 4: dict(reps=5), 8: dict(reps=1), 16: dict(reps=1, max_iter=1, time_limit=0.0)}


def part_em_points(reps=3, d=32):
    """tiltax's Lee-Scott EM on the d = 32 data sets of `dims` with more points per component for the moments: the EM
    uses each iteration's Monte Carlo moments as they are, so their noise stays in the fit."""
    records = []
    for rep in range(reps):
        problem = problem_with_mass(d, P_DIMS, seed=100 * d + rep)
        lp_true, _ = true_log_p(problem)
        x, _, _ = simulate(problem, N_OBS, rep)
        ev = Evaluator(problem, lp_true, x)
        lo, up, xj = jnp.asarray(problem["lower"]), jnp.asarray(problem["upper"]), jnp.asarray(x)
        init = fit_untruncated(x)
        eta0 = eta_from_weights(*init, lo, up, jax.random.key(11))
        args = (jnp.asarray(eta0), jnp.asarray(init[1]), jnp.asarray(init[2]), xj, lo, up, jax.random.key(1000 + rep))
        for n in EM_POINTS:
            t_c, wall, ((eta, m, S), _) = run_timed(jitted(f"em{n}", lambda n=n: make_tiltax_em(EM_ITERS, n)), *args)
            w = weights_from_eta(eta, m, S, lo, up, jax.random.key(12))
            records.append(dict(part="em_points", method="tiltax Lee-Scott EM", d=d, rep=rep, n_qmc=n, wall=wall,
                                compile=t_c, iters=EM_ITERS, p_true=float(np.exp(lp_true)),
                                loglik_truth=ev.loglik_truth, **ev(w, m, S)))
            show(records[-1])
    return records


def merge(name, new, replace, source):
    """Adds `new` records to the results file `name`, dropping the old records for which `replace(record)` holds. The
    environment of the file stays that of its run; the supplementary run's is kept in `meta["supplements"]`."""
    old = load(name)
    records = [r for r in old["records"] if not replace(r)] + new
    supplements = old["meta"].get("supplements", []) + [dict(source=source["environment"],
                                                              parts=sorted({r["part"] for r in new}))]
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(dict(environment=old["environment"], meta=dict(old["meta"], supplements=supplements),
                                    records=records), indent=1))
    print(f"wrote {path}")


def main(args):
    name = "app_truncated_mixture" + ("_cpu" if args.backend == "cpu" else "")
    if args.merge_from:  # only merge the records of another result file (a supplementary run) into this one
        source = json.loads(Path(args.merge_from).read_text())
        new = source["records"]
        keys = {(r["part"], r.get("keep") if r["part"] == "mass" else None) for r in new}
        merge(name, new, lambda r: (r.get("part"), r.get("keep") if r.get("part") == "mass" else None) in keys, source)
        return
    if SLURM_CPUS:
        os.sched_setaffinity(0, SLURM_CPUS[:8])
    print(jax.devices(), flush=True)
    global KEEPS
    if args.keeps:
        KEEPS = [float(k) for k in args.keeps.split(",")]
    parts = ["illustration", "dims", "mass", "em_points", "moments"] if args.part == "all" else [args.part]
    exp = Experiment(not args.no_baselines, args.baseline_reps)
    t_start = time.perf_counter()
    if "illustration" in parts:
        exp.keep_params = True
        exp.run_dataset("illustration", illustration_problem(), 0, tgmm=dict(reps=1), long_pygmmis=3000)
        exp.keep_params = False
        exp.flush_tgmm(timeout=900.0)
    if "dims" in parts:
        for d in DIMS:
            for rep in range(args.reps):
                exp.run_dataset("dims", problem_with_mass(d, P_DIMS, seed=100 * d + rep), rep, tgmm=TGMM_PLAN.get(d),
                                config=("dims", d))
        exp.flush_tgmm(timeout=args.tgmm_timeout)
        save(name, exp.records, partial=True)
    if "mass" in parts:
        for keep in KEEPS:
            for rep in range(args.reps):
                # the same mixtures at every keep: only the box changes
                exp.run_dataset("mass", make_problem(D_MASS, keep, seed=5000 + rep), rep)
        save(name, exp.records, partial=True)
    if "em_points" in parts:
        exp.records += part_em_points()
    moments = part_moments(DIMS, KEEP_MOMENTS) if "moments" in parts and not args.no_baselines else []
    gpu_done = time.perf_counter() - t_start
    save(name, exp.records + moments, partial=True)
    records = exp.finish() + moments
    illus = illustration_problem()
    x_illus, _, _ = simulate(illus, N_OBS, 0)
    save(name, records, gpu_seconds=gpu_done, total_seconds=time.perf_counter() - t_start,
         settings=dict(K=K, n_obs=N_OBS, steps=STEPS, n_qmc=N_QMC, em_iters=EM_ITERS, budget=BUDGET,
                       pygmmis=PYGMMIS, max_imputed=MAX_IMPUTED, tgmm_time_limit=TGMM_TIME_LIMIT,
                       tgmm_long_timeout=TGMM_LONG_TIMEOUT,
                       tgmm_plan={str(k): v for k, v in TGMM_PLAN.items()}, dims=DIMS, p_dims=P_DIMS,
                       keep_moments=KEEP_MOMENTS, em_points=EM_POINTS,
                       keeps=KEEPS, d_mass=D_MASS, reps=args.reps, baseline_reps=args.baseline_reps),
         illustration=dict(x=x_illus[:2000].tolist(), **{k: np.asarray(v).tolist() for k, v in illus.items()
                                                          if k in ("weights", "locs", "covs", "lower", "upper")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", nargs="?", default="gpu", choices=["cpu", "gpu"])
    parser.add_argument("--part", default="all",
                        choices=["all", "illustration", "dims", "mass", "em_points", "moments"])
    parser.add_argument("--keeps", default=None, help="comma-separated fractions per coordinate for `mass`")
    parser.add_argument("--merge-from", default=None, help="merge the records of this result file into ours")
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--baseline-reps", type=int, default=3)
    parser.add_argument("--tgmm-timeout", type=float, default=4500.0, help="seconds for the Julia process of `dims`")
    parser.add_argument("--no-baselines", action="store_true")
    main(parser.parse_args())
