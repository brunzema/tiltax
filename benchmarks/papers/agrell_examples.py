"""Agrell (2019, JMLR) Examples 2 and 3: constrained GP regression with virtual points found by a greedy search.

- "pipeline" (Example 3): the burst capacity of a corroded pipeline (DNV GL RP-F101) in 5 standardized inputs, 25 noisy
  observations, and a bounded and monotone model: f >= 0, df/dx_1 >= 0, df/dx_2 <= 0, df/dx_3 >= 0, df/dx_4 <= 0,
  df/dx_5 <= 0.
- "robot" (Example 2): the end position of a two-link robot arm in 4 inputs, 40 noise-free observations, and the sign
  of df/dx_1 and df/dx_2 (the link lengths) known everywhere.

Both use a Matern-5/2 ARD kernel with maximum-likelihood hyperparameters and impose each constraint at virtual points
v as a virtual observation C = (L f)(v) + N(0, 1e-6) bounded by [a, b]. Agrell's search (`find_XV_subop`) starts with
no virtual points and, in every iteration, samples the constrained posterior of the current virtual observations,
estimates for each of 1000 random candidate points and each constraint the probability that the constraint holds
there (an average over the samples of a univariate Gaussian probability), and adds the candidate with the smallest
probability to that constraint; it stops when all exceed p_target = 0.7 or after `max_iter` iterations. `search`
reproduces it with tiltax; the truncated normal of the final virtual observations is the instance (`instance`).

The notebooks' designs and searches were unseeded and their points not saved, so the data here are seeded Latin
hypercubes and the virtual points are those of our search, saved to benchmarks/data/agrell_<name>_xv.json.
"""

import json
import time

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.scipy.special import ndtr

from benchmarks.common import ROOT
from benchmarks.papers.constrained_gp import cross_cov
from tiltax import TruncatedMVN

DATA = ROOT / "benchmarks" / "data"
CONSTR_VAR = 1e-6  # variance of the virtual observations (Agrell's constr_likelihood)
_S5 = np.sqrt(5.0)


# Matern-5/2 as a function of r^2, with derivatives written out: k is twice differentiable at r = 0, but autodiff of
# sqrt(r^2) there gives 0/0. dk/d(r^2) and d^2k/d(r^2)^2 are smooth.
@jax.custom_jvp
def _m52(r2):
    r = jnp.sqrt(r2)
    return (1.0 + _S5 * r + 5.0 / 3.0 * r2) * jnp.exp(-_S5 * r)


@jax.custom_jvp
def _dm52(r2):
    r = jnp.sqrt(r2)
    return -5.0 / 6.0 * (1.0 + _S5 * r) * jnp.exp(-_S5 * r)


@_m52.defjvp
def _m52_jvp(primals, tangents):
    return _m52(primals[0]), _dm52(primals[0]) * tangents[0]


@_dm52.defjvp
def _dm52_jvp(primals, tangents):
    return _dm52(primals[0]), 25.0 / 12.0 * jnp.exp(-_S5 * jnp.sqrt(primals[0])) * tangents[0]


def matern52(ell, variance):
    ell = jnp.asarray(ell)
    return lambda a, b: variance * _m52(jnp.sum(((a - b) / ell) ** 2))


def robot_arm(X):
    """u, the horizontal end position of a planar arm with link lengths X[:, :m] and angles 2 pi X[:, m:]."""
    m = X.shape[1] // 2
    angles = np.cumsum(2 * np.pi * X[:, m:], axis=1)
    return np.sum(X[:, :m] * np.cos(angles), axis=1)


def pipe_burst(X):
    """Burst capacity (MPa) of a corroded pipe, DNV GL RP-F101, from standardized inputs in [0, 1]^5."""
    su = 450 + 100 * X[:, 0]
    t = 5 + 25 * X[:, 2]
    D = (10 + 40 * X[:, 1]) * t
    d = X[:, 3] * t
    l = 1000 * X[:, 4]
    p0 = 1.05 * 2 * t * su / (D - t)
    Q = np.sqrt(1 + 0.31 * l**2 / (D * t))
    return p0 * (1 - d / t) / (1 - d / t / Q)


EXAMPLES = {
    "pipeline": dict(fun=pipe_burst, dim=5, n=25, noise_std=2.0, fit_noise=True, max_iter=200,
                     ops=[("value",)] + [("d", i) for i in range(5)], signs=[1, 1, -1, 1, -1, -1]),
    "robot": dict(fun=robot_arm, dim=4, n=40, noise_std=0.0, fit_noise=False, max_iter=80,
                  ops=[("d", 0), ("d", 1)], signs=None),
}


def bounds(name, op_index, X):
    """Bounds (a, b) of constraint `op_index` at points X (k, dim)."""
    ex = EXAMPLES[name]
    if ex["signs"] is not None:
        s = np.full(len(X), ex["signs"][op_index], float)
    else:  # robot arm: the sign of the true derivative, by finite differences as in the notebook
        i = ex["ops"][op_index][1]
        X2 = X.copy()
        X2[:, i] += 1e-3
        s = np.sign(ex["fun"](X2) - ex["fun"](X))
    return np.where(s > 0, 0.0, -np.inf), np.where(s > 0, np.inf, 0.0)


def data(name, seed=0, num_test=100):
    from scipy.stats import qmc

    ex = EXAMPLES[name]
    rng = np.random.default_rng(seed)
    X = qmc.LatinHypercube(d=ex["dim"], seed=seed).random(ex["n"])
    y = ex["fun"](X) + ex["noise_std"] * rng.standard_normal(ex["n"])
    X_test = rng.uniform(size=(num_test, ex["dim"]))
    return X, y, X_test, ex["fun"](X_test)


def fit(name, X, y):
    """Maximum-likelihood ARD lengthscales, variance and (for noisy data) noise variance, zero mean as in Agrell."""
    from scipy.optimize import minimize

    ex = EXAMPLES[name]
    n, dim = X.shape

    def nll(p):
        ell, var = jnp.exp(p[:dim]), jnp.exp(p[dim])
        noise = jnp.exp(p[dim + 1]) if ex["fit_noise"] else 1e-6
        K = cross_cov(matern52(ell, var), X, [("value",)] * n, X, [("value",)] * n) + noise * jnp.eye(n)
        L = jnp.linalg.cholesky(K)
        a = jax.scipy.linalg.solve_triangular(L, y, lower=True)
        return 0.5 * a @ a + jnp.sum(jnp.log(jnp.diag(L)))

    f = jax.jit(jax.value_and_grad(nll))
    p0 = np.r_[np.zeros(dim), np.log(np.var(y)), np.log(0.1 * np.var(y))][: dim + 1 + ex["fit_noise"]]
    best = min((minimize(lambda p: [np.asarray(v) for v in f(p)], p0 + shift, jac=True, method="L-BFGS-B",
                         bounds=[(-4, 6)] * dim + [(-10, 12)] * (1 + ex["fit_noise"]))
                for shift in (0.0, 1.0, -1.0)), key=lambda r: r.fun)
    p = best.x
    return dict(lengthscales=np.exp(p[:dim]).tolist(), variance=float(np.exp(p[dim])),
                noise_var=float(np.exp(p[dim + 1])) if ex["fit_noise"] else 1e-6)


class Model:
    """GP posterior given the data, with Gaussian and constrained quantities at virtual and candidate points."""

    def __init__(self, name, X, y, hyper):
        self.name, self.X, self.y = name, jnp.asarray(X), jnp.asarray(y)
        self.k = matern52(hyper["lengthscales"], hyper["variance"])
        n = len(X)
        self.xops = [("value",)] * n
        Kxx = cross_cov(self.k, self.X, self.xops, self.X, self.xops) + hyper["noise_var"] * jnp.eye(n)
        self.Lx = jnp.linalg.cholesky(Kxx)
        self.alpha = jax.scipy.linalg.cho_solve((self.Lx, True), self.y)

    def joint(self, P, ops):
        """Posterior mean and covariance of (L f)(P) given the data."""
        K = cross_cov(self.k, P, ops, P, ops)
        Kpx = cross_cov(self.k, P, ops, self.X, self.xops)
        W = jax.scipy.linalg.solve_triangular(self.Lx, Kpx.T, lower=True)
        return Kpx @ self.alpha, K - W.T @ W

    def cross(self, P1, ops1, P2, ops2):
        K = cross_cov(self.k, P1, ops1, P2, ops2)
        W1 = jax.scipy.linalg.solve_triangular(self.Lx, cross_cov(self.k, P1, ops1, self.X, self.xops).T, lower=True)
        W2 = jax.scipy.linalg.solve_triangular(self.Lx, cross_cov(self.k, P2, ops2, self.X, self.xops).T, lower=True)
        return K - W1.T @ W2


def virtual_problem(model, V, vops, lower, upper):
    """The box-truncated normal of the virtual observations C = (L f)(V) + N(0, CONSTR_VAR I) given the data."""
    m, S = model.joint(jnp.asarray(V), vops)
    return np.asarray(m), np.asarray(S) + CONSTR_VAR * np.eye(len(V)), np.asarray(lower), np.asarray(upper)


def _pad(mean, cov, lower, upper, size):
    # Independent unconstrained standard normals fill the problem up to `size`, so that the shapes (and the compiled
    # code) change only every few iterations; they do not affect the real coordinates.
    k = size - len(mean)
    cov = np.block([[cov, np.zeros((len(mean), k))], [np.zeros((k, len(mean))), np.eye(k)]])
    return np.r_[mean, np.zeros(k)], cov, np.r_[lower, np.full(k, -np.inf)], np.r_[upper, np.full(k, np.inf)]


def search(name, model, key, p_target=0.7, num_candidates=1000, num_samples=1000, seed=1, pad_to=8):
    """Agrell's greedy search for virtual points; returns the points, their constraint indices and a log.

    Virtual points are always candidates, so the posterior covariance of all (candidate, constraint) pairs given the
    data is computed once; every iteration then only indexes it, samples the current virtual observations with tiltax
    and averages univariate Gaussian probabilities over the samples, for all candidates and constraints at once.
    """
    ex = EXAMPLES[name]
    ops = ex["ops"]
    nu = np.sqrt(CONSTR_VAR) * 0.5244005127080407  # constr_likelihood * Phi^-1(p_target), as in the notebook
    Omega = np.random.default_rng(seed).uniform(size=(num_candidates, ex["dim"]))
    rows = jnp.asarray(np.tile(Omega, (len(ops), 1)))
    row_ops = [op for op in ops for _ in range(num_candidates)]
    mean, S = (np.asarray(a) for a in model.joint(rows, row_ops))       # (ops * cand,), (ops * cand, ops * cand)
    var = np.diag(S).copy()
    lo, up = (np.concatenate(x) for x in zip(*(bounds(name, i, Omega) for i in range(len(ops)))))
    lo, up = lo - nu, up + nu
    chosen, log = [], []
    for it in range(ex["max_iter"] + 1):
        t0 = time.perf_counter()
        if not chosen:
            mu, s = mean[:, None], np.sqrt(var)[:, None]
        else:
            idx = np.asarray(chosen)
            mv, Sv = mean[idx], S[np.ix_(idx, idx)] + CONSTR_VAR * np.eye(len(idx))
            size = -(-len(idx) // pad_to) * pad_to
            t = TruncatedMVN.create(*_pad(mv, Sv, lo[idx] + nu, up[idx] - nu, size))
            key, k = jax.random.split(key)
            C = np.asarray(t.sample(k, num_samples))[:, : len(idx)]
            Scv = S[:, idx]                                                  # (rows, v)
            A = np.linalg.solve(Sv, Scv.T).T                                 # Scv Sv^-1
            mu = mean[:, None] + A @ (C - mv).T                              # (rows, samples)
            s = np.sqrt(np.maximum(var - np.sum(A * Scv, axis=1), 1e-300))[:, None]
        probs = np.asarray(jnp.mean(ndtr((up[:, None] - mu) / s) - ndtr((lo[:, None] - mu) / s), axis=1))
        r = int(np.argmin(probs))
        log.append(dict(iteration=it, num_virtual=len(chosen), p_min=float(probs[r]), op=r // num_candidates,
                        time=time.perf_counter() - t0))
        if probs[r] >= p_target or it == ex["max_iter"]:
            break
        chosen.append(r)
    V = Omega[np.asarray(chosen, dtype=int) % num_candidates] if chosen else np.zeros((0, ex["dim"]))
    return V, [c // num_candidates for c in chosen], log


def instance(name, seed=0):
    """The frozen truncated normal of the virtual observations found by `search`
    (benchmarks/data/agrell_<name>_xv.json), in the format of constrained_gp_papers."""
    saved = json.loads((DATA / f"agrell_{name}_xv.json").read_text())
    X, y, _, _ = data(name, seed)
    model = Model(name, X, y, saved["hyper"])
    V, vidx = np.asarray(saved["V"]), saved["op_index"]
    ops = EXAMPLES[name]["ops"]
    lo = np.array([bounds(name, i, V[j][None])[0][0] for j, i in enumerate(vidx)])
    up = np.array([bounds(name, i, V[j][None])[1][0] for j, i in enumerate(vidx)])
    mean, cov, lower, upper = virtual_problem(model, V, [ops[i] for i in vidx], lo, up)
    return dict(name=f"agrell2019_{name}", mean=mean, cov=cov, lower=lower, upper=upper,
                samples=10_000 if name == "pipeline" else 1000)


def predict(name, model, V, vidx, X_test, key, n=10_000):
    """Unconstrained and constrained predictive mean and 95% interval of f at X_test (the constrained one from exact
    samples of the virtual observations, then f | C Gaussian)."""
    ops = EXAMPLES[name]["ops"]
    vops = [ops[i] for i in vidx]
    Xt = jnp.asarray(X_test)
    tops = [("value",)] * len(X_test)
    mt, St = (np.asarray(a) for a in model.joint(Xt, tops))
    sd = np.sqrt(np.maximum(np.diag(St), 0.0))
    out = dict(unconstrained=(mt, mt - 1.96 * sd, mt + 1.96 * sd))
    lo = np.array([bounds(name, i, V[j][None])[0][0] for j, i in enumerate(vidx)])
    up = np.array([bounds(name, i, V[j][None])[1][0] for j, i in enumerate(vidx)])
    mv, Sv, lo, up = virtual_problem(model, V, vops, lo, up)
    k1, k2 = jax.random.split(key)
    C = np.asarray(TruncatedMVN.create(mv, Sv, lo, up).sample(k1, n))
    Stv = np.asarray(model.cross(Xt, tops, jnp.asarray(V), vops))
    A = np.linalg.solve(Sv, Stv.T).T
    mu = mt[:, None] + A @ (C - mv).T                                        # (test, n)
    s_cond = np.sqrt(np.maximum(np.diag(St) - np.sum(A * Stv, axis=1), 0.0))[:, None]
    f = mu + s_cond * np.asarray(jax.random.normal(k2, mu.shape))
    out["constrained"] = (f.mean(1), np.quantile(f, 0.025, axis=1), np.quantile(f, 0.975, axis=1))
    return out


def scores(pred, y_test):
    """Q^2, mean width of the 95% interval (Agrell's AWoCI) and its coverage."""
    mean, lo, hi = pred
    q2 = 1.0 - np.sum((mean - y_test) ** 2) / np.sum((y_test - y_test.mean()) ** 2)
    return dict(q2=float(q2), awoci=float(np.mean(hi - lo)), coverage=float(np.mean((y_test >= lo) & (y_test <= hi))))
