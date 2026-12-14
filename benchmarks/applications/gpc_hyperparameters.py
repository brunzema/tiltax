"""Hyperparameters of GP classification on Ionosphere: exact evidence, its gradient, and where Laplace breaks.

The probit GP classifier has an exact marginal likelihood: with Y = diag(s)(f + eps), s_i = 2 y_i - 1, it is the
orthant probability p(y) = P(Y > 0) for Y ~ N(0, diag(s)(K + I)diag(s)), which tiltax estimates with an error bar and
differentiates (`jax.grad`) with respect to the kernel hyperparameters. Kuss & Rasmussen (JMLR 2005) showed on this
dataset, with annealed importance sampling as the reference, that the Laplace approximation of the evidence fails for
large signal variances while EP stays close. This script

1. maps the log evidence over (lengthscale, signal std) for the exact estimator, Laplace and EP, in one batched call
   per method;
2. maximizes each of the three by gradient ascent (type-II maximum likelihood), on several train/test splits;
3. scores the hyperparameters found on held-out data, with each method's own predictive and with the exact one.

Data: UCI Ionosphere (351 radar returns, 34 features in [-1, 1]; a02 is constant and dropped), benchmarks/data.

    python -m benchmarks.applications.gpc_hyperparameters
"""

import time
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.scipy.special import log_ndtr, ndtr
from jax.scipy.stats import norm

from benchmarks.applications.gp_classification import kernel, laplace
from benchmarks.common import save, timed
from tiltax import TruncatedMVN

JITTER = 1e-6
N_TRAIN = 200


def ionosphere():
    raw = np.genfromtxt(Path(__file__).resolve().parents[1] / "data" / "ionosphere.csv", delimiter=",", skip_header=1,
                        dtype=str)
    X = np.delete(raw[:, :-1].astype(float), 1, axis=1)
    return X, (raw[:, -1] == "g").astype(float)


def split(X, y, seed):
    idx = np.random.default_rng(seed).permutation(len(y))
    tr, te = idx[:N_TRAIN], idx[N_TRAIN:]
    return jnp.asarray(X[tr]), jnp.asarray(y[tr]), jnp.asarray(X[te]), jnp.asarray(y[te])


def gram(X, theta):
    ell, sf = jnp.exp(theta[0]), jnp.exp(theta[1])
    return kernel(X, X, ell, sf**2) + JITTER * jnp.eye(X.shape[0])


def exact_problem(X, y, theta, pilot=0):
    # pilot=0 skips the acceptance-rate estimate, which only sizes the proposal rounds of sample().
    s = 2.0 * y - 1.0
    n = X.shape[0]
    cov = s[:, None] * (gram(X, theta) + jnp.eye(n)) * s[None]
    return TruncatedMVN.create(jnp.zeros(n), cov, jnp.zeros(n), jnp.full(n, jnp.inf), pilot=pilot)


def exact_log_evidence(X, y, theta, key, num=8192):
    return exact_problem(X, y, theta).log_normalizer(key, num)


def exact_predict(X, y, Xs, theta, key, num_samples=4000):
    """Exact predictive P(y* = 1 | y) from iid samples of z = f + eps; f* | z is Gaussian."""
    t = exact_problem(X, y, theta, pilot=4096)
    Y, info = t.sample(key, num_samples, return_info=True)
    Z = Y * (2.0 * y - 1.0)
    ell, sf = jnp.exp(theta[0]), jnp.exp(theta[1])
    C = gram(X, theta) + jnp.eye(X.shape[0])
    Ks = kernel(Xs, X, ell, sf**2)
    W = jnp.linalg.solve(C, Ks.T).T
    v = sf**2 - jnp.sum(W * Ks, axis=1)
    p = jnp.mean(ndtr((Z @ W.T) / jnp.sqrt(1.0 + v)), axis=0)
    return p, info


def ep(X, y, theta, iters=300, damping=0.5):
    """Parallel EP for the probit GP classifier; returns the site precisions and shifts (tau, nu)."""
    K = gram(X, theta)
    n = X.shape[0]
    s = 2.0 * y - 1.0

    def step(c, _):
        tau, nu = c
        mc, vc = _cavity(K, tau, nu)
        z = s * mc / jnp.sqrt(1.0 + vc)
        r = jnp.exp(norm.logpdf(z) - log_ndtr(z))
        mh = mc + s * vc * r / jnp.sqrt(1.0 + vc)
        vh = vc - vc**2 * r * (z + r) / (1.0 + vc)
        tau_new = jnp.maximum(1.0 / vh - 1.0 / vc, 1e-10)
        nu_new = mh / vh - mc / vc
        return ((1 - damping) * tau + damping * tau_new, (1 - damping) * nu + damping * nu_new), None

    (tau, nu), _ = jax.lax.scan(step, (jnp.full(n, 1e-6), jnp.zeros(n)), None, length=iters)
    return tau, nu


def _cavity(K, tau, nu):
    sq = jnp.sqrt(tau)
    L = jnp.linalg.cholesky(jnp.eye(K.shape[0]) + sq[:, None] * K * sq[None])
    V = jax.scipy.linalg.solve_triangular(L, sq[:, None] * K, lower=True)
    Sig = K - V.T @ V
    v = jnp.diag(Sig)
    mu = Sig @ nu
    return (mu / v - nu) / (1.0 / v - tau), 1.0 / (1.0 / v - tau)


def ep_log_evidence(X, y, theta):
    """log Z_EP = sum_i [log Zhat_i - log N(m_-i; mt_i, v_-i + vt_i)] + log N(mt; 0, K + diag(vt)).

    At an EP fixed point the derivative with respect to the site parameters vanishes, so the gradient is that of the
    last term with the sites held fixed (Rasmussen & Williams, Sec. 3.6).
    """
    tau, nu = jax.lax.stop_gradient(ep(X, y, theta))
    K = gram(X, theta)
    s = 2.0 * y - 1.0
    mc, vc = _cavity(K, tau, nu)
    mt, vt = nu / tau, 1.0 / tau
    sites = log_ndtr(s * mc / jnp.sqrt(1.0 + vc)) - norm.logpdf(mc, mt, jnp.sqrt(vc + vt))
    gauss = jax.scipy.stats.multivariate_normal.logpdf(mt, jnp.zeros_like(mt), K + jnp.diag(vt))
    return jax.lax.stop_gradient(jnp.sum(sites)) + gauss


def ep_predict(X, y, Xs, theta):
    tau, nu = ep(X, y, theta)
    ell, sf = jnp.exp(theta[0]), jnp.exp(theta[1])
    C = gram(X, theta) + jnp.diag(1.0 / tau)
    Ks = kernel(Xs, X, ell, sf**2)
    m = Ks @ jnp.linalg.solve(C, nu / tau)
    v = sf**2 - jnp.sum(Ks * jnp.linalg.solve(C, Ks.T).T, axis=1)
    return ndtr(m / jnp.sqrt(1.0 + v))


def laplace_log_evidence(X, y, theta):
    return laplace(X, y, X[:1], jnp.exp(theta[0]), jnp.exp(2 * theta[1]), iters=100, jitter=JITTER)[1]


def laplace_predict(X, y, Xs, theta):
    return laplace(X, y, Xs, jnp.exp(theta[0]), jnp.exp(2 * theta[1]), iters=100, jitter=JITTER)[0]


def adam(value_and_grad, theta, steps, lr=0.05, b1=0.9, b2=0.999):
    """Gradient ascent with Adam; `value_and_grad(theta, i)` may be stochastic. Returns the path and the values."""
    m = v = jnp.zeros_like(theta)
    path, values = [theta], []
    for i in range(steps):
        val, g = value_and_grad(theta, i)
        m, v = b1 * m + (1 - b1) * g, b2 * v + (1 - b2) * g**2
        theta = theta + lr * (m / (1 - b1 ** (i + 1))) / (jnp.sqrt(v / (1 - b2 ** (i + 1))) + 1e-8)
        path.append(theta)
        values.append(float(val))
    return np.asarray(path), np.asarray(values)


def scores(p, y):
    p = jnp.clip(p, 1e-12, 1 - 1e-12)
    nll = -jnp.mean(y * jnp.log(p) + (1 - y) * jnp.log1p(-p))
    return float(nll), float(jnp.mean((p > 0.5) != (y > 0.5)))


def run(grid=25, splits=5, steps=150, start=(0.0, 0.0)):
    X_all, y_all = ionosphere()
    records = []

    # 1. Evidence maps on the first split.
    X, y, Xs, ys = split(X_all, y_all, 0)
    log_ell, log_sf = np.linspace(-1.0, 3.0, grid), np.linspace(-1.0, 5.0, grid)
    thetas = jnp.asarray(np.stack(np.meshgrid(log_ell, log_sf, indexing="ij"), -1).reshape(-1, 2))

    @jax.jit
    def exact_map(key):
        keys = jax.random.split(key, len(thetas))

        def one(args):
            th, k = args
            t = exact_problem(X, y, th)
            lp, err = t.log_normalizer(k, 8192)
            return lp, err, lp - t.log_bound

        return jax.lax.map(one, (thetas, keys), batch_size=25)

    laplace_map = jax.jit(jax.vmap(lambda th: laplace_log_evidence(X, y, th)))
    ep_map = jax.jit(jax.vmap(lambda th: ep_log_evidence(X, y, th)))
    maps = {}
    for name, f in [("exact", lambda: exact_map(jax.random.key(0))), ("laplace", lambda: laplace_map(thetas)),
                    ("ep", lambda: ep_map(thetas))]:
        timed(f)
        t, out = timed(f)
        maps[name] = out
        records.append(dict(part="map", method=name, points=len(thetas), n=N_TRAIN, time=t))
        print(records[-1], flush=True)
    ev_exact, ev_err, log_acc = maps["exact"]
    for name in ("laplace", "ep"):
        gap = np.asarray(maps[name] - ev_exact)
        records.append(dict(part="map-gap", method=name, max_abs_gap=float(np.abs(gap).max()),
                            median_abs_gap=float(np.median(np.abs(gap))), max_rel_err_exact=float(ev_err.max()),
                            min_acceptance=float(np.exp(log_acc.min()))))
        print(records[-1], flush=True)

    # 2./3. Type-II maximum likelihood by gradient ascent, then held-out scores, on several splits.
    paths = {}
    for seed in range(splits):
        X, y, Xs, ys = split(X_all, y_all, seed)
        exact_vg = jax.jit(jax.value_and_grad(lambda th, k: exact_log_evidence(X, y, th, k)[0]))
        objectives = {
            "exact": lambda th, i: exact_vg(th, jax.random.fold_in(jax.random.key(100 + seed), i)),
            "laplace": jax.jit(jax.value_and_grad(lambda th, i: laplace_log_evidence(X, y, th))),
            "ep": jax.jit(jax.value_and_grad(lambda th, i: ep_log_evidence(X, y, th))),
        }
        for name, vg in objectives.items():
            vg(jnp.asarray(start), 0)  # compile
            t0 = time.perf_counter()
            path, values = adam(vg, jnp.asarray(start), steps)
            t_opt = time.perf_counter() - t0
            theta = jnp.asarray(path[-20:].mean(0))  # average the last iterates (the exact gradient is stochastic)
            lp, err = exact_log_evidence(X, y, theta, jax.random.key(7), 65_536)
            p_exact, info = exact_predict(X, y, Xs, theta, jax.random.key(8))
            own = {"exact": lambda: p_exact, "laplace": lambda: laplace_predict(X, y, Xs, theta),
                   "ep": lambda: ep_predict(X, y, Xs, theta)}[name]()
            nll_own, err_own = scores(own, ys)
            nll_exact, err_exact = scores(p_exact, ys)
            records.append(dict(part="ml2", method=name, split=seed, steps=steps, time=t_opt,
                                time_per_step=t_opt / steps, lengthscale=float(jnp.exp(theta[0])),
                                signal_std=float(jnp.exp(theta[1])), exact_log_evidence=float(lp),
                                exact_log_evidence_rel_err=float(err), test_nll_own=nll_own, test_err_own=err_own,
                                test_nll_exact=nll_exact, test_err_exact=err_exact,
                                acceptance=float(info["acceptance_rate"]),
                                max_abs_pred_diff=float(jnp.max(jnp.abs(own - p_exact)))))
            print(records[-1], flush=True)
            if seed == 0:
                paths[name] = path.tolist()

    extra = dict(log_lengthscale=log_ell.tolist(), log_signal_std=log_sf.tolist(),
                 exact=np.asarray(ev_exact).reshape(grid, grid).tolist(),
                 exact_rel_err=np.asarray(ev_err).reshape(grid, grid).tolist(),
                 log_acceptance=np.asarray(log_acc).reshape(grid, grid).tolist(),
                 laplace=np.asarray(maps["laplace"]).reshape(grid, grid).tolist(),
                 ep=np.asarray(maps["ep"]).reshape(grid, grid).tolist(), paths=paths)
    return records, extra


if __name__ == "__main__":
    records, extra = run()
    save("app_gpc_hyperparameters", records, extra=extra)
