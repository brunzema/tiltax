"""Exact Gaussian-process classification: iid posterior samples and the exact marginal likelihood.

With a GP prior f ~ N(0, K) and the probit likelihood P(y_i = 1 | f) = Phi(f_i), write y_i = 1 iff f_i + eps_i > 0
with eps ~ N(0, I). The posterior of f is then the law of f given s_i (f_i + eps_i) > 0, s_i = 2 y_i - 1: a normal
under n linear constraints in 2n dimensions, which `LinearTruncatedMVN` samples exactly; and the marginal
likelihood p(y) is its normalizer, estimated with an error bar. The usual tools approximate both: the Laplace
approximation (Rasmussen & Williams, Alg. 3.1/3.2) and elliptical slice sampling (Murray et al., 2010), an MCMC
method for latent GPs. Data: two interleaved half-moons in 2-d.

    python -m benchmarks.applications.gp_classification
"""


import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.scipy.special import log_ndtr, ndtr

from benchmarks.common import save, timed
from tiltax import LinearTruncatedMVN


def two_moons(n, noise=0.25, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, np.pi, n // 2)
    b = rng.uniform(0, np.pi, n - n // 2)
    X = np.r_[np.c_[np.cos(a), np.sin(a)], np.c_[1 - np.cos(b), 0.5 - np.sin(b)]] + noise * rng.standard_normal((n, 2))
    y = np.r_[np.ones(n // 2), np.zeros(n - n // 2)]
    return X, y


def kernel(A, B, lengthscale, variance):
    d2 = jnp.sum((A[:, None] - B[None]) ** 2, axis=-1)
    return variance * jnp.exp(-0.5 * d2 / lengthscale**2)


def exact_posterior(X, y, lengthscale, variance, jitter=1e-6):
    n = X.shape[0]
    K = kernel(X, X, lengthscale, variance) + jitter * jnp.eye(n)
    s = 2.0 * y - 1.0
    cov = jax.scipy.linalg.block_diag(K, jnp.eye(n))
    A = jnp.concatenate([jnp.diag(s), jnp.diag(s)], axis=1)
    return LinearTruncatedMVN.create(jnp.zeros(2 * n), cov, A, jnp.zeros(n), jnp.full(n, jnp.inf))


def predict_from_latent(X, Xs, F, lengthscale, variance, jitter=1e-6, chunk=8192):
    """Mean predictive P(y* = 1) over latent samples F (S, n): E_f[Phi(m*(f) / sqrt(1 + v*))]."""
    K = kernel(X, X, lengthscale, variance) + jitter * jnp.eye(X.shape[0])
    Ks = kernel(Xs, X, lengthscale, variance)
    W = jnp.linalg.solve(K, Ks.T).T
    v = variance - jnp.sum(W * Ks, axis=1)
    total = sum(jnp.sum(ndtr((F[i:i + chunk] @ W.T) / jnp.sqrt(1.0 + v)), axis=0) for i in range(0, len(F), chunk))
    return total / len(F)


def laplace(X, y, Xs, lengthscale, variance, iters=50, jitter=1e-6):
    """Laplace approximation with the probit likelihood (Rasmussen & Williams, Algorithms 3.1 and 3.2)."""
    n = X.shape[0]
    K = kernel(X, X, lengthscale, variance) + jitter * jnp.eye(n)
    s = 2.0 * y - 1.0

    def derivs(f):
        z = s * f
        ratio = jnp.exp(-0.5 * z**2 - 0.5 * jnp.log(2 * jnp.pi) - log_ndtr(z))  # phi(z) / Phi(z)
        grad = s * ratio
        W = ratio**2 + z * ratio
        return grad, W

    def step(f, _):
        grad, W = derivs(f)
        sW = jnp.sqrt(W)
        B = jnp.eye(n) + sW[:, None] * K * sW[None]
        L = jnp.linalg.cholesky(B)
        b = W * f + grad
        a = b - sW * jax.scipy.linalg.cho_solve((L, True), sW * (K @ b))
        return K @ a, None

    f, _ = jax.lax.scan(step, jnp.zeros(n), None, length=iters)
    grad, W = derivs(f)
    sW = jnp.sqrt(W)
    L = jnp.linalg.cholesky(jnp.eye(n) + sW[:, None] * K * sW[None])
    a = jnp.linalg.solve(K, f)
    log_evidence = -0.5 * a @ f + jnp.sum(log_ndtr(s * f)) - jnp.sum(jnp.log(jnp.diag(L)))
    Ks = kernel(Xs, X, lengthscale, variance)
    m = Ks @ grad
    V = jax.scipy.linalg.solve_triangular(L, sW[:, None] * Ks.T, lower=True)
    var = variance - jnp.sum(V * V, axis=0)
    return ndtr(m / jnp.sqrt(1.0 + var)), log_evidence


def elliptical_slice(X, y, lengthscale, variance, key, num_chains, num_iters, jitter=1e-6):
    """Elliptical slice sampling (Murray, Adams & MacKay, 2010) for the latent f, many chains in parallel."""
    n = X.shape[0]
    chol = jnp.linalg.cholesky(kernel(X, X, lengthscale, variance) + jitter * jnp.eye(n))
    s = 2.0 * y - 1.0

    def loglik(f):
        return jnp.sum(log_ndtr(s * f))

    def step(f, key):
        k1, k2, k3 = jax.random.split(key, 3)
        nu = chol @ jax.random.normal(k1, (n,))
        log_y = loglik(f) + jnp.log(jax.random.uniform(k2))
        theta = jax.random.uniform(k3, minval=0.0, maxval=2 * jnp.pi)

        def body(c):  # shrink the angle bracket until the proposal is above the slice
            theta, lo, hi, _, key = c
            f_new = f * jnp.cos(theta) + nu * jnp.sin(theta)
            ok = loglik(f_new) > log_y
            key, k = jax.random.split(key)
            lo = jnp.where(theta < 0, theta, lo)
            hi = jnp.where(theta >= 0, theta, hi)
            new_theta = jax.random.uniform(k, minval=lo, maxval=hi)
            return jnp.where(ok, theta, new_theta), lo, hi, jnp.where(ok, jnp.inf, 0.0), key

        theta, *_ = jax.lax.while_loop(lambda c: c[3] < 1.0, body, (theta, theta - 2 * jnp.pi, theta, 0.0, k3))
        f_new = f * jnp.cos(theta) + nu * jnp.sin(theta)
        return f_new, f_new

    def chain(key):
        return jax.lax.scan(step, jnp.zeros(n), jax.random.split(key, num_iters))[1]

    return jax.vmap(chain)(jax.random.split(key, num_chains))


def run(n=200, lengthscale=0.5, variance=4.0, num_samples=4000, grid=60):
    X, y = two_moons(n)
    X, y = jnp.asarray(X), jnp.asarray(y)
    lo, hi = np.asarray(X).min(0) - 0.4, np.asarray(X).max(0) + 0.4  # the map covers every data point
    g = np.linspace(lo[0], hi[0], grid), np.linspace(lo[1], hi[1], grid)
    Xs = jnp.asarray(np.stack(np.meshgrid(*g), -1).reshape(-1, 2))
    records = []

    # Exact posterior (tiltax): setup + iid samples of f + the predictive map, and the exact evidence.
    def exact():
        post = exact_posterior(X, y, lengthscale, variance)
        F, info = post.astype(jnp.float32).sample(jax.random.key(0), num_samples, return_info=True)
        return post, F[:, :n].astype(jnp.float64), info

    timed(exact)
    t_exact, (post, F, info) = timed(exact)
    p_exact = predict_from_latent(X, Xs, F, lengthscale, variance)
    t_ev, (log_ev, ev_err) = timed(lambda: post.log_normalizer(jax.random.key(1), 20_000))
    records.append(dict(method="exact (tiltax)", n=n, time=t_exact, acceptance=float(info["acceptance_rate"]),
                        num_accepted=int(info["num_accepted"]), log_evidence=float(log_ev),
                        evidence_rel_err=float(ev_err), evidence_time=t_ev))
    print(records[-1], flush=True)

    lap = jax.jit(lambda: laplace(X, y, Xs, lengthscale, variance))
    timed(lap)
    t_lap, (p_lap, ev_lap) = timed(lap)
    records.append(dict(method="Laplace", n=n, time=t_lap, log_evidence=float(ev_lap),
                        max_abs_error=float(jnp.max(jnp.abs(p_lap - p_exact))),
                        mean_abs_error=float(jnp.mean(jnp.abs(p_lap - p_exact)))))
    print(records[-1], flush=True)

    for chains, iters in [(16, 250), (16, 2500), (64, 2500)]:
        ess_run = jax.jit(lambda k: elliptical_slice(X, y, lengthscale, variance, k, chains, iters))
        timed(lambda: ess_run(jax.random.key(5)))
        t_ess, draws = timed(lambda: ess_run(jax.random.key(6)))
        burn = iters // 5
        F_ess = draws[:, burn:].reshape(-1, n)
        p_ess = predict_from_latent(X, Xs, F_ess, lengthscale, variance)
        records.append(dict(method="elliptical slice", n=n, chains=chains, iters=iters, time=t_ess,
                            max_abs_error=float(jnp.max(jnp.abs(p_ess - p_exact))),
                            mean_abs_error=float(jnp.mean(jnp.abs(p_ess - p_exact)))))
        print(records[-1], flush=True)

    # Evidence over a lengthscale grid, all in one batched call, against the Laplace approximation.
    scales = jnp.asarray(np.geomspace(0.1, 2.0, 24))

    @jax.jit
    def evidence_curve(key):
        def one(ell, k):
            p = exact_posterior(X, y, ell, variance)
            return p.projected.log_normalizer(k, 8192)
        return jax.vmap(one)(scales, jax.random.split(key, len(scales)))

    timed(lambda: evidence_curve(jax.random.key(2)))
    t_curve, (ev_curve, ev_curve_err) = timed(lambda: evidence_curve(jax.random.key(3)))
    lap_curve = jnp.stack([laplace(X, y, Xs[:1], ell, variance)[1] for ell in scales])
    records.append(dict(method="evidence-curve", n=n, points=len(scales), time=t_curve,
                        max_rel_err=float(jnp.max(ev_curve_err))))
    print(records[-1], flush=True)

    extra = dict(X=np.asarray(X).tolist(), y=np.asarray(y).tolist(), grid=[a.tolist() for a in g],
                 p_exact=np.asarray(p_exact).tolist(), p_laplace=np.asarray(p_lap).tolist(),
                 p_ess=np.asarray(p_ess).tolist(), scales=np.asarray(scales).tolist(),
                 log_evidence=np.asarray(ev_curve).tolist(), log_evidence_err=np.asarray(ev_curve_err).tolist(),
                 log_evidence_laplace=np.asarray(lap_curve).tolist())
    return records, extra


if __name__ == "__main__":
    records, extra = run()
    save("app_gp_classification", records, extra=extra)
