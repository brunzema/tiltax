"""Batch max-value entropy search: exact information gain against GIBBON.

Max-value entropy search (Wang & Jegelka 2017) scores a query by the mutual information between its value and the
maximum f* of the GP, with the conditioning on f* approximated by truncating the queried values at f*. For a batch
f_B ~ N(m, S) of q noise-free values and one sample of f*,

    I(f_B; f*) = H[f_B] - H[f_B | f_B <= f*] = q/2 - E[r^T S^-1 r | f_B <= f*] / 2 - log P(f_B <= f*),  r = f_B - m,

since the density of the truncated vector is the Gaussian density divided by P. tiltax gives log P with its relative
error and the expectation from exact samples; averaging over samples of f* gives the batch criterion. GIBBON (Moss et
al. 2021), as implemented in BoTorch's qLowerBoundMaxValueEntropy, replaces it by a cheap approximation: the log
determinant of the batch's correlation matrix plus, per point, the bound -log(1 - r(gamma + r)) / 2 from the
variance of a one-dimensional truncated normal. For q = 1 the exact criterion is MES's closed form
gamma phi / (2 Phi) - log Phi, which checks the estimator.

On the 1-d GP of app_prob_best.py this script compares the two on random batches (rank agreement) and in greedy batch
construction, where every batch is scored by the exact criterion.

    python -m benchmarks.applications.batch_mes
"""

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.scipy.special import log_ndtr
from jax.scipy.stats import norm

from benchmarks.applications.prob_best import gp_posterior
from benchmarks.common import save, timed
from tiltax import TruncatedMVN


def max_value_samples(key, mean, cov, num):
    # f* = max of exact posterior draws on a dense grid
    L = jnp.linalg.cholesky(cov + 1e-9 * jnp.eye(len(mean)))
    return jnp.max(mean + jax.random.normal(key, (num, len(mean))) @ L.T, axis=1)


def exact_gain(m, S, fstar, key, noise=0.0, num_samples=2048, num_qmc=2048, num_y=64):
    """I(y_B; f*) for one batch (m, S) of latent values observed with noise variance `noise`, and one f*; also the
    relative error of P.

    Noise-free, I = q/2 - E[r^T S^-1 r | f_B <= f*] / 2 - log P with r = f_B - m. With noise, y = f_B + eps and
    S_y = S + noise I, I = q/2 - E[(y - m)^T S_y^-1 (y - m) | f*] / 2 + E[log P(f_B <= f* | y) | f*] - log P, where
    f_B | y is Gaussian with a covariance that does not depend on y (see applications/bo.py).
    """
    q = m.shape[0]
    lo, up = jnp.full(q, -jnp.inf), jnp.full(q, fstar)
    t = TruncatedMVN.create(m, S, lo, up)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    log_p, err = t.log_normalizer(k1, num_qmc)
    if noise == 0.0:
        r = t.sample(k2, num_samples) - m
        quad = jnp.mean(jnp.sum(r * jnp.linalg.solve(S, r.T).T, axis=1))
        return 0.5 * q - 0.5 * quad - log_p, err
    Sy = S + noise * jnp.eye(q)
    G = jnp.linalg.solve(Sy, S).T
    S_post = S - G @ S
    S_post = 0.5 * (S_post + S_post.T) + 1e-12 * jnp.eye(q)
    f = t.sample(k2, num_y)
    r = f + jnp.sqrt(noise) * jax.random.normal(k3, f.shape) - m
    quad = jnp.mean(jnp.sum(r * jnp.linalg.solve(Sy, r.T).T, axis=1))
    lp_y = jax.vmap(lambda mu, k: TruncatedMVN.create(mu, S_post, lo, up, pilot=0).log_normalizer(k, num_qmc // 4)[0])(
        m + r @ G.T, jax.random.split(k4, num_y))
    return 0.5 * q - 0.5 * quad + jnp.mean(lp_y) - log_p, err


def gibbon(m, S, fstars, noise=0.0):
    """GIBBON for a whole batch: log|R| / 2 + sum_i mean_f* [-log(1 - rho_i^2 r_i (gamma_i + r_i)) / 2], with R the
    correlation matrix of the noisy observations and rho_i^2 = var f_i / var y_i (1 without noise)."""
    Sy = S + noise * jnp.eye(len(m))
    sy = jnp.sqrt(jnp.diag(Sy))
    R = Sy / (sy[:, None] * sy[None])
    sd = jnp.sqrt(jnp.diag(S))
    rho2 = jnp.diag(S) / jnp.diag(Sy)
    gamma = (fstars[:, None] - m[None]) / sd[None]                      # (num_fstar, q)
    ratio = jnp.exp(norm.logpdf(gamma) - log_ndtr(gamma))
    quality = -0.5 * jnp.log(jnp.clip(1.0 - rho2[None] * ratio * (gamma + ratio), 1e-10))
    return 0.5 * jnp.linalg.slogdet(R)[1] + jnp.sum(jnp.mean(quality, axis=0))


def mes_closed_form(m, s, fstars):
    gamma = (fstars - m) / s
    return jnp.mean(0.5 * gamma * jnp.exp(norm.logpdf(gamma) - log_ndtr(gamma)) - log_ndtr(gamma))


NOISE_VAR = 0.05**2  # the observation noise of the GP of applications/prob_best.py


def run(N=64, num_fstar=64, num_random=200, q_max=8, batch_sizes=(2, 4, 8), noise=NOISE_VAR):
    x, mean, cov, x_obs, y_obs = gp_posterior(N)
    mean, cov = jnp.asarray(mean), jnp.asarray(cov)
    _, dense_mean, dense_cov, _, _ = gp_posterior(1000)
    fstars = max_value_samples(jax.random.key(0), jnp.asarray(dense_mean), jnp.asarray(dense_cov), num_fstar)
    # Greedy batches are scored on independent samples, so the exact batch gains nothing from being selected on them.
    fstars_eval = max_value_samples(jax.random.key(1), jnp.asarray(dense_mean), jnp.asarray(dense_cov), 4 * num_fstar)
    records = []

    def exact_batches(idx, key, fs=fstars):
        """Exact criterion for batches idx (R, q) of candidate indices: mean over f* and the largest P error."""
        R = idx.shape[0]
        keys = jax.random.split(key, R * len(fs)).reshape(R, len(fs))

        def one(args):
            b, ks = args
            m, S = mean[b], cov[b][:, b]
            g, err = jax.vmap(lambda f, k: exact_gain(m, S, f, k, noise))(fs, ks)
            return jnp.mean(g), jnp.max(err), jnp.std(g) / jnp.sqrt(len(fs))

        return jax.lax.map(one, (idx, keys), batch_size=8)

    gibbon_batches = jax.jit(jax.vmap(lambda b: gibbon(mean[b], cov[b][:, b], fstars, noise)))
    exact_jit = jax.jit(exact_batches)

    # q = 1, noise-free: the estimator against MES's closed form.
    single = jnp.arange(N)[:, None]
    exact_free = jax.jit(lambda idx, key: jax.vmap(lambda b, k: jnp.mean(jax.vmap(
        lambda f, kk: exact_gain(mean[b], cov[b][:, b], f, kk)[0])(fstars, jax.random.split(k, len(fstars)))))(
        idx, jax.random.split(key, idx.shape[0])))
    g1 = exact_free(single, jax.random.key(1))
    _, err1, _ = exact_jit(single, jax.random.key(1))
    mes = jax.vmap(lambda i: mes_closed_form(mean[i], jnp.sqrt(cov[i, i]), fstars))(jnp.arange(N))
    records.append(dict(part="q1-check", N=N, max_abs_diff=float(jnp.max(jnp.abs(g1 - mes))),
                        max_value=float(jnp.max(mes)), max_rel_err_P=float(jnp.max(err1))))
    print(records[-1], flush=True)

    # Random batches: rank agreement and time.
    rng = np.random.default_rng(0)
    rand = {}
    for q in batch_sizes:
        idx = jnp.asarray(np.stack([rng.choice(N, q, replace=False) for _ in range(num_random)]))
        timed(lambda: exact_jit(idx, jax.random.key(2)))
        t_exact, (ge, err, se) = timed(lambda: exact_jit(idx, jax.random.key(3)))
        timed(lambda: gibbon_batches(idx))
        t_gib, gg = timed(lambda: gibbon_batches(idx))
        ge, gg = np.asarray(ge), np.asarray(gg)
        rho = float(np.corrcoef(np.argsort(np.argsort(ge)), np.argsort(np.argsort(gg)))[0, 1])
        records.append(dict(part="random", q=q, batches=num_random, fstars=num_fstar, time_exact=t_exact,
                            time_gibbon=t_gib, spearman=rho, max_rel_err_P=float(np.max(err)),
                            max_se=float(np.max(se)), exact_of_gibbon_best=float(ge[np.argmax(gg)]),
                            exact_best=float(ge.max())))
        print(records[-1], flush=True)
        rand[q] = dict(exact=ge.tolist(), gibbon=gg.tolist())

    # Greedy batches: add the candidate that maximizes the criterion of the enlarged batch.
    greedy = {}
    for name in ("exact", "gibbon"):
        batch = []
        for q in range(1, q_max + 1):
            rest = [j for j in range(N) if j not in batch]
            idx = jnp.asarray([batch + [j] for j in rest])
            score = exact_jit(idx, jax.random.key(10 + q))[0] if name == "exact" else gibbon_batches(idx)
            batch.append(rest[int(jnp.argmax(score))])
        greedy[name] = batch
    for name, batch in greedy.items():
        for q in range(1, q_max + 1):
            g, _, se = exact_jit(jnp.asarray([batch[:q]]), jax.random.key(99), fstars_eval)
            records.append(dict(part="greedy", method=name, q=q, exact_gain=float(g[0]), se=float(se[0]),
                                x=[float(x[j]) for j in batch[:q]]))
            print(records[-1], flush=True)

    extra = dict(x=x.tolist(), mean=np.asarray(mean).tolist(), sd=np.sqrt(np.diag(np.asarray(cov))).tolist(),
                 x_obs=x_obs.tolist(), y_obs=y_obs.tolist(), fstars=np.asarray(fstars).tolist(),
                 random={str(q): v for q, v in rand.items()}, greedy=greedy)
    return records, extra


if __name__ == "__main__":
    records, extra = run()
    save("app_batch_mes", records, extra=extra)
