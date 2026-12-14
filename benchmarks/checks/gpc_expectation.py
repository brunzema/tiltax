"""The GP-classification predictive from importance weights (`expectation`) against exact samples (`sample`).

Ionosphere, first split of app_gpc_hyperparameters.py, at the exact optimum and at two settings with large signal
variance, where the acceptance probability of the exact sampler is 1e-3 to 1e-5. The predictive P(y* = 1) at the 151
test points is E[Phi(m*(z) / sqrt(1 + v*))] over the posterior of z = f + eps: once as an average over exact samples
(the reference, 4000 draws as in app_gpc_hyperparameters.py), once from weighted proposals, with as many proposals as
give the same largest standard error. Records times and the difference between the two.

    python -m benchmarks.checks.gpc_expectation
"""

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.scipy.special import ndtr

from benchmarks.applications.gp_classification import kernel
from benchmarks.applications.gpc_hyperparameters import exact_problem, gram, ionosphere, split
from benchmarks.common import save, timed


def predictive_parts(X, y, Xs, theta):
    ell, sf = jnp.exp(theta[0]), jnp.exp(theta[1])
    C = gram(X, theta) + jnp.eye(X.shape[0])
    Ks = kernel(Xs, X, ell, sf**2)
    W = jnp.linalg.solve(C, Ks.T).T
    return W, jnp.sqrt(1.0 + sf**2 - jnp.sum(W * Ks, axis=1)), 2.0 * y - 1.0


if __name__ == "__main__":
    X, y, Xs, ys = split(*ionosphere(), 0)
    records = []
    for ell, sf in [(3.82, 9.65), (4.0, 64.0), (8.0, 128.0)]:
        theta = jnp.log(jnp.array([ell, sf]))
        W, scale, s = predictive_parts(X, y, Xs, theta)
        t = exact_problem(X, y, theta, pilot=4096)
        acceptance = float(t.acceptance_rate)
        # exact samples (draws of Y = diag(s)(f + eps)); batch sized from the acceptance as in run_instance
        n = 4000
        batch = int(min(2**26 // t.dim, np.ceil(1.25 * n / acceptance)))
        sample = lambda k: t.sample(k, n, batch_size=batch, max_rounds=100_000)
        timed(lambda: sample(jax.random.key(0)))
        t_sample, Y = timed(lambda: sample(jax.random.key(1)))
        _, info_s = t.sample(jax.random.key(1), n, batch_size=batch, max_rounds=100_000, return_info=True)
        P = ndtr(((Y * s) @ W.T) / scale)
        p_exact, se_exact = P.mean(0), P.std(0) / np.sqrt(n)
        f = lambda z: ndtr((W @ (z * s)) / scale)
        # proposals for the same largest standard error: scale a pilot run by the ratio of errors squared
        _, se_pilot, _ = t.expectation(jax.random.key(2), f, 2**14, return_info=True)
        m = int(min(2**22, max(2**12, 2**14 * (float(jnp.max(se_pilot)) / float(jnp.max(se_exact))) ** 2)))
        timed(lambda: t.expectation(jax.random.key(3), f, m))
        t_weighted, (p_w, se_w, info) = timed(lambda: t.expectation(jax.random.key(4), f, m, return_info=True))
        z = np.abs(np.asarray(p_w - p_exact)) / np.sqrt(np.asarray(se_w) ** 2 + np.asarray(se_exact) ** 2)
        records.append(dict(lengthscale=ell, signal_std=sf, acceptance=acceptance, draws=n, time_sample=t_sample,
                            proposals=m, time_expectation=t_weighted, ess=float(info["effective_sample_size"]),
                            max_se_sample=float(jnp.max(se_exact)), max_se_expectation=float(jnp.max(se_w)),
                            max_abs_diff=float(jnp.max(jnp.abs(p_w - p_exact))), max_z=float(z.max()),
                            num_accepted=int(info_s["num_accepted"]),
                            p_exact=np.asarray(p_exact).tolist(), se_exact=np.asarray(se_exact).tolist(),
                            p_weighted=np.asarray(p_w).tolist(), se_weighted=np.asarray(se_w).tolist(),
                            group_estimates=np.asarray(info["group_estimates"]).tolist()))
        print({k: v for k, v in records[-1].items() if not isinstance(v, list)}, flush=True)
    save("check_gpc_expectation", records)
