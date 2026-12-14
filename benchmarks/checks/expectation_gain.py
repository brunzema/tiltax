"""How much importance weighting (`expectation`) gains over accept-reject (`sample`), per proposal.

With weights w = exp(psi - psi*) <= 1, accept-reject keeps a fraction alpha = E[w] of the proposals, while the
self-normalized estimator has an effective sample size of n E[w]^2 / E[w^2] >= alpha n. The gain E[w] / E[w^2] is
large when the bound is loose (all weights small) and near one when the weights are near 0 or 1. Measured on the
orthant problems of the benchmarks and on the GP-classification posteriors of app_gpc_hyperparameters.py. The ratio
is a property of the distribution of the weights, not of the device.

    python -m benchmarks.checks.expectation_gain
"""

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
import benchmarks.applications.gpc_hyperparameters as gpc
from benchmarks.common import orthant_problem, save
from tiltax import TruncatedMVN


def gain(t, n=2**16):
    _, logw = t.weighted_sample(jax.random.key(0), n)
    w = np.exp(np.asarray(logw))
    return dict(d=t.dim, acceptance=float(w.mean()), ess_per_proposal=float(w.mean() ** 2 / (w**2).mean()),
                gain=float(w.mean() / (w**2).mean()))


if __name__ == "__main__":
    records = []
    for d, a in [(20, 2.0), (100, 1.0), (1000, 1.0)]:
        mean, cov, lower, upper = orthant_problem(d, a)
        records.append(dict(problem=f"orthant d={d} a={a}", **gain(TruncatedMVN.create(mean, cov, lower, upper))))
        print(records[-1], flush=True)
    X, y, _, _ = gpc.split(*gpc.ionosphere(), 0)
    for ell, sf in [(3.82, 9.65), (4.0, 64.0), (8.0, 128.0)]:
        t = gpc.exact_problem(X, y, jnp.log(jnp.array([ell, sf])), pilot=0)
        records.append(dict(problem=f"GPC Ionosphere ell={ell} sf={sf}", lengthscale=ell, signal_std=sf, **gain(t)))
        print(records[-1], flush=True)
    save("check_expectation_gain", records)
