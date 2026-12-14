"""Frozen truncated-normal instances from published constrained-Gaussian-process experiments.

Each builder returns a dict with the box problem (mean, cov, lower, upper) that the paper's sampler draws from, plus
what is needed to map draws back and score them. All randomness is seeded, so an instance is identical across
machines and can be exported for the R baselines (`export`).

- maatouk2026: Maatouk, Rullière & Bay (Technometrics 2026, Table 1), TN_d(-5, Matérn 3/2 with ell = 0.4) on [0, 10]^d
  for d = 50 ... 5000, 20,000 samples.
- additive2022: López-Lopera, Bachoc & Roustant (NeurIPS 2022, Sec. 5.1.2, Table 1), additive GP with 5 hat-basis
  knots per input and monotonicity in every input; the truncated normal lives on the knot differences eta = Lambda xi.
"""

import json

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from benchmarks.common import ROOT

INSTANCES = ROOT / "benchmarks" / "data" / "instances"


def matern32(t, ell, variance=1.0):
    r = np.sqrt(3.0) * np.abs(t[:, None] - t[None]) / ell
    return variance * (1.0 + r) * np.exp(-r)


def matern52(t1, t2, ell, variance=1.0):
    r = np.sqrt(5.0) * np.abs(t1[:, None] - t2[None]) / ell
    return variance * (1.0 + r + r**2 / 3.0) * np.exp(-r)


def maatouk2026(d, ell=0.4):
    t = np.linspace(0.0, 1.0, d)
    return dict(name=f"maatouk2026_d{d}", mean=np.full(d, -5.0), cov=matern32(t, ell), lower=np.zeros(d),
                upper=np.full(d, 10.0), samples=20_000)


def additive_target(X):
    D = X.shape[1]
    a = 5.0 * (1.0 - np.arange(1, D + 1) / (D + 1))
    return np.sum(np.arctan(a * X), axis=1)


def hat_basis(x, knots):
    """Hat (piecewise-linear) basis functions at x: (len(x), len(knots))."""
    h = knots[1] - knots[0]
    return np.maximum(0.0, 1.0 - np.abs(x[:, None] - knots[None]) / h)


def additive2022(D, rep=0, noise_var=0.05, nugget=1e-7, m=5, ell=2.0, variance=1.0):
    """Posterior of the knot values xi (m per input) given n = 2D noisy observations, as a box problem on
    eta = Lambda xi.

    Lambda is block-diagonal with first differences in every block; its first row is free, the others are >= 0.
    """
    from scipy.stats import qmc

    n = 2 * D
    X = qmc.LatinHypercube(d=D, seed=rep).random(n)
    y = additive_target(X)
    knots = np.linspace(0.0, 1.0, m)
    Gamma = matern52(knots, knots, ell, variance)
    Phi = np.concatenate([hat_basis(X[:, k], knots) for k in range(D)], axis=1)  # (n, m D)
    # xi ~ N(0, blockdiag(Gamma)); y = Phi xi + eps; posterior via the n x n system.
    G = np.kron(np.eye(D), Gamma)
    S = Phi @ G @ Phi.T + noise_var * np.eye(n)
    gain = np.linalg.solve(S, Phi @ G).T  # (m D, n)
    mu = gain @ y
    Sigma = G - gain @ Phi @ G
    block = np.eye(m) - np.eye(m, k=-1)
    Lam = np.kron(np.eye(D), block)
    cov = Lam @ Sigma @ Lam.T
    cov = 0.5 * (cov + cov.T) + nugget * np.eye(m * D)
    lower = np.tile(np.r_[-np.inf, np.zeros(m - 1)], D)
    return dict(name=f"additive2022_D{D}_rep{rep}", mean=Lam @ mu, cov=cov, lower=lower, upper=np.full(m * D, np.inf),
                samples=1000, D=D, m=m, knots=knots, xi_mean=mu)


def eta_to_xi(eta, D, m):
    """Inverts Lambda: cumulative sums within each block of m knots."""
    return jnp.cumsum(eta.reshape(*eta.shape[:-1], D, m), axis=-1).reshape(eta.shape)


def additive_predict(xi, X, D, m):
    """sum_k interp(x_k; knots, xi_k) for a single xi (m D,) at X (N, D)."""
    knots = jnp.linspace(0.0, 1.0, m)
    blocks = xi.reshape(D, m)
    return jnp.sum(jax.vmap(lambda xk, bk: jnp.interp(xk, knots, bk), in_axes=(1, 0))(X, blocks), axis=0)


def q2(y_true, y_pred):
    return 1.0 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2)


def additive_test_set(D, N=10**5, seed=12345):
    from scipy.stats import qmc

    X = qmc.LatinHypercube(d=D, seed=seed).random(N)
    return X, additive_target(X)


def _posterior_of_functionals(kernel, X, y, noise_var, V, ops, extra_var):
    """Mean and covariance of (L f)(V) given y = f(X) + noise, with `extra_var` added to the diagonal (virtual
    noise)."""
    from benchmarks.papers.constrained_gp import cross_cov

    xops = [("value",)] * len(X)
    K_xx = np.asarray(cross_cov(kernel, X, xops, X, xops)) + noise_var * np.eye(len(X))
    K_vx = np.asarray(cross_cov(kernel, V, ops, X, xops))
    K_vv = np.asarray(cross_cov(kernel, V, ops, V, ops))
    gain = np.linalg.solve(K_xx, K_vx.T).T
    cov = K_vv - gain @ K_vx.T
    return gain @ np.asarray(y), 0.5 * (cov + cov.T) + extra_var * np.eye(len(V))


def agrell2019_ex1():
    """Agrell (2019, JMLR), Example 1 as run in the gp_constr notebook Example_1a: 2 bound + 17 derivative points.

    The virtual points are the notebook's own (found by its unseeded search), read from its saved output.
    """
    from benchmarks.papers.constrained_gp import rbf

    X = jnp.asarray([0.6, 0.43333333333333335, 0.35, 0.30000000000000004, 0.26666666666666666, 0.24285714285714285,
                     0.225])[:, None]
    y = (np.arctan(20 * np.asarray(X[:, 0]) - 10) - np.arctan(-10)) / 3
    xv_bound = [0.0010010814937163603, 1.0]
    xv_deriv = [0.7057663758291143, 0.8646458208728413, 0.9999980648865576, 0.62204124775259, 0.7829322134549825,
                0.9279287616463088, 0.07333368713996838, 0.18406919925262274, 0.001, 0.14313428668615483,
                0.03852569475526371, 0.6598795713926683, 0.1080947703205071, 0.8215839292091695,
                0.7504251738422454, 0.9013579940310914, 0.9589929917036282]
    V = jnp.asarray(xv_bound + xv_deriv)[:, None]
    ops = [("value",)] * 2 + [("d", 0)] * 17

    def kernel(a, b):
        return rbf(a, b, 0.1, 0.5)

    mean, cov = _posterior_of_functionals(kernel, X, y, 1e-6, V, ops, 1e-6)
    upper = np.r_[np.log(30 * np.asarray(xv_bound) + 1) / 3 + 0.1, np.full(17, np.inf)]
    return dict(name="agrell2019_ex1", mean=mean, cov=cov, lower=np.zeros(19), upper=upper, samples=10_000)


MCQMC_X = np.array([0.0, 0.2, 0.5, 0.75, 1.0])
MCQMC_Y = np.array([0.0, -0.5, -0.3, 0.5, 0.4])


def _mcqmc_parts(ell, noise_var, m=100, variance=10.0):
    knots = np.linspace(0.0, 1.0, m)
    Gamma = matern52(knots, knots, ell, variance)
    Phi = hat_basis(MCQMC_X, knots)
    return Gamma, Phi, Phi @ Gamma @ Phi.T + noise_var * np.eye(len(MCQMC_X))


def mcqmc2018_ml():
    """ML estimates of (ell, tau^2) for López-Lopera et al. (MCQMC 2018, Sec. 3.1); the paper does not report them."""
    from scipy.optimize import minimize

    nugget = 1e-7 * np.std(MCQMC_Y, ddof=1)

    def nll(p):
        _, _, S = _mcqmc_parts(np.exp(p[0]), np.exp(p[1]) + nugget)
        sign, logdet = np.linalg.slogdet(S)
        return 0.5 * (logdet + MCQMC_Y @ np.linalg.solve(S, MCQMC_Y))

    best = min((minimize(nll, [np.log(l0), np.log(t0)], method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-10))
                for l0 in [0.05, 0.2, 0.5] for t0 in [1e-4, 1e-2, 1e-1]), key=lambda r: r.fun)
    return float(np.exp(best.x[0])), float(np.exp(best.x[1]))


def mcqmc2018(alpha, noisy=True, ell=None, noise_var=None):
    """Knot values xi (m = 100, hat basis) given the 5 points, truncated to [-alpha, alpha]^100."""
    if ell is None:
        ell, noise_var = mcqmc2018_ml()
    tau2 = noise_var if noisy else 0.0
    Gamma, Phi, S = _mcqmc_parts(ell, tau2)
    gain = np.linalg.solve(S + 1e-12 * np.eye(len(S)), Phi @ Gamma).T
    cov = Gamma - gain @ Phi @ Gamma
    cov = 0.5 * (cov + cov.T) + 1e-7 * np.std(MCQMC_Y, ddof=1) * np.eye(100)
    name = f"mcqmc2018_alpha{alpha}_{'noisy' if noisy else 'noisefree'}"
    return dict(name=name, mean=gain @ MCQMC_Y, cov=cov, lower=np.full(100, -alpha), upper=np.full(100, alpha),
                samples=10_000, ell=ell, noise_var=tau2)


def export(inst):
    """Writes the box problem as raw little-endian float64 (+ JSON metadata) for the R baselines."""
    INSTANCES.mkdir(parents=True, exist_ok=True)
    d = len(inst["mean"])
    meta = dict(name=inst["name"], d=d, samples=inst["samples"])
    (INSTANCES / f"{inst['name']}.json").write_text(json.dumps(meta))
    np.concatenate([inst["mean"], inst["lower"], inst["upper"], inst["cov"].ravel()]).astype("<f8").tofile(
        INSTANCES / f"{inst['name']}.bin")
