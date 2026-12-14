"""Portfolio credit risk in the Gaussian and t copula: joint defaults, k-th-to-default probabilities, stress scenarios.

In the Gaussian copula (Li, 2000) with factors (Vasicek's one-factor model, multi-factor models as in Glasserman and Li,
2005), obligor i has the latent variable X_i = a_i^T Z + b_i eps_i, with systematic factors Z ~ N(0, I_d), independent
eps_i ~ N(0, 1) and b_i = sqrt(1 - |a_i|^2), and defaults when X_i < c_i = Phi^-1(p_i). Which quantities are tiltax
problems:

- the joint default of a basket S is the orthant {X_S < c_S} of N(0, R_SS), R = A A^T + diag(b^2): `TruncatedMVN` (or
  `mvn_box_log_prob`) in |S| dimensions, with relative accuracy far into the tail and gradients with respect to the
  thresholds (default probabilities) and the correlations;
- "at least k of the m names of a basket default" (k-th-to-default) is a union of C(m, k) orthants. It is also the
  disjoint union of C(m, k) boxes: for each k-subset T = {t_1 < ... < t_k}, the names of T default, the other names
  before t_k survive and the names after t_k are free (t_k is the k-th default in index order). `TruncatedUnion.create`
  takes either: the overlapping orthants with the Karp-Luby weight, or the disjoint boxes (differentiable). k = 1 is
  `TruncatedUnion.outside` of the survival orthant;
- stress scenarios: (Z, X_S) given that the basket S defaulted is a truncated normal in d + |S| dimensions (Z free);
  its exact draws give the factors, and through them the loss distribution of the rest of the portfolio, which
  defaults independently given Z;
- the t copula (X = sqrt(nu / W) (A Z + B eps), W ~ chi^2_nu) has the same structure with `TruncatedMVT`; given an
  exact draw T = (sqrt(nu / W) Z, X_S), W is Gamma((nu + q) / 2, rate (1 + T^T C^-1 T / nu) / 2), q = d + |S|.

Not a tiltax problem: the loss tail P(L > x) of a large portfolio, L = sum_i e_i 1{X_i < c_i}, is a union of as many
orthants as there are minimal default sets with loss above x (C(1000, 30) for 1000 equal exposures and 30 defaults).
The standard and efficient route conditions on Z (defaults are then independent) and samples Z by importance sampling,
which Glasserman and Li (2005) do; it is implemented here (factor shift and exponential twist) and checked on their
portfolio, without tiltax.

Portfolios from the literature: the deterministic 21-factor portfolio of Glasserman, Kang and Shahabuddin (2008;
GL's 21-factor model for their case A), with four loading sets from strong (idiosyncratic b = 0.2) to weak (b = 0.95)
dependence; baskets of names in distinct regions have exact references by nested quadrature (given the market factor
the industries are independent). The t copula on Bassamboo, Juneja and Zeevi's (2008) one-factor portfolio, exact by
2-d quadrature (which also gives their headline P(L > nb) exactly). GL's 10-factor portfolio (random loadings, seed
fixed here) only for checking the GL implementation on the loss tail. A dense correlation without a factor structure
stands for correlations estimated from data.

Compared, on accuracy against time on this machine's CPU in float64 (all estimators in JAX and jitted; SciPy's Genz
QMC is NumPy): tiltax; Glasserman-Li importance sampling (the factor mean shifted to the mode of the zero-variance
density, then either the conditional probability given Z in closed form, "GL-CMC", also with the randomized lattice
tiltax uses, "GL-CMC-QMC", or GL's exponential twist of the conditional defaults, "GL-twist"); naive Monte Carlo; and
Genz's QMC algorithm (SciPy, Genz-Bretz for the t) for single orthants.

    python -m benchmarks.applications.credit_risk            # writes benchmarks/results/app_credit_risk.json
    python -m benchmarks.applications.credit_risk --quick    # a smoke test, small budgets
    JAX_PLATFORMS=cuda python -m benchmarks.applications.credit_risk   # the same on a GPU (naive MC up to 2^26)

The estimators run where JAX runs; SciPy's Genz QMC and the quadrature references always run on the host CPU.
"""

import argparse
import itertools
import math
import os
import time
from typing import NamedTuple

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.scipy.special import log_ndtr, logsumexp, ndtr
from scipy import stats
from scipy.special import logsumexp as np_logsumexp
from scipy.special import ndtr as np_ndtr

from benchmarks.common import median_time, save
from tiltax import TruncatedMVN, TruncatedMVT, TruncatedUnion

SEEDS = 10  # independent repetitions per budget (the repository's protocol for probabilities)
NAIVE_MAX = 2**26 if jax.default_backend() == "gpu" else 2**23  # naive Monte Carlo's largest budget
NAIVE_SEEDS = 5  # for naive Monte Carlo, whose largest budget takes seconds per call


# --- portfolios ---------------------------------------------------------------------------------------------------
class Portfolio(NamedTuple):
    """m obligors: default probabilities p, exposures e, factor loadings A (m, d); X = A Z + b eps, b^2 = 1 - |a|^2."""
    p: np.ndarray
    e: np.ndarray
    A: np.ndarray

    @property
    def b(self):
        return np.sqrt(1.0 - np.sum(self.A**2, axis=1))

    @property
    def c(self):
        return stats.norm.ppf(self.p)

    def t_c(self, nu):
        return stats.t.ppf(self.p, nu)

    def corr(self, S):
        A = self.A[S]
        return A @ A.T + np.diag(self.b[S] ** 2)


def gl_portfolio(m=1000, d=10, seed=0):
    """Glasserman and Li's (2005) 10-factor portfolio: p_k = 0.01 (1 + sin(16 pi k / m)), exposures ceil(5 k / m)^2
    (1, 4, 9, 16, 25, 200 obligors each), loadings iid U(0, 1 / sqrt(d)) (drawn here with a fixed seed)."""
    k = np.arange(1, m + 1)
    p = 0.01 * (1.0 + np.sin(16.0 * np.pi * k / m))
    e = np.ceil(5.0 * k / m) ** 2
    A = np.random.default_rng(seed).uniform(0.0, 1.0 / math.sqrt(d), (m, d))
    return Portfolio(p, e, A)


GKS_CASES = {"A": (0.8, 0.4, 0.4), "B": (0.5, 0.4, 0.4), "C": (0.2, 0.4, 0.4), "D": (0.25, 0.15, 0.05)}


def gks_portfolio(case="A"):
    """The deterministic 21-factor portfolio of Glasserman, Kang and Shahabuddin (2008, section 6.2; GL's 21-factor
    model for case A): m = 1000 obligors, p_k = 0.01 (1 + sin(16 pi k / 1000)), exposures 1 + 99 (k - 1) / 999, and
    100 types of 10 consecutive obligors, type t loading c_R on the market factor, c_F on industry floor(t / 10) and
    c_G on region t mod 10, with (c_R, c_F, c_G) = GKS_CASES[case] (idiosyncratic b = 0.2, 0.66, 0.80, 0.95)."""
    cR, cF, cG = GKS_CASES[case]
    m = 1000
    k = np.arange(1, m + 1)
    t = (k - 1) // 10
    A = np.zeros((m, 21))
    A[:, 0] = cR
    A[np.arange(m), 1 + t // 10] = cF
    A[np.arange(m), 11 + t % 10] = cG
    return Portfolio(0.01 * (1.0 + np.sin(16.0 * np.pi * k / m)), 1.0 + 99.0 * (k - 1) / 999.0, A)


def gks_basket(port, size, seed=0, p_min=0.005):
    """`size` <= 10 names with p >= p_min in distinct regions (a random choice, fixed by `seed`). Their region factors
    then act like idiosyncratic terms, which gives the exact references of `reference_portfolio`."""
    region = np.argmax(port.A[:, 11:], axis=1)
    out, used = [], set()
    for i in np.random.default_rng(seed).permutation(len(port.p)):
        if port.p[i] >= p_min and region[i] not in used:
            out.append(i)
            used.add(region[i])
        if len(out) == size:
            break
    return np.sort(np.array(out))


def reference_portfolio(port):
    """The GKS portfolio without its region columns: for names in distinct regions the same joint law (each region
    factor merges into its name's idiosyncratic term), and a market + sector (industry) model for the quadrature."""
    return Portfolio(port.p, port.e, port.A[:, :11])


def bjz_portfolio(n=250, rho=0.25, sd_eta=3.0, nu=12.0):
    """Bassamboo, Juneja and Zeevi's (2008) t-copula portfolio, also used by Chan and Kroese (2010, 2012): obligor i
    defaults when (rho Z + sqrt(1 - rho^2) eta_i) / W > 0.5 sqrt(n), with eta_i ~ N(0, sd_eta^2) and W =
    sqrt(chi^2_nu / nu). Standardized (and mirrored to the lower tail), a one-factor t copula with loading rho / s,
    s^2 = rho^2 + sd_eta^2 (1 - rho^2), and p = P(t_nu < -0.5 sqrt(n) / s) (9.45e-3 for the base case)."""
    s = math.sqrt(rho**2 + sd_eta**2 * (1 - rho**2))
    p = stats.t.cdf(-0.5 * math.sqrt(n) / s, nu)
    return Portfolio(np.full(n, p), np.ones(n), np.full((n, 1), rho / s))


def bjz_loss_tail(n=250, rho=0.25, sd_eta=3.0, nu=12.0, b=0.25, nodes=4001):
    """P(L > n b) and P(L >= n b) for the BJZ portfolio, exactly: given (Z, W) the n defaults are independent, so the
    probability is a 2-d integral of a binomial tail (trapezoid over z and log W)."""
    z = np.linspace(-12.0, 12.0, 961)
    log_wz = stats.norm.logpdf(z) + math.log(z[1] - z[0])
    v = np.linspace(math.log(1e-12), math.log(80.0 * nu), nodes)  # log of chi^2_nu
    log_wv = stats.chi2.logpdf(np.exp(v), nu) + v + math.log(v[1] - v[0])
    W = np.sqrt(np.exp(v) / nu)
    q = stats.norm.logsf((0.5 * math.sqrt(n) * W[:, None] - rho * z[None, :]) / (sd_eta * math.sqrt(1 - rho**2)))
    p = np.exp(q)
    out = {}
    for name, j in (("gt", math.floor(n * b)), ("ge", math.ceil(n * b) - 1)):
        log_tail = stats.binom.logsf(j, n, p)  # log P(Bin > j)
        out[name] = float(np.exp(np_logsumexp(log_wv[:, None] + log_wz[None, :] + log_tail)))
    return out


# --- exact references (nested quadrature) ------------------------------------------------------------------------
GRID = np.linspace(-10.0, 10.0, 801)  # trapezoid in each factor: spectrally accurate for these smooth integrands
LOG_W = stats.norm.logpdf(GRID) + math.log(GRID[1] - GRID[0])


def poisson_binomial(p):
    """(..., k) independent default probabilities -> (..., k + 1) distribution of the number of defaults."""
    dist = np.zeros(p.shape[:-1] + (p.shape[-1] + 1,))
    dist[..., 0] = 1.0
    for i in range(p.shape[-1]):
        q = p[..., i:i + 1]
        dist[..., 1:] = dist[..., 1:] * (1 - q) + dist[..., :-1] * q
        dist[..., 0] *= 1 - q[..., 0]
    return dist


def ref_count_dist(port, S, c=None):
    """Exact P(N = j), j = 0..|S|, for the number N of defaults in basket S of a global + sector model (at most one
    nonzero loading beyond the first per obligor), by nested quadrature: given the global factor z0 the sectors are
    independent, and given their own factor the names of a sector default independently."""
    A, b = np.c_[port.A[S], np.zeros(len(S))], port.b[S]  # (a zero sector column for one-factor models)
    c = port.c[S] if c is None else c
    if np.any(np.count_nonzero(A[:, 1:], axis=1) > 1):
        raise ValueError("ref_count_dist needs at most one sector factor per obligor")
    sector = np.argmax(np.abs(A[:, 1:]), axis=1)
    beta = A[np.arange(len(S)), 1 + sector]
    w0 = np.exp(LOG_W)
    dist = np.ones((len(GRID), 1))
    for s in np.unique(sector):
        idx = sector == s
        arg = (c[idx] - A[idx, 0] * GRID[:, None, None] - beta[idx] * GRID[None, :, None]) / b[idx]
        ds = np.einsum("u,zuj->zj", w0, poisson_binomial(np_ndtr(arg)))  # integrate the sector factor out
        dist = np.stack([np.convolve(r, q) for r, q in zip(dist, ds)])
    return w0 @ dist


def ref_tail(dist):
    """P(N >= k) for k = 0..|S| from P(N = j)."""
    return np.cumsum(dist[::-1])[::-1]


def ref_t_count_dist(port, S, nu, nodes=1500):
    """The same for the one-factor t copula (A of one column): X = sqrt(nu / W) (a z + b eps), W ~ chi^2_nu, by a 2-d
    quadrature over z and log W."""
    A, b, c = port.A[S, 0], port.b[S], port.t_c(nu)[S]
    v = np.linspace(math.log(1e-9 * nu), math.log(60.0 * nu), nodes)  # log W
    log_wv = stats.chi2.logpdf(np.exp(v), nu) + v + math.log(v[1] - v[0])
    scale = np.sqrt(np.exp(v) / nu)
    arg = (c * scale[:, None, None] - A * GRID[None, :, None]) / b  # (nodes, z, k)
    dist = poisson_binomial(np_ndtr(arg))
    return np.einsum("v,z,vzj->j", np.exp(log_wv), np.exp(LOG_W), dist)


# --- estimators: all return (log P-hat, relative standard error) and include their setup ------------------------
def log_mean(log_w):
    """log of the mean of exp(log_w) and the relative standard error of that mean (iid weights)."""
    n = log_w.shape[0]
    m = logsumexp(log_w) - math.log(n)
    r = jnp.exp(log_w - jnp.where(jnp.isfinite(m), m, 0.0))
    rel = jnp.sqrt(jnp.sum((r - 1.0) ** 2) / (n - 1) / n)
    return m, jnp.where(jnp.isfinite(m), rel, jnp.inf)


def tail_count_prob(p, k):
    """P(N >= k) for independent Bernoulli(p) (..., m), by the recursion over the names truncated at k (linear space:
    only sums of nonnegative terms)."""
    m = p.shape[-1]
    dist = jnp.zeros(p.shape[:-1] + (k + 1,)).at[..., 0].set(1.0)  # states 0..k-1 and ">= k"
    for i in range(m):
        q = p[..., i:i + 1]
        moved = dist[..., :-1] * q
        stay = dist * (1.0 - jnp.concatenate([q * jnp.ones_like(dist[..., :-1]), jnp.zeros_like(q)], -1))
        dist = stay.at[..., 1:].add(moved)
    return dist[..., k]


def log_tail_count(u, k):
    """log P(N >= k) for independent defaults with probabilities Phi(u) (..., m), by the same recursion in log space:
    in linear space it underflows far from the mode (p_i = Phi(-11.6) at z = 0 for b = 0.2), and the log of 0 stops
    the mode search. Empty states hold -1e4 instead of -inf, so that gradients stay finite."""
    lp, lq = log_ndtr(u), log_ndtr(-u)
    m = u.shape[-1]
    dist = jnp.full(u.shape[:-1] + (k + 1,), -1e4).at[..., 0].set(0.0)  # states 0..k-1 and ">= k"
    for i in range(m):
        a, b = lp[..., i:i + 1], lq[..., i:i + 1]
        stay = dist + jnp.concatenate([jnp.broadcast_to(b, dist[..., :-1].shape), jnp.zeros_like(b)], -1)
        dist = stay.at[..., 1:].set(jnp.logaddexp(stay[..., 1:], dist[..., :-1] + a))
    return dist[..., k]


def _mode(f, d, iters=40):
    """argmax of a smooth, (nearly) concave f on R^d by damped Newton steps from 0, under jit."""
    g, H = jax.grad(f), jax.hessian(f)

    def step(z, _):
        h = H(z)
        h = h - jnp.maximum(0.0, jnp.max(jnp.linalg.eigvalsh(h)) + 1e-6) * jnp.eye(d)  # keep the step ascending
        dz = -jnp.linalg.solve(h, g(z))
        dz = dz * jnp.minimum(1.0, 2.0 / (jnp.linalg.norm(dz) + 1e-30))  # trust region of radius 2
        return z + dz, None

    return jax.lax.scan(step, jnp.zeros(d), None, iters)[0]


def jit_data(f, *data):
    """jax.jit(f), called as f(*args, *data): the problem's arrays are passed as arguments, not closed over, because XLA
    would constant-fold the setup at compile time (110 s instead of 2.6 s for a union of 252 boxes on the CPU)."""
    g = jax.jit(f)
    return lambda *args: g(*args, *data)


def make_tiltax_joint(R, c, n):
    run = lambda key, R, c: TruncatedMVN.create(jnp.zeros(c.shape[0]), R, -jnp.inf, c, pilot=0).log_normalizer(key, n)
    return jit_data(run, jnp.asarray(R), jnp.asarray(c))


def _primes(k):
    out, q = [], 2
    while len(out) < k:
        if all(q % r for r in out if r * r <= q):
            out.append(q)
        q += 1
    return np.array(out, float)


def factor_draws(key, mu, n, qmc, shifts=12):
    """n draws of Z ~ N(mu, I): iid, or `shifts` randomly shifted Richtmyer lattices with the baker's transform (the
    construction tiltax uses), returned as (shifts, n / shifts, d)."""
    d = mu.shape[0]
    if not qmc:
        return mu + jax.random.normal(key, (1, n, d))
    per = -(-n // shifts)
    alpha = jnp.asarray(np.sqrt(_primes(d)) % 1.0)
    u = (jnp.arange(1, per + 1)[None, :, None] * alpha + jax.random.uniform(key, (shifts, 1, d))) % 1.0
    u = jnp.clip(1.0 - jnp.abs(2.0 * u - 1.0), 1e-16, 1.0 - 1e-16)
    return mu + jax.scipy.special.ndtri(u)


def group_mean(log_w):
    """log P-hat and its relative standard error from (groups, points) log weights: iid points for one group, else
    the spread of the group means (independent lattice shifts)."""
    if log_w.shape[0] == 1:
        return log_mean(log_w[0])
    g = logsumexp(log_w, axis=1) - math.log(log_w.shape[1])
    return log_mean(g)


def make_gl_joint(A, b, c, n, qmc=False):
    """Glasserman-Li for a joint default: Z ~ N(mu, I) with mu the mode of P(all default | z) phi(z); given Z, the
    defaults are independent, so the conditional probability prod_i Phi((c_i - a_i^T Z) / b_i) replaces the twist (the
    twist that makes all |S| names default with probability one, theta = inf, is exactly this). `qmc`: Z from
    randomly shifted lattices instead (not in GL's paper; the same QMC as tiltax)."""
    d = np.shape(A)[1]

    def run(key, A, b, c):
        log_cond = lambda z: jnp.sum(log_ndtr((c - z @ A.T) / b), axis=-1)
        mu = _mode(lambda z: log_cond(z) - 0.5 * z @ z, d)
        Z = factor_draws(key, mu, n, qmc)
        return group_mean(log_cond(Z) - Z @ mu + 0.5 * mu @ mu)

    return jit_data(run, *(jnp.asarray(a) for a in (A, b, c)))


def make_naive_counts(A, b, c, n, chunk=2**16):
    """Naive Monte Carlo: the histogram of the number of defaults in the basket over n draws (in chunks)."""
    k, d = np.shape(A)
    chunk = min(chunk, n)
    reps = -(-n // chunk)

    def run(key, A, b, c):
        def body(i, hist):
            kz, ke = jax.random.split(jax.random.fold_in(key, i))
            X = jax.random.normal(kz, (chunk, d)) @ A.T + b * jax.random.normal(ke, (chunk, k))
            return hist + jnp.bincount(jnp.sum(c > X, axis=1), length=k + 1)

        return jax.lax.fori_loop(0, reps, body, jnp.zeros(k + 1, jnp.int64)), reps * chunk

    return jit_data(run, *(jnp.asarray(a) for a in (A, b, c)))


def naive_tail(hist, total, k):
    """log P-hat(N >= k) and its relative standard error from a histogram."""
    hits = float(np.sum(np.asarray(hist)[k:]))
    p = hits / total
    return (math.log(p) if hits else -math.inf), (math.sqrt((1 - p) / (p * total)) if hits else math.inf)


def genz_joint(R, c, maxpts, abseps=1e-300, seed=0):
    """SciPy's port of Genz's randomized lattice QMC; it stops on an absolute error (abseps) or after maxpts."""
    mvn = stats.multivariate_normal(np.zeros(len(c)), R, maxpts=maxpts, abseps=abseps)
    p = float(mvn.cdf(c, rng=np.random.default_rng(seed)))
    return (math.log(p) if p > 0 else -math.inf), math.nan


def kth_masks(m, k, disjoint=True):
    """Which names default and which survive in each of the C(m, k) boxes whose union is {at least k of the m names
    default}, one per k-subset T: the orthant {X_T < c_T} (overlapping), or the disjoint box in which T defaults, the
    names before max(T) outside T survive and the names after it are free (max(T) is then the k-th default in index
    order)."""
    subsets = list(itertools.combinations(range(m), k))
    default = np.zeros((len(subsets), m), bool)
    survive = np.zeros((len(subsets), m), bool)
    for r, T in enumerate(subsets):
        default[r, list(T)] = True
        if disjoint:
            survive[r, :T[-1]] = ~default[r, :T[-1]]
    return default, survive


def kth_boxes(c, k, disjoint=True):
    """The boxes of `kth_masks` for thresholds c (differentiable in c): (K, m) lower and upper bounds."""
    default, survive = kth_masks(c.shape[-1], k, disjoint)
    return jnp.where(survive, c, -jnp.inf), jnp.where(default, c, jnp.inf)


def make_tiltax_kth(R, c, k, n, disjoint=True):
    """tiltax for P(N >= k): `TruncatedUnion` of the C(m, k) boxes of `kth_boxes` (n points per box)."""
    lo, up = kth_boxes(jnp.asarray(c), k, disjoint)
    run = lambda key, R, lo, up: TruncatedUnion.create(jnp.zeros(R.shape[0]), R, lo, up, disjoint=disjoint,
                                                       pilot=0).log_normalizer(key, n)
    return jit_data(run, jnp.asarray(R), lo, up)


def _logit(u):
    """log p - log(1 - p) for p = Phi(u), without rounding p to 0 or 1."""
    return log_ndtr(u) - log_ndtr(-u)


def _psi(theta, u, e):
    """The conditional cumulant generating function of the loss sum_i e_i D_i, D_i ~ Bernoulli(Phi(u_i)) independent:
    sum_i log(1 - p_i + p_i exp(theta e_i)), stable for large theta e_i and for p_i near 0 or 1."""
    return jnp.sum(log_ndtr(-u) + jax.nn.softplus(_logit(u) + theta * e), axis=-1)


def _twist(u, e, x, iters=40):
    """GL's twist theta(Z) = max(0, root of d psi / d theta = x), by bisection (vectorized over the rows of u). Any
    theta(Z) keeps the estimator unbiased, so its precision only affects the variance."""
    logit = _logit(u)
    mean = lambda th: jnp.sum(e * jax.nn.sigmoid(logit + th[..., None] * e), axis=-1)
    lo, hi = jnp.zeros(u.shape[:-1]), jnp.full(u.shape[:-1], 60.0 / jnp.min(e))

    def step(c, _):
        lo, hi = c
        mid = 0.5 * (lo + hi)
        below = mean(mid) < x
        return (jnp.where(below, mid, lo), jnp.where(below, hi, mid)), None

    (lo, hi), _ = jax.lax.scan(step, (lo, hi), None, iters)
    return jnp.where(mean(jnp.zeros_like(lo)) >= x, 0.0, 0.5 * (lo + hi))


def make_gl_kth(A, b, c, k, n, twist=True, qmc=False):
    """Glasserman-Li for P(N >= k) in a basket: Z ~ N(mu, I), mu the mode of P(N >= k | z) phi(z) (exact here, by the
    recursion); then either GL's exponential twist of the conditional defaults to mean k ("GL-twist", one draw of the
    defaults per Z), or the conditional probability itself ("GL-CMC"; `qmc` as in `make_gl_joint`)."""
    m, d = np.shape(A)
    ones = jnp.ones(m)

    def run(key, A, b, c):
        probit = lambda z: (c - z @ A.T) / b
        mu = _mode(lambda z: log_tail_count(probit(z), k) - 0.5 * z @ z, d)
        kz, kd = jax.random.split(key)
        if not twist:
            Z = factor_draws(kz, mu, n, qmc)
            return group_mean(log_tail_count(probit(Z), k) - Z @ mu + 0.5 * mu @ mu)
        Z = mu + jax.random.normal(kz, (n, d))
        log_lr = -Z @ mu + 0.5 * mu @ mu
        u = probit(Z)
        theta = _twist(u, ones, float(k))
        p_theta = jax.nn.sigmoid(_logit(u) + theta[:, None])
        N = jnp.sum(jax.random.uniform(kd, u.shape) < p_theta, axis=1)
        log_w = jnp.where(k <= N, -theta * N + _psi(theta[:, None], u, ones[None]), -jnp.inf) + log_lr
        return log_mean(log_w)

    return jit_data(run, *(jnp.asarray(a) for a in (A, b, c)))


# --- the t copula: X = sqrt(nu / W) (A Z + b eps), W ~ chi^2_nu ------------------------------------------------
def make_tiltax_t_joint(R, c, nu, n):
    run = lambda key, R, c: TruncatedMVT.create(jnp.zeros(c.shape[0]), R, -jnp.inf, c, df=nu,
                                                pilot=0).log_normalizer(key, n)
    return jit_data(run, jnp.asarray(R), jnp.asarray(c))


def make_tiltax_t_kth(R, c, nu, k, n):
    lo, up = kth_boxes(jnp.asarray(c), k, True)
    return jit_data(lambda key, R, lo, up: TruncatedUnion.create(jnp.zeros(R.shape[0]), R, lo, up, df=nu,
                                                                 disjoint=True, pilot=0).log_normalizer(key, n),
                    jnp.asarray(R), lo, up)


def make_is_t(A, b, c, nu, n, k=None):
    """Importance sampling for the t copula in the manner of GL: given (Z, W) the defaults are independent with
    p_i = Phi((c_i sqrt(W / nu) - a_i^T Z) / b_i), used in closed form (all names, or P(N >= k) by the recursion);
    Z ~ N(mu, I) and W ~ chi^2_nu / (1 + 2 theta), an exponential twist toward small W (large common scale), with
    (mu, W*) the mode of the zero-variance density over (Z, log W) and theta matching the twisted mean to W*."""
    m, d = np.shape(A)
    k = m if k is None else k
    return jit_data(lambda key, A, b, c: log_mean(sum(_t_proposal(key, _t_log_cond(A, b, c, nu, k), d, nu, n))),
                    *(jnp.asarray(a) for a in (A, b, c)))


def _t_log_cond(A, b, c, nu, k):
    """log P(N >= k | Z, W) in the t copula (k = all names: the joint default)."""
    return lambda z, w: log_tail_count((c * jnp.sqrt(w / nu)[..., None] - z @ A.T) / b, k)


def _t_proposal(key, log_cond, d, nu, n, parts=False):
    """The proposal of `make_is_t`: (log P(event | Z, W), log likelihood ratio), or with `parts` also (Z, W)."""
    log_chi2 = lambda w: jax.scipy.stats.chi2.logpdf(w, nu)
    offset = jnp.r_[jnp.zeros(d), math.log(nu)]

    def h(x):  # log of the zero-variance density over (z, v = log w)
        z, v = x[:d], x[d]
        return log_cond(z, jnp.exp(v)) - 0.5 * z @ z + log_chi2(jnp.exp(v)) + v

    x = _mode(lambda x: h(x + offset), d + 1) + offset
    mu, w_star = x[:d], jnp.exp(x[d])
    theta = jnp.maximum(0.0, 0.5 * (nu / w_star - 1.0))
    kz, kw = jax.random.split(key)
    Z = mu + jax.random.normal(kz, (n, d))
    W = jax.random.chisquare(kw, nu, (n,)) / (1.0 + 2.0 * theta)
    log_lr = -Z @ mu + 0.5 * mu @ mu - 0.5 * nu * jnp.log1p(2.0 * theta) + theta * W  # f / g for Z and W
    return (log_cond(Z, W), log_lr, Z, W) if parts else (log_cond(Z, W), log_lr)


def make_naive_t_counts(A, b, c, nu, n, chunk=2**16):
    k, d = np.shape(A)
    chunk = min(chunk, n)
    reps = -(-n // chunk)

    def run(key, A, b, c):
        def body(i, hist):
            kz, ke, kw = jax.random.split(jax.random.fold_in(key, i), 3)
            G = jax.random.normal(kz, (chunk, d)) @ A.T + b * jax.random.normal(ke, (chunk, k))
            X = G * jnp.sqrt(nu / jax.random.chisquare(kw, nu, (chunk, 1)))
            return hist + jnp.bincount(jnp.sum(c > X, axis=1), length=k + 1)

        return jax.lax.fori_loop(0, reps, body, jnp.zeros(k + 1, jnp.int64)), reps * chunk

    return jit_data(run, *(jnp.asarray(a) for a in (A, b, c)))


def genz_t_joint(R, c, nu, maxpts, seed=0):
    """SciPy's port of Genz and Bretz's QMC for the multivariate t (stops at an absolute error of 1e-5, or maxpts)."""
    p = float(stats.multivariate_t(np.zeros(len(c)), R, df=nu).cdf(c, maxpts=maxpts,
                                                                    random_state=np.random.default_rng(seed)))
    return (math.log(p) if p > 0 else -math.inf), math.nan


# --- stress scenarios: the factors given a rare joint default, and the loss of the rest of the portfolio --------
def scenario_problem(port, S, nu=None):
    """(Z, X_S) given X_S < c_S: the normal (or t, with W) in d + |S| dimensions, Z unconstrained."""
    d = port.A.shape[1]
    AS = port.A[S]
    C = np.block([[np.eye(d), AS.T], [AS, port.corr(S)]])
    c = port.c[S] if nu is None else port.t_c(nu)[S]
    upper = np.r_[np.full(d, np.inf), c]
    return C, upper


def make_tiltax_scenario(port, S, n, nu=None):
    """Exact draws of the factors Z (and of W for the t copula) given that basket S defaulted, by tiltax. For the t
    copula, T = sqrt(nu / W) (Z, G_S) is drawn exactly, then W | T ~ chi^2_(nu + q) / (1 + T^T C^-1 T / nu) (the event
    depends on T alone), and Z = T_Z sqrt(W / nu)."""
    d = port.A.shape[1]
    C, upper = (jnp.asarray(a) for a in scenario_problem(port, S, nu))
    q = C.shape[0]

    def run(key, C, upper, Cinv):
        k1, k2 = jax.random.split(key)
        if nu is None:
            t = TruncatedMVN.create(jnp.zeros(q), C, -jnp.inf, upper)
            x, info = t.sample(k1, n, return_info=True)
            return x[:, :d], jnp.ones(n), info["acceptance_rate"]
        t = TruncatedMVT.create(jnp.zeros(q), C, -jnp.inf, upper, df=nu)
        x, info = t.sample(k1, n, return_info=True)
        delta = jnp.einsum("ni,ij,nj->n", x, Cinv, x)
        W = jax.random.chisquare(k2, nu + q, (n,)) / (1.0 + delta / nu)
        return x[:, :d] * jnp.sqrt(W / nu)[:, None], W, info["acceptance_rate"]

    return jit_data(run, C, upper, jnp.linalg.inv(C))


def make_gl_scenario(port, S, n):
    """GL's factor shift as a weighted sample of Z given the joint default (self-normalized importance sampling):
    Z ~ N(mu, I) with weights phi(Z) / phi(Z - mu) prod_{i in S} Phi((c_i - a_i^T Z) / b_i)."""
    d = port.A.shape[1]

    def run(key, A, b, c):
        log_cond = lambda z: jnp.sum(log_ndtr((c - z @ A.T) / b), axis=-1)
        mu = _mode(lambda z: log_cond(z) - 0.5 * z @ z, d)
        Z = mu + jax.random.normal(key, (n, d))
        log_w = log_cond(Z) - Z @ mu
        return Z, jnp.exp(log_w - jnp.max(log_w)), mu

    return jit_data(run, *(jnp.asarray(a) for a in (port.A[S], port.b[S], port.c[S])))


def make_rest_loss(port, rest, nu=None, chunk=2**12):
    """One draw of the loss of the obligors `rest` per row of Z (and W), defaults independent given the factors (in
    chunks of rows; n a multiple of the chunk or smaller than it)."""
    data = tuple(jnp.asarray(a) for a in (port.A[rest], port.b[rest], port.e[rest],
                                          port.c[rest] if nu is None else port.t_c(nu)[rest]))
    return jit_data(lambda key, Z, W, *data: rest_loss(key, Z, W, data, nu, chunk), *data)


def rest_loss(key, Z, W, data, nu=None, chunk=2**12):
    """The traceable body of `make_rest_loss`, data = (A, b, e, c) of the obligors."""
    A, b, e, c = data

    def one(args):
        key, Z, W = args
        scale = 1.0 if nu is None else jnp.sqrt(W / nu)[:, None]
        p = ndtr((c * scale - Z @ A.T) / b)
        return (jax.random.uniform(key, p.shape) < p) @ e

    n = Z.shape[0]
    size = min(chunk, n)
    W = jnp.ones(n) if W is None else W
    keys = jax.random.split(key, n // size)
    return jax.lax.map(one, (keys, Z.reshape(-1, size, Z.shape[1]), W.reshape(-1, size))).reshape(-1)


# --- the loss tail of the whole portfolio: Glasserman-Li's two-step importance sampling (no tiltax) -------------
def gl_loss_shift(port, x):
    """GL's factor shift for P(L > x): mu = argmax_z F_x(z) - |z|^2 / 2, with F_x(z) = min_theta>=0 psi(theta, z) -
    theta x the log of the conditional Chernoff bound (their tail-bound approximation), by BFGS on the host."""
    A, b, c, e = (jnp.asarray(a) for a in (port.A, port.b, port.c, port.e))

    def neg(z):
        u = (c - A @ z) / b
        theta = jax.lax.stop_gradient(_twist(u[None], e, x)[0])  # envelope theorem: no derivative through theta
        return -(_psi(theta, u, e) - theta * x - 0.5 * z @ z)

    vg = jax.jit(jax.value_and_grad(neg))
    from scipy.optimize import minimize

    res = minimize(lambda z: tuple(np.asarray(v, float) for v in vg(jnp.asarray(z))), np.zeros(port.A.shape[1]),
                   jac=True, method="BFGS", options=dict(gtol=1e-8))
    return res.x


def make_gl_loss(port, x, n, mu, chunk=2**12):
    """GL's estimator of P(L > x): Z ~ N(mu, I), then defaults twisted by theta_x(Z) (mean loss x when E[L | Z] < x),
    weight exp(-theta L + psi(theta, Z)) phi(Z) / phi(Z - mu) on {L > x}."""
    chunk = min(chunk, n)
    reps = -(-n // chunk)

    def run(key, A, b, c, e, mu):
        def one(i):
            kz, kd = jax.random.split(jax.random.fold_in(key, i))
            Z = mu + jax.random.normal(kz, (chunk, mu.shape[0]))
            u = (c - Z @ A.T) / b
            theta = _twist(u, e, x)
            p_theta = jax.nn.sigmoid(_logit(u) + theta[:, None] * e)
            L = (jax.random.uniform(kd, u.shape) < p_theta) @ e
            return jnp.where(x < L, -theta * L + _psi(theta[:, None], u, e[None]), -jnp.inf) - Z @ mu + 0.5 * mu @ mu

        return log_mean(jax.lax.map(one, jnp.arange(reps)).reshape(-1))

    return jit_data(run, *(jnp.asarray(a) for a in (port.A, port.b, port.c, port.e, mu)))


def make_naive_loss(port, xs, n, chunk=2**12):
    """Naive Monte Carlo of the portfolio loss: counts of {L > x} for every x in xs."""
    m, d = port.A.shape
    chunk = min(chunk, n)
    reps = -(-n // chunk)

    def run(key, A, b, c, e, xs):
        def body(i, hits):
            kz, ke = jax.random.split(jax.random.fold_in(key, i))
            X = jax.random.normal(kz, (chunk, d)) @ A.T + b * jax.random.normal(ke, (chunk, m))
            L = (c > X) @ e
            return hits + jnp.sum(L[:, None] > xs, axis=0)

        return jax.lax.fori_loop(0, reps, body, jnp.zeros(xs.shape[0], jnp.int64)), reps * chunk

    return jit_data(run, *(jnp.asarray(a) for a in (port.A, port.b, port.c, port.e, np.asarray(xs, float))))


# --- experiments ------------------------------------------------------------------------------------------------
def _errors(log_p, log_ref):
    """|P-hat / P - 1|; an estimate of 0 (log -inf) has error 1."""
    log_p = np.asarray(log_p, float)
    return np.where(np.isfinite(log_p), np.abs(np.expm1(log_p - log_ref)), 1.0)


def sweep(method, make, budgets, log_ref, seeds=SEEDS, **tags):
    """Accuracy against time: per budget, the median time of one call (setup included, compilation excluded) and the
    errors of `seeds` independent calls against the reference. `make(n)` returns key -> (log P-hat, rel. s.e.)."""
    out = []
    for n in budgets:
        f = make(n)
        t = median_time(lambda: f(jax.random.key(0)))
        res = [f(jax.random.key(s)) for s in range(seeds)]
        log_p = np.array([float(r[0]) for r in res])
        rel = np.array([float(r[1]) for r in res])
        err = _errors(log_p, log_ref)
        rec = dict(method=method, n=int(n), time=t, median_error=float(np.median(err)), errors=err.tolist(),
                   median_rel_se=float(np.median(rel)), log_p=log_p.tolist(), log_ref=float(log_ref), **tags)
        print({k: v for k, v in rec.items() if k not in ("errors", "log_p")}, flush=True)
        out.append(rec)
    return out


def naive_sweep(make_counts, budgets, events, seeds=SEEDS, **tags):
    """Naive Monte Carlo: one run gives every event {N >= k}; `events` maps k -> (log reference, tags)."""
    out = []
    for n in budgets:
        f = make_counts(n)
        t = median_time(lambda: f(jax.random.key(0)))
        runs = [f(jax.random.key(s)) for s in range(seeds)]
        for k, (log_ref, extra) in events.items():
            est = [naive_tail(h, tot, k) for h, tot in runs]
            err = _errors([e[0] for e in est], log_ref)
            rec = dict(method="naive", n=int(runs[0][1]), time=t, median_error=float(np.median(err)),
                       errors=err.tolist(), median_rel_se=float(np.median([e[1] for e in est])),
                       log_p=[e[0] for e in est], log_ref=float(log_ref), k=int(k), **tags, **extra)
            print({k_: v for k_, v in rec.items() if k_ not in ("errors", "log_p")}, flush=True)
            out.append(rec)
    return out


def genz_sweep(R, c, budgets, log_ref, seeds=SEEDS, df=None, **tags):
    out = []
    for maxpts in budgets:
        if df is None:
            f = lambda s, m=maxpts: genz_joint(R, c, m, abseps=1e-5 if m is None else 1e-300, seed=s)
        else:
            f = lambda s, m=maxpts: genz_t_joint(R, c, df, m, seed=s)
        t = median_time(lambda: f(0), reps=3)
        log_p = np.array([f(s)[0] for s in range(seeds)])
        err = _errors(log_p, log_ref)
        rec = dict(method="genz" if maxpts is not None else "genz-default", n=maxpts, time=t,
                   median_error=float(np.median(err)), errors=err.tolist(), log_p=log_p.tolist(),
                   log_ref=float(log_ref), **tags)
        print({k: v for k, v in rec.items() if k not in ("errors", "log_p")}, flush=True)
        out.append(rec)
    return out


def joint_problems(quick):
    """Basket joint defaults in the GKS portfolios (10 or 5 names in distinct regions; exact references by nested
    quadrature): (label, portfolio, basket, log reference, how the reference was obtained)."""
    out = []
    for case, size in ((("A", 10), ("B", 10)) if quick else (("A", 10), ("B", 10), ("C", 5), ("C", 10), ("D", 10))):
        port = gks_portfolio(case)
        S = gks_basket(port, size)
        log_ref = math.log(ref_tail(ref_count_dist(reference_portfolio(port), S))[-1])
        out.append((f"GKS-{case}-{size}", port, S, log_ref, "quadrature"))
    return out


def dense_problem(size=10, idio=0.15, seed=3, n_ref=2**20):
    """A full-rank correlation (no factor structure with fewer than `size` factors): R = (1 - idio) C + idio I with C a
    random correlation matrix; as a factor model it needs d = size factors and b_i^2 = idio. Its reference is tiltax
    itself with n_ref points (four keys), cross-checked against GL-CMC-QMC with 2^22 points."""
    rng = np.random.default_rng(seed)
    G = 0.35 * rng.standard_normal((size, size)) + 0.3
    C = G @ G.T
    C = C / np.sqrt(np.outer(np.diag(C), np.diag(C)))
    R = (1 - idio) * C + idio * np.eye(size)
    A = np.linalg.cholesky((1 - idio) * C + 1e-12 * np.eye(size))
    port = Portfolio(np.full(size, 0.01), np.ones(size), A)
    S = np.arange(size)
    f = make_tiltax_joint(R, port.c, n_ref)
    est = [f(jax.random.key(1000 + s)) for s in range(4)]
    log_ref = float(np.log(np.mean([math.exp(float(e[0])) for e in est])))
    gl = make_gl_joint(A, port.b, port.c, 2**22, qmc=True)(jax.random.key(7))
    check = dict(tiltax_rel_se=float(np.median([float(e[1]) for e in est])) / 2, gl_qmc_log_p=float(gl[0]),
                 gl_qmc_rel_se=float(gl[1]), gl_vs_ref=float(np.expm1(float(gl[0]) - log_ref)))
    return ("dense-10", port, S, log_ref, f"tiltax n = 4 x {n_ref}", check)


def run_joint(quick):
    records = []
    problems = joint_problems(quick) + [dense_problem(n_ref=2**16 if quick else 2**20)]
    tb = [2**10, 2**12, 2**14] if quick else [2**10, 2**12, 2**14, 2**16]
    gb = [2**12, 2**14] if quick else [2**12, 2**14, 2**16, 2**18]
    nb = [2**16, 2**20] if quick else [2**16, 2**20, NAIVE_MAX]
    zb = [10**4, 10**5] if quick else [10**4, 10**5, 10**6]
    for prob in problems:
        label, port, S, log_ref, how = prob[:5]
        R, c, A, b = port.corr(S), port.c[S], port.A[S], port.b[S]
        tags = dict(kind="joint", problem=label, basket=len(S), factors=A.shape[1], reference=how)
        rec = dict(kind="joint_problem", problem=label, names=S.tolist(), log_ref=log_ref, reference=how,
                   p=port.p[S].tolist(), b_mean=float(b.mean()), corr_min=float(R[np.triu_indices(len(S), 1)].min()),
                   corr_max=float(R[np.triu_indices(len(S), 1)].max()), check=prob[5] if len(prob) > 5 else None)
        print(rec, flush=True)
        records.append(rec)
        records += sweep("tiltax", lambda n: make_tiltax_joint(R, c, n), tb, log_ref, **tags)
        records += sweep("GL", lambda n: make_gl_joint(A, b, c, n), gb, log_ref, **tags)
        records += sweep("GL-CMC-QMC", lambda n: make_gl_joint(A, b, c, n, qmc=True), gb, log_ref, **tags)
        records += naive_sweep(lambda n: make_naive_counts(A, b, c, n), nb, {len(S): (log_ref, {})}, NAIVE_SEEDS,
                               **tags)
        records += genz_sweep(R, c, zb + [None], log_ref, seeds=3 if quick else SEEDS, **tags)
    return records


def run_kth(quick):
    """P(N >= k) for a basket of 10 names in GKS case B, every k; accuracy against time at k = 2, 5, 8; every k at one
    budget also for case A."""
    port = gks_portfolio("B")
    S = gks_basket(port, 10)
    tail = ref_tail(ref_count_dist(reference_portfolio(port), S))
    R, c, A, b = port.corr(S), port.c[S], port.A[S], port.b[S]
    records = [dict(kind="kth_problem", case="B", names=S.tolist(), p=port.p[S].tolist(), tail=tail.tolist(),
                    pieces={k: math.comb(len(S), k) for k in range(1, len(S) + 1)})]
    ks = (2, 5) if quick else (2, 5, 8)
    tb = [2**8, 2**10] if quick else [2**8, 2**10, 2**12]
    gb = [2**12, 2**14] if quick else [2**12, 2**14, 2**16, 2**18]
    seeds = 4 if quick else SEEDS
    for k in ks:
        log_ref = math.log(tail[k])
        tags = dict(kind="kth", case="B", k=k, pieces=math.comb(len(S), k))
        records += sweep("tiltax-disjoint", lambda n: make_tiltax_kth(R, c, k, n, True), tb, log_ref, seeds, **tags)
        records += sweep("tiltax-KL", lambda n: make_tiltax_kth(R, c, k, n, False), tb, log_ref, seeds, **tags)
        records += sweep("GL-twist", lambda n: make_gl_kth(A, b, c, k, n, True), gb, log_ref, seeds, **tags)
        records += sweep("GL-CMC", lambda n: make_gl_kth(A, b, c, k, n, False), gb, log_ref, seeds, **tags)
        records += sweep("GL-CMC-QMC", lambda n: make_gl_kth(A, b, c, k, n, False, True), gb, log_ref, seeds,
                         **tags)
    events = {k: (math.log(tail[k]), dict(pieces=math.comb(len(S), k))) for k in ks}
    naive_budgets = [2**16, 2**20] if quick else [2**16, 2**20, NAIVE_MAX]
    records += naive_sweep(lambda n: make_naive_counts(A, b, c, n), naive_budgets,
                           events, min(seeds, NAIVE_SEEDS), kind="kth", case="B")
    # every k at one budget, tiltax (disjoint union) and GL-CMC-QMC against the exact tail, in cases A and B
    for case in ("A", "B"):
        port = gks_portfolio(case)
        tail = ref_tail(ref_count_dist(reference_portfolio(port), S))
        R, c, A, b = port.corr(S), port.c[S], port.A[S], port.b[S]
        records.append(dict(kind="kth_all_problem", case=case, tail=tail.tolist()))
        for k in range(1, len(S)) if not quick else (1, 3):
            tags = dict(kind="kth_all", case=case, k=k, pieces=math.comb(len(S), k))
            records += sweep("tiltax-disjoint", lambda n: make_tiltax_kth(R, c, k, n, True), [2**10],
                             math.log(tail[k]), seeds, **tags)
            records += sweep("GL-CMC-QMC", lambda n: make_gl_kth(A, b, c, k, n, False, True), [2**16],
                             math.log(tail[k]), seeds, **tags)
        events = {k: (math.log(tail[k]), dict(pieces=math.comb(len(S), k))) for k in range(1, len(S) + 1)}
        records += naive_sweep(lambda n: make_naive_counts(A, b, c, n), [2**16 if quick else NAIVE_MAX], events,
                               min(seeds, NAIVE_SEEDS), kind="kth_all", case=case)
    return records


def _weighted_stats(L, w, v):
    """Mean, standard deviation, 99% quantile and P(L > v) of a (weighted) sample."""
    L, w = np.asarray(L, float), np.asarray(w, float)
    w = w / w.sum()
    order = np.argsort(L)
    cdf = np.cumsum(w[order])
    mean = float(w @ L)
    return dict(mean=mean, sd=float(math.sqrt(max(w @ (L - mean) ** 2, 0.0))),
                q99=float(L[order][min(np.searchsorted(cdf, 0.99), len(L) - 1)]), tail=float(w @ (v < L)),
                ess=float(1.0 / np.sum(w**2)))


def run_scenario(quick, nu=None):
    """The loss of the other 990 obligors of GKS case B given that a basket of 10 names (distinct regions) defaulted
    (P about 7e-8 in the Gaussian copula): exact draws of the factors by tiltax, against GL's factor shift as a weighted
    sample (self-normalized importance sampling) and naive rejection (its cost from the time of a naive draw). With nu,
    the t copula with the same correlations."""
    port = gks_portfolio("B")
    S = gks_basket(port, 10)
    rest = np.setdiff1d(np.arange(len(port.p)), S)
    loss = make_rest_loss(port, rest, nu)
    d = port.A.shape[1]
    tag = "gauss" if nu is None else f"t{nu:g}"
    # the event's probability and the unconditional loss of the rest (its 99.9% quantile is the stress level v)
    if nu is None:
        log_pB, rel_pB = make_tiltax_joint(port.corr(S), port.c[S], 2**16)(jax.random.key(11))
    else:
        log_pB, rel_pB = make_tiltax_t_joint(port.corr(S), port.t_c(nu)[S], nu, 2**16)(jax.random.key(11))
    n0 = 2**16 if quick else 2**18
    k0, k1, k2 = jax.random.split(jax.random.key(12), 3)
    Z0 = jax.random.normal(k0, (n0, d))
    W0 = None if nu is None else jax.random.chisquare(k1, nu, (n0,))
    L0 = np.asarray(loss(k2, Z0, W0))
    v = float(np.quantile(L0, 0.999))
    tiltax = make_tiltax_scenario(port, S, 2**15 if quick else 2**17, nu)
    Zr, Wr, acc = tiltax(jax.random.key(13))
    Lr = np.asarray(loss(jax.random.key(14), Zr, Wr))
    ref = _weighted_stats(Lr, np.ones(Zr.shape[0]), v)
    grid = np.linspace(0.0, float(port.e[rest].sum()), 401)  # exceedance curves P(L > x) for the figure
    exceedance = dict(x=grid.tolist(), unconditional=[float(np.mean(x < L0)) for x in grid],
                      conditional=[float(np.mean(Lr > x)) for x in grid], unconditional_draws=n0,
                      conditional_draws=int(Lr.shape[0]))
    records = [dict(kind="scenario_problem", copula=tag, case="B", names=S.tolist(), log_p_basket=float(log_pB),
                    rel_se_basket=float(rel_pB), acceptance_rate=float(acc), stress_level_v=v,
                    unconditional=_weighted_stats(L0, np.ones(n0), v), reference=ref, reference_draws=int(Zr.shape[0]),
                    posterior_mean_Z=np.asarray(Zr.mean(0)).tolist(), posterior_sd_Z=np.asarray(Zr.std(0)).tolist(),
                    posterior_mean_W=None if nu is None else float(Wr.mean()), exceedance=exceedance)]
    print(records[-1], flush=True)

    basket_data = tuple(jnp.asarray(a) for a in (port.A[S], port.b[S], port.c[S] if nu is None else port.t_c(nu)[S]))
    rest_data = tuple(jnp.asarray(a) for a in (port.A[rest], port.b[rest], port.e[rest],
                                               port.c[rest] if nu is None else port.t_c(nu)[rest]))

    def proposal(key, n, A, b, c):
        if nu is not None:
            return _t_proposal(key, _t_log_cond(A, b, c, nu, len(S)), d, nu, n, parts=True)
        log_cond = lambda z: jnp.sum(log_ndtr((c - z @ A.T) / b), axis=-1)
        mu = _mode(lambda z: log_cond(z) - 0.5 * z @ z, d)
        Z = mu + jax.random.normal(key, (n, d))
        return log_cond(Z), -Z @ mu, Z, jnp.ones(n)

    def gl_run(n):
        def f(key, basket_data, rest_data):
            k1, k2 = jax.random.split(key)
            lc, llr, Z, W = proposal(k1, n, *basket_data)
            lw = lc + llr
            return rest_loss(k2, Z, W, rest_data, nu), jnp.exp(lw - jnp.max(lw))
        return jit_data(f, basket_data, rest_data)

    def tiltax_run(n):
        C, upper = (jnp.asarray(a) for a in scenario_problem(port, S, nu))

        def f(key, C, upper, rest_data):
            k1, k2, k3 = jax.random.split(key, 3)
            q = C.shape[0]
            if nu is None:
                x = TruncatedMVN.create(jnp.zeros(q), C, -jnp.inf, upper).sample(k1, n)
                Z, W = x[:, :d], None
            else:
                x = TruncatedMVT.create(jnp.zeros(q), C, -jnp.inf, upper, df=nu).sample(k1, n)
                delta = jnp.einsum("ni,ij,nj->n", x, jnp.linalg.inv(C), x)
                W = jax.random.chisquare(k3, nu + q, (n,)) / (1.0 + delta / nu)
                Z = x[:, :d] * jnp.sqrt(W / nu)[:, None]
            return rest_loss(k2, Z, W, rest_data, nu), jnp.ones(n)
        return jit_data(f, C, upper, rest_data)

    seeds = 4 if quick else SEEDS
    budgets = dict(tiltax=[2**10, 2**12] if quick else [2**10, 2**12, 2**14],
                   GL=[2**10, 2**12, 2**14] if quick else [2**10, 2**12, 2**14, 2**16])
    for method, make in (("tiltax", tiltax_run), ("GL", gl_run)):
        for n in budgets[method]:
            f = make(n)
            t = median_time(lambda: f(jax.random.key(0)))
            runs = [_weighted_stats(*f(jax.random.key(100 + s)), v) for s in range(seeds)]
            rec = dict(kind="scenario", copula=tag, method=method, n=n, time=t,
                       ess=float(np.median([r["ess"] for r in runs])),
                       mean_error=float(np.median([abs(r["mean"] / ref["mean"] - 1) for r in runs])),
                       tail_error=float(np.median([abs(r["tail"] / ref["tail"] - 1) for r in runs])),
                       q99_error=float(np.median([abs(r["q99"] / ref["q99"] - 1) for r in runs])), runs=runs)
            print({k: v_ for k, v_ in rec.items() if k != "runs"}, flush=True)
            records.append(rec)
    # naive rejection: 1 / P(basket) draws of the 1000 latent variables per accepted scenario
    naive = make_naive_loss(port, [v], 2**14)
    t = median_time(lambda: naive(jax.random.key(0)))
    records.append(dict(kind="scenario", copula=tag, method="naive-rejection", time_per_draw=t / 2**14,
                        expected_time_per_scenario=t / 2**14 / math.exp(float(log_pB)), obligors=len(port.p),
                        note="the Gaussian draws' time also for the t copula" if nu is not None else ""))
    print(records[-1], flush=True)
    return records


def run_t(quick):
    """The t copula on the BJZ portfolio (one factor; nu = 4 and 12): basket joint defaults and P(N >= 3) in 10 names,
    exact by a 2-d quadrature."""
    records = []
    tb = [2**10, 2**12] if quick else [2**10, 2**12, 2**14, 2**16]
    gb = [2**12, 2**14] if quick else [2**12, 2**14, 2**16, 2**18]
    nb = [2**16, 2**20] if quick else [2**16, 2**20, NAIVE_MAX]
    for nu, size in (((4.0, 10), (12.0, 5)) if quick else ((4.0, 10), (4.0, 20), (12.0, 5), (12.0, 10))):
        port = bjz_portfolio(nu=nu)
        S = np.arange(size)
        tail = ref_tail(ref_t_count_dist(port, S, nu))
        R, c, A, b = port.corr(S), port.t_c(nu)[S], port.A[S], port.b[S]
        tags = dict(kind="t_joint", nu=nu, basket=size)
        records.append(dict(kind="t_problem", nu=nu, basket=size, p=float(port.p[0]), loading=float(port.A[0, 0]),
                            tail=tail.tolist(), gauss_tail=ref_tail(ref_count_dist(port, S)).tolist()))
        log_ref = math.log(tail[-1])
        records += sweep("tiltax", lambda n: make_tiltax_t_joint(R, c, nu, n), tb, log_ref, **tags)
        records += sweep("IS-t", lambda n: make_is_t(A, b, c, nu, n), gb, log_ref, **tags)
        records += naive_sweep(lambda n: make_naive_t_counts(A, b, c, nu, n), nb, {size: (log_ref, {})}, NAIVE_SEEDS,
                               **tags)
        records += genz_sweep(R, c, [10**4, 10**5] if quick else [10**4, 10**5, 10**6], log_ref, df=nu,
                              seeds=3 if quick else SEEDS, **tags)
        if (size == 10 and nu == 12.0) or quick:  # at least 3 of the basket: a union of C(size, 3) boxes
            tags3 = dict(kind="t_kth", nu=nu, basket=size, k=3, pieces=math.comb(size, 3))
            records += sweep("tiltax-disjoint", lambda n: make_tiltax_t_kth(R, c, nu, 3, n), [2**8, 2**10, 2**12],
                             math.log(tail[3]), 4 if quick else SEEDS, **tags3)
            records += sweep("IS-t", lambda n: make_is_t(A, b, c, nu, n, k=3), gb, math.log(tail[3]), **tags3)
    return records


# Published P(L > x) (two significant digits or fewer), as transcribed from the papers: GKS 2008 Table 3 (case A,
# 21 factors), GL 2005 Table 1 (the same model, Dec 2003 draft), Hintz et al. 2022 Table 1 (GL's 10-factor portfolio
# with their own random loadings, GL's IS), and for the BJZ portfolio CK 2010 (P(L > nb)), CK 2012 and BJZ 2008
# (algorithms 1 and 2; P(L >= nb) per CK 2010's footnote).
PUBLISHED = dict(
    gks_A={10000: 0.0116, 15000: 0.0053, 20000: 0.0027, 25000: 0.0013, 30000: 0.0006, 35000: 0.0002, 40000: 0.0001},
    gl_21={10000: 0.0114, 14000: 0.0065, 18000: 0.0037, 22000: 0.0021, 30000: 0.0006, 40000: 0.0001},
    hintz_gl10={1000: 0.0079, 2000: 7.7e-4, 3000: 9.2e-5, 4000: 1.1e-5},
    bjz=dict(
        nu={4: dict(ck10=8.13e-3, ck12=8.14e-3, bjz=(8.08e-3, 8.16e-3)),
            8: dict(ck10=2.42e-4, ck12=2.41e-4, bjz=(2.39e-4, 2.40e-4)),
            12: dict(ck10=1.07e-5, ck12=1.08e-5, bjz=(1.06e-5, 1.04e-5)),
            16: dict(ck10=6.16e-7, ck12=6.08e-7, bjz=(6.08e-7, 5.71e-7)),
            20: dict(ck10=4.38e-8, ck12=4.43e-8, bjz=(4.51e-8, 4.27e-8))},
        rho={0.1: dict(ck10=8.58e-6, ck12=8.52e-6, bjz=(8.58e-6, 8.77e-6)),
             0.2: dict(ck10=9.83e-6, ck12=9.77e-6, bjz=(9.74e-6, 1.01e-5)),
             0.3: dict(ck10=1.19e-5, ck12=1.17e-5, bjz=(1.18e-5, 1.18e-5)),
             0.4: dict(ck10=1.46e-5, ck12=1.37e-5, bjz=(1.39e-5, 1.50e-5))},
        n={100: dict(ck10=1.83e-3, ck12=1.86e-3, bjz=(2.49e-3, 2.57e-3)),
           500: dict(ck10=1.51e-7, ck12=1.47e-7, bjz=(1.66e-7, 1.62e-7)),
           1000: dict(ck10=2.28e-9, ck12=2.28e-9, bjz=(2.38e-9, 2.30e-9))},
        b={0.1: dict(ck10=3.47e-3, ck12=3.47e-3, bjz=(3.95e-3, 4.01e-3)),
           0.2: dict(ck10=7.37e-5, ck12=7.44e-5, bjz=(8.77e-5, 8.83e-5)),
           0.3: dict(ck10=1.12e-6, ck12=1.12e-6, bjz=(1.33e-6, 1.29e-6))}))


def run_gl_loss(quick):
    """GL's two-step importance sampling for P(L > x) on GKS case A (GL's 21-factor model) and on GL's 10-factor
    portfolio, against naive Monte Carlo and the published values; no tiltax (see the module docstring)."""
    records = []
    for label, port, xs, published in (
            ("GKS-A", gks_portfolio("A"), (10000, 20000, 30000, 40000), PUBLISHED["gks_A"]),
            ("GL-10", gl_portfolio(), (1000, 2000, 3000, 4000), PUBLISHED["hintz_gl10"])):
        xs = xs[:2] if quick else xs
        n_naive = 2**18 if quick else 2**20
        naive = make_naive_loss(port, list(xs), n_naive)
        t0 = time.perf_counter()
        hits, total = jax.block_until_ready(naive(jax.random.key(0)))
        t_naive = time.perf_counter() - t0
        for x, h in zip(xs, np.asarray(hits)):
            t0 = time.perf_counter()
            mu = gl_loss_shift(port, x)
            t_shift = time.perf_counter() - t0
            n = 2**12 if quick else 2**14
            f = make_gl_loss(port, x, n, mu)
            t = median_time(lambda: f(jax.random.key(0)), reps=3)
            est = [f(jax.random.key(1 + s)) for s in range(3 if quick else 5)]
            p = np.exp([float(e[0]) for e in est])
            rec = dict(kind="gl_loss", portfolio=label, x=x, mu=mu.tolist(), shift_time=t_shift, n=n, time=t,
                       p=p.tolist(), rel_se=[float(e[1]) for e in est], naive_hits=int(h), naive_n=int(total),
                       naive_time=t_naive, naive_p=float(h / total), published=published.get(x))
            print(rec, flush=True)
            records.append(rec)
    return records


def run_bjz_exact(quick):
    """Exact P(L > nb) and P(L >= nb) on the BJZ/CK grid (2-d quadrature, no tiltax), against the published values."""
    records = []
    grid = dict(nu=(4.0, 8.0, 12.0, 16.0, 20.0), rho=(0.1, 0.2, 0.3, 0.4), n=(100, 500, 1000), b=(0.1, 0.2, 0.3))
    for param, values in grid.items():
        for value in values[:2] if quick else values:
            t0 = time.perf_counter()
            exact = bjz_loss_tail(**{param: value})
            pub = PUBLISHED["bjz"][param][int(value) if param in ("nu", "n") else value]
            rec = dict(kind="bjz_exact", param=param, value=value, exact_gt=exact["gt"], exact_ge=exact["ge"],
                       time=time.perf_counter() - t0, published=pub)
            print(rec, flush=True)
            records.append(rec)
    return records


def run_greeks(quick):
    """Sensitivities of P(N >= k) in the 10-name basket of GKS case B: d log P / d c_i (thresholds, i.e. default
    probabilities) and d log P / d s for loadings s A (correlation), by autodiff through tiltax's disjoint union and
    through GL-CMC (QMC), against central differences of the exact quadrature."""
    port = gks_portfolio("B")
    S = gks_basket(port, 10)
    A0, c0 = port.A[S], port.c[S]
    records = []

    def corr(s):
        G = s**2 * (A0 @ A0.T)
        return G - jnp.diag(jnp.diag(G)) + jnp.eye(len(S))

    def exact(c, s, k):
        ref = reference_portfolio(Portfolio(port.p[S], port.e[S], s * A0))
        return math.log(ref_tail(ref_count_dist(ref, np.arange(len(S)), c))[k])

    for k in ((1, 3) if quick else (1, 3, 5)):
        h = 1e-4
        fd_c = np.array([(exact(c0 + h * np.eye(10)[i], 1.0, k) - exact(c0 - h * np.eye(10)[i], 1.0, k)) / (2 * h)
                         for i in range(10)])
        fd_s = (exact(c0, 1.0 + h, k) - exact(c0, 1.0 - h, k)) / (2 * h)
        n = 2**10

        def tiltax_lp(c, s, key):
            lo, up = kth_boxes(c, k, True)
            return TruncatedUnion.create(jnp.zeros(10), corr(s), lo, up, disjoint=True, pilot=0).log_normalizer(
                key, n)[0]

        def gl_lp(c, s, key):
            A, b = s * jnp.asarray(A0), jnp.sqrt(1 - s**2 * jnp.sum(jnp.asarray(A0) ** 2, axis=1))
            cond = lambda z, c=c: log_tail_count((c - z @ A.T) / b, k)
            mu = jax.lax.stop_gradient(_mode(lambda z: cond(z) - 0.5 * z @ z, A.shape[1]))
            Z = factor_draws(key, mu, 2**16, True)
            return group_mean(cond(Z) - Z @ mu + 0.5 * mu @ mu)[0]

        for method, fn in (("tiltax-disjoint", tiltax_lp), ("GL-CMC-QMC", gl_lp)):
            g = jax.jit(jax.grad(fn, argnums=(0, 1)))
            t = median_time(lambda: g(jnp.asarray(c0), 1.0, jax.random.key(0)), reps=3)
            grads = [g(jnp.asarray(c0), 1.0, jax.random.key(s)) for s in range(4 if quick else SEEDS)]
            gc = np.array([np.asarray(x[0]) for x in grads])
            gs = np.array([float(x[1]) for x in grads])
            rec = dict(kind="greeks", case="B", k=k, method=method, n=n if method.startswith("tiltax") else 2**16,
                       time=t, fd_c=fd_c.tolist(), fd_s=float(fd_s), grad_c_mean=gc.mean(0).tolist(),
                       grad_s=gs.tolist(),
                       c_rel_error=float(np.median(np.linalg.norm(gc - fd_c, axis=1) / np.linalg.norm(fd_c))),
                       s_rel_error=float(np.median(np.abs(gs / fd_s - 1))))
            print({k_: v for k_, v in rec.items() if k_ not in ("fd_c", "grad_c_mean", "grad_s")}, flush=True)
            records.append(rec)
    return records


EXPERIMENTS = ("joint", "kth", "scenario", "scenario_t", "t", "bjz_exact", "gl_loss", "greeks")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", default=",".join(EXPERIMENTS), help="comma-separated subset of " + str(EXPERIMENTS))
    parser.add_argument("--quick", action="store_true", help="small budgets, a smoke test")
    parser.add_argument("--name", default="app_credit_risk")
    args = parser.parse_args()
    load = os.getloadavg()
    records = []
    t0 = time.perf_counter()
    runs = {"joint": run_joint, "kth": run_kth, "scenario": run_scenario, "t": run_t, "bjz_exact": run_bjz_exact,
            "gl_loss": run_gl_loss, "greeks": run_greeks, "scenario_t": lambda q: run_scenario(q, nu=4.0)}
    for exp in args.only.split(","):
        print(f"--- {exp}", flush=True)
        t1 = time.perf_counter()
        records += runs[exp](args.quick)
        records.append(dict(kind="experiment_time", experiment=exp, wall=time.perf_counter() - t1))
        print(f"--- {exp}: {time.perf_counter() - t1:.0f} s", flush=True)
    save(args.name, records, quick=args.quick, seeds=SEEDS, wall=time.perf_counter() - t0, load_before=load,
         load_after=os.getloadavg(), published=PUBLISHED,
         gks_portfolio=dict(m=1000, factors=21, cases=GKS_CASES, p="0.01 (1 + sin(16 pi k / 1000))",
                            e="1 + 99 (k - 1) / 999", types="10 consecutive obligors; industry t // 10, region t % 10"),
         gl_portfolio=dict(m=1000, d=10, p="0.01 (1 + sin(16 pi k / m))", e="ceil(5 k / m)^2",
                           A="iid U(0, 1 / sqrt(d)), seed 0 (GL give no seed)"),
         bjz_portfolio=dict(n=250, rho=0.25, sd_eta=3.0, threshold="0.5 sqrt(n)"))


if __name__ == "__main__":
    main()
