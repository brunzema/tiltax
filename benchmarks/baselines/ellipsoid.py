"""P(Q <= r^2) for quadratic forms in normal variables: EllipsoidTruncatedMVN against the methods it cites.

    uv run --with gx2 python -m benchmarks.baselines.ellipsoid cpu    # accuracy (any CPU)
    JAX_PLATFORMS=cpu uv run --with gx2 --with mpmath python -m benchmarks.baselines.ellipsoid cpu-ryzen  # CPU times
    JAX_PLATFORMS=cuda uv run --with mpmath python -m benchmarks.baselines.ellipsoid gpu   # GPU accuracy and times
    ... ellipsoid <part> twist-numpy sampling ...   # only these ("sampling", "batch", "paper" for those parts), merged

All parts write benchmarks/results/ellipsoid_baselines.json, each replacing its own records (the parts run on
different machines; the CPU times are from an otherwise idle machine, part "cpu-ryzen"). mpmath (for the references)
comes with the "related" dependency group; gx2 is optional (not a dependency of the project).

The quantity is P = P((X - c)^T A (X - c) <= r^2) for X ~ N(loc, cov), equivalently P(Q <= x), x = r^2, for the
weighted sum of noncentral chi-squares Q = sum_i lam_i (Z_i + delta_i)^2, Z ~ N(0, I). Each problem is given by
(lam, delta, x) and posed as an ellipsoid by a random rotation U: cov = I, c = 0, A = U diag(lam) U^T, loc = U delta
(the "general" problems instead have a random correlated cov, A, loc and c). Every method starts from
(loc, cov, c, A, r); its time per estimate includes the reduction to (lam, delta) (Cholesky and eigh, in NumPy for the
NumPy and SciPy methods and in JAX for the JAX ones) and is the median of five calls after a warm-up call
(benchmarks.common.median_time).

Problem families (`problems`): (a) balls around the mean (lam = 1, delta = 0; P is a central chi-square CDF),
d = 2..100, P = 1e-1..1e-100; (a') balls off the mean (equal weights, |delta| = 1 and 5; noncentral chi-square);
(b) geometric eigenvalue decay lam_i = kappa^(-(i-1)/(d-1)), kappa = 1e2, 1e4, 1e6, centred (delta = 0) and noncentral
(delta_i = 1, the setting of Ben Issaid et al.'s experiments), P = 1e-2..1e-50; (c) moderate probabilities P = 0.1,
0.5, 0.9 (two geometric problems and a general correlated ellipsoid in d = 30).

Estimates of P (`jobs`): tiltax with the walk (QMC, the default, and iid points; method "tiltax"), with the plain
exponential twist as its proposal ("tiltax-twist", proposal="twist", QMC) and with proposal="auto" ("tiltax-auto", the
library's default, which picks one of the two by their bounds); Ben Issaid, Alouini & Tempone's importance sampler
(issaid.py) and the exponential twist of Q (Glasserman, Heidelberger & Shahabuddin 2000, twist.py), both in NumPy and
JAX; naive Monte Carlo; all with the same number n of points per estimate. Imhof's integral (scipy quad, with the
default tolerances of R CompQuadForm::imhof and with tight ones); Davies' algorithm (his C code qfc.c, downloaded from
the author's page and compiled into a shared library at first use, see `davies_library`; acc 1e-4 as in
CompQuadForm::davies and a tight 1e-10); Ruben's series (beta = lam_min as in CompQuadForm::farebrother, at most 1e5
terms); gx2.cdf (if installed); SciPy's chi2 / ncx2 for equal weights. Exact sampling (`run_sampling`, kind
"sampling"): tiltax's `sample` (walk, twist and auto) against rejection from the twisted normal with the Chernoff
bound, acceptance rates (P / bound) and times per draw. Batches (`run_batch`): 1000 (GPU) or 200 (CPU) balls in
d = 10 under jit(vmap). The setting of Fig. 1 of Ben Issaid et al. (`run_paper_setting`, kind "paper") checks the
implementation of their estimator.

References (`reference`): central equal weights: the regularized incomplete gamma function in mpmath (50 digits).
Otherwise Ruben's series of chi-square CDFs with beta = lam_min, whose terms are all positive: in mpmath (40 digits) if
it needs at most 1500 terms, otherwise in float64 with a truncation bound below 1e-14 of P (both agree to ~1e-14 where
both are computed); where it needs more than 1e5 terms (kappa = 1e6 at moderate P) Imhof's integral with tight
tolerances (P >= 1e-5 there, so its absolute error of ~1e-14 is a relative ~1e-9). Each problem's reference, its method
and a cross-check against an independent evaluation are in meta[part]["references"].
"""

import ctypes
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import tarfile
import time
import urllib.request
import warnings
from dataclasses import dataclass
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import mpmath
import numpy as np
import scipy.special as sp
import scipy.stats as st
from scipy import integrate
from scipy.linalg import solve_triangular
from scipy.optimize import brentq

from benchmarks.baselines import issaid, twist
from benchmarks.common import RESULTS, environment, median_time
from tiltax import EllipsoidTruncatedMVN

NAME = "ellipsoid_baselines"
BUDGETS = [10_000, 100_000]  # points per estimate, the same for every Monte Carlo method
SEEDS = 10
EPS = float(np.finfo(float).eps)
IMHOF_DEFAULT = dict(epsabs=1e-6, epsrel=1e-6, limit=10_000)  # R CompQuadForm::imhof
IMHOF_TIGHT = dict(epsabs=1e-14, epsrel=1e-12, limit=10_000)
DAVIES_DEFAULT = dict(acc=1e-4, lim=10_000)  # R CompQuadForm::davies
DAVIES_TIGHT = dict(acc=1e-10, lim=1_000_000)
RUBEN = dict(eps=1e-10, max_terms=100_000)  # relative truncation bound; maxit of CompQuadForm::farebrother
SAMPLES = 10_000  # exact draws per call in the sampling comparison
DAVIES_URL = "https://www.robertnz.net/ftp/qf.tar.gz"
DAVIES_SHA256 = "088324ce4c6286efa9629838d0402f8f61e7446d15e9e4a85fec35402c60e264"
DAVIES_DIR = Path(os.environ.get("TILTAX_DAVIES_DIR", Path.home() / ".cache" / "tiltax-benchmarks" / "davies"))
try:  # gx2 (Das & Geisler) is not a dependency of the project: uv run --with gx2 ...
    import gx2 as GX2
except ImportError:
    GX2 = None


# ---------------------------------------------------------------------------------------------------- problems


@dataclass
class Problem:
    family: str
    d: int
    kappa: float
    offset: float  # |delta| for the balls, delta_i for the geometric family
    p_target: float
    lam: np.ndarray
    delta: np.ndarray
    x: float = math.nan
    loc: np.ndarray = None
    cov: np.ndarray = None
    center: np.ndarray = None
    A: np.ndarray = None

    def key(self):
        return dict(family=self.family, d=self.d, kappa=self.kappa, offset=self.offset, p_target=self.p_target)


def _rotation(d, rng):
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    return q * np.sign(np.diag(r))


def _pose(prob, rng):
    """cov = I, c = 0, A = U diag(lam) U^T, loc = U delta for a random rotation U."""
    U = _rotation(prob.d, rng)
    A = (U * prob.lam) @ U.T
    prob.loc, prob.cov, prob.center, prob.A = U @ prob.delta, np.eye(prob.d), np.zeros(prob.d), 0.5 * (A + A.T)


def _general(d, rng):
    B, C = rng.standard_normal((d, d)), rng.standard_normal((d, d))
    cov, A = B @ B.T / d + 0.5 * np.eye(d), C @ C.T / d + 0.2 * np.eye(d)
    loc, center = 0.3 * rng.standard_normal(d), 0.3 * rng.standard_normal(d)
    return loc, cov, center, A


def problems():
    rng = np.random.default_rng(2021)
    out = []
    for d in [2, 5, 10, 20, 50, 100]:
        for p in [1e-1, 1e-3, 1e-10, 1e-30, 1e-100]:
            out.append(Problem("ball", d, 1.0, 0.0, p, np.ones(d), np.zeros(d)))
    for d in [5, 20]:
        for s in [1.0, 5.0]:
            u = rng.standard_normal(d)
            for p in [1e-1, 1e-5, 1e-20, 1e-50]:
                out.append(Problem("ball-offset", d, 1.0, s, p, np.ones(d), s * u / np.linalg.norm(u)))
    for d in [10, 50]:
        for kappa in [1e2, 1e4, 1e6]:
            for off in [0.0, 1.0]:
                for p in [1e-2, 1e-5, 1e-20, 1e-50]:
                    lam = kappa ** (-np.arange(d) / (d - 1))
                    out.append(Problem("geometric", d, kappa, off, p, lam, np.full(d, off)))
    moderate = [(5, 10.0, np.full(5, 0.5)), (20, 1e3, rng.standard_normal(20))]
    for d, kappa, delta in moderate:
        for p in [0.1, 0.5, 0.9]:
            out.append(Problem("moderate", d, kappa, float(np.linalg.norm(delta)), p,
                               kappa ** (-np.arange(d) / (d - 1)), delta))
    general = _general(30, rng)
    lam, delta = reduce(*general)
    for p in [0.1, 0.5, 0.9]:
        prob = Problem("general", 30, float(lam.max() / lam.min()), float(np.linalg.norm(delta)), p, lam, delta)
        prob.loc, prob.cov, prob.center, prob.A = general
        out.append(prob)
    for prob in out:
        if prob.loc is None:
            _pose(prob, rng)
        prob.x = solve_threshold(prob.lam, prob.delta, prob.p_target, central=prob.family == "ball")
    return out


def reduce(loc, cov, center, A):
    """(lam, delta) with (X - c)^T A (X - c) = sum_i lam_i Y_i^2, Y ~ N(delta, I); zero eigenvalues dropped."""
    R = np.linalg.cholesky(cov)
    M = R.T @ A @ R
    lam, V = np.linalg.eigh(0.5 * (M + M.T))
    delta = V.T @ solve_triangular(R, loc - center, lower=True)
    keep = lam > 16 * len(lam) * EPS * lam[-1]
    return lam[keep], delta[keep]


def reduce_map(loc, cov, center, A):
    """(lam, delta, R V) with X - c = R V Y; all coordinates, eigenvalues clipped at 0 (zero ones are free)."""
    R = np.linalg.cholesky(cov)
    M = R.T @ A @ R
    lam, V = np.linalg.eigh(0.5 * (M + M.T))
    lam = np.where(lam > 16 * len(lam) * EPS * lam[-1], lam, 0.0)
    return lam, V.T @ solve_triangular(R, loc - center, lower=True), R @ V


@jax.jit
def reduce_jax(loc, cov, center, A):
    """As `reduce_map`, in JAX; eigenvalues are not clipped (the JAX estimators mask small ones)."""
    R = jnp.linalg.cholesky(cov)
    M = R.T @ A @ R
    lam, V = jnp.linalg.eigh(0.5 * (M + M.T))
    return lam, V.T @ jax.scipy.linalg.solve_triangular(R, loc - center, lower=True), R @ V


# ---------------------------------------------------------------------------------------------------- classical methods


def log_gammainc_lower(a, y):
    """log P(a, y) (the regularized lower incomplete gamma function), with relative accuracy where it underflows."""
    a, y = np.broadcast_arrays(np.asarray(a, float), np.asarray(y, float))
    shape, a, y = a.shape, a.ravel(), y.ravel()
    with np.errstate(divide="ignore"):
        out = np.log(sp.gammainc(a, y))
    small = ~(out > -600.0)  # there y << a, and the series below converges fast
    if small.any():
        aa, yy = a[small], y[small]
        terms = np.cumsum(np.log(yy[:, None]) - np.log(aa[:, None] + np.arange(1, 400)), axis=1)
        out[small] = aa * np.log(yy) - yy - sp.gammaln(aa + 1) + np.log1p(np.sum(np.exp(terms), axis=1))
    return out.reshape(shape)


def _ruben_h(gam, nc2, j):
    # h_j = j g_j, log A(u) = c0 + sum_j g_j u^j: h_j = sum_i gam_i^j / 2 + j sum_i nc2_i (1 - gam_i) gam_i^(j-1) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        pw = np.exp(np.outer(j - 1, np.log(gam)))
    pw[:, gam == 0] = (j == 1)[:, None]
    return 0.5 * (pw @ gam) + 0.5 * j * (pw @ (nc2 * (1 - gam)))


def ruben_log_cdf(lam, delta, x, eps=1e-10, max_terms=100_000):
    """log P(Q <= x) by Ruben's (1962) series P = sum_k a_k P(chi2_{d+2k} <= x / beta) with beta = min(lam).

    With beta <= min(lam) the a_k are nonnegative and sum to one (the coefficients of
    A(u) = prod_i (beta / lam_i)^(1/2) (1 - gam_i u)^(-1/2) exp(-|delta|^2 / 2 + sum_i delta_i^2 (1 - gam_i) u /
    (2 (1 - gam_i u))), gam_i = 1 - beta / lam_i, computed by the power-series recursion a_k = sum_j h_j a_{k-j} / k).
    The terms after K are at most (1 - sum_{k<K} a_k) P(chi2_{d+2K} <= x / beta), which stops the sum at a relative
    bound eps. Returns (log P, number of terms, log of the relative truncation bound, converged).
    """
    lam, delta = np.asarray(lam, float), np.asarray(delta, float)
    d, beta = len(lam), float(lam.min())
    gam, nc2 = 1.0 - beta / lam, delta**2
    c0 = 0.5 * np.sum(np.log(beta / lam)) - 0.5 * nc2.sum()
    y = x / (2.0 * beta)
    b, h = np.zeros(max_terms + 1), np.zeros(max_terms + 1)  # b_k = a_k / exp(c0 + log_scale)
    b[0], log_scale, logs = 1.0, 0.0, []
    start, block = 0, 32
    while start < max_terms:
        stop = min(start + block, max_terms)
        j = np.arange(max(start, 1), stop + 1)
        h[j] = _ruben_h(gam, nc2, j.astype(float))
        for k in range(max(start, 1), stop):
            b[k] = np.dot(h[1 : k + 1], b[k - 1 :: -1]) / k
        top = b[:stop].max()
        if top > 1e250:
            b[:stop] /= top
            log_scale += math.log(top)
            logs = [v - math.log(top) for v in logs]
        with np.errstate(divide="ignore"):
            logs.append(np.log(b[start:stop]) + log_gammainc_lower(0.5 * d + np.arange(start, stop), y))
        allv = np.concatenate(logs)
        m = allv.max()
        log_p = c0 + log_scale + m + math.log(np.sum(np.exp(allv - m)))
        log_a = c0 + log_scale + math.log(np.sum(b[:stop]))  # log sum_{k<stop} a_k
        tail = max(-math.expm1(min(log_a, 0.0)), 0.0) + stop * EPS
        log_rel_bound = math.log(tail) + float(log_gammainc_lower(0.5 * d + stop, y)) - log_p
        if log_rel_bound < math.log(eps):
            return log_p, stop, log_rel_bound, True
        start, block = stop, min(2 * block, 4096)
    return log_p, max_terms, log_rel_bound, False


def ruben_log_cdf_mp(lam, delta, x, terms, dps=40):
    """Ruben's series as in `ruben_log_cdf` with `terms` terms, in mpmath: (log P, relative truncation bound)."""
    with mpmath.workdps(dps):
        lam, delta = [mpmath.mpf(float(v)) for v in lam], [mpmath.mpf(float(v)) for v in delta]
        d, beta = len(lam), min(lam)
        gam, nc2 = [1 - beta / v for v in lam], [v * v for v in delta]
        c0 = mpmath.fsum(mpmath.log(beta / v) for v in lam) / 2 - mpmath.fsum(nc2) / 2
        y = mpmath.mpf(float(x)) / (2 * beta)
        pw = [mpmath.mpf(1)] * d  # gam_i^(j-1)
        h = [mpmath.mpf(0)]
        for j in range(1, terms + 1):
            h.append(mpmath.fsum(g * p for g, p in zip(gam, pw)) / 2
                     + j * mpmath.fsum(n * (1 - g) * p for g, n, p in zip(gam, nc2, pw)) / 2)
            pw = [p * g for g, p in zip(gam, pw)]
        b = [mpmath.mpf(1)]
        for k in range(1, terms):
            b.append(mpmath.fdot(h[1 : k + 1], b[::-1]) / k)
        cdf = lambda k: mpmath.gammainc(mpmath.mpf(d) / 2 + k, 0, y, regularized=True)
        s = mpmath.fsum(bk * cdf(k) for k, bk in enumerate(b))
        tail = (1 - mpmath.exp(c0) * mpmath.fsum(b)) * cdf(terms)
        return float(c0 + mpmath.log(s)), float(abs(tail) / (mpmath.exp(c0) * s))


def imhof_cdf(lam, delta, x, epsabs, epsrel, limit):
    """P(Q <= x) by Imhof's (1961) integral, 1/2 - (1/pi) int_0^inf sin(theta(u)) / (u rho(u)) du, by scipy's quad
    (QUADPACK qagi, as R's integrate in CompQuadForm::imhof). Returns (P, quad's absolute error estimate / pi)."""
    lam, delta, nc2 = np.asarray(lam), np.asarray(delta), np.asarray(delta) ** 2

    def f(u):
        lu = lam * u
        q = 1.0 + lu * lu
        theta = 0.5 * np.sum(np.arctan(lu) + nc2 * lu / q) - 0.5 * x * u
        log_rho = 0.25 * np.sum(np.log(q)) + 0.5 * np.sum(nc2 * lu * lu / q)
        return math.sin(theta) / u * math.exp(-log_rho)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", integrate.IntegrationWarning)
        val, err = integrate.quad(f, 0, np.inf, epsabs=epsabs, epsrel=epsrel, limit=limit)
    return 0.5 - val / math.pi, err / math.pi


def davies_library():
    """Davies' (1980) algorithm AS 155, his C translation qfc.c, compiled into a shared library on first use.

    The archive is downloaded from the author's page (checked against its SHA-256) into TILTAX_DAVIES_DIR (default
    ~/.cache/tiltax-benchmarks/davies); the code is not part of this repository. Two lines are changed for a library
    build: the include of malloc.h (not on macOS; stdlib.h has malloc) and the demo main(), made static. Returns the
    loaded library, or None with a reason.
    """
    lib_path = DAVIES_DIR / "libqfc.so"
    try:
        if not lib_path.exists():
            DAVIES_DIR.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(DAVIES_URL, timeout=60) as r:
                data = r.read()
            if hashlib.sha256(data).hexdigest() != DAVIES_SHA256:
                return None, f"{DAVIES_URL} does not match its recorded SHA-256"
            with tarfile.open(fileobj=io.BytesIO(data)) as tar:
                src = tar.extractfile("qfc.c").read().decode("latin-1")
            src = src.replace("#include <malloc.h>", "").replace("void main(void)", "static void qfc_demo_main(void)")
            (DAVIES_DIR / "qfc.c").write_text(src)
            subprocess.run([os.environ.get("CC", "cc"), "-O2", "-shared", "-fPIC", "-o", str(lib_path),
                            str(DAVIES_DIR / "qfc.c"), "-lm"], check=True, capture_output=True)
        lib = ctypes.CDLL(str(lib_path))
    except (OSError, subprocess.CalledProcessError) as e:
        return None, f"Davies' qfc.c unavailable: {e}"
    dp, ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
    lib.qf.restype = ctypes.c_double
    lib.qf.argtypes = [dp, dp, ip, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_double, dp,
                       ip]
    # The first case of Davies' own test file qf.dat / qfc.txt: 6 chi2_1 + 3 chi2_1 + chi2_1 <= 1 is 0.054213.
    p = _davies(lib, np.array([6.0, 3.0, 1.0]), np.zeros(3), 1.0, 1e-4, 1000)[0]
    if abs(p - 0.054213) > 1e-6:
        return None, f"Davies' qfc.c fails its own test case ({p} instead of 0.054213)"
    return lib, None


def _davies(lib, lam, nc2, x, acc, lim):
    r = len(lam)
    lb, nc = np.ascontiguousarray(lam, float), np.ascontiguousarray(nc2, float)
    df = np.ones(r, dtype=np.intc)
    trace, fault = np.zeros(7), ctypes.c_int(0)
    dp, ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
    p = lib.qf(lb.ctypes.data_as(dp), nc.ctypes.data_as(dp), df.ctypes.data_as(ip), r, 0.0, float(x), int(lim),
               float(acc), trace.ctypes.data_as(dp), ctypes.byref(fault))
    return p, fault.value, trace


# ---------------------------------------------------------------------------------------------------- references


def quick_log_cdf(lam, delta, x):
    """log P(Q <= x) to ~1e-8, for choosing thresholds: Ruben's series, or Imhof's integral where it is too long."""
    log_p, _, _, ok = ruben_log_cdf(lam, delta, x, eps=1e-8, max_terms=20_000)
    if ok:
        return log_p
    p = imhof_cdf(lam, delta, x, **IMHOF_TIGHT)[0]
    return math.log(p) if p > 0 else -np.inf


def solve_threshold(lam, delta, p, central=False):
    """x with P(Q <= x) = p (to a relative 1e-6 in x; the reference is then computed at this x)."""
    if central:  # lam = 1, delta = 0
        f = lambda lx: st.chi2.logcdf(math.exp(lx), len(lam)) - math.log(p)
    else:
        f = lambda lx: quick_log_cdf(lam, delta, math.exp(lx)) - math.log(p)
    hi = math.log(10 * np.sum(lam * (1 + delta**2)) + 10)
    return math.exp(brentq(f, -740.0, hi, xtol=1e-6))


def reference(prob):
    """(log P, how it was computed, a cross-check: the relative difference to an independent evaluation or None)."""
    lam, delta, x, d = prob.lam, prob.delta, prob.x, prob.d
    if prob.family == "ball":
        with mpmath.workdps(50):
            log_p = float(mpmath.log(mpmath.gammainc(mpmath.mpf(d) / 2, 0, mpmath.mpf(x) / 2, regularized=True)))
        check = abs(math.expm1(ruben_log_cdf(lam, delta, x, eps=1e-14)[0] - log_p))
        return log_p, "mpmath regularized incomplete gamma P(d/2, x/2), 50 digits", check, "ruben-float64"
    log_p, terms, _, ok = ruben_log_cdf(lam, delta, x, eps=1e-14, max_terms=100_000)
    if ok and terms <= 1500:
        n_mp = terms + 32
        log_mp, bound = ruben_log_cdf_mp(lam, delta, x, n_mp)
        while bound > 1e-17 and n_mp < 3000:
            n_mp = int(1.5 * n_mp)
            log_mp, bound = ruben_log_cdf_mp(lam, delta, x, n_mp)
        return log_mp, "Ruben series (beta = min lam), mpmath, 40 digits", abs(math.expm1(log_p - log_mp)), \
            "ruben-float64"
    if ok:
        p_imhof = imhof_cdf(lam, delta, x, **IMHOF_TIGHT)[0] if log_p > math.log(1e-6) else None
        check = abs(p_imhof / math.exp(log_p) - 1) if p_imhof is not None else None
        return log_p, f"Ruben series (beta = min lam), float64, {terms} terms, truncation < 1e-14", check, "imhof-tight"
    p = imhof_cdf(lam, delta, x, **IMHOF_TIGHT)[0]
    lib, _ = davies_library()
    check = abs(_davies(lib, lam, delta**2, x, **DAVIES_TIGHT)[0] / p - 1) if lib is not None else None
    return math.log(p), "Imhof integral, scipy quad, epsabs 1e-14, epsrel 1e-12", check, "davies-tight"


# ---------------------------------------------------------------------------------------------------- methods


def _log(p):
    return math.log(p) if p > 0 else -math.inf


# tiltax's proposals by method name: "tiltax" (and "tiltax-iid") is the walk, as in the runs before the twist was a
# proposal of the library
PROPOSALS = {"tiltax": "walk", "tiltax-iid": "walk", "tiltax-twist": "twist", "tiltax-auto": "auto"}


def tiltax_estimate(prob, n, seed, qmc=True, dtype=jnp.float64, proposal="walk"):
    loc, cov, center, A, radius = (jnp.asarray(a, dtype) for a in (prob.loc, prob.cov, prob.center, prob.A,
                                                                    math.sqrt(prob.x)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a setup that did not converge is recorded instead
        t = EllipsoidTruncatedMVN.create(loc, cov, center, radius, A=A, pilot=0, proposal=proposal)
    log_p, rel = t.log_normalizer(jax.random.key(seed), n, qmc=qmc)
    return dict(log_p=log_p, reported=rel, converged=t.converged, radial_tilt=t.radial_tilt, log_bound=t.log_bound,
                proposal=t.proposal)


def issaid_numpy(prob, n, seed):
    lam, delta = reduce(prob.loc, prob.cov, prob.center, prob.A)
    log_p, rel = issaid.estimate_numpy(lam, delta, prob.x, n, np.random.default_rng(seed))
    return dict(log_p=log_p, reported=rel)


def issaid_jax(prob, n, seed, dtype=jnp.float64):
    lam, delta, _ = reduce_jax(*(jnp.asarray(a, dtype) for a in (prob.loc, prob.cov, prob.center, prob.A)))
    log_p, rel = issaid.estimate_jax(jax.random.key(seed), lam, delta, jnp.asarray(prob.x, dtype), n)
    return dict(log_p=log_p, reported=rel)


def twist_numpy(prob, n, seed):
    lam, delta, _ = reduce_map(prob.loc, prob.cov, prob.center, prob.A)
    log_p, rel, theta = twist.estimate_numpy(lam, delta, prob.x, n, np.random.default_rng(seed))
    return dict(log_p=log_p, reported=rel, theta=theta)


def twist_jax(prob, n, seed, dtype=jnp.float64):
    lam, delta, _ = reduce_jax(*(jnp.asarray(a, dtype) for a in (prob.loc, prob.cov, prob.center, prob.A)))
    lam = jnp.where(lam > 16 * prob.d * jnp.finfo(dtype).eps * lam[-1], lam, 0.0)
    log_p, rel = twist.estimate_jax(jax.random.key(seed), lam, delta, jnp.asarray(prob.x, dtype), n)
    return dict(log_p=log_p, reported=rel)


def gx2_cdf(prob):
    """gx2.cdf with its defaults (method='auto'); entries below ~1e-308 come back as log10 values."""
    lam, delta = reduce(prob.loc, prob.cov, prob.center, prob.A)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        v = float(np.asarray(GX2.cdf(prob.x, lam, np.ones(len(lam)), delta**2, 0.0, 0.0)).ravel()[0])
    return dict(log_p=v * math.log(10) if v < 0 else _log(v))


def naive_mc(prob, n, seed):
    rng = np.random.default_rng(seed)
    X = prob.loc + rng.standard_normal((n, prob.d)) @ np.linalg.cholesky(prob.cov).T
    D = X - prob.center
    hits = int(np.sum(np.sum((D @ prob.A) * D, axis=1) <= prob.x))
    p = hits / n
    return dict(log_p=_log(p), reported=math.sqrt((1 - p) / (n * p)) if hits else math.nan, hits=hits)


def imhof(prob, tight):
    lam, delta = reduce(prob.loc, prob.cov, prob.center, prob.A)
    p, err = imhof_cdf(lam, delta, prob.x, **(IMHOF_TIGHT if tight else IMHOF_DEFAULT))
    return dict(p=p, log_p=_log(p), abserr=err)


def davies(prob, lib, tight):
    lam, delta = reduce(prob.loc, prob.cov, prob.center, prob.A)
    p, fault, trace = _davies(lib, lam, delta**2, prob.x, **(DAVIES_TIGHT if tight else DAVIES_DEFAULT))
    return dict(p=p, log_p=_log(p), ifault=fault, terms=int(trace[1]))


def ruben(prob):
    lam, delta = reduce(prob.loc, prob.cov, prob.center, prob.A)
    log_p, terms, log_bound, ok = ruben_log_cdf(lam, delta, prob.x, **RUBEN)
    return dict(log_p=log_p, terms=terms, rel_bound=math.exp(log_bound), converged=ok)


def scipy_chi2(prob):
    """chi2.logcdf / ncx2.logcdf of x / lam for equal weights (None otherwise)."""
    lam, delta = reduce(prob.loc, prob.cov, prob.center, prob.A)
    if lam.max() > lam.min() * (1 + 1e-8):
        return None
    nc = float(np.sum(delta**2))
    y = prob.x / float(lam.mean())
    log_p = st.chi2.logcdf(y, len(lam)) if nc == 0 else st.ncx2.logcdf(y, len(lam), nc)
    return dict(log_p=float(log_p))


# ---------------------------------------------------------------------------------------------------- runner


def _finite(v):
    v = float(v)
    return v if math.isfinite(v) else None


def _rel_err(out, log_ref):
    """|P-hat / P - 1|: 1 for an estimate of 0, larger for a negative one (Imhof), None for NaN."""
    if "p" in out and out["p"] < 0:
        return 1.0 + math.exp(min(math.log(-out["p"]) - log_ref, 690.0))
    lp = float(out["log_p"])
    if math.isnan(lp):
        return None
    return 1.0 if lp == -math.inf else abs(math.expm1(lp - log_ref))


def _clean(out):
    res = {}
    for k, v in out.items():
        v = np.asarray(v).item() if isinstance(v, jax.Array | np.ndarray | np.generic) else v
        res[k] = _finite(v) if isinstance(v, float) else v
    return res


def measure(prob, ref, method, f, seeds, **fields):
    """One record: the estimate for each seed, relative errors, and the median time of one estimate (seed 0)."""
    errs, outs = [], []
    for seed in range(seeds):
        try:
            out = jax.block_until_ready(f(seed))
        except Exception as e:  # e.g. float32 underflow of tiny radii
            return dict(prob.key(), kind="single", method=method, **fields, status="failed",
                        error=f"{type(e).__name__}: {e}"[:300])
        outs.append(_clean(out))
        errs.append(_rel_err(out, ref["log_p"]))
    time_s = median_time(lambda: f(0))
    rec = dict(prob.key(), kind="single", method=method, **fields, x=prob.x, log_p_ref=ref["log_p"], time_s=time_s,
               load1=os.getloadavg()[0], seeds=seeds, rel_err=errs, median_rel_err=_median(errs),
               log_p=[o.get("log_p") for o in outs])
    if "reported" in outs[0]:
        rep = [o["reported"] for o in outs]
        rec.update(reported=rep, median_reported=_median(rep),
                   within_2_reported=float(np.mean([e is not None and r is not None and e <= 2 * r
                                                    for e, r in zip(errs, rep)])))
    rec["status"] = "ok" if all(e is not None for e in errs) else "nan"
    for k in outs[0]:
        if k not in ("log_p", "reported"):
            values = [o[k] for o in outs]
            rec[k] = values[0] if all(v == values[0] for v in values) else values  # one value if seed-independent
    return rec


def _median(v):
    v = [e for e in v if e is not None]
    return float(np.median(v)) if v else None


def jobs(prob, device, lib):
    """(method, function of the seed, seeds, record fields) for every estimate of P on this device."""
    out = []
    if device == "cpu":
        cpu = dict(device="cpu", dtype="float64")
        for n in BUDGETS:
            out += [("tiltax", lambda s, n=n: tiltax_estimate(prob, n, s), SEEDS, dict(cpu, n=n)),
                    ("tiltax-iid", lambda s, n=n: tiltax_estimate(prob, n, s, qmc=False), SEEDS, dict(cpu, n=n)),
                    ("tiltax-twist", lambda s, n=n: tiltax_estimate(prob, n, s, proposal="twist"), SEEDS,
                     dict(cpu, n=n)),
                    ("tiltax-auto", lambda s, n=n: tiltax_estimate(prob, n, s, proposal="auto"), SEEDS,
                     dict(cpu, n=n)),
                    ("issaid-numpy", lambda s, n=n: issaid_numpy(prob, n, s), SEEDS, dict(cpu, n=n)),
                    ("issaid-jax", lambda s, n=n: issaid_jax(prob, n, s), SEEDS, dict(cpu, n=n)),
                    ("twist-numpy", lambda s, n=n: twist_numpy(prob, n, s), SEEDS, dict(cpu, n=n)),
                    ("twist-jax", lambda s, n=n: twist_jax(prob, n, s), SEEDS, dict(cpu, n=n)),
                    ("naive-mc", lambda s, n=n: naive_mc(prob, n, s), SEEDS, dict(cpu, n=n))]
        out += [("imhof", lambda s: imhof(prob, False), 1, cpu), ("imhof-tight", lambda s: imhof(prob, True), 1, cpu)]
        if lib is not None:
            out += [("davies", lambda s: davies(prob, lib, False), 1, cpu),
                    ("davies-tight", lambda s: davies(prob, lib, True), 1, cpu)]
        out.append(("ruben", lambda s: ruben(prob), 1, cpu))
        if GX2 is not None:
            out.append(("gx2", lambda s: gx2_cdf(prob), 1, cpu))
        if scipy_chi2(prob) is not None:
            out.append(("scipy", lambda s: scipy_chi2(prob), 1, cpu))
    else:
        for dtype in [jnp.float64, jnp.float32]:
            gpu = dict(device="gpu", dtype=jnp.dtype(dtype).name)
            for n in BUDGETS:
                out += [("tiltax", lambda s, n=n, t=dtype: tiltax_estimate(prob, n, s, dtype=t), SEEDS, dict(gpu, n=n)),
                        ("tiltax-twist", lambda s, n=n, t=dtype: tiltax_estimate(prob, n, s, dtype=t, proposal="twist"),
                         SEEDS, dict(gpu, n=n)),
                        ("tiltax-auto", lambda s, n=n, t=dtype: tiltax_estimate(prob, n, s, dtype=t, proposal="auto"),
                         SEEDS, dict(gpu, n=n)),
                        ("issaid-jax", lambda s, n=n, t=dtype: issaid_jax(prob, n, s, t), SEEDS, dict(gpu, n=n)),
                        ("twist-jax", lambda s, n=n, t=dtype: twist_jax(prob, n, s, t), SEEDS, dict(gpu, n=n))]
    return out


def run_problem(prob, ref, device, lib, wanted=None):
    return [measure(prob, ref, method, f, seeds, **fields) for method, f, seeds, fields in jobs(prob, device, lib)
            if wanted is None or method in wanted]


# ---------------------------------------------------------------------------------------------------- sampling


def tiltax_sampler(prob, dtype, proposal="walk"):
    loc, cov, center, A, radius = (jnp.asarray(a, dtype) for a in (prob.loc, prob.cov, prob.center, prob.A,
                                                                    math.sqrt(prob.x)))

    def setup():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            # with the default pilot, which sizes the rounds
            return EllipsoidTruncatedMVN.create(loc, cov, center, radius, A=A, proposal=proposal)

    def draw(t, key):
        x, info = t.sample(key, SAMPLES, return_info=True)
        return x, info["num_accepted"], info["acceptance_rate"], info["bound_violations"]

    return setup, draw


def twist_sampler(prob, backend, dtype=jnp.float64):
    if backend == "numpy":
        def setup():
            return reduce_map(prob.loc, prob.cov, prob.center, prob.A)

        def draw(red, seed):
            x, proposed, accepted = twist.sample_numpy(*red[:2], prob.x, red[2], prob.center, SAMPLES,
                                                       np.random.default_rng(seed))
            return x, len(x), accepted / proposed, 0
    else:
        def setup():
            lam, delta, to_x = reduce_jax(*(jnp.asarray(a, dtype) for a in (prob.loc, prob.cov, prob.center, prob.A)))
            return jnp.where(lam > 16 * prob.d * jnp.finfo(dtype).eps * lam[-1], lam, 0.0), delta, to_x

        def draw(red, seed):
            x, proposed, accepted = twist.sample_jax(jax.random.key(seed), *red[:2], jnp.asarray(prob.x, dtype),
                                                     red[2], jnp.asarray(prob.center, dtype), SAMPLES)
            return x, SAMPLES, accepted / proposed, 0
    return setup, draw


def run_sampling(prob, ref, device):
    """Exact samples, SAMPLES per call: acceptance rates (exact, P / bound, and observed) and times per draw."""
    recs = []
    lam, delta = reduce(prob.loc, prob.cov, prob.center, prob.A)
    theta, log_b = twist.log_chernoff_bound(lam, delta, prob.x)
    samplers = [(m, lambda t=t, m=m: tiltax_sampler(prob, t, PROPOSALS[m]), jnp.dtype(t).name)
                for m in ("tiltax", "tiltax-twist", "tiltax-auto")
                for t in ([jnp.float64] if device == "cpu" else [jnp.float64, jnp.float32])]
    samplers += [("twist-numpy", lambda: twist_sampler(prob, "numpy"), "float64")] if device == "cpu" else []
    samplers += [("twist-jax", lambda t=t: twist_sampler(prob, "jax", t), jnp.dtype(t).name)
                 for t in ([jnp.float64] if device == "cpu" else [jnp.float64, jnp.float32])]
    for method, make, dtype in samplers:
        rec = dict(prob.key(), kind="sampling", method=method, device=device, dtype=dtype, m=SAMPLES, x=prob.x,
                   log_p_ref=ref["log_p"])
        try:
            setup, draw = make()
            t = setup()
            key = jax.random.key(0) if method.startswith("tiltax") else 0
            x, accepted, observed, violations = jax.block_until_ready(draw(t, key))
            setup_s = median_time(setup)
            sample_s = median_time(lambda: draw(t, key)[0])
        except Exception as e:
            recs.append(dict(rec, status="failed", error=f"{type(e).__name__}: {e}"[:300]))
            continue
        x = np.asarray(x, float)
        r = x - prob.center
        q = np.einsum("ni,ij,nj->n", r, prob.A, r)
        if method.startswith("tiltax"):
            exact, extra = math.exp(ref["log_p"] - float(t.log_bound)), dict(radial_tilt=float(t.radial_tilt),
                                                                           converged=bool(t.converged),
                                                                           proposal=t.proposal)
        else:
            exact, extra = math.exp(ref["log_p"] - log_b), dict(theta=theta)
        rec.update(status="ok", acceptance=exact, observed_acceptance=float(observed), accepted=int(accepted),
                   bound_violations=int(violations), nan_rows=int(np.isnan(x).any(axis=1).sum()),
                   outside=int(np.sum(q > prob.x * (1 + math.sqrt(float(jnp.finfo(dtype).eps))))),  # beyond rounding
                   setup_s=setup_s, sample_s=sample_s,
                   time_per_sample_s=(setup_s + sample_s) / SAMPLES, load1=os.getloadavg()[0], **extra)
        recs.append(rec)
    return recs


def run_paper_setting():
    """The setting of Fig. 1 of Ben Issaid et al. (arXiv:2009.03677v1): [A]_ij = 0.4^|i-j|, [cov]_ij = 0.8^|i-j|,
    loc = 1, N = 10, 20, 30 and gamma_0 from -20 to 10 dB, M* = 1e4: their estimator (as a check of this
    implementation), the twist and tiltax, against Ruben's series (float64, truncation below 1e-14)."""
    recs = []
    for N in [10, 20, 30]:
        i = np.arange(N)
        A, cov = 0.4 ** np.abs(i[:, None] - i), 0.8 ** np.abs(i[:, None] - i)
        lam, delta = reduce(np.ones(N), cov, np.zeros(N), A)
        for db in [-20, -10, 0, 10]:
            prob = Problem("issaid-fig1", N, float(lam.max() / lam.min()), float(np.linalg.norm(delta)), db, lam,
                           delta, 10 ** (db / 10), np.ones(N), cov, np.zeros(N), A)
            log_p, terms, _, ok = ruben_log_cdf(lam, delta, prob.x, eps=1e-14)
            assert ok, (N, db)
            ref = dict(log_p=log_p)
            for method, f in [("issaid-numpy", lambda s, prob=prob: issaid_numpy(prob, 10_000, s)),
                              ("twist-numpy", lambda s, prob=prob: twist_numpy(prob, 10_000, s)),
                              ("tiltax", lambda s, prob=prob: tiltax_estimate(prob, 10_000, s))]:
                rec = measure(prob, ref, method, f, SEEDS, n=10_000, device="cpu", dtype="float64")
                recs.append(dict(rec, kind="paper", gamma0_db=db, reference=f"Ruben series, float64, {terms} terms"))
            print(f"Fig. 1 setting N={N} {db} dB: P={math.exp(log_p):.3e}, " + ", ".join(
                f"{r['method']} {r['median_rel_err']:.1e}" for r in recs[-3:]), flush=True)
    return recs


# ---------------------------------------------------------------------------------------------------- batches


def batch_problems(K, d=10, seed=0):
    """K balls of radius r_k around points at distance s_k from the mean of N(0, I_d): P from ~1e-1 to ~1e-40."""
    rng = np.random.default_rng(seed)
    u = rng.standard_normal((K, d))
    s = rng.uniform(0.0, 3.0, K)
    loc = s[:, None] * u / np.linalg.norm(u, axis=1, keepdims=True)  # the centre is 0, so delta = loc
    radius = np.exp(rng.uniform(np.log(1e-4), np.log(2.0), K))
    log_ref = np.array([ruben_log_cdf(np.ones(d), m, r * r, eps=1e-14)[0] for m, r in zip(loc, radius)])
    return loc, radius, log_ref


def _batch_functions(d, n, dtype):
    cov, zero, lam = jnp.eye(d, dtype=dtype), jnp.zeros(d, dtype), jnp.ones(d, dtype)

    def one_tiltax(m, r, key, proposal="walk"):
        return EllipsoidTruncatedMVN.create(m, cov, zero, r, pilot=0, proposal=proposal).log_normalizer(key, n)

    def one_issaid(m, r, key):  # delta = m, the centre is 0 and cov = I
        return issaid.estimate_jax(key, lam, m, r * r, n)

    def one_twist(m, r, key):
        return twist.estimate_jax(key, lam, m, r * r, n)

    # Under vmap, "auto" chooses per problem at run time, and where a batch holds both choices both proposals run.
    tiltax = {m: jax.jit(jax.vmap(lambda m_, r, key, p=p: one_tiltax(m_, r, key, p)))
              for m, p in PROPOSALS.items() if m != "tiltax-iid"}
    return {**tiltax, "issaid-jax": jax.jit(jax.vmap(one_issaid)), "twist-jax": jax.jit(jax.vmap(one_twist))}


def run_batch(device, K, n=10_000):
    """Many problems at once: tiltax by jit(vmap(create + log_normalizer)), the others by jit(vmap(estimate))."""
    d = 10
    loc, radius, log_ref = batch_problems(K, d)
    recs = []
    for dtype in [jnp.float64, jnp.float32] if device == "gpu" else [jnp.float64]:
        m, r = jnp.asarray(loc, dtype), jnp.asarray(radius, dtype)
        keys = jax.random.split(jax.random.key(0), K)
        for method, f in _batch_functions(d, n, dtype).items():
            t0 = time.perf_counter()
            jax.block_until_ready(f(m, r, keys))
            compile_s = time.perf_counter() - t0
            est, rep = (np.asarray(v, float) for v in f(m, r, keys))
            err = np.abs(np.expm1(est - log_ref))
            err = np.where(np.isnan(err), 1.0, err)
            time_s = median_time(lambda f=f: f(m, r, keys))
            rec = dict(kind="batch", method=method, device=device, dtype=jnp.dtype(dtype).name, K=K, d=d, n=n,
                       time_s=time_s, time_per_problem_s=time_s / K, first_call_s=compile_s,
                       median_rel_err=float(np.median(err)), p90_rel_err=float(np.quantile(err, 0.9)),
                       max_rel_err=float(np.max(err)), median_reported=float(np.nanmedian(rep)),
                       within_2_reported=float(np.mean(err <= 2 * rep)),
                       log10_p_range=[float(log_ref.min() / math.log(10)), float(log_ref.max() / math.log(10))])
            print(rec, flush=True)
            recs.append(rec)
    return recs


# ---------------------------------------------------------------------------------------------------- main


def _selector(r):
    return r["kind"] if r.get("kind") in ("sampling", "batch", "paper") else r["method"]


def save(part, records, meta, replaced=None):
    """Merges this part's records into the result file (the CPU and GPU parts run on different machines): replaces the
    part's records of the methods in `replaced` (all if None)."""
    path = RESULTS / f"{NAME}.json"
    old = json.loads(path.read_text()) if path.exists() else dict(environment={}, meta={}, records=[])
    old["environment"][part] = environment()
    old["meta"][part] = {**old["meta"].get(part, {}), **meta}
    keep = [r for r in old["records"]
            if r.get("part") != part or (replaced is not None and _selector(r) not in replaced)]
    old["records"] = keep + [dict(r, part=part) for r in records]
    RESULTS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(old), indent=1, allow_nan=False))
    print(f"wrote {path}")


def _json_safe(obj):
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    return _finite(obj) if isinstance(obj, float) else obj


def _cached_references():
    """References already in the result file (any part), by problem and threshold, so that reruns skip mpmath."""
    path = RESULTS / f"{NAME}.json"
    if not path.exists():
        return {}
    meta = json.loads(path.read_text())["meta"]
    return {(r["family"], r["d"], r["kappa"], r["offset"], r["p_target"]): r
            for m in meta.values() for r in m.get("references", [])}


def main(part="cpu", *methods):
    """Runs the CPU or GPU part; with method names (and/or "sampling", "batch") only those, merged into the file."""
    device = jax.devices()[0].platform
    if part == "gpu" and device != "gpu":
        sys.exit(f"the GPU part needs a GPU; JAX uses {jax.devices()}")
    if part != "gpu" and device != "cpu":
        sys.exit(f"the CPU parts run JAX on the CPU (JAX_PLATFORMS=cpu); JAX uses {jax.devices()}")
    device = "gpu" if part == "gpu" else "cpu"
    env = environment()
    machine = f"{env['cpu']}, {env['cpu_count']} threads" + (f", {env['device']}" if part == "gpu" else "")
    wanted = set(methods) or None
    lib, why = davies_library() if device == "cpu" else (None, "CPU part only")
    notes = [why] if why else []
    if device == "cpu" and GX2 is None:
        notes.append("gx2 not installed (uv run --with gx2 ...): no gx2 records")
    print(*notes, sep="\n", flush=True)
    cache = _cached_references()
    records, refs = [], []
    t_start = time.time()
    for prob in problems():
        old = cache.get(tuple(prob.key().values()))
        if old is not None and abs(old["x"] / prob.x - 1) < 1e-12:
            log_p, how, check, check_method = old["log_p_ref"], old["reference"], old["check"], old["check_method"]
        else:
            log_p, how, check, check_method = reference(prob)
        ref = dict(log_p=log_p)
        refs.append(dict(prob.key(), x=prob.x, log_p_ref=log_p, reference=how, check=check, check_method=check_method))
        recs = run_problem(prob, ref, device, lib, wanted)
        for r in recs:
            r["reference"] = how
            if r.get("method") in PROPOSALS and r.get("log_bound") is not None:
                bounds = [b for b in np.atleast_1d(r["log_bound"]) if b is not None]
                r["acceptance"] = float(math.exp(log_p - bounds[0])) if bounds else None
        if wanted is None or "sampling" in wanted:
            recs += run_sampling(prob, ref, device)
        records += recs
        summary = ", ".join(
            f"{r['method']}{'/' + str(r['n']) if 'n' in r else ''}: "
            + (f"acc {r['acceptance']:.3f} ({r['time_per_sample_s'] * 1e6:.3g} us/draw)" if r["kind"] == "sampling"
               else f"{r.get('median_rel_err') or 0:.1e} ({r.get('time_s', math.nan) * 1e3:.3g} ms)")
            for r in recs if r.get("status") != "failed")
        print(f"[{time.time() - t_start:6.0f} s] {prob.family} d={prob.d} kappa={prob.kappa:g} off={prob.offset:g} "
              f"P={math.exp(log_p):.2e} ({how[:20]}, check {check}) | {summary}", flush=True)
    if device == "cpu" and (wanted is None or "paper" in wanted):
        records += run_paper_setting()
    if wanted is None or "batch" in wanted:
        records += run_batch(device, 1000 if device == "gpu" else 200)
    for r in records:
        r["machine"] = machine
    meta = dict(budgets=BUDGETS, seeds=SEEDS, samples=SAMPLES, imhof_default=IMHOF_DEFAULT, imhof_tight=IMHOF_TIGHT,
                davies_default=DAVIES_DEFAULT, davies_tight=DAVIES_TIGHT, ruben=RUBEN, davies=why or DAVIES_URL,
                gx2=getattr(GX2, "__version__", None), references=refs, notes=notes,
                protocol="time_s: median of five calls after a warm-up call (common.median_time), setup and reduction "
                "included; rel_err = |P-hat / P - 1| per seed; sampling: setup_s and sample_s (SAMPLES draws) "
                "timed separately, acceptance = P / bound")
    save(part, records, meta, wanted)


if __name__ == "__main__":
    main(*sys.argv[1:])
