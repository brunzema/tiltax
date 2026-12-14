"""Shared helpers for the benchmarks: test problems, timing, environment capture and result files."""

import json
import os
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import scipy.special as sp
import scipy.stats as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("TILTAX_RESULTS", ROOT / "benchmarks" / "results"))
DATA = ROOT / "benchmarks" / "data"
sys.path.insert(0, str(ROOT / "tests" / "reference"))  # the original NumPy sampler, a baseline


def orthant_problem(d, a=1.0, rho=0.5):
    """X ~ N(0, (1 - rho) I + rho 11^T) truncated to X_i >= a: Botev's equicorrelated test case."""
    return np.zeros(d), (1.0 - rho) * np.eye(d) + rho * np.ones((d, d)), np.full(d, a), np.full(d, np.inf)


def random_problem(d, rng):
    """A random correlated problem with box constraints of moderate probability."""
    A = rng.standard_normal((d, d)) / np.sqrt(d)
    cov = A @ A.T + 0.5 * np.eye(d)
    mean = 0.3 * rng.standard_normal(d)
    lower = rng.uniform(-1.0, 0.0, d)
    upper = lower + rng.uniform(1.0, 3.0, d)
    return mean, cov, lower, upper


def exact_log_prob(d, a, rho=0.5):
    # X_i = sqrt(rho) Z_0 + sqrt(1 - rho) Z_i, so P(X >= a) = E[Phi_c((a - sqrt(rho) Z_0) / sqrt(1 - rho))^d].
    z = np.linspace(-40.0, 40.0, 400_001)
    log_f = st.norm.logpdf(z) + d * sp.log_ndtr(-(a - np.sqrt(rho) * z) / np.sqrt(1.0 - rho))
    m = log_f.max()
    return m + np.log(np.trapezoid(np.exp(log_f - m), z))


def exact_t_log_prob(d, a, df, rho=0.5):
    """log P(T_i >= a for all i) for the equicorrelated multivariate t (shape (1 - rho) I + rho 11^T, df degrees of
    freedom): with T = sqrt(df) Z / R, a 2-d integral over the chi radius R and the common factor of Z."""
    import scipy.integrate as si
    from scipy.special import logsumexp

    w, gw = np.polynomial.hermite_e.hermegauss(240)
    lgw = np.log(gw / gw.sum())

    def log_inner(r):  # log P(Z_i >= a r / sqrt(df) for all i), Z equicorrelated
        z = (a * r / np.sqrt(df) - np.sqrt(rho) * w) / np.sqrt(1 - rho)
        return logsumexp(lgw + d * sp.log_ndtr(-z))

    grid = np.linspace(1e-6, np.sqrt(df) + 40.0, 4001)
    vals = np.array([st.chi.logpdf(r, df) + log_inner(r) for r in grid])
    m = vals.max()
    total = si.quad(lambda r: np.exp(st.chi.logpdf(r, df) + log_inner(r) - m), 0, np.inf, epsabs=0, epsrel=1e-11,
                    limit=1000, points=None)[0]
    return m + np.log(total)


def exact_marginal(d, a, rho=0.5):
    """Exact marginal mean, variance and CDF of X_1 on the orthant problem.

    With X_i = sqrt(rho) Z_0 + sqrt(1 - rho) Z_i, the X_i given Z_0 = z are iid N(sqrt(rho) z, 1 - rho) truncated to
    [a, inf), and Z_0 has a density proportional to phi(z) P(X_i >= a | z)^d: 1-d integrals, as in exact_log_prob.
    """
    z = np.linspace(-40.0, 40.0, 100_001)
    s, mu = np.sqrt(1.0 - rho), np.sqrt(rho) * z
    alpha = (a - mu) / s
    log_w = st.norm.logpdf(z) + d * sp.log_ndtr(-alpha)
    keep = log_w > log_w.max() - 60.0
    z, mu, alpha, log_w = z[keep], mu[keep], alpha[keep], log_w[keep]
    w = np.exp(log_w - log_w.max())
    w /= np.trapezoid(w, z)
    lam = np.exp(st.norm.logpdf(alpha) - sp.log_ndtr(-alpha))  # inverse Mills ratio
    m1, v1 = mu + s * lam, s**2 * (1.0 + alpha * lam - lam**2)
    mean = np.trapezoid(w * m1, z)
    var = np.trapezoid(w * (v1 + m1**2), z) - mean**2
    grid = np.linspace(a, a + 12.0, 4001)
    F = [np.trapezoid(w * np.clip(-np.expm1(sp.log_ndtr(-(x - mu) / s) - sp.log_ndtr(-alpha)), 0.0, 1.0), z)
         for x in grid]
    return mean, var, lambda x: np.interp(x, grid, F)


try:  # imported here, not inside block(): a lazy import would charge ~0.2 s to the first timed call
    import jax as _jax
except ImportError:
    _jax = None


def block(x):
    return _jax.block_until_ready(x) if _jax is not None else x


def timed(f):
    t0 = time.perf_counter()
    out = block(f())
    return time.perf_counter() - t0, out


def median_time(f, reps=5, slow=2.0, warmup=True):
    """Median wall time of `reps` calls after an untimed warm-up call (one timed call if it takes over `slow` s).

    The warm-up excludes compilation and first-call effects; the same protocol is used for every method, ours and the
    baselines (the R and Julia drivers implement it the same way).
    """
    if warmup:
        block(f())
    t, _ = timed(f)
    if t > slow:
        return t
    return float(np.median([t] + [timed(f)[0] for _ in range(reps - 1)]))


def gpu_energy(f, min_seconds=3.0):
    """Board energy per call of `f` on the first GPU, from NVML's cumulative energy counter (millijoules).

    Repeats `f` (after a warm-up call) for at least `min_seconds`, so the counter's update interval does not matter, and
    also measures the idle board power for as long right before. Returns joules and seconds per call, the average and
    the idle power in watts; None without an NVIDIA GPU or `nvidia-ml-py`.
    """
    try:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        energy = lambda: pynvml.nvmlDeviceGetTotalEnergyConsumption(h) / 1e3
        energy()
    except Exception:  # no GPU, no NVML, or no energy counter
        return None
    e0, t0 = energy(), time.perf_counter()
    time.sleep(min_seconds)
    idle = (energy() - e0) / (time.perf_counter() - t0)
    block(f())
    calls, e0, t0 = 0, energy(), time.perf_counter()
    while time.perf_counter() - t0 < min_seconds:
        block(f())
        calls += 1
    seconds, joules = time.perf_counter() - t0, energy() - e0
    return dict(joules=joules / calls, seconds=seconds / calls, watts=joules / seconds, idle_watts=idle, calls=calls)


def ess(chains):
    """Effective sample size of (chains, iters) draws, with Geyer's initial positive sequence (as in Stan).

    Reliable only for chains much longer than their autocorrelation time (n / tau of 20 or more): with many short
    chains the autocorrelations stay positive to the last lag, the truncation never applies and tau is overestimated.
    """
    m, n = chains.shape
    x = chains - chains.mean(axis=1, keepdims=True)
    f = np.fft.rfft(x, n=2 * n)
    acov = np.fft.irfft(f * np.conj(f))[:, :n] / n
    w = acov[:, 0].mean() * n / (n - 1)
    var_plus = w * (n - 1) / n + (chains.mean(axis=1).var(ddof=1) if m > 1 else 0.0)
    rho = 1.0 - (w - acov.mean(axis=0)) / var_plus
    rho[0] = 1.0
    total, k = 0.0, 0
    while k + 1 < n:
        pair = rho[k] + rho[k + 1]
        if pair < 0:
            break
        total += pair
        k += 2
    return m * n / max(-1.0 + 2.0 * total, 1e-12) if total > 0 else float(m * n)


def environment():
    env = dict(date=datetime.now(UTC).isoformat(timespec="seconds"),
               python=platform.python_version(), numpy=np.__version__, cpu=_cpu_name(), cpu_count=os.cpu_count())
    try:
        import jax
        import scipy

        env.update(jax=jax.__version__, scipy=scipy.__version__, device=str(jax.devices()[0].device_kind),
                   platform=jax.devices()[0].platform)
    except ImportError:
        pass
    return env


def _cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def save(name, records, **meta):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(dict(environment=environment(), meta=meta, records=records), indent=1))
    print(f"wrote {path}")


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def legacy_source(commit):
    """The `src` directory of tiltax at `commit`, for before/after benchmarks against an earlier library:
    $TILTAX_LEGACY/<commit>/src (default: tiltax-legacy in the temporary directory), extracted there from this
    repository by `git archive` unless it exists. Without the repository's history, prepare it once from a clone:

        mkdir -p /tmp/tiltax-legacy/<commit> && git archive <commit> src | tar -x -C /tmp/tiltax-legacy/<commit>
    """
    import contextlib
    import io
    import subprocess
    import tarfile
    import tempfile

    base = Path(os.environ.get("TILTAX_LEGACY", Path(tempfile.gettempdir()) / "tiltax-legacy"))
    src = base / commit / "src"
    if not (src / "tiltax").is_dir():
        base.mkdir(parents=True, exist_ok=True)
        archive = subprocess.run(["git", "-C", str(ROOT), "archive", commit, "src"], capture_output=True)
        if archive.returncode:
            raise RuntimeError(f"cannot extract tiltax at {commit} ({archive.stderr.decode().strip()}); prepare it "
                               f"with `git archive {commit} src | tar -x -C {base / commit}` from a clone")
        tmp = Path(tempfile.mkdtemp(dir=base))  # extracted aside and renamed: concurrent runs see all or nothing
        with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
            tar.extractall(tmp, filter="data")
        with contextlib.suppress(OSError):  # unless another run has extracted it in the meantime
            tmp.rename(base / commit)
    return src
