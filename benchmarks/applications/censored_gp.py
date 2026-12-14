"""Gaussian-process inference for light curves with non-detections (upper limits), as in gamma-ray astronomy.

The log-flux of an active galactic nucleus is modeled as a damped random walk (an Ornstein-Uhlenbeck Gaussian
process with mean mu, amplitude sigma and timescale tau), observed with known noise. Fermi-LAT reports a flux for a
week when the source is detected and a 95% upper limit c otherwise. The exact likelihood is

    p(data | theta) = N(y_det; mu, Sigma_dd) * P(y_cens <= c | y_det),

where the second factor is a multivariate normal probability with one dimension per upper limit (hundreds for a
faint source). tiltax estimates it with minimax tilting; common practice instead ignores the limits or substitutes
the limit (or half of it) as if it were a detection. A simulation study measures the resulting bias, and the real
light curve of the gamma-ray narrow-line Seyfert 1 PMN J0948+0022 (4FGL J0948.9+0022; 943 weeks, 487 upper limits)
shows the effect on data.

    python -m benchmarks.applications.censored_gp [--sims 60] [--part real|sims]
"""

import argparse
import json
import time

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import scipy.stats as st

from benchmarks.common import ROOT, load, save, timed
from tiltax import LinearTruncatedMVN, TruncatedMVN

DATA = ROOT / "benchmarks" / "data" / "fermi_lcr_4FGL_J0948.9+0022_weekly.json"
LOG_2PI = float(np.log(2 * np.pi))
METHODS = ["exact (tiltax)", "ignore upper limits", "limit as detection", "half limit as detection"]
ORACLE = "oracle (no censoring)"
SECONDS_PER_WEEK = 7 * 86400.0


def load_fermi(path=DATA):
    """Weekly light curve as (t [weeks], y [log10 flux or log10 limit], s [log10 noise], detected)."""
    d = json.loads(path.read_text())
    det = {t: (f, lo, hi) for (t, f), (_, lo, hi) in zip(d["flux"], d["flux_error"])}
    lims = {t: u for t, u in d["flux_upper_limits"]}
    times = sorted(set(det) | set(lims))
    y, s, is_det = [], [], []
    for t in times:
        if t in det:
            f, lo, hi = det[t]
            y.append(np.log10(f))
            s.append((np.log10(hi) - np.log10(max(lo, 1e-3 * f))) / 2)
            is_det.append(True)
        else:
            y.append(np.log10(lims[t]))
            s.append(np.nan)
            is_det.append(False)
    s = np.asarray(s)
    s[np.isnan(s)] = np.nanmedian(s)  # noise of the censored measurements: the typical detection noise
    t = (np.asarray(times) - times[0]) / SECONDS_PER_WEEK
    return t, np.asarray(y), s, np.asarray(is_det)


def drw_cov(t, log_sigma, log_tau):
    return 10.0 ** (2 * log_sigma) * jnp.exp(-jnp.abs(t[:, None] - t[None]) / 10.0**log_tau)


def gaussian_parts(theta, t, y, s, det):
    """Log density of the detections, and the conditional normal of all measurements given them.

    Works on all T epochs with masks (non-detections become independent dummies), so data sets with different
    numbers of upper limits share one compiled function.
    """
    mu, log_sigma, log_tau = theta
    Sigma = drw_cov(t, log_sigma, log_tau) + jnp.diag(s**2)
    M = det.astype(Sigma.dtype)
    S_dd = Sigma * M[:, None] * M[None] + jnp.diag(1.0 - M)
    r = (y - mu) * M
    chol = jnp.linalg.cholesky(S_dd)
    alpha = jax.scipy.linalg.cho_solve((chol, True), r)
    log_gauss = -0.5 * r @ alpha - jnp.sum(jnp.log(jnp.diag(chol))) - 0.5 * jnp.sum(M) * LOG_2PI
    S_ad = Sigma * M[None, :]
    mean = mu + S_ad @ alpha
    cov = Sigma - S_ad @ jax.scipy.linalg.cho_solve((chol, True), S_ad.T)
    return log_gauss, mean, cov


def censored_problem(theta, t, y, s, det):
    """The truncated normal of the censored measurements given the detections (detections become free dummies)."""
    log_gauss, mean, cov = gaussian_parts(theta, t, y, s, det)
    Mc = (~det).astype(cov.dtype)
    cov = cov * Mc[:, None] * Mc[None] + jnp.diag(1.0 - Mc)
    mean = jnp.where(det, 0.0, mean)
    upper = jnp.where(det, jnp.inf, y)
    return log_gauss, mean, 0.5 * (cov + cov.T), jnp.full_like(y, -jnp.inf), upper


def exact_loglik(theta, t, y, s, det, key, n_qmc):
    log_gauss, mean, cov, lower, upper = censored_problem(theta, t, y, s, det)
    log_p, rel_err = TruncatedMVN.create(mean, cov, lower, upper, pilot=0).log_normalizer(key, n_qmc)
    return log_gauss + log_p, rel_err


def substituted_loglik(theta, t, y, s, det, shift):
    """Treats each upper limit, minus `shift` dex, as a detection (shift = None ignores the limits)."""
    if shift is None:
        return gaussian_parts(theta, t, y, s, det)[0]
    y_sub = jnp.where(det, y, y - shift)
    return gaussian_parts(theta, t, y_sub, s, jnp.ones_like(det))[0]


def grid_logliks(grid, t, y, s, det, key, n_qmc=2048, batch=128, y_full=None):
    """Log-likelihoods of all methods on a grid of theta = (mu, log10 sigma, log10 tau).

    With `y_full` (simulations only), appends the oracle that sees the measurements before censoring.
    """
    keys = jax.random.split(key, len(grid))

    def one(args):
        theta, k = args
        exact, err = exact_loglik(theta, t, y, s, det, k, n_qmc)
        lls = [exact, substituted_loglik(theta, t, y, s, det, None), substituted_loglik(theta, t, y, s, det, 0.0),
               substituted_loglik(theta, t, y, s, det, float(np.log10(2.0)))]
        if y_full is not None:
            lls.append(substituted_loglik(theta, t, y_full, s, jnp.ones_like(det), None))
        return jnp.stack(lls), err

    return jax.lax.map(one, (grid, keys), batch_size=batch)


def method_logliks(mesh, method, t, y, s, det, key, n_qmc=2048, batch=32, y_full=None):
    """Log-likelihoods of one method (index into METHODS, or 4 for the oracle, which needs `y_full`) on a grid."""
    keys = jax.random.split(key, len(mesh))
    shift = [None, None, 0.0, float(np.log10(2.0)), None][method]

    def one(args):
        theta, k = args
        if method == 0:
            return exact_loglik(theta, t, y, s, det, k, n_qmc)[0]
        if method == 4:
            return substituted_loglik(theta, t, y_full, s, jnp.ones_like(det), None)
        return substituted_loglik(theta, t, y, s, det, shift)

    return jax.lax.map(one, (mesh, keys), batch_size=batch)


PRIOR_BOX = np.array([[-9.5, -1.5, -0.5], [-5.0, 0.5, 3.0]])  # flat prior on (mu, log10 sigma, log10 tau [weeks])


def refine(method, center, half, t, y, s, det, points=13, attempts=6, verbose=False, box=PRIOR_BOX, y_full=None,
           evaluate=None):
    """A grid of `points`^3 fitted to one method's posterior, separately on each side of each axis: a side is
    widened while its face carries mass, and narrowed while it reaches beyond three times the distance from the
    median to the 0.05% (or 99.95%) quantile, the posteriors being skewed and heavy-tailed. The grid stays inside the
    flat prior's `box`."""
    if evaluate is None:
        evaluate = jax.jit(lambda mesh, key: method_logliks(mesh, method, t, y, s, det, key, y_full=y_full))
    lo, hi = np.asarray(center, float) - half, np.asarray(center, float) + half
    for attempt in range(attempts):
        axes = [np.linspace(a, b, points) for a, b in zip(lo, hi)]
        mesh = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        ll = np.asarray(evaluate(jnp.asarray(mesh), jax.random.key(100 + attempt)))
        w = np.exp(ll - ll.max()).reshape(points, points, points)
        margins = [w.sum(axis=tuple(k for k in range(3) if k != j)) for j in range(3)]
        done = True
        for j, (m, a) in enumerate(zip(margins, axes)):
            cdf = np.cumsum(m) / m.sum()
            q_lo, med, q_hi = np.interp([0.0005, 0.5, 0.9995], cdf, a)
            for side, edge, inner, extent in [(0, m[0], med - q_lo, med - lo[j]), (1, m[-1], q_hi - med, hi[j] - med)]:
                inner = max(inner, (a[1] - a[0]) / 2)
                if edge > 1e-3 * m.max():
                    extent = 2.0 * extent
                elif extent > 3.0 * inner:
                    extent = 1.6 * inner
                else:
                    continue
                done = False
                if side == 0:
                    lo[j] = med - extent
                else:
                    hi[j] = med + extent
                lo[j], hi[j] = max(lo[j], box[0, j]), min(hi[j], box[1, j])
        if verbose:
            print(attempt, np.round(lo, 4), np.round(hi, 4), flush=True)
        if done:
            break
    return axes, mesh, ll, attempt


def make_grid(center, half_widths, points):
    axes = [np.linspace(c - h, c + h, points) for c, h in zip(center, half_widths)]
    mesh = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    return axes, mesh


def posterior_summaries(logliks, mesh):
    """Posterior means and 5-95% intervals of (mu, log sigma, log tau) under a flat prior on a regular grid box.

    Each grid node carries the posterior mass of its cell, spread evenly over the cell, so the quantiles interpolate
    the marginal CDF linearly within cells instead of snapping to nodes (snapping would count the whole cell of a
    value on a node and inflate coverage).
    """
    axes = [np.unique(mesh[:, j]) for j in range(3)]
    out = []
    for ll in logliks.T:
        w = np.exp(ll - ll.max())
        w /= w.sum()
        means = w @ mesh
        p3 = w.reshape(*(len(a) for a in axes))
        intervals = []
        for j, a in enumerate(axes):
            m = p3.sum(axis=tuple(k for k in range(3) if k != j))
            h = a[1] - a[0]
            edges = np.concatenate([[a[0] - h / 2], a + h / 2])
            cdf = np.concatenate([[0.0], np.cumsum(m)])
            intervals.append(tuple(np.interp([0.05, 0.95], cdf, edges)))
        out.append((means, np.asarray(intervals)))
    return out


def simulate(key, T, theta, noise, limit):
    """A damped-random-walk light curve; weeks with a measurement below `limit` report only the limit (Tobit)."""
    t = jnp.arange(T, dtype=jnp.float64)
    k1, k2 = jax.random.split(key)
    L = jnp.linalg.cholesky(drw_cov(t, theta[1], theta[2]) + 1e-10 * jnp.eye(T))
    x = theta[0] + L @ jax.random.normal(k1, (T,))
    y = x + noise * jax.random.normal(k2, (T,))
    det = y > limit
    return t, jnp.where(det, y, limit), jnp.full(T, noise), det, y


def simulate_fermi(key, T, theta, sigma_flux, typical_noise=0.15):
    """A light curve censored as the Fermi-LAT light-curve repository does it, which our model only approximates.

    The flux F = 10^x is measured with Gaussian noise in linear units, F_hat = F + sigma_flux * eps; a week is a
    detection if TS >= 4, i.e. F_hat >= 2 sigma_flux, reported as log10 F_hat with the log-noise sigma_flux / (F_hat
    ln 10), and otherwise as the 95% upper limit max(F_hat, 0) + 1.645 sigma_flux. The models treat a limit as a
    measurement below it with the typical detection noise, as for the real data. The oracle sees x with the typical
    log-noise in every week.
    """
    t = jnp.arange(T, dtype=jnp.float64)
    k1, k2, k3 = jax.random.split(key, 3)
    L = jnp.linalg.cholesky(drw_cov(t, theta[1], theta[2]) + 1e-10 * jnp.eye(T))
    x = theta[0] + L @ jax.random.normal(k1, (T,))
    f_hat = 10.0**x + sigma_flux * jax.random.normal(k2, (T,))
    det = f_hat >= 2.0 * sigma_flux
    y = jnp.where(det, jnp.log10(jnp.maximum(f_hat, 1e-30)), jnp.log10(jnp.maximum(f_hat, 0.0) + 1.645 * sigma_flux))
    s = jnp.where(det, sigma_flux / (jnp.maximum(f_hat, 1e-30) * jnp.log(10.0)), jnp.nan)
    s = jnp.where(det, s, jnp.nanmedian(s))
    y_oracle = x + typical_noise * jax.random.normal(k3, (T,))
    return t, y, s, det, y_oracle


SIM_BOX = np.array([[-1.2, -1.3, 0.3], [1.8, 0.3, 2.3]])  # flat prior for the simulations (not centered on the truth)
SIM_TRUTH = (0.0, float(np.log10(0.4)), float(np.log10(20.0)))  # (mu, log10 sigma, log10 tau) of the simulations


def simulation_study(num_sims, mechanism="tobit", T=200, truth=SIM_TRUTH, noise=0.15, limit=0.0, coarse=9, points=11):
    """Bias and coverage of every method over simulated light curves: each method's posterior on a grid refined
    around it inside the flat prior box SIM_BOX, after a coarse grid over the whole box."""
    axes, mesh = make_grid(SIM_BOX.mean(0), (SIM_BOX[1] - SIM_BOX[0]) / 2, coarse)
    mesh_j = jnp.asarray(mesh)
    coarse_eval = jax.jit(lambda t, y, s, det, key, y_full: grid_logliks(mesh_j, t, y, s, det, key, y_full=y_full))
    evals = {}
    records, censored, walls = [], [], []
    names = METHODS + [ORACLE]
    for i in range(num_sims):
        key = jax.random.key(1000 + i)
        if mechanism == "tobit":
            t, y, s, det, y_full = simulate(key, T, jnp.asarray(truth), noise, limit)
        else:
            t, y, s, det, y_full = simulate_fermi(key, T, jnp.asarray(truth), sigma_flux=0.5 * 10.0 ** truth[0])
        censored.append(float(1.0 - det.mean()))
        t0 = time.perf_counter()
        ll, _ = coarse_eval(t, y, s, det, jax.random.key(i), y_full)
        ll = np.asarray(ll)
        step = np.array([a[1] - a[0] for a in axes])
        for k, name in enumerate(names):
            if k not in evals:  # one compilation per method, reused for every simulation
                evals[k] = jax.jit(lambda mesh, key, t, y, s, det, y_full, k=k: method_logliks(
                    mesh, k, t, y, s, det, key, y_full=y_full))
            (means, _), = posterior_summaries(ll[:, k:k + 1], mesh)
            w = np.exp(ll[:, k] - ll[:, k].max())
            sd = np.sqrt(np.maximum((w / w.sum()) @ (mesh - means) ** 2, 0.0))
            _, f_mesh, f_ll, _ = refine(k, mesh[np.argmax(ll[:, k])], np.maximum(4 * sd, step), t, y, s, det,
                                        points=points, attempts=5, box=SIM_BOX, y_full=y_full,
                                        evaluate=lambda m, kk, k=k: evals[k](m, kk, t, y, s, det, y_full))
            (means, intervals), = posterior_summaries(f_ll[:, None], f_mesh)
            records.append(dict(part=f"simulation-{mechanism}", method=name, sim=i, mu=means[0], log_sigma=means[1],
                                log_tau=means[2], intervals=intervals.tolist(),
                                covered=[bool(lo <= tr <= hi) for (lo, hi), tr in zip(intervals, truth)]))
        walls.append(time.perf_counter() - t0)
        print(f"{mechanism} sim {i}: censored {censored[-1]:.0%}, {walls[-1]:.1f} s", flush=True)
    summary = []
    for name in names:
        rs = [r for r in records if r["method"] == name]
        est = np.array([[r["mu"], r["log_sigma"], r["log_tau"]] for r in rs])
        cov = np.array([r["covered"] for r in rs]).mean(0)
        summary.append(dict(part=f"simulation-{mechanism}-summary", method=name, sims=num_sims, T=T, truth=list(truth),
                            bias=(est.mean(0) - np.asarray(truth)).tolist(), sd=est.std(0).tolist(),
                            rmse=np.sqrt(np.mean((est - np.asarray(truth)) ** 2, 0)).tolist(),
                            coverage_90=cov.tolist(),
                            coverage_se=np.sqrt(cov * (1 - cov) / num_sims).tolist(),
                            censored_fraction=float(np.mean(censored)), seconds_per_sim=float(np.median(walls))))
        print(summary[-1], flush=True)
    return records + summary


def real_data(points=11, weeks=None):
    t, y, s, det = load_fermi()
    if weeks:  # a shorter light curve, for quick development runs
        t, y, s, det = t[:weeks], y[:weeks], s[:weeks], det[:weeks]
    T, n_cens = len(t), int((~det).sum())
    t_j, y_j, s_j, det_j = (jnp.asarray(a) for a in (t, y, s, det))
    # Center the grid on the estimate that ignores the limits, widened enough to contain every method's posterior.
    center = (float(np.mean(y[det])) - 0.15, float(np.log10(np.std(y[det]))), float(np.log10(20.0)))
    axes, mesh = make_grid(center, (0.45, 0.45, 1.0), points)
    evaluate = jax.jit(lambda key: grid_logliks(jnp.asarray(mesh), t_j, y_j, s_j, det_j, key, n_qmc=4096, batch=32))
    compile_time, _ = timed(lambda: evaluate(jax.random.key(0)))
    wall, (ll, err) = timed(lambda: evaluate(jax.random.key(1)))
    ll = np.asarray(ll)
    records = [dict(part="real-timing", T=T, censored=n_cens, grid_points=len(mesh), wall=wall,
                    per_likelihood=wall / len(mesh), compile=compile_time - wall, max_rel_err=float(np.max(err)))]
    print(records[-1], flush=True)

    # Each method's posterior is far narrower than the coarse grid: refine around it on a grid of its own.
    step = np.array([a[1] - a[0] for a in axes])
    fine, summaries = [], []
    for k, name in enumerate(METHODS):
        (means, _), = posterior_summaries(ll[:, k:k + 1], mesh)
        w = np.exp(ll[:, k] - ll[:, k].max())
        sd = np.sqrt(np.maximum((w / w.sum()) @ (mesh - means) ** 2, 0.0))
        t_fine, (f_axes, f_mesh, f_ll, attempts) = timed(
            lambda: refine(k, mesh[np.argmax(ll[:, k])], np.maximum(4 * sd, step), t_j, y_j, s_j, det_j))
        (f_means, f_intervals), = posterior_summaries(f_ll[:, None], f_mesh)
        summaries.append((f_means, f_intervals))
        p3 = np.exp(f_ll - f_ll.max()).reshape(*(len(a) for a in f_axes))
        fine.append(dict(axes=[a.tolist() for a in f_axes], marginal_sigma_tau=(p3.sum(0) / p3.sum()).tolist()))
        records.append(dict(part="real", method=name, mu=f_means[0], log_sigma=f_means[1], log_tau=f_means[2],
                            intervals=f_intervals.tolist(), grid_points=len(f_mesh), widenings=attempts,
                            time=t_fine))
        print(records[-1], flush=True)

    # Sensitivity of the exact posterior to the model of a non-detection, "a measurement below the limit with the
    # typical noise": a limit is about F_hat + 1.645 sigma_F while detection needs F_hat >= 2 sigma_F, so the effective
    # threshold sits up to ~0.2 dex below the limit, and the noise of a faint week is larger than the typical one.
    for label, shift, noise_factor in [("threshold -0.1 dex", 0.1, 1.0), ("threshold -0.2 dex", 0.2, 1.0),
                                       ("censored noise x1.5", 0.0, 1.5)]:
        y_v = jnp.where(det_j, y_j, y_j - shift)
        s_v = jnp.where(det_j, s_j, s_j * noise_factor)
        k = 0
        w = np.exp(ll[:, k] - ll[:, k].max())
        (means, _), = posterior_summaries(ll[:, k:k + 1], mesh)
        sd = np.sqrt(np.maximum((w / w.sum()) @ (mesh - means) ** 2, 0.0))
        t_v, (_, v_mesh, v_ll, attempts) = timed(lambda: refine(0, mesh[np.argmax(ll[:, k])], np.maximum(4 * sd, step),
                                                                  t_j, y_v, s_v, det_j, points=9, attempts=4))
        (v_means, v_intervals), = posterior_summaries(v_ll[:, None], v_mesh)
        records.append(dict(part="real-sensitivity", method="exact (tiltax)", variant=label, mu=v_means[0],
                            log_sigma=v_means[1], log_tau=v_means[2], intervals=v_intervals.tolist(),
                            grid_points=len(v_mesh), time=t_v))
        print(records[-1], flush=True)

    # Exact posterior of the latent log-flux at every week, at the posterior mean of theta (exact method):
    # X = (x_1..x_T, eps_cens) given the detections, conditioned on x_c + eps_c <= c.
    theta = jnp.asarray(summaries[0][0])
    mu, log_sigma, log_tau = theta
    K = drw_cov(t_j, log_sigma, log_tau)
    idx_d, idx_c = np.flatnonzero(det), np.flatnonzero(~det)
    K_dd = K[np.ix_(idx_d, idx_d)] + jnp.diag(s_j[idx_d] ** 2)
    gain = jnp.linalg.solve(K_dd, K[idx_d]).T  # (T, n_det)
    m_x = mu + gain @ (y_j[idx_d] - mu)
    C_x = K - gain @ K[idx_d]
    mean = jnp.concatenate([m_x, jnp.zeros(n_cens)])
    cov = jax.scipy.linalg.block_diag(0.5 * (C_x + C_x.T), jnp.diag(s_j[idx_c] ** 2))
    A = jnp.concatenate([jnp.eye(T)[idx_c], jnp.eye(n_cens)], axis=1)
    post = LinearTruncatedMVN.create(mean, cov, A, jnp.full(n_cens, -jnp.inf), y_j[idx_c])
    sample_time, (draws, info) = timed(lambda: post.astype(jnp.float32).sample(jax.random.key(7), 2000,
                                                                                return_info=True))
    x = np.asarray(draws[:, :T], np.float64)
    # The same without the limits (the plain GP posterior given the detections).
    x_gp = np.asarray(m_x)[None] + np.random.default_rng(0).standard_normal((2000, T)) @ np.linalg.cholesky(
        np.asarray(C_x) + 1e-9 * np.eye(T)).T
    records.append(dict(part="real-imputation", n_samples=2000, time=sample_time,
                        acceptance=float(info["acceptance_rate"]), num_accepted=int(info["num_accepted"]),
                        projected_dim=n_cens))
    print(records[-1], flush=True)

    # Runtime of one exact likelihood evaluation, against SciPy's Genz algorithm on the same probability.
    _, mean_c, cov_c, _, up_c = censored_problem(theta, t_j, y_j, s_j, det_j)
    mc, uc = np.asarray(mean_c)[idx_c], np.asarray(up_c)[idx_c]
    cc = np.asarray(cov_c)[np.ix_(idx_c, idx_c)]
    one = jax.jit(lambda k: TruncatedMVN.create(mc, cc, np.full(n_cens, -np.inf), uc).log_normalizer(k, 4096))
    timed(lambda: one(jax.random.key(0)))
    t_one, (lp, lp_err) = timed(lambda: one(jax.random.key(1)))
    t0 = time.perf_counter()
    p_genz = st.multivariate_normal.cdf(uc, mc, cc, maxpts=10**6, abseps=0.0, releps=1e-3, rng=0)
    t_genz = time.perf_counter() - t0
    records.append(dict(part="real-single-likelihood", dim=n_cens, tiltax_time=t_one, tiltax_log_p=float(lp),
                        tiltax_rel_err=float(lp_err), genz_time=t_genz, genz_p=float(p_genz),
                        genz_log_p=float(np.log(p_genz)) if p_genz > 0 else None))
    print(records[-1], flush=True)

    # The same probability at several budgets: tiltax's estimate is stable within its error bar, while SciPy's
    # Genz algorithm (no error estimate returned) moves by far more between budgets.
    for points in [4096, 2**16, 2**20]:
        f = jax.jit(lambda k, points=points: TruncatedMVN.create(mc, cc, np.full(n_cens, -np.inf), uc)
                    .log_normalizer(k, points))
        timed(lambda: f(jax.random.key(0)))
        t_p, (lp_p, err_p) = timed(lambda: f(jax.random.key(2)))
        records.append(dict(part="real-likelihood-check", method="tiltax", points=points, log_p=float(lp_p),
                            time=t_p, rel_err=float(err_p)))
        print(records[-1], flush=True)
    for points in [10**5, 10**6]:
        t0 = time.perf_counter()
        p_g = st.multivariate_normal.cdf(uc, mc, cc, maxpts=points, abseps=0.0, releps=1e-3, rng=0)
        records.append(dict(part="real-likelihood-check", method="genz", points=points,
                            log_p=float(np.log(p_g)) if p_g > 0 else None, time=time.perf_counter() - t0, rel_err=None))
        print(records[-1], flush=True)

    lo, mid, hi = np.quantile(x, [0.05, 0.5, 0.95], axis=0)
    lo_gp, mid_gp, hi_gp = np.quantile(x_gp, [0.05, 0.5, 0.95], axis=0)
    extra = dict(t=t.tolist(), y=y.tolist(), s=s.tolist(), det=det.tolist(), lo=lo.tolist(), mid=mid.tolist(),
                 hi=hi.tolist(), lo_gp=lo_gp.tolist(), mid_gp=mid_gp.tolist(), hi_gp=hi_gp.tolist(),
                 axes=[a.tolist() for a in axes], logliks=ll.tolist(), theta=np.asarray(theta).tolist(), fine=fine)
    return records, extra


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sims", type=int, default=60)
    parser.add_argument("--weeks", type=int, default=None, help="a shorter real light curve, for development")
    parser.add_argument("--points", type=int, default=11)
    parser.add_argument("--part", choices=["all", "real", "sims"], default="all")
    args = parser.parse_args()
    old = load("app_censored_gp") if args.part != "all" else None
    if args.part in ("all", "real"):
        records, extra = real_data(args.points, args.weeks)
    else:
        records, extra = [r for r in old["records"] if r["part"].startswith("real")], old["meta"]["extra"]
    if args.part in ("all", "sims"):
        save("app_censored_gp", records, extra=extra)
        for mechanism in ["tobit", "fermi"]:
            records += simulation_study(args.sims, mechanism)
            save("app_censored_gp", records, extra=extra)
    else:
        records += [r for r in old["records"] if r["part"].startswith("simulation")]
        save("app_censored_gp", records, extra=extra)
