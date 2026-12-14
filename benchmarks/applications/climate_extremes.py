"""Compound heat extremes: the probability that every grid cell of a region exceeds its local 99th percentile of daily
maximum temperature on the same day, its dependence on a warming offset, and exact draws of the whole temperature field
given that event.

Data: NOAA CPC Global Unified Temperature (daily Tmax on a 0.5 degree grid, 1979-), a 32 x 32 box over the Pacific
Northwest of the US and Canada (40.75-56.25 N, 125.75-110.25 W; land cells only), the region of the June 2021 heat
wave. Per cell, a linear trend and the seasonal cycle (three harmonics) are fitted to May-September and removed; the
June-August anomalies are mapped to normal scores through their empirical CDF, and the field of normal scores is
modeled as N(0, R): a Gaussian copula with the empirical margins. Three dependence models:
  - "empirical": R is the correlation matrix of the normal scores;
  - "matern": a stationary Matern (nu = 1) GP on the grid in its SPDE/GMRF form, Q = (kappa^2 I + L)^2 with L the
    graph Laplacian (spacings in km), scaled to unit variances; kappa by maximum likelihood. Its precision is sparse,
    the model class of the `excursions` R package;
  - "t": a Student-t copula (tail dependence), its shape the correlation of the t scores and its degrees of freedom
    chosen to reproduce the record's counts of days with all cells of nested regions above their 95th or 99th
    percentile (the pseudo-likelihood of the bulk prefers the Gaussian limit; the joint exceedances do not).

"Every cell of region A exceeds its local q-quantile" is then the orthant event {Z_i >= Phi^-1(q), i in A}, and a
warming offset Delta (in K, the same for every cell) moves the thresholds to Phi^-1(F_i(t_i - Delta)), with F_i the
empirical margin and t_i its q-quantile (or to Phi^-1(q) - Delta / s_i with Gaussian margins). tiltax gives log P with
a relative error bar for regions of 1 to ~900 cells, the derivative of log P with respect to Delta, and exact iid draws
of the whole field given the event on a core region (the study region of Philip et al. 2022, 45-52 N, 119-123 W,
112 cells). The Gaussian copula has no tail dependence, so every model is checked against the counts of such days in
the record.

The probabilities are compared with SciPy's Genz QMC (multivariate_normal.cdf), plain Monte Carlo and, if R is
available, `excursions::gaussint` (sequential importance sampling with a sparse precision; Bolin & Lindgren 2015) and
`mvtnorm::pmvnorm` (Genz-Bretz), on the same problems.

The data come from NOAA PSL's OPeNDAP server as ASCII subsets (no account; about 80 MB). Downloaded files are untrusted:
keep them outside the repository, pass their directory as an argument and run with `python -I`, which keeps the data
directory and the current directory off sys.path:

    uv run python -I benchmarks/applications/climate_extremes.py fetch --data ~/code/tiltax-data/climate/cpc_global_temp
    uv run --group bench python -I benchmarks/applications/climate_extremes.py run \\
        --data ~/code/tiltax-data/climate/cpc_global_temp \\
        [--rscript "micromamba run -n rexc Rscript"]   # writes benchmarks/results/app_climate_extremes.json

CPC Global Unified Temperature data provided by the NOAA PSL, Boulder, Colorado, USA,
https://psl.noaa.gov/data/gridded/data.cpc.globaltemp.html
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repository root (python -I does not add it)

import argparse
import datetime as dt
import json
import math
import shlex
import subprocess
import tempfile
import time
import urllib.request

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import scipy.linalg as sl
import scipy.special as sp
import scipy.stats as st
from scipy.optimize import minimize_scalar
from scipy.stats import multivariate_normal

from benchmarks.common import save
from tiltax import TruncatedMVN, TruncatedMVT, mvn_box_log_prob

URL = ("https://psl.noaa.gov/thredds/dodsC/Datasets/cpc_global_temp/tmax.{year}.nc.ascii?"
       "tmax[{t0}:1:{t1}][{i0}:1:{i1}][{j0}:1:{j1}]")
# The box: lat 56.25 ... 40.75 N (rows 67-98 of the 89.75 ... -89.75 grid), lon 234.25 ... 249.75 E (columns 468-499).
ROWS, COLS = (67, 98), (468, 499)
YEARS = (1979, 2025)
MISSING = -9.0e36
CENTER = (48.5, -121.0)  # the center of the study region of Philip et al. (2022), 45-52 N, 119-123 W
CORE = ((45.0, 52.0), (-123.0, -119.0))
SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)  # nested regions: the cells nearest to CENTER (and all cells)
LEVELS = (0.9, 0.95, 0.99)
COMPARE = (0.9, 0.99, 0.999)  # levels of the method comparison
T_DFS = (4, 6, 8, 12, 16, 24, 32, 64)
CALIBRATION = ("nearest 16", "nearest 64", "core", "nearest 256")  # regions that calibrate the t copula
WARMING = tuple(np.round(np.arange(0.0, 4.01, 0.5), 2))
KM = 111.2  # km per degree of latitude
LN10 = math.log(10.0)


# --- data -------------------------------------------------------------------------------------------------------------
def _season(year):
    """Indices of May 1 and September 30 in the year's daily files."""
    leap = int(year % 4 == 0 and (year % 100 != 0 or year % 400 == 0))
    return 120 + leap, 272 + leap


def fetch(data):
    """One ASCII OPeNDAP subset per year (May-September of the box) into `data`, which must be new or hold only them."""
    data = Path(data).expanduser()
    data.mkdir(parents=True, exist_ok=True)
    unexpected = [p.name for p in data.iterdir() if not p.name.startswith("tmax.")]
    if unexpected:
        raise SystemExit(f"{data} holds other files ({unexpected[:3]}); use a new, empty directory")
    for year in range(YEARS[0], YEARS[1] + 1):
        path = data / f"tmax.{year}.mjjas.ascii"
        if path.exists() and path.stat().st_size > 0:
            continue
        t0, t1 = _season(year)
        url = URL.format(year=year, t0=t0, t1=t1, i0=ROWS[0], i1=ROWS[1], j0=COLS[0], j1=COLS[1])
        with urllib.request.urlopen(url, timeout=600) as response:
            text = response.read()
        path.write_bytes(text)
        print(f"{year}: {len(text) / 1e6:.1f} MB", flush=True)


def _parse(path):
    """The array, time (hours since 1900-01-01), lat and lon of one ASCII OPeNDAP grid response; plain text only."""
    lines = path.read_text().splitlines()
    heads = [k for k, line in enumerate(lines) if line.startswith("tmax.")]
    shape = tuple(int(s) for s in lines[heads[0]].split("[", 1)[1].rstrip("]").split("]["))
    rows = [line.split(",", 1)[1] for line in lines[heads[0] + 1:heads[1]] if line.startswith("[")]
    values = np.array(",".join(rows).split(","), dtype=float).reshape(shape)
    maps = [np.array(lines[h + 1].split(","), dtype=float) for h in heads[1:]]
    return values, *maps


def load(data):
    """Daily Tmax (days, lat, lon) in degC with NaN for missing values, the dates, latitudes and longitudes (E)."""
    data = Path(data).expanduser()
    values, dates = [], []
    lat = lon = None
    for year in range(YEARS[0], YEARS[1] + 1):
        v, t, la, lo = _parse(data / f"tmax.{year}.mjjas.ascii")
        if lat is None:
            lat, lon = la, lo
        assert np.array_equal(la, lat) and np.array_equal(lo, lon), year
        values.append(np.where(v < MISSING, np.nan, v))
        dates += [dt.date(1900, 1, 1) + dt.timedelta(hours=float(h)) for h in t]
    return np.concatenate(values), np.array(dates), lat, lon


def anomalies(tmax, dates, lat, lon):
    """June-August anomalies (days, cells) of the land cells (complete records), their dates, coordinates and trends.

    Days missing everywhere (four, three of them in June-August) are dropped, and so are the cells without a complete
    record (18 coastal cells that the land mask drops from 2006). Per cell, least squares on May-September:
    a + b (year - 2002) + three harmonics of the day of year.
    """
    lat2, lon2 = np.meshgrid(lat, lon - 360.0, indexing="ij")
    Y = tmax.reshape(len(dates), -1)
    present = ~np.all(np.isnan(Y), axis=1)
    Y, dates = Y[present], dates[present]
    land = np.all(np.isfinite(Y), axis=0)
    Y = Y[:, land]
    year = np.array([d.year for d in dates], float)
    w = 2 * np.pi * np.array([d.timetuple().tm_yday for d in dates], float) / 365.25
    X = np.column_stack([np.ones_like(w), year - 2002.0] + [f(k * w) for k in (1, 2, 3) for f in (np.cos, np.sin)])
    beta = np.linalg.lstsq(X, Y, rcond=None)[0]
    jja = np.array([d.month in (6, 7, 8) for d in dates])
    return (Y - X @ beta)[jja], dates[jja], lat2.ravel()[land], lon2.ravel()[land], beta[1], int((~land).sum())


class Margins:
    """Empirical margins: per cell, the CDF interpolated linearly between the order statistics at (k - 1/2) / n."""

    def __init__(self, A):
        self.x = np.sort(A, axis=0)
        self.p = (np.arange(1, len(A) + 1) - 0.5) / len(A)
        self.sd = A.std(axis=0)

    def cdf(self, x):
        return np.array([np.interp(x[i], self.x[:, i], self.p) for i in range(self.x.shape[1])])

    def quantile(self, u):
        """u: (..., d) probabilities -> anomalies (K); clamped to the record beyond its extreme order statistics."""
        return np.stack([np.interp(u[..., i], self.p, self.x[:, i]) for i in range(self.x.shape[1])], -1)

    def lower(self, q, delta, gaussian=False):
        """The normal-score threshold of "exceeds the local q-quantile" after a warming offset delta (K)."""
        if gaussian:
            return st.norm.ppf(q) - delta / self.sd
        tau = self.quantile(np.full(self.x.shape[1], q))
        return st.norm.ppf(np.clip(self.cdf(tau - delta), 1e-300, 1.0))


def normal_scores(A):
    return st.norm.ppf((st.rankdata(A, axis=0) - 0.5) / len(A))


# --- dependence models ------------------------------------------------------------------------------------------------
def grid_laplacian(lat, lon):
    """Graph Laplacian of the 4-neighbour grid of the cells, with weights 1 / h^2 for neighbors h km apart."""
    index = {(math.floor(2 * a), math.floor(2 * b)): i for i, (a, b) in enumerate(zip(lat, lon))}  # centers at .25, .75
    W = np.zeros((len(lat), len(lat)))
    for i, (a, b) in enumerate(zip(lat, lon)):
        for da, db, h in ((1, 0, 0.5 * KM), (0, 1, 0.5 * KM * math.cos(math.radians(a)))):
            j = index.get((math.floor(2 * a) + da, math.floor(2 * b) + db))
            if j is not None:
                W[i, j] = W[j, i] = 1.0 / h**2
    return np.diag(W.sum(axis=1)) - W


def matern_gmrf(L, Z):
    """Precision and correlation of the unit-variance Matern (nu = 1) GMRF, kappa by maximum likelihood of Z."""
    n, d = Z.shape
    S = Z.T @ Z / n

    def build(log_kappa):
        K = math.exp(2 * log_kappa) * np.eye(d) + L
        Q = K @ K
        s = np.sqrt(np.diag(np.linalg.inv(Q)))
        return Q * np.outer(s, s)  # the precision of the correlation (D^1/2 Q D^1/2, D = diag(Q^-1))

    def nll(log_kappa):
        Qs = build(log_kappa)
        return -0.5 * n * (np.linalg.slogdet(Qs)[1] - np.sum(Qs * S))

    res = minimize_scalar(nll, bounds=(math.log(math.sqrt(8) / 5000), math.log(math.sqrt(8) / 20)), method="bounded",
                          options=dict(xatol=1e-4))
    Qs = build(res.x)
    R = np.linalg.inv(Qs)
    return Qs, (R + R.T) / 2, dict(kappa=math.exp(res.x), range_km=math.sqrt(8) / math.exp(res.x),
                                   loglik=-float(res.fun), nonzeros=int(np.count_nonzero(Qs)))


def copula_loglik(W, R, df):
    """Pseudo log-likelihood of the Gaussian (df = inf) or t copula with correlation/shape R at the scores W."""
    n, d = W.shape
    Lc = np.linalg.cholesky(R)
    q = np.sum(sl.solve_triangular(Lc, W.T, lower=True) ** 2, axis=0)
    logdet = 2 * np.sum(np.log(np.diag(Lc)))
    if np.isinf(df):
        return float(np.sum(-0.5 * q - 0.5 * logdet + 0.5 * np.sum(W**2, axis=1)))
    joint = (sp.gammaln((df + d) / 2) - sp.gammaln(df / 2) - d / 2 * math.log(df * math.pi) - logdet / 2
             - (df + d) / 2 * np.log1p(q / df))
    return float(np.sum(joint - st.t.logpdf(W, df).sum(axis=1)))


def calibrate_t(U, R_gauss, regions, counts, days, keys, n):
    """The degrees of freedom of the t copula (shape: the correlation of the t scores, an approximation of the usual
    Kendall's-tau estimate), chosen to reproduce the record's joint exceedances: the df whose expected numbers of days
    with all cells of a calibration region above their 95th or 99th percentile are closest to the record's counts
    (squared log ratio of the counts + 1/2). Also the pseudo-likelihood profile, which rises towards the Gaussian
    limit: the bulk of the data does not ask for heavier joint tails, the record's joint exceedances do."""
    rows, profile, loss = [], [], {}
    for df in (None,) + T_DFS:
        if df is None:
            model = dict(R=R_gauss, df=None)
        else:
            W = st.t.ppf(U, df)
            model = dict(R=np.corrcoef(W.T), df=df)
            profile.append((df, copula_loglik(W, model["R"], df)))
        loss[df] = 0.0
        for region in CALIBRATION:
            idx = regions[region]
            for q in (0.95, 0.99):
                lp = tiltax_log_p(model, idx, np.full(len(idx), thresholds(model, q)), next(keys), n)[0]
                expected, observed = days * math.exp(lp), counts[region, q][0]
                loss[df] += math.log((expected + 0.5) / (observed + 0.5)) ** 2
                rows.append(dict(df=df, region=region, cells=len(idx), q=q, expected_days=expected,
                                 record_days=observed, record_events=counts[region, q][1]))
    df = min(T_DFS, key=loss.get)
    W = st.t.ppf(U, df)
    return df, np.corrcoef(W.T), profile, rows, [(k, v) for k, v in loss.items()]


def thresholds(model, q):
    """The normal-score (or t-score) threshold of the q-quantile."""
    return st.t.ppf(q, model["df"]) if model["df"] else st.norm.ppf(q)


def to_scores(model, z_lower):
    """Thresholds from the normal-score scale (Gaussian copula) to the t-score scale of a t copula."""
    return st.t.ppf(st.norm.cdf(z_lower), model["df"]) if model["df"] else z_lower


# --- probabilities ----------------------------------------------------------------------------------------------------
def tiltax_log_p(model, idx, lower, key, n):
    """log P(Z_A >= lower) by tiltax, its relative error and the wall time of setup + estimate."""
    cov = model["R"][np.ix_(idx, idx)]
    t0 = time.perf_counter()
    if model["df"]:
        t = TruncatedMVT.create(np.zeros(len(idx)), cov, lower, np.inf, df=float(model["df"]), pilot=0)
    else:
        t = TruncatedMVN.create(np.zeros(len(idx)), cov, lower, np.inf, pilot=0)
    lp, rel = t.log_normalizer(key, n)
    lp, rel = float(lp), float(rel)
    return lp, rel, time.perf_counter() - t0


def mc_counts(model, regions, levels, n, seed=0, chunk=50_000):
    """Plain Monte Carlo: the number of n iid fields in each event {Z_A >= threshold(q)} (float32 draws)."""
    rng = np.random.default_rng(seed)
    Lc = np.linalg.cholesky(model["R"]).astype(np.float32)
    counts = {(name, q): 0 for name in regions for q in levels}
    t0 = time.perf_counter()
    for start in range(0, n, chunk):
        m = min(chunk, n - start)
        Z = rng.standard_normal((m, Lc.shape[0]), dtype=np.float32) @ Lc.T
        if model["df"]:
            Z /= np.sqrt(rng.chisquare(model["df"], (m, 1)) / model["df"]).astype(np.float32)
        for q in levels:
            above = np.float32(thresholds(model, q)) <= Z
            for name, idx in regions.items():
                counts[name, q] += int(np.all(above[:, idx], axis=1).sum())
    return counts, (time.perf_counter() - t0) / (len(regions) * len(levels))


def record_counts(A, margins, regions, levels, dates):
    """Days (and separate events: runs of consecutive days) in the record on which all cells of A exceed their
    q-quantile."""
    out = {}
    ordinal = np.array([d.toordinal() for d in dates])
    for q in levels:
        above = margins.quantile(np.full(A.shape[1], q)) <= A
        for name, idx in regions.items():
            hit = np.all(above[:, idx], axis=1)
            events = int(hit.sum() - np.sum(hit[1:] & hit[:-1] & (np.diff(ordinal) == 1)))
            out[name, q] = (int(hit.sum()), events, [str(d) for d in dates[hit]][:40])
    return out


R_DRIVER = r"""
args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
suppressMessages({library(Matrix); library(excursions); library(mvtnorm); library(jsonlite)})
probs <- fromJSON(file.path(dir, "problems.json"), simplifyVector = FALSE)
out <- list()
for (p in probs) {
  n <- p$n
  a <- sapply(p$lower_Q, function(v) if (is.null(v)) -Inf else v)  # null: unconstrained cells of the full field
  tr <- matrix(readBin(file.path(dir, p$Q), "double", 3 * p$nnz), ncol = 3)
  Q <- sparseMatrix(i = tr[, 1] + 1, j = tr[, 2] + 1, x = tr[, 3], dims = c(n, n))
  for (rep in 1:3) {
    t0 <- proc.time()[["elapsed"]]
    # "limits": the unconstrained nodes first, then a sparsity reordering (CAMD)
    g <- gaussint(mu = rep(0, n), Q = Q, a = a, b = rep(Inf, n), n.iter = p$n_iter, seed = rep,
                  use.reordering = "limits")
    out[[length(out) + 1]] <- list(id = p$id, method = "excursions::gaussint", P = g$P, E = g$E,
                                   time = proc.time()[["elapsed"]] - t0, rep = rep)
  }
  d <- p$d
  a <- unlist(p$lower)
  if (d <= 1000) {
    S <- matrix(readBin(file.path(dir, p$S), "double", d * d), d, d)
    for (rep in seq_len(p$reps)) {
      set.seed(rep)
      t0 <- proc.time()[["elapsed"]]
      r <- pmvnorm(lower = a, upper = rep(Inf, d), sigma = S,
                   algorithm = GenzBretz(maxpts = p$maxpts, abseps = p$abseps, releps = 0))
      out[[length(out) + 1]] <- list(id = p$id, method = "mvtnorm::pmvnorm", P = as.numeric(r),
                                     E = attr(r, "error"), time = proc.time()[["elapsed"]] - t0, rep = rep)
    }
  }
}
write_json(out, file.path(dir, "out.json"), digits = NA, auto_unbox = TRUE)
"""


def run_r(rscript, problems, n_iter, maxpts):
    """excursions::gaussint and mvtnorm::pmvnorm on the comparison problems, by Rscript in a temporary directory.

    gaussint gets a precision Q with its lower limits `lower_Q` (-inf: unconstrained), pmvnorm the covariance S of the
    region with `lower`.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        meta = []
        for k, p in enumerate(problems):
            Q = p["Q"]
            i, j = np.nonzero(Q)
            np.column_stack([i, j, Q[i, j]]).astype("<f8").T.tofile(tmp / f"Q{k}.bin")
            np.asarray(p["S"], "<f8").T.tofile(tmp / f"S{k}.bin")
            meta.append(dict(id=p["id"], d=len(p["lower"]), lower=list(map(float, p["lower"])), n=len(Q),
                             lower_Q=[None if np.isinf(v) else float(v) for v in p["lower_Q"]], Q=f"Q{k}.bin",
                             nnz=len(i), S=f"S{k}.bin", reps=p["reps"], n_iter=n_iter, maxpts=maxpts,
                             abseps=max(1e-3 * p["p_ref"], 1e-300)))
        (tmp / "problems.json").write_text(json.dumps(meta))
        (tmp / "driver.R").write_text(R_DRIVER)
        subprocess.run(shlex.split(rscript) + [str(tmp / "driver.R"), str(tmp)], check=True)
        return json.loads((tmp / "out.json").read_text())


# --- the study --------------------------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", choices=["fetch", "run"])
    parser.add_argument("--data", required=True, help="directory of the downloaded subsets (outside the repository)")
    parser.add_argument("--n", type=int, default=10_000, help="tiltax points per probability")
    parser.add_argument("--n-ref", type=int, default=2**16, help="tiltax points of the reference values")
    parser.add_argument("--mc", type=int, default=10**6, help="plain Monte Carlo fields per model")
    parser.add_argument("--draws", type=int, default=5000, help="exact conditional fields")
    parser.add_argument("--genz-maxpts", type=int, default=10_000, help="maxpts of the Genz runs with a tight abseps")
    parser.add_argument("--parts", default="footprint,warming,gradient,conditional,comparison")
    parser.add_argument("--rscript", default="", help="command that runs Rscript with excursions and mvtnorm")
    parser.add_argument("--name", default="app_climate_extremes")
    args = parser.parse_args()
    if args.part == "fetch":
        return fetch(args.data)

    records, keys = [], iter(jax.random.split(jax.random.key(0), 100_000))
    tmax, dates, lat, lon = load(args.data)
    A, days, clat, clon, trend, missing = anomalies(tmax, dates, lat, lon)
    d = A.shape[1]
    margins = Margins(A)
    Z = normal_scores(A)
    U = st.norm.cdf(Z)
    records.append(dict(kind="data", days=len(days), years=list(YEARS), cells=d, cells_without_complete_record=missing,
                        lat=clat.tolist(), lon=clon.tolist(), trend_K_per_decade=(10 * trend).tolist(),
                        sd_K=margins.sd.tolist(), q99_K=margins.quantile(np.full(d, 0.99)).tolist(),
                        skewness=st.skew(A, axis=0).tolist(),
                        excess_kurtosis=st.kurtosis(A, axis=0).tolist()))
    print(f"{len(days)} JJA days, {d} land cells; skewness median {np.median(st.skew(A, axis=0)):.2f}", flush=True)

    # regions: the cells nearest to the center of the study region of Philip et al., and that region itself
    dist = KM * np.hypot(clat - CENTER[0], (clon - CENTER[1]) * math.cos(math.radians(CENTER[0])))
    order = np.argsort(dist, kind="stable")
    regions = {f"nearest {m}": order[:m] for m in SIZES if m < d} | {"all": order}
    core = np.flatnonzero((clat >= CORE[0][0]) & (clat <= CORE[0][1]) & (clon >= CORE[1][0]) & (clon <= CORE[1][1]))
    regions["core"] = core
    print(f"core region: {len(core)} cells", flush=True)
    counts = record_counts(A, margins, regions, LEVELS, days)

    # dependence models
    R_emp = np.corrcoef(Z.T)
    L = grid_laplacian(clat, clon)
    Q_gp, R_gp, gp_info = matern_gmrf(L, Z)
    df, R_t, profile, calibration, loss = calibrate_t(U, R_emp, regions, counts, len(days), keys, args.n)
    models = dict(empirical=dict(R=R_emp, df=None), matern=dict(R=R_gp, df=None), t=dict(R=R_t, df=df))
    neighbours = L < 0
    records.append(dict(kind="models", matern=gp_info, t_df=df, t_profile=profile, t_calibration=calibration,
                        t_calibration_loss=loss, loglik_gaussian_empirical=copula_loglik(Z, R_emp, np.inf),
                        loglik_gaussian_matern=copula_loglik(Z, R_gp, np.inf),
                        corr_median=dict(empirical=float(np.median(R_emp[np.triu_indices(d, 1)])),
                                         matern=float(np.median(R_gp[np.triu_indices(d, 1)]))),
                        corr_neighbours_median=dict(empirical=float(np.median(R_emp[neighbours])),
                                                    matern=float(np.median(R_gp[neighbours]))),
                        min_eigenvalue=dict(empirical=float(np.linalg.eigvalsh(R_emp)[0]),
                                            matern=float(np.linalg.eigvalsh(R_gp)[0]))))
    print({k: v for k, v in records[-1].items() if k not in ("t_profile", "t_calibration")}, flush=True)

    # plain Monte Carlo
    mc = {name: mc_counts(model, regions, sorted(set(LEVELS + COMPARE)), args.mc) for name, model in models.items()}

    parts = args.parts.split(",")
    # footprints: P(all cells of a region exceed their q-quantile), every region, level and model
    for name, model in models.items() if "footprint" in parts else ():
        for region, idx in regions.items():
            for q in LEVELS:
                lower = np.full(len(idx), thresholds(model, q))
                lp, rel, wall = tiltax_log_p(model, idx, lower, next(keys), args.n)
                k = mc[name][0][region, q]
                rec = dict(kind="footprint", model=name, region=region, cells=len(idx), q=q, log10_p=lp / LN10,
                           rel_err=rel, time=wall, expected_days=len(days) * math.exp(lp),
                           record_days=counts[region, q][0], record_events=counts[region, q][1],
                           mc_count=k, mc_n=args.mc)
                if region == "core" or len(idx) <= 8:
                    rec["record_dates"] = counts[region, q][2]
                records.append(rec)
                print({k: v for k, v in rec.items() if k != "record_dates"}, flush=True)

    # warming: P(core / all cells exceed their 99th percentile) against a uniform offset Delta
    for name in ("empirical", "t", "matern") if "warming" in parts else ():
        model = models[name]
        for region in ("core", "all"):
            idx = regions[region]
            for gaussian in (False, True):
                if gaussian and name != "empirical":
                    continue
                for delta in WARMING:
                    lower = to_scores(model, margins.lower(0.99, delta, gaussian)[idx])
                    lp, rel, wall = tiltax_log_p(model, idx, lower, next(keys), args.n)
                    records.append(dict(kind="warming", model=name, region=region, cells=len(idx), q=0.99,
                                        delta=float(delta), margins="gaussian" if gaussian else "empirical",
                                        log10_p=lp / LN10, rel_err=rel, time=wall,
                                        days_per_summer=92 * math.exp(lp)))
                    print(records[-1], flush=True)

    if "gradient" in parts:
        gradient_check(records, R_emp, core, margins.sd, next(keys), args.n)
    if "conditional" in parts:
        conditional_fields(records, models, margins, A, days, core, keys, args.draws)
    if "comparison" in parts:
        comparison(records, models, regions, mc, Q_gp, keys, args)
    save(args.name, records, center=CENTER, core=CORE, sizes=SIZES, levels=LEVELS, warming=WARMING, n=args.n,
         n_ref=args.n_ref, mc=args.mc, draws=args.draws, genz_maxpts=args.genz_maxpts, years=YEARS,
         source="NOAA CPC Global Unified Temperature (tmax), NOAA PSL OPeNDAP")


def gradient_check(records, R_emp, idx, sd, key, n):
    """d log P(core) / d Delta at Delta = 1 K with Gaussian margins (smooth thresholds Phi^-1(0.99) - Delta / s_i),
    from the gradient with respect to the lower bounds, against central differences with common random numbers."""
    s = jnp.asarray(sd[idx])
    cov = jnp.asarray(R_emp[np.ix_(idx, idx)])
    f = jax.jit(lambda low: mvn_box_log_prob(key, jnp.zeros(len(idx)), cov, low, jnp.inf, n)[0])
    low1 = st.norm.ppf(0.99) - 1.0 / s
    grad = jax.jit(jax.grad(f))
    jax.block_until_ready(grad(low1))
    t0 = time.perf_counter()
    g = jax.block_until_ready(grad(low1))
    wall = time.perf_counter() - t0
    h = 0.02
    fd = (float(f(low1 - h / s)) - float(f(low1 + h / s))) / (2 * h)
    records.append(dict(kind="gradient", region="core", cells=len(idx), delta=1.0, dlogp_ddelta=float(-g @ (1.0 / s)),
                        finite_difference=fd, h=h, grad_time=wall))
    print(records[-1], flush=True)


def conditional_fields(records, models, margins, A, days, core, keys, draws):
    """Exact draws of the whole field given "every core cell exceeds its 99th percentile" (Gaussian and t copulas),
    against the observed field of the day of the 2021 heat wave with the warmest core."""
    d = A.shape[1]
    hot = np.array([k for k in range(len(days)) if days[k].year == 2021 and days[k].month in (6, 7)])
    peak = hot[np.argmax(A[hot][:, core].mean(axis=1))]
    observed_above = A[peak] >= margins.quantile(np.full(d, 0.99))
    for name in ("empirical", "t"):
        model = models[name]
        lower = np.full(d, -np.inf)
        lower[core] = thresholds(model, 0.99)
        t0 = time.perf_counter()
        tm = (TruncatedMVT.create(np.zeros(d), model["R"], lower, np.inf, df=float(model["df"])) if model["df"]
              else TruncatedMVN.create(np.zeros(d), model["R"], lower, np.inf))
        x, info = tm.sample(next(keys), draws, return_info=True)
        x = np.asarray(jax.block_until_ready(x))
        wall = time.perf_counter() - t0
        u = st.t.cdf(x, model["df"]) if model["df"] else st.norm.cdf(x)
        above = u >= 0.99
        field = margins.quantile(u)
        footprint = above.sum(axis=1)
        records.append(dict(
            kind="conditional", model=name, constrained=len(core), cells=d, draws=draws, time=wall,
            acceptance_rate_pilot=float(tm.acceptance_rate), acceptance_rate=float(info["acceptance_rate"]),
            num_accepted=int(info["num_accepted"]), bound_violations=int(info["bound_violations"]),
            constraints_hold=bool(np.all(x[:, core] >= lower[core])),
            mean_anomaly_K=field.mean(axis=0).tolist(), p_above_99=above.mean(axis=0).tolist(),
            core_mean_anomaly_quantiles={str(p): float(np.quantile(field[:, core].mean(axis=1), p))
                                         for p in (0.05, 0.5, 0.95)},
            footprint_quantiles={str(p): float(np.quantile(footprint, p)) for p in (0.05, 0.25, 0.5, 0.75, 0.95)},
            footprint_mean=float(footprint.mean()), footprints=footprint.tolist(), observed_date=str(days[peak]),
            observed_anomaly_K=A[peak].tolist(), observed_core_mean_anomaly_K=float(A[peak, core].mean()),
            observed_footprint=int(observed_above.sum()), observed_core_all_above=bool(observed_above[core].all()),
            observed_footprint_rank=float(np.mean(footprint <= observed_above.sum())),
            observed_core_mean_rank=float(np.mean(field[:, core].mean(axis=1) <= A[peak, core].mean())),
            example_fields_K=field[:4].tolist()))
        print({k: v for k, v in records[-1].items() if not isinstance(v, list)}, flush=True)


def comparison(records, models, regions, mc, Q_gp, keys, args):
    """tiltax, Genz QMC (SciPy; R mvtnorm), excursions::gaussint and plain Monte Carlo on the same problems."""
    problems, d = [], len(regions["all"])
    for name in ("empirical", "matern"):
        model = models[name]
        for region in ("nearest 64", "core", "nearest 256", "nearest 512", "all"):
            idx = regions[region]
            cov = model["R"][np.ix_(idx, idx)]
            for q in COMPARE:
                lower = np.full(len(idx), st.norm.ppf(q))
                ref = tiltax_log_p(model, idx, lower, next(keys), args.n_ref)
                runs = [tiltax_log_p(model, idx, lower, next(keys), args.n) for _ in range(4)]
                pid = f"{name}/{region}/{q}"
                rec = dict(kind="comparison", id=pid, model=name, region=region, cells=len(idx), q=q,
                           log10_p_ref=ref[0] / LN10, rel_err_ref=ref[1], n_ref=args.n_ref, results=[])
                for lp, rel, wall in runs[1:]:  # the first call compiles
                    rec["results"].append(dict(method="tiltax", n=args.n, log10_p=lp / LN10, rel_err=rel, time=wall))
                # SciPy's defaults start with about 1400 d points (over an hour at d = 963 on one core): only for
                # d <= 128; the runs with a tight abseps use about as many points as tiltax
                genz = [("scipy (abseps = P/1000)", dict(abseps=1e-3 * math.exp(ref[0]), releps=0.0,
                                                         maxpts=args.genz_maxpts))]
                if len(idx) <= 128:
                    genz.insert(0, ("scipy (defaults)", dict()))
                reps = 3 if len(idx) <= 128 else 2 if len(idx) <= 256 else 1
                for label, kw in genz:
                    for rep in range(1 if label == "scipy (defaults)" else reps):
                        t0 = time.perf_counter()
                        p = float(multivariate_normal(np.zeros(len(idx)), cov, **kw).cdf(
                            np.full(len(idx), np.inf), lower_limit=lower, rng=np.random.default_rng(rep)))
                        rec["results"].append(dict(method=label, log10_p=math.log10(p) if p > 0 else None,
                                                   time=time.perf_counter() - t0))
                k = mc[name][0][region, q]
                rec["results"].append(dict(method="plain Monte Carlo", n=args.mc, count=k,
                                           log10_p=math.log10(k / args.mc) if k else None, time=mc[name][1]))
                records.append(rec)
                if name == "matern":  # as excursions is used: the sparse precision of the whole field, with the cells
                    # outside the region unconstrained (the marginal of a GMRF on a region is not sparse)
                    Q, lower_Q = Q_gp, np.full(d, -np.inf)
                    lower_Q[idx] = lower
                else:
                    Q, lower_Q = np.linalg.inv(cov), lower
                problems.append(dict(id=pid, lower=lower, Q=Q, lower_Q=lower_Q, S=cov, p_ref=math.exp(ref[0]),
                                     reps=reps))
                print({k: v for k, v in rec.items() if k != "results"}, flush=True)
                for r in rec["results"]:
                    print("   ", r, flush=True)
    if args.rscript:
        by_id = {r["id"]: r for r in records if r["kind"] == "comparison"}
        for r in run_r(args.rscript, problems, n_iter=args.n, maxpts=args.genz_maxpts):
            P = float(r["P"]) if r["P"] is not None else 0.0
            by_id[r["id"]]["results"].append(dict(method=r["method"], log10_p=math.log10(P) if P > 0 else None,
                                                  error=r["E"], time=r["time"]))
            print(r, flush=True)


if __name__ == "__main__":
    main()
