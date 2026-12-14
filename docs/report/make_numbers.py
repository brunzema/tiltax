"""Turns benchmarks/results/*.json into LaTeX tables and number macros for tiltax.tex.

    uv run python docs/report/make_numbers.py

Writes generated/numbers.tex (\\benchdef{key}{value}, used in the text as \\bench{key}) and generated/tab_*.tex. Every
benchmark number in the write-up comes from here, so a rerun of the benchmarks only needs a rerun of this script.
"""

import json
import math
import re
from collections import defaultdict
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = Path(os.environ.get("TILTAX_RESULTS", HERE.parents[1] / "benchmarks" / "results"))
OUT = HERE / "generated"

VARIANTS = [("original", "float64"), ("tiltax-cpu", "float64"), ("tiltax-cpu", "float32"), ("tiltax-gpu", "float64"),
            ("tiltax-gpu", "float32"), ("tiltax-gpu-warp", "float32")]
SHORT = {("original", "float64"): "orig", ("tiltax-cpu", "float64"): "cpu64", ("tiltax-cpu", "float32"): "cpu32",
         ("tiltax-gpu", "float64"): "gpu64", ("tiltax-gpu", "float32"): "gpu32",
         ("tiltax-gpu-warp", "float32"): "warp32"}


def load(name):
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def ms(seconds):
    """Milliseconds with about three significant digits, as a siunitx number."""
    x = 1e3 * seconds
    fmt = "{:.0f}" if x >= 100 else "{:.1f}" if x >= 10 else "{:.2f}" if x >= 1 else "{:.3f}"
    return r"\num{" + fmt.format(x) + "}"


def sig(x, digits=2):
    """A number rounded to `digits` significant digits (integers above 100), as a siunitx number."""
    if abs(x) >= 100:
        return r"\num{" + f"{x:.0f}" + "}"
    return r"\num{" + f"{x:.{digits}g}" + "}"


def sci(x, digits=2):
    """A number in scientific notation with `digits` significant digits, as a siunitx number (math mode)."""
    return r"\num{" + f"{x:.{digits - 1}e}" + "}"


def _cells(row):
    """The cells of a generated table row (None for rules and headers)."""
    body = row.rstrip()
    if not body.endswith(r"\\") or body.startswith(("\\midrule", "\\cmidrule", "\\multicolumn", "&")):
        return None
    return [c.strip() for c in body[:-2].rstrip().split(" & ")]


def _value(cell):
    """The number in a cell, or None: missing, failed, or marked as wrong or approximate (dagger, double dagger)."""
    if "dagger" in cell:
        return None
    m = re.search(r"\\num(?:\[[^]]*\])?\{([^}]*)\}", cell)
    try:
        return float(m.group(1)) if m else float(cell.strip("$").split(" ")[0])
    except ValueError:
        return None


def best(cell):
    return r"\best{" + cell + "}"


def bold_rows(rows, groups, pick=min):
    """Bolds the best value of each row within each group of column indices."""
    out = []
    for row in rows:
        cells = _cells(row)
        if cells is not None:
            for cols in groups:
                vals = {c: _value(cells[c]) for c in cols if c < len(cells)}
                vals = {c: v for c, v in vals.items() if v is not None}
                if vals:
                    b = pick(vals.values())
                    for c, v in vals.items():
                        if v == b:
                            cells[c] = best(cells[c])
            row = " & ".join(cells) + r" \\"
        out.append(row)
    return out


def exact(cells):
    """Rows of exact methods (approximate ones are marked with an asterisk in their label)."""
    return "$^*$" not in cells[0]


def ours_below(rows):
    """A light rule between the third-party rows and the first tiltax row below them."""
    i = next((k for k, r in enumerate(rows) if r.startswith("tiltax")), None)
    return rows if i in (None, 0) else rows[:i] + [r"\cmidrule(lr){1-5}"] + rows[i:]


def bold_columns(rows, cols, pick=min, eligible=lambda cells: True, keep=lambda cells, c: True):
    """Bolds the best value of each column in `cols` across the eligible rows (`keep(cells, c)` can veto a cell)."""
    table = [_cells(r) for r in rows]
    for c in cols:
        vals = {i: _value(t[c]) for i, t in enumerate(table) if t is not None and eligible(t) and keep(t, c)}
        vals = {i: v for i, v in vals.items() if v is not None}
        if vals:
            b = pick(vals.values())
            for i, v in vals.items():
                if v == b:
                    table[i][c] = best(table[i][c])
    return [" & ".join(t) + r" \\" if t is not None else r for t, r in zip(table, rows)]


def main():
    runs = [load(f"sampling_{b}") for b in ("original", "cpu", "gpu")]
    records = [r for run in runs if run for r in run["records"]]
    meta = next(run["meta"] for run in runs if run)
    vs_n_dims = sorted({r["d"] for r in records if r["n"] != meta["vs_d_samples"]})

    # The vs-n sweep comes first in each file and the vs-d sweep (n = vs_d_samples) second; both contain
    # (d in vs_n_dims, n = vs_d_samples), so take the first occurrence for vs-n and the last one for vs-d.
    vs_n, vs_d = {}, {}
    for r in records:
        key = (r["method"], r["dtype"])
        if r["d"] in vs_n_dims:
            vs_n.setdefault(key + (r["d"], r["n"]), r)
        if r["n"] == meta["vs_d_samples"]:
            vs_d[key + (r["d"],)] = r

    defs = {}

    def define(key, value):
        defs[key] = value

    OUT.mkdir(exist_ok=True)

    # Table: sampling time vs n.
    rows = []
    for d in vs_n_dims:
        ns = sorted({k[3] for k in vs_n if k[2] == d})
        for i, n in enumerate(ns):
            cells = [rf"\multirow{{{len(ns)}}}{{*}}{{{d}}}" if i == 0 else "", rf"$10^{{{len(str(n)) - 1}}}$"]
            for v in VARIANTS:
                r = vs_n.get(v + (d, n))
                cells.append(ms(r["sample"]) if r else "--")
            rows.append(" & ".join(cells) + r" \\")
        rows.append(r"\midrule")
    rows = bold_rows(rows[:-1], [range(2, 2 + len(VARIANTS))])
    (OUT / "tab_sampling_n.tex").write_text("\n".join(rows) + "\n")

    # Table: setup and sampling time vs d.
    rows = []
    ds = sorted({k[2] for k in vs_d})
    for d in ds:
        acc = vs_d.get(("tiltax-gpu", "float64", d)) or vs_d.get(("tiltax-cpu", "float64", d))
        cells = [str(d), f"{acc['acceptance']:.2f}" if acc else "--"]
        for v in [("original", "float64"), ("tiltax-cpu", "float64"), ("tiltax-gpu", "float64")]:
            r = vs_d.get(v + (d,))
            cells.append(ms(r["setup"]) if r else "--")
        for v in VARIANTS:
            r = vs_d.get(v + (d,))
            cells.append(ms(r["sample"]) if r else "--")
        rows.append(" & ".join(cells) + r" \\")
    rows = bold_rows(rows, [range(2, 5), range(5, 5 + len(VARIANTS))])
    (OUT / "tab_scaling_d.tex").write_text("\n".join(rows) + "\n")

    # Headline numbers for the text.
    n_max = max(k[3] for k in vs_n)
    for d in vs_n_dims:
        orig = vs_n.get(("original", "float64", d, n_max))
        for v in VARIANTS:
            r = vs_n.get(v + (d, n_max))
            if r is None:
                continue
            tag = f"{SHORT[v]}-d{d}-nmax"
            define(f"time-{tag}", sig(r["sample"], 2))
            define(f"rate-{tag}", sci(n_max / r["sample"], 2))
            if orig and v != ("original", "float64"):
                define(f"spd-{tag}", sig(orig["sample"] / r["sample"], 2))
                define(f"spd-total-{tag}", sig((orig["setup"] + orig["sample"]) / (r["setup"] + r["sample"]), 2))
    define("nmax", rf"10^{{{len(str(n_max)) - 1}}}")
    for (method, dtype, d, n), r in vs_n.items():  # sampling times at every n, e.g. time-gpu32-d100-n6
        define(f"time-{SHORT[(method, dtype)]}-d{d}-n{len(str(n)) - 1}", sig(r["sample"], 2))
    for (method, dtype, d, n), r in vs_n.items():  # speedups over the original at every n, e.g. spd-warp32-d10-n6
        orig = vs_n.get(("original", "float64", d, n))
        if orig and method != "original":
            define(f"spd-{SHORT[(method, dtype)]}-d{d}-n{len(str(n)) - 1}", sig(orig["sample"] / r["sample"], 2))
            define(f"spd-total-{SHORT[(method, dtype)]}-d{d}-n{len(str(n)) - 1}",  # setup included
                   sig((orig["setup"] + orig["sample"]) / (r["setup"] + r["sample"]), 2))

    def ratio_range(num, den, n_min):
        vals = [vs_n[num + k[2:]]["sample"] / vs_n[k]["sample"] for k in vs_n
                if k[:2] == den and k[3] >= n_min and num + k[2:] in vs_n]
        return (min(vals), max(vals)) if vals else None

    for tag, num, den in [("gpu-f64-over-f32", ("tiltax-gpu", "float64"), ("tiltax-gpu", "float32")),
                          ("orig-over-cpu64", ("original", "float64"), ("tiltax-cpu", "float64")),
                          ("orig-over-cpu32", ("original", "float64"), ("tiltax-cpu", "float32")),
                          ("orig-over-gpu64", ("original", "float64"), ("tiltax-gpu", "float64")),
                          ("orig-over-gpu32", ("original", "float64"), ("tiltax-gpu", "float32"))]:
        rng = ratio_range(num, den, 10**5)
        if rng:
            define(f"{tag}-min", sig(rng[0], 2))
            define(f"{tag}-max", sig(rng[1], 2))

    pairs = [(k, k2) for k in list(vs_n) + list(vs_d) if k[:2] == ("tiltax-gpu", "float32")
             for k2 in [("tiltax-gpu-warp", "float32") + k[2:]] if k2 in vs_n or k2 in vs_d]
    ratios = [((vs_n.get(k) or vs_d.get(k))["sample"] / (vs_n.get(k2) or vs_d.get(k2))["sample"]) for k, k2 in pairs]
    if ratios:
        define("jax-over-warp-min", sig(min(ratios), 2))
        define("jax-over-warp-max", sig(max(ratios), 2))

    for d in ds:
        for v in VARIANTS:
            r = vs_d.get(v + (d,))
            if r is None:
                continue
            define(f"setup-{SHORT[v]}-d{d}", sig(r["setup"], 2))
            define(f"sample-{SHORT[v]}-d{d}", sig(r["sample"], 2))
            define(f"setup-{SHORT[v]}-d{d}-ms", sig(1e3 * r["setup"], 2))
            define(f"sample-{SHORT[v]}-d{d}-ms", sig(1e3 * r["sample"], 2))
            if "acceptance" in r and v[1] == "float64":
                define(f"acc-d{d}", f"{r['acceptance']:.2f}")
        orig = vs_d.get(("original", "float64", d))
        for v in VARIANTS[1:]:
            r = vs_d.get(v + (d,))
            if orig and r:
                define(f"spd-sample-{SHORT[v]}-d{d}", sig(orig["sample"] / r["sample"], 2))
                define(f"spd-setup-{SHORT[v]}-d{d}", sig(orig["setup"] / r["setup"], 2))
    define("dmax", str(max(ds)))
    define("vsdn", rf"10^{{{len(str(meta['vs_d_samples'])) - 1}}}")

    # Compile times (first call minus best call; runs that hit the compilation cache are excluded).
    for backend in ("cpu", "gpu"):
        recs = [r for r in records if r["method"] == f"tiltax-{backend}"]
        for part in ("setup", "sample"):
            vals = sorted(r[f"compile_{part}"] for r in recs if r[f"compile_{part}"] > 0.05)
            if vals:
                define(f"compile-{backend}-{part}-min", sig(vals[0], 2))
                define(f"compile-{backend}-{part}-median", sig(vals[len(vals) // 2], 2))
                define(f"compile-{backend}-{part}-max", sig(vals[-1], 2))

    # Setup stages from the profile (milliseconds), e.g. \bench{profile-gpu-jax-d100-cholperm-ms}.
    for platform in ("gpu", "cpu"):
        prof = load(f"profile_{platform}")
        for r in prof["records"] if prof else []:
            for stage in ("cholperm", "tilting_solve", "acceptance_pilot", "setup_total", "walk", "sample_total"):
                if stage in r:
                    define(f"profile-{platform}-{r['backend']}-d{r['d']}-{stage.replace('_', '')}-ms",
                           sig(1e3 * r[stage], 2))

    applications(define)
    censored_gp(define)
    gp_classification(define)
    gpc_hyperparameters(define)
    batch_mes(define)
    expectation_gain(define)
    more_constraints(define)
    batch_mes_suite(define)
    hard_wall(define)
    liability(define)
    drone_gates(define)
    chance_squeeze(define)
    method_numbers(define)
    polytope_basis_auto(define)
    saturation(define)
    saturation(define, "saturation_rtx5090", "sat-rtx5090")
    saturation(define, "saturation_rtx6000", "sat-rtx6000")
    climate_extremes(define)
    credit_risk(define)
    truncated_mixture(define)
    multi_gpu(define)
    energy(define)
    (OUT / "tab_papers.tex").write_text(constrained_gp_papers(define))
    (OUT / "tab_polytope.tex").write_text(polytope_acceptance(define))
    (OUT / "tab_setup.tex").write_text(setup_speed(define))
    (OUT / "tab_order_search.tex").write_text(order_search(define))
    (OUT / "tab_ablation_setup.tex").write_text(ablation_setup(define))
    (OUT / "tab_ablation_walk.tex").write_text(ablation_walk(define))
    tn_setup_check(define)
    (OUT / "tab_baselines.tex").write_text(baselines(define))
    extras(define)
    devices(define)

    env = {b: run["environment"] for b, run in zip(("original", "cpu", "gpu"), runs) if run}
    if "gpu" in env:
        define("env-gpu", env["gpu"]["device"])
        define("env-jax", env["gpu"]["jax"])
        define("env-python", env["gpu"]["python"])
    if "cpu" in env:
        define("env-cpu", env["cpu"]["cpu"])
        define("env-numpy", env["cpu"]["numpy"])
        define("env-scipy", env["cpu"]["scipy"])

    lines = ["% Generated by make_numbers.py from benchmarks/results/*.json; do not edit."]
    lines += [rf"\benchdef{{{k}}}{{{v}}}" for k, v in sorted(defs.items())]
    (OUT / "numbers.tex").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(defs)} numbers and the tables to {OUT}")


def applications(define):
    """Numbers from the batch, probability and application benchmarks, where their result files exist."""
    for backend in ("gpu", "cpu", "original"):
        run = load(f"batch_{backend}")
        for r in run["records"] if run else []:
            tag = f"batch-{backend}{r['dtype'][5:]}-d{r['d']}-B{r['B']}"
            define(f"{tag}-total", sig(r["total"], 2))
            define(f"{tag}-total-ms", sig(1e3 * r["total"], 2))
            define(f"{tag}-rate", sci(r["B"] * r["n"] / r["total"], 2))
            define(f"{tag}-problems", sci(r["B"] / r["total"], 2))
            if "setup" in r:  # the original has no separate setup timing
                define(f"{tag}-setup", sig(r["setup"], 2))
                define(f"{tag}-rounds", str(r["max_rounds"]))
        if run and backend != "original":
            define(f"batch-{backend}-all-accepted", "yes" if all(r["all_accepted"] for r in run["records"]) else "no")
            define(f"batch-{backend}-max-rounds", str(max(r["max_rounds"] for r in run["records"])))

    for backend in ("gpu", "cpu"):
        run = load(f"probability_{backend}")
        for r in run["records"] if run else []:
            tag = f"prob-{backend}{r['dtype'][5:]}-d{r['d']}-n{len(str(r['budget'])) - 1}"
            define(f"{tag}-time", sig(r["time"], 2))
            define(f"{tag}-time-ms", sig(1e3 * r["time"], 2))
            define(f"{tag}-relerr", sci(r["rel_err"], 2))
            define(f"{tag}-reported", sci(r["reported_rel_err"], 1))
            define(f"prob-truth-d{r['d']}", sci(math.exp(r["log_prob_true"]), 2))

    run = load("app_prob_best")
    for r, extra in zip(run["records"], run["meta"]["extras"]) if run else []:
        tag = f"pbest-N{r['N']}"
        for key in ("time_tiltax", "time_mc", "time_genz_per_problem", "time_genz_all_extrapolated"):
            define(f"{tag}-{key.replace('_', '')}", sig(r[key], 2))
        define(f"{tag}-sump", f"{r['sum_p']:.4f}")
        define(f"{tag}-maxerr-pct", f"{100 * r['max_rel_err']:.1f}")
        define(f"{tag}-minp-log10", f"{math.floor(math.log10(r['min_p'])):d}" if r["min_p"] > 0 else r"$-\\infty$")
        errs = sorted(extra["rel_err"])
        define(f"{tag}-medianerr", sci(errs[len(errs) // 2], 1))
        define(f"{tag}-belowmc", str(r["num_p_below_mc_resolution"]))
        define(f"{tag}-mcdraws", sci(r["mc_draws"], 1))
        # Reported relative errors of the candidates that are not astronomically unlikely.
        p_i, err = extra["p"], extra["rel_err"]
        likely = sorted(e for p, e in zip(p_i, err) if p >= 1e-30)
        define(f"{tag}-likely-maxerr", f"{100 * likely[-1]:.1f}")
        define(f"{tag}-likely-medianerr", sci(likely[len(likely) // 2], 1))
        poor = [(p, e) for p, e in zip(p_i, err) if p >= 1e-30 and e > 0.1]
        define(f"{tag}-poor-count", str(len(poor)))
        if poor:
            define(f"{tag}-poor-minerr", f"{100 * min(e for _, e in poor):.0f}")
            define(f"{tag}-poor-maxerr", f"{100 * max(e for _, e in poor):.0f}")

    run = load("app_state_estimation")
    short = {"Kalman smoother": "kalman", "projection": "proj", "truncation": "trunc", "MAP / MHE": "mhe",
             "particle smoother (equal time)": "pfeq", "particle smoother (8x time)": "pfeight",
             "exact (tiltax)": "exact"}
    cases = {"well-specified": "ws", "impacts": "imp"}
    for r in run["records"] if run else []:
        if r["case"] in cases and r["method"] in short:
            tag = f"se-{cases[r['case']]}-{short[r['method']]}"
            for key in ("rmse_p_near", "cov_p_near", "width_p_near", "rmse_v_near", "cov_v_near", "rmse_p", "cov_p",
                        "brier", "calibration", "dev_p_near", "dev_event"):
                if math.isfinite(r[key]):
                    define(f"{tag}-{key.replace('_', '')}", r"\num{" + f"{r[key]:.3f}" + "}")
            for key in ("rmse_p_near", "rmse_v_near", "brier"):
                if f"{key}_vs_exact" in r:  # the ratio to the exact posterior's metric, and its excess in percent
                    define(f"{tag}-{key.replace('_', '')}-ratio", f"{r[key + '_vs_exact']:.2f}")
                    define(f"{tag}-{key.replace('_', '')}-pct", f"{100 * (r[key + '_vs_exact'] - 1):.0f}")
            for key in ("cov_p_near", "calibration"):
                lo, hi = r[key + "_ci"]
                if math.isfinite(lo):
                    define(f"{tag}-{key.replace('_', '')}-lo", r"\num{" + f"{lo:.3f}" + "}")
                    define(f"{tag}-{key.replace('_', '')}-hi", r"\num{" + f"{hi:.3f}" + "}")
            define(f"se-{cases[r['case']]}-fraction-near", f"{100 * r['fraction_near']:.1f}")
            define(f"se-{cases[r['case']]}-event-rate", f"{100 * r['event_rate']:.0f}")
            define("se-replicates", str(r["replicates"]))
            define("se-samples", str(r["draws"]))
    checks = [r for r in run["records"] if r["method"] == "checks"] if run else []
    if checks:
        define("se-min-acceptance", f"{min(r['min_acceptance'] for r in checks):.2f}")
        define("se-all-accepted", "yes" if all(r["all_accepted"] for r in checks) else "no")
        define("se-mhe-bvls", sci(max(r["mhe_vs_bvls"] for r in checks), 1))
        define("se-mhe-kkt", sci(max(r["mhe_kkt"] for r in checks), 1))
    timing = {r["method"]: r for r in run["records"] if r["case"] == "timing"} if run else {}
    for name, r in timing.items():
        if name in short:
            define(f"se-{short[name]}-wall", sig(r["wall"], 2))
            define(f"se-{short[name]}-wall-ms", sig(1e3 * r["wall"], 2))
            define(f"se-{short[name]}-compile", sig(r["compile"], 2))
            if "particles" in r:
                define(f"se-{short[name]}-particles", str(r["particles"]))
    if "exact (tiltax)" in timing:
        define("se-wall-ms", sig(1e3 * timing["exact (tiltax)"]["wall"], 2))
    if "original-one-replicate" in timing:
        one = timing["original-one-replicate"]["time"]
        define("se-original", sig(one, 2))
        define("se-original-all", sig(timing["exact (tiltax)"]["replicates"] * one, 2))

    run = load("app_probit")
    if run:
        recs = run["records"]
        med = [r["ess_per_s_iid"] / r["ess_per_s_gibbs_median"] for r in recs]
        worst = [r["ess_per_s_iid"] / r["ess_per_s_gibbs_min"] for r in recs]
        define("probit-ratio-median-min", sig(min(med), 2))
        define("probit-ratio-median-max", sig(max(med), 2))
        define("probit-ratio-worst-min", sig(min(worst), 2))
        define("probit-ratio-worst-max", sig(max(worst), 2))
        if all("num_accepted" in r for r in recs):
            define("probit-all-complete", "yes" if all(r["num_accepted"] >= r["num_samples"] for r in recs) else "no")
            define("probit-rounds-max", str(max(r["rounds"] for r in recs)))
        if all("acceptance" in r for r in recs):
            m, e = f"{min(r['acceptance'] for r in recs):.1e}".split("e")
            define("probit-acc-min", rf"{m}\times10^{{{int(e)}}}")
        others = [r["max_abs_z_mean_diff"] for r in recs if (r["n_obs"], r["p"]) != (200, 400)]
        define("probit-maxz-others-min", f"{min(others):.1f}")
        define("probit-maxz-others-max", f"{max(others):.1f}")
    for r in run["records"] if run else []:
        tag = f"probit-{r['n_obs']}x{r['p']}"
        define(f"{tag}-timeiid", sig(r["time_iid"], 2))
        define(f"{tag}-essiid", sci(r["ess_per_s_iid"], 2))
        define(f"{tag}-essgibbsmin", sci(r["ess_per_s_gibbs_min"], 2))
        define(f"{tag}-essgibbsmedian", sci(r["ess_per_s_gibbs_median"], 2))
        define(f"{tag}-maxz", f"{r['max_abs_z_mean_diff']:.1f}")
        define("probit-chains", str(r["num_chains"]))
        define("probit-iters", str(r["num_iters"]))
        define("probit-burnin", str(r["burn_in"]))
        define("probit-samples", str(r["num_samples"]))


MISSING = r"\textbf{??}"


def devices(define):
    """The device of every result file, for captions: \bench{device-<file stem>}."""
    for path in sorted(RESULTS.glob("*.json")):
        env = json.loads(path.read_text()).get("environment", {})
        if not env:
            continue
        gpu = env.get("platform") == "gpu"
        define(f"device-{path.stem}", env.get("device", "?") if gpu else f"{env.get('cpu', '?')} (CPU)")
        define(f"cpu-{path.stem}", env.get("cpu", "?"))
        if env.get("cpu_count"):
            define(f"cores-{path.stem}", str(env["cpu_count"]))


CENSORED = {"exact (tiltax)": "exact", "ignore upper limits": "ignore", "limit as detection": "limit",
            "half limit as detection": "half", "oracle (no censoring)": "oracle"}


def _points_tag(points):
    k = round(math.log10(points))
    return f"1e{k}" if 10**k == points else str(points)


def censored_gp(define):
    """app_censored_gp.json: real light curve, likelihood checks, and the simulation study."""
    run = load("app_censored_gp")

    def check(method, points, log_p, seconds, rel_err=None):
        tag = f"cens-check-{method}-{_points_tag(points)}"
        if log_p is not None:
            define(f"{tag}-logp", f"{log_p:.3f}" if method == "tiltax" else f"{log_p:.2f}")
        define(f"{tag}-time", sig(seconds, 2))
        define(f"{tag}-time-ms", sig(1e3 * seconds, 2))
        if rel_err is not None:
            define(f"{tag}-err", sci(rel_err, 1))  # relative error of P = absolute error of log P

    for r in run["records"] if run else []:
        part = r["part"]
        if part == "real-timing":
            define("cens-T", str(r["T"]))
            define("cens-ncens", str(r["censored"]))
            define("cens-ndet", str(r["T"] - r["censored"]))
            define("cens-grid", str(r["grid_points"]))
            define("cens-grid-wall", sig(r["wall"], 2))
            define("cens-per-lik-ms", sig(1e3 * r["per_likelihood"], 2))
            define("cens-grid-maxrelerr", sci(r["max_rel_err"], 1))
        elif part == "real":
            m = CENSORED[r["method"]]
            for key in ("mu", "log_sigma", "log_tau"):
                define(f"cens-real-{m}-{key.replace('_', '')}", f"{r[key]:.2f}")
            (s_lo, s_hi), (t_lo, t_hi) = r["intervals"][1], r["intervals"][2]
            define(f"cens-real-{m}-sigma", f"{10 ** r['log_sigma']:.2f}")
            define(f"cens-real-{m}-sigma-int", f"{10 ** s_lo:.2f}--{10 ** s_hi:.2f}")
            define(f"cens-real-{m}-tau", f"{10 ** r['log_tau']:.1f}")
            define(f"cens-real-{m}-tau-int", f"{10 ** t_lo:.1f}--{10 ** t_hi:.1f}")
            if "grid_points" in r:
                define(f"cens-real-{m}-gridpoints", str(r["grid_points"]))
            if "time" in r:
                define(f"cens-real-{m}-time", sig(r["time"], 2))
        elif part == "real-imputation":
            define("cens-imp-samples", str(r["n_samples"]))
            define("cens-imp-time", sig(r["time"], 2))
            define("cens-imp-acc", sci(r["acceptance"], 2))
            define("cens-imp-dim", str(r["projected_dim"]))
            define("cens-imp-complete", "yes" if r["num_accepted"] >= r["n_samples"] else "no")
        elif part == "real-single-likelihood":
            define("cens-dim", str(r["dim"]))
            check("tiltax", 4096, r["tiltax_log_p"], r["tiltax_time"], r["tiltax_rel_err"])
            check("genz", 10**6, r.get("genz_log_p"), r["genz_time"])
        elif part == "real-likelihood-check":  # {method: "genz" | "tiltax", points, log_p, time, rel_err?}
            check(r["method"], r["points"], r.get("log_p"), r["time"], r.get("rel_err"))
        elif part in ("simulation-summary", "simulation-tobit-summary"):  # the Tobit study (censored at a limit)
            m = CENSORED[r["method"]]
            for j, name in enumerate(("mu", "logsigma", "logtau")):
                define(f"cens-sim-{m}-bias-{name}", f"{r['bias'][j]:+.2f}")
                define(f"cens-sim-{m}-sd-{name}", f"{r['sd'][j]:.2f}")
                define(f"cens-sim-{m}-cov-{name}", f"{r['coverage_90'][j]:.2f}")
            define("cens-sim-n", str(r["sims"]))
            define("cens-sim-cov-se", f"{math.sqrt(0.9 * 0.1 / r['sims']):.2f}")  # of a 90% coverage, binomial
            define("cens-sim-T", str(r["T"]))
            define("cens-sim-censored", f"{100 * r['censored_fraction']:.0f}")
            define("cens-sim-time", sig(r["seconds_per_sim"], 2))  # median wall time per light curve, all methods
            truth = r["truth"]
            define("cens-sim-truth-mu", f"{truth[0]:g}")
            define("cens-sim-truth-sigma", f"{10 ** truth[1]:.2g}")
            define("cens-sim-truth-tau", f"{10 ** truth[2]:.3g}")

    # Genz's two estimates differ by this factor (both without a warning).
    recs = run["records"] if run else []
    genz = {}
    for r in recs:
        if r["part"] == "real-likelihood-check" and r["method"] == "genz" and r.get("log_p") is not None:
            genz[r["points"]] = r["log_p"]
        elif r["part"] == "real-single-likelihood" and r.get("genz_log_p") is not None:
            genz.setdefault(10**6, r["genz_log_p"])
    if len(genz) >= 2:
        define("cens-genz-factor", f"{math.exp(max(genz.values()) - min(genz.values())):.2f}")

    # Tables: posteriors on the real light curve, and bias/coverage in the simulation study.
    # the approximations first, then the exact likelihood (and the oracle as a reference) below a rule
    labels = [("ignore", "ignore limits"), ("limit", "limit as value"), ("half", "half limit as value"),
              ("exact", "exact (tiltax)"), ("oracle", "oracle (uncensored)")]
    real = {CENSORED[r["method"]]: r for r in recs if r["part"] == "real"}
    rows = []
    for m, label in labels[:4]:
        if m == "exact":
            rows.append(r"\midrule")
        r = real.get(m)
        if r is None:
            rows.append(" & ".join([label] + [MISSING] * 3) + r" \\")
            continue
        (m_lo, m_hi), (s_lo, s_hi), (t_lo, t_hi) = r["intervals"]
        rows.append(" & ".join([label, f"${r['mu']:.2f}$ [${m_lo:.2f}, {m_hi:.2f}$]",
                                f"{10 ** r['log_sigma']:.2f} [{10 ** s_lo:.2f}, {10 ** s_hi:.2f}]",
                                f"{10 ** r['log_tau']:.1f} [{10 ** t_lo:.1f}, {10 ** t_hi:.1f}]"]) + r" \\")
    (OUT / "tab_censored_real.tex").write_text("\n".join(rows) + "\n")
    summ = {CENSORED[r["method"]]: r for r in recs if r["part"] in ("simulation-summary", "simulation-tobit-summary")}
    rows = []
    for m, label in labels:
        if m == "exact":
            rows.append(r"\midrule")
        r = summ.get(m)
        if r is None:
            rows.append(" & ".join([label] + [MISSING] * 6) + r" \\")
            continue
        rows.append(" & ".join([label] + [f"${b:+.2f}$" for b in r["bias"]] + [f"{c:.2f}" for c in r["coverage_90"]])
                    + r" \\")
    # No bold: with 60 light curves a coverage has a standard error of about 0.04, more than most of the differences
    # between the methods that come close to the oracle.
    (OUT / "tab_censored_sim.tex").write_text("\n".join(rows) + "\n")


def gp_classification(define):
    """app_gp_classification.json: exact posterior and evidence against Laplace and elliptical slice sampling."""
    run = load("app_gp_classification")
    recs = run["records"] if run else []
    exact = next((r for r in recs if r["method"] == "exact (tiltax)"), None)
    laplace = next((r for r in recs if r["method"] == "Laplace"), None)
    ess = [r for r in recs if r["method"] == "elliptical slice"]
    curve = next((r for r in recs if r["method"] == "evidence-curve"), None)
    if exact:
        define("gpc-n", str(exact["n"]))
        define("gpc-dim", str(2 * exact["n"]))
        define("gpc-exact-time", sig(exact["time"], 2))
        define("gpc-exact-time-ms", sig(1e3 * exact["time"], 2))
        define("gpc-exact-samples", str(exact["num_accepted"]))
        define("gpc-exact-acc", sci(exact["acceptance"], 2))
        define("gpc-exact-logev", f"{exact['log_evidence']:.2f}")
        define("gpc-exact-logev-err", sci(exact["evidence_rel_err"], 1))
    if laplace:
        define("gpc-laplace-time-ms", sig(1e3 * laplace["time"], 2))
        define("gpc-laplace-logev", f"{laplace['log_evidence']:.2f}")
        define("gpc-laplace-meanerr", f"{laplace['mean_abs_error']:.3f}")
        define("gpc-laplace-maxerr", f"{laplace['max_abs_error']:.3f}")
        if exact:
            define("gpc-laplace-gap", f"{abs(exact['log_evidence'] - laplace['log_evidence']):.2f}")
    for r in ess:
        tag = f"gpc-ess-c{r['chains']}-i{r['iters']}"
        define(f"{tag}-time", sig(r["time"], 2))
        define(f"{tag}-meanerr", f"{r['mean_abs_error']:.4f}")
        define(f"{tag}-maxerr", f"{r['max_abs_error']:.3f}")
    if ess:
        best = max(ess, key=lambda r: r["chains"] * r["iters"])
        define("gpc-ess-best-chains", str(best["chains"]))
        define("gpc-ess-best-iters", str(best["iters"]))
        define("gpc-ess-best-time", sig(best["time"], 2))
        define("gpc-ess-best-meanerr", f"{best['mean_abs_error']:.4f}")
        define("gpc-ess-best-maxerr", f"{best['max_abs_error']:.3f}")
    if curve:
        define("gpc-curve-points", str(curve["points"]))
        define("gpc-curve-time", sig(curve["time"], 2))
        define("gpc-curve-maxrelerr", sci(curve["max_rel_err"], 1))


def gpc_hyperparameters(define):
    """app_gpc_hyperparameters.json: evidence maps and type-II ML with exact, Laplace and EP evidence (Ionosphere)."""
    run = load("app_gpc_hyperparameters")
    if not run:
        return
    recs = run["records"]
    for r in recs:
        if r["part"] == "map":
            define(f"gpch-map-{r['method']}-time", sig(r["time"], 2))
            define("gpch-map-points", str(r["points"]))
            define("gpch-n", str(r["n"]))
        if r["part"] == "map-gap":
            define(f"gpch-map-{r['method']}-maxgap", sig(r["max_abs_gap"], 2))
            define(f"gpch-map-{r['method']}-mediangap", sig(r["median_abs_gap"], 2))
            define("gpch-map-maxrelerr", sig(100 * r["max_rel_err_exact"], 2))
    log_acc = min(min(row) for row in run["meta"]["extra"]["log_acceptance"])
    define("gpch-map-minacc-log10", str(math.floor(log_acc / math.log(10))))
    define("gpch-map-minacc", sci(math.exp(log_acc), 1))
    rel = [x for row in run["meta"]["extra"]["exact_rel_err"] for x in row]  # the acceptance where the error peaks
    acc = [x for row in run["meta"]["extra"]["log_acceptance"] for x in row]
    define("gpch-map-maxrelerr-acc", sci(math.exp(acc[rel.index(max(rel))]), 1))
    ml2 = [r for r in recs if r["part"] == "ml2"]
    splits = sorted({r["split"] for r in ml2})
    define("gpch-splits", str(len(splits)))
    define("gpch-steps", str(ml2[0]["steps"]))
    by = {(r["method"], r["split"]): r for r in ml2}
    values = {}
    for m in ("exact", "laplace", "ep"):
        rs = [by[(m, k)] for k in splits]

        def avg(key, rs=rs):
            return sum(r[key] for r in rs) / len(rs)

        values[m] = dict(nll_own=avg("test_nll_own"), nll_exact=avg("test_nll_exact"), step=avg("time_per_step"))
        define(f"gpch-{m}-ell", sig(avg("lengthscale"), 2))
        define(f"gpch-{m}-sf", sig(avg("signal_std"), 2))
        define(f"gpch-{m}-nll-own", f"{avg('test_nll_own'):.3f}")
        define(f"gpch-{m}-nll-exact", f"{avg('test_nll_exact'):.3f}")
        define(f"gpch-{m}-err-own", f"{100 * avg('test_err_own'):.1f}")
        define(f"gpch-{m}-err-exact", f"{100 * avg('test_err_exact'):.1f}")
        define(f"gpch-{m}-step-ms", sig(1e3 * avg("time_per_step"), 2))
        define(f"gpch-{m}-acc", sci(min(r["acceptance"] for r in rs), 1))
        define(f"gpch-{m}-preddiff", f"{max(r['max_abs_pred_diff'] for r in rs):.3f}")
        gaps = [by[("exact", k)]["exact_log_evidence"] - by[(m, k)]["exact_log_evidence"] for k in splits]
        define(f"gpch-{m}-dlogev", f"{sum(gaps) / len(gaps):.2f}")
        define(f"gpch-{m}-dlogev-max", f"{max(gaps):.2f}")
    define("gpch-relerr-max", sig(max(r["exact_log_evidence_rel_err"] for r in ml2), 1))
    # table cells with the best value of each column in bold (lowest test NLL, fastest step)
    for key, macro, fmt in [("nll_own", "nll-own", lambda v: f"{v:.3f}"), ("nll_exact", "nll-exact", lambda v: f"{v:.3f}"),
                            ("step", "step-ms", lambda v: sig(1e3 * v, 2))]:
        top = min(v[key] for v in values.values())
        for m, v in values.items():
            cell = fmt(v[key])
            define(f"gpch-{m}-{macro}-cell", best(cell) if fmt(top) == cell else cell)


def batch_mes(define):
    """app_batch_mes.json: exact batch MES information gain against GIBBON."""
    run = load("app_batch_mes")
    if not run:
        return
    recs = run["records"]
    for r in recs:
        if r["part"] == "q1-check":
            define("mes-q1-diff", sci(r["max_abs_diff"], 1))
            define("mes-q1-max", f"{r['max_value']:.3f}")
        if r["part"] == "random":
            q = r["q"]
            define(f"mes-q{q}-spearman", f"{r['spearman']:.2f}")
            define(f"mes-q{q}-time", sig(r["time_exact"], 2))
            define(f"mes-q{q}-time-gibbon", ms(r["time_gibbon"]))
            define(f"mes-q{q}-best", f"{r['exact_best']:.2f}")
            define(f"mes-q{q}-gibbonbest", f"{r['exact_of_gibbon_best']:.2f}")
            define("mes-batches", str(r["batches"]))
            define("mes-fstars", str(r["fstars"]))
    greedy = {(r["method"], r["q"]): r for r in recs if r["part"] == "greedy"}
    qmax = max(q for _, q in greedy)
    define("mes-qmax", str(qmax))
    for m in ("exact", "gibbon"):
        define(f"mes-greedy-{m}", f"{greedy[(m, qmax)]['exact_gain']:.2f}")
    same = max(q for q in range(1, qmax + 1)
               if greedy[("exact", q)]["x"][:q] == greedy[("gibbon", q)]["x"][:q])
    define("mes-greedy-same", str(same))
    if same < qmax:  # the first point where the two batches differ
        for m in ("exact", "gibbon"):
            define(f"mes-greedy-next-{m}", f"{greedy[(m, same + 1)]['exact_gain']:.2f}")
    # With observation noise, each (batch, f*) costs one box problem for P and one per draw of y given f*
    # (num_y = 64 in batch_mes.exact_gain).
    rq = next((r for r in recs if r["part"] == "random"), None)
    if rq:
        define("mes-boxes", rf"\num{{{rq['batches'] * rq['fstars'] * (1 + 64)}}}")
    define("mes-greedy-se-min", f"{min(r['se'] for r in greedy.values()):.2g}")
    define("mes-greedy-se-max", f"{max(r['se'] for r in greedy.values()):.2g}")


def expectation_gain(define):
    """check_expectation_gain.json: effective samples per proposal of `expectation` over accept-reject."""
    run = load("check_expectation_gain")
    if not run:
        return
    orth = [r for r in run["records"] if r["problem"].startswith("orthant")]
    gpc = [r for r in run["records"] if r["problem"].startswith("GPC")]
    for tag, rs in (("orth", orth), ("gpc", gpc)):
        define(f"exg-{tag}-min", sig(min(r["gain"] for r in rs), 2))
        define(f"exg-{tag}-max", sig(max(r["gain"] for r in rs), 2))
        define(f"exg-{tag}-accmin", sci(min(r["acceptance"] for r in rs), 1) if tag == "gpc"
               else sig(min(r["acceptance"] for r in rs), 2))
        define(f"exg-{tag}-accmax", sig(max(r["acceptance"] for r in rs), 2))


def more_constraints(define):
    """check_more_constraints.json: rejection rows and pass rates with and without reduce_constraints."""
    run = load("check_more_constraints")
    if not run:
        return
    for r in run["records"]:
        tag = f"mc-d{r['d']}-{'reduced' if r['constraints'] == 'reduced' else 'all'}"
        define(f"{tag}-onesided", str(r["one_sided"]))
        define(f"{tag}-rejrows", str(r["rejection_rows"]))
        x = r["extra_acceptance"]
        define(f"{tag}-pass", sci(x, 2) if x < 0.01 else f"{x:.4f}" if x > 0.99 else f"{x:.3f}")
        define(f"mc-d{r['d']}-time", sig(r["time_reduce"], 2))
        define(f"{tag}-tiltacc", f"{r['tilting_acceptance']:.3f}")
        total = r["tilting_acceptance"] * r["extra_acceptance"]
        define(f"{tag}-total", sci(total, 2) if total < 0.01 else f"{total:.3f}")


def batch_mes_suite(define):
    """app_batch_mes_suite.json: greedy GIBBON vs greedy exact batches on random GP problems, scored exactly."""
    run = load("app_batch_mes_suite")
    if not run:
        return
    recs = run["records"]
    pairs = {}
    for r in recs:
        pairs.setdefault((r["dim"], r["seed"]), {})[r["method"]] = r
    qmax = len(recs[0]["gains"])
    define("mess-qmax", str(qmax))
    for dim in sorted({k[0] for k in pairs}):
        ps_ = [v for k, v in pairs.items() if k[0] == dim]
        define(f"mess-d{dim}-problems", str(len(ps_)))
        for q in (2, 4, qmax):
            ratios = sorted(v["gibbon"]["gains"][q - 1] / v["exact"]["gains"][q - 1] for v in ps_)
            # both batches are scored on the same samples of f*: the paired standard error where the file has it
            se = lambda v, q=q: (v["exact"]["paired_se"][q - 1] if "paired_se" in v["exact"]
                                 else math.hypot(v["exact"]["ses"][q - 1], v["gibbon"]["ses"][q - 1]))
            better = sum(v["exact"]["gains"][q - 1] - v["gibbon"]["gains"][q - 1] > 2 * se(v) for v in ps_)
            mid = len(ratios) // 2
            median = ratios[mid] if len(ratios) % 2 else 0.5 * (ratios[mid - 1] + ratios[mid])
            define(f"mess-d{dim}-q{q}-median", f"{median:.2f}")
            define(f"mess-d{dim}-q{q}-min", f"{ratios[0]:.2f}")
            define(f"mess-d{dim}-q{q}-max", f"{ratios[-1]:.2f}")
            define(f"mess-d{dim}-q{q}-better", str(better))
        same = sorted(v["gibbon"]["same_prefix"] for v in ps_)
        define(f"mess-d{dim}-same-median", str(same[len(same) // 2]))
        define(f"mess-d{dim}-same-first", str(sum(x >= 1 for x in same)))  # problems whose first points agree
    define("mess-time", sig(max(r["time_select_both"] for r in recs), 2))
    # At q = qmax: in how many problems GIBBON's batch carries less information, and by how many paired standard
    # errors it is ahead in the others.
    q = qmax
    gain = lambda v, m: v[m]["gains"][q - 1]
    less = [v for v in pairs.values() if gain(v, "gibbon") < gain(v, "exact")]
    define("mess-problems", str(len(pairs)))
    define("mess-qmax-less", str(len(less)))
    ahead = [(gain(v, "gibbon") - gain(v, "exact")) / v["exact"].get("paired_se", v["exact"]["ses"])[q - 1]
             for v in pairs.values() if v not in less]
    if ahead:
        define("mess-qmax-ahead-z", f"{max(ahead):.1f}")
        define("mess-qmax-ahead-ratio", f"{max(gain(v, 'gibbon') / gain(v, 'exact') for v in pairs.values()):.2f}")


def hard_wall(define):
    """app_hard_wall.json: walks and free fields above a hard wall."""
    run = load("app_hard_wall")
    if not run:
        return
    recs = run["records"]
    define("hw-beta", f"{run['meta']['beta']:.4f}")
    oned = sorted((r for r in recs if r["part"] == "1d"), key=lambda r: r["n"])
    for r in oned:
        tag = f"hw-1d-n{r['n']}"
        define(f"{tag}-gap", f"{r['gap_mid_mean']:.3f}")
        define(f"{tag}-se", f"{r['gap_mid_se']:.3f}")
        define(f"{tag}-acc", f"{r['acceptance']:.2g}")
        define(f"{tag}-time", sig(r["time"], 2))
    if oned:
        define("hw-1d-nmax", str(oned[-1]["n"]))
        define("hw-1d-draws", f"{oned[0]['draws']:,}".replace(",", r"\,"))
        define("hw-1d-maxz", f"{max(abs(r['gap_mid_mean'] - r['beta']) / r['gap_mid_se'] for r in oned):.1f}")
    ex = sorted((r for r in recs if r["part"] == "2d"), key=lambda r: r["L"])
    wt = sorted((r for r in recs if r["part"] == "2d-weighted"), key=lambda r: r["L"])
    for r in ex:
        tag = f"hw-2d-L{r['L']}"
        define(f"{tag}-log10p", f"{r['log_p'] / math.log(10):.1f}")
        define(f"{tag}-acc", _acc(r["acceptance"]))
        define(f"{tag}-time", sig(r["time"], 2))
        define(f"{tag}-center", f"{r['center_mean']:.2f}")
        define(f"{tag}-freesd", f"{r['free_center_sd']:.2f}")
    for r in wt:
        tag = f"hw-w-L{r['L']}"
        define(f"{tag}-log10p", f"{r['log_p'] / math.log(10):.0f}")
        define(f"{tag}-essfrac", f"{r['ess'] / r['proposals']:.2g}")
        define(f"{tag}-center", f"{r['center_mean']:.2f}")
        define(f"{tag}-time", sig(r["time"], 2))
        define(f"{tag}-freesd", f"{r['free_center_sd']:.2f}")
    if ex and wt:
        define("hw-draws", str(ex[0]["draws"]))
        define("hw-Lmax", str(ex[-1]["L"]))
        define("hw-wLmax", str(wt[-1]["L"]))
        define("hw-wdmax", str(wt[-1]["d"]))
        pts = sorted({(r["L"], r["center_mean"]) for r in ex + wt})
        x = [math.log(L) for L, _ in pts]
        y = [h for _, h in pts]
        mx, my = sum(x) / len(x), sum(y) / len(y)
        slope = sum((a - mx) * (b - my) for a, b in zip(x, y)) / sum((a - mx) ** 2 for a in x)
        define("hw-slope", f"{slope:.2f}")
        define("hw-ess-min", f"{min(r['ess'] / r['proposals'] for r in wt):.2g}")


def liability(define):
    """app_liability.json (GPU) and app_liability_r.json (CPU, with CRAN LTFHPlus): LT-FH++ posterior liabilities."""
    run = load("app_liability")
    if not run:
        return
    recs = run["records"]
    tl = sorted((r for r in recs if r["kind"] == "tiltax"), key=lambda r: r["probands"])
    gb = sorted((r for r in recs if r["kind"] == "gibbs"), key=lambda r: r["probands"])
    big, g = tl[-1], gb[-1]
    define("liab-probands", rf"\num{{{big['probands']}}}")
    define("liab-tiltax-wall", sig(big["wall"], 2))
    define("liab-tiltax-us", sig(1e6 * big["per_proband"], 2))
    define("liab-tiltax-se", sci(big["mean_se"], 2))
    define("liab-tiltax-rmse", sci(big["ref_rmse"], 2))
    define("liab-tiltax-stdz", f"{big['ref_std_z']:.2f}")
    define("liab-tiltax-minlogp", f"{big['min_log_p'] / math.log(10):.1f}")
    define("liab-gibbs-wall", sig(g["wall"], 3))
    define("liab-gibbs-us", sig(1e6 * g["per_proband"], 3))
    define("liab-gibbs-se", sci(g["mean_se"], 2))
    define("liab-gibbs-over-tiltax", sig(g["wall"] / big["wall"], 2))
    define("liab-gibbs-var-ratio", sig((g["mean_se"] / big["mean_se"]) ** 2, 2))
    ref = next(r for r in recs if r["kind"] == "reference")
    define("liab-ref-probands", rf"\num{{{ref['probands']}}}")
    define("liab-ref-points", rf"2^{{{int(math.log2(ref['n']))}}}")
    for r in recs:
        if r["kind"] == "ltfh_check":
            tag = {"control, 0 affected parents": "c0", "control, 1 affected parent": "c1",
                   "case, 2 affected parents": "a2"}[r["config"]]
            define(f"liab-check-{tag}", f"{r['estimate']:.3f}")
            define(f"liab-check-{tag}-quad", f"{r['quadrature']:.3f}")
            define(f"liab-check-{tag}-pub", f"{r['published']:.2f}")
        if r["kind"] == "calibration":
            define("liab-cal-probands", rf"\num{{{r['probands']}}}")
            define("liab-cal-slope", f"{r['slope']:.3f}")
            define("liab-cal-slope-se", f"{r['slope_se']:.3f}")
            define("liab-cal-intercept", f"{r['intercept']:.4f}")
    rej = [r for r in recs if r["kind"] == "rejection"]
    if rej:
        define("liab-rej-families", str(len(rej)))
        define("liab-rej-maxz", f"{max(abs(r['z']) for r in rej):.1f}")
    sw = {r["n"]: r for r in recs if r["kind"] == "sweep_tiltax"}
    sg = {r["n_sim"]: r for r in recs if r["kind"] == "sweep_gibbs"}
    if sw and sg:  # tiltax's cheapest lattice that matches the Gibbs default's error
        target = sg[max(sg)]["rmse"]
        n = min(k for k, r in sw.items() if r["rmse"] <= target)
        define("liab-match-n", str(n))
        define("liab-match-speedup", sig(sg[max(sg)]["per_proband"] / sw[n]["per_proband"], 2))
    pub = run["meta"]["published_ltfhplus"]
    define("liab-pub-ms-core", sig(1e3 * pub["single_core_s_per_family"], 2))
    cpu = load("app_liability_r")
    if cpu:
        lt = next(r for r in cpu["records"] if r["kind"] == "ltfhplus")
        tc = next(r for r in cpu["records"] if r["kind"] == "tiltax")
        define("liab-r-families", rf"\num{{{lt['probands']}}}")
        define("liab-r-workers", str(lt["workers"]))
        define("liab-r-wall", sig(lt["wall"], 2))
        define("liab-r-ms-core", sig(1e3 * lt["per_proband_core"], 2))
        define("liab-r-se", sci(lt["mean_se"], 2))
        define("liab-r-version", lt["version"])
        define("liab-cpu-tiltax-wall", sig(tc["wall"], 2))
        define("liab-cpu-over-r", sig(lt["wall"] / tc["wall"], 2))
        define("liab-cpu-err-ratio", f"{lt['mean_se'] / tc['mean_se']:.0f}")  # LTFHPlus's standard error over tiltax's
        define("liab-r-over-gpu", sig(lt["per_proband"] / big["per_proband"], 2))
        # LTFHPlus on the GPU cohort, extrapolated from its time per proband on these cores
        define("liab-r-cohort-hours", sig(lt["per_proband"] * big["probands"] / 3600, 2))
        cpu_name = re.sub(r"\((R|TM)\)|\s*\d+-Core Processor", "", cpu["environment"].get("cpu", "?"))
        define("liab-r-cpu", re.sub(r"^(AMD|Intel) ", "", cpu_name).strip())
        define("liab-r-stdz", f"{lt['vs_tiltax_std_z']:.2f}")


def drone_gates(define):
    """app_drone_gates.json: a drone flying a two-storey course in gusts under a joint chance constraint."""
    run = load("app_drone_gates")
    if not run:
        return
    by = {(r["method"], r["delta"]): r for r in run["records"]}
    deltas = sorted({d for _, d in by})
    exact = [by[("exact", d)] for d in deltas]
    boole = [by[("boole", d)] for d in deltas]
    step = [by[("per-step", d)] for d in deltas]
    pct = lambda x: f"{100 * x:.2g}"
    define("dg-delta-min", pct(deltas[0]))
    define("dg-delta-max", pct(deltas[-1]))
    define("dg-steps", str(run["meta"]["extra"]["steps"]))
    define("dg-exact-maxrel", f"{100 * max(abs(r['violation_mc'] / r['delta'] - 1) for r in exact):.1f}")
    define("dg-exact-maxz", f"{max(abs(r['violation_mc'] - r['delta']) / r['violation_se'] for r in exact):.1f}")
    define("dg-boole-frac-min", f"{min(r['violation_mc'] / r['delta'] for r in boole):.2f}")
    define("dg-boole-frac-max", f"{max(r['violation_mc'] / r['delta'] for r in boole):.2f}")
    define("dg-step-riskier-min", f"{min(r['violation_mc'] / r['delta'] for r in step):.1f}")
    define("dg-step-riskier-max", f"{max(r['violation_mc'] / r['delta'] for r in step):.1f}")
    extra = [b["cost"] / e["cost"] - 1 for b, e in zip(boole, exact)]
    define("dg-boole-extra-min", f"{100 * min(extra):.1f}")
    define("dg-boole-extra-max", f"{100 * max(extra):.1f}")
    planned = [b["effort"] / e["effort"] - 1 for b, e in zip(boole, exact)]
    define("dg-boole-extra-planned-min", f"{100 * min(planned):.1f}")
    define("dg-boole-extra-planned-max", f"{100 * max(planned):.1f}")
    shown = run["meta"]["extra"]["shown_delta"]
    for name, tag in (("exact", "exact"), ("boole", "boole"), ("per-step", "step")):
        r = by[(name, shown)]
        define(f"dg-{tag}-shown-viol", pct(r["violation_mc"]))
        define(f"dg-{tag}-shown-clear", f"{r['clearance']:.2f}")
        define(f"dg-{tag}-shown-collision", pct(r["collision_mc"]))
    define("dg-shown-delta", pct(shown))
    define("dg-collision-share-min", f"{100 * min(r['collision_mc'] / r['violation_mc'] for r in by.values()):.0f}")
    define("dg-collision-share-max", f"{100 * max(r['collision_mc'] / r['violation_mc'] for r in by.values()):.0f}")
    median = lambda xs: (sorted(xs)[len(xs) // 2] + sorted(xs)[(len(xs) - 1) // 2]) / 2
    define("dg-exact-time-median", f"{median([r['time'] for r in exact]):.1f}")
    for name, rs in (("exact", exact), ("boole", boole)):  # seconds per solve, one decimal
        define(f"dg-{name}-time-min", f"{min(r['time'] for r in rs):.1f}")
        define(f"dg-{name}-time-max", f"{max(r['time'] for r in rs):.1f}")
    define("dg-tiltax-vs-mc", sci(max(abs(r["violation_tiltax"] - r["violation_mc"]) / r["violation_mc"]
                                      for r in by.values()), 1))
    define("dg-device", "CPU" if run["environment"].get("platform") == "cpu" else "GPU")
    per_eval = lambda rs: sorted(1e3 * r["time"] / r["evaluations"] for r in rs)[len(rs) // 2]  # median, ms
    define("dg-exact-ms-per-eval", sig(per_eval(exact), 2))
    define("dg-boole-ms-per-eval", sig(per_eval(boole), 2))
    define("dg-exact-evals-median", str(sorted(r["evaluations"] for r in exact)[len(exact) // 2]))
    define("dg-boole-evals-median", str(sorted(r["evaluations"] for r in boole)[len(boole) // 2]))


def chance_squeeze(define):
    """app_chance_squeeze.json: the car passing the truck while an oncoming car meets it (joint chance constraint)."""
    run = load("app_chance_squeeze")
    if not run:
        return
    extra = run["meta"]["extra"]
    pct = lambda x: f"{100 * x:.2g}"
    for scen in ("uncertain", "known"):
        tag = "cs" if scen == "uncertain" else "cs-known"
        recs = [r for r in run["records"] if r.get("scenario") == scen and r.get("experiment", "sweep") == "sweep"]
        by = {(r["method"], r["delta"]): r for r in recs}
        deltas = sorted({d for _, d in by})
        exact = [by[("exact-fe", d)] for d in deltas if by[("exact-fe", d)]["feasible"]]
        boole = [(by[("boole", d)], by[("exact-fe", d)]) for d in deltas if by[("boole", d)]["feasible"]]
        step = [by[("per-step", d)] for d in deltas]
        th = extra["thresholds"][scen]
        define(f"{tag}-min-boole", f"{100 * th['min_boole']:.2g}")
        define(f"{tag}-min-joint", f"{100 * th['min_joint']:.2g}")
        define(f"{tag}-exact-frac-min", f"{min(r['violation_mc'] / r['delta'] for r in exact):.3f}")
        define(f"{tag}-exact-frac-max", f"{max(r['violation_mc'] / r['delta'] for r in exact):.3f}")
        define(f"{tag}-exact-maxrel", f"{100 * max(abs(r['violation_mc'] / r['delta'] - 1) for r in exact):.1f}")
        define(f"{tag}-boole-frac-min", f"{min(b['violation_mc'] / b['delta'] for b, _ in boole):.2f}")
        define(f"{tag}-boole-frac-max", f"{max(b['violation_mc'] / b['delta'] for b, _ in boole):.2f}")
        define(f"{tag}-boole-extra-min", f"{100 * min(b['cost'] / e['cost'] - 1 for b, e in boole):.0f}")
        define(f"{tag}-boole-extra-max", f"{100 * max(b['cost'] / e['cost'] - 1 for b, e in boole):.0f}")
        define(f"{tag}-step-riskier-min", f"{min(r['violation_mc'] / r['delta'] for r in step):.1f}")
        define(f"{tag}-step-riskier-max", f"{max(r['violation_mc'] / r['delta'] for r in step):.1f}")
        define(f"{tag}-exact-time-min", sig(min(r["time"] for r in exact), 2))
        define(f"{tag}-exact-time-max", sig(max(r["time"] for r in exact), 2))
        define(f"{tag}-delta-min", pct(deltas[0]))
        define(f"{tag}-delta-max", pct(deltas[-1]))
        if scen == "uncertain":
            define("cs-coordinates", str(th["coordinates"]))
            e05 = by[("exact-fe", deltas[0])]
            define("cs-oncoming-share-smallest", f"{100 * e05['hit_oncoming_car'] / e05['violation_mc']:.0f}")
    define("cs-shown-delta", pct(extra["shown_delta"]))
    define("cs-device", "CPU" if run["environment"].get("platform") == "cpu" else "GPU")
    boole_times = [r["time"] for r in run["records"] if r.get("scenario") == "uncertain" and r["method"] == "boole"
                   and r.get("feasible", True) and "time" in r]
    define("cs-boole-time-max", sig(max(boole_times), 1))
    sweep = [r for r in run["records"] if r.get("scenario") == "uncertain" and "time" in r and r.get("feasible", True)]
    for method, tag in (("exact-fe", "exact"), ("boole", "boole")):
        ms = sorted(1e3 * r["time"] / r["evaluations"] for r in sweep if r["method"] == method)
        define(f"cs-{tag}-ms-per-eval", sig(ms[len(ms) // 2], 2))


def polytope_acceptance(define):
    """polytope_acceptance.json: convexity with bounds on a hat basis; the rows of tab:polytope and the text's numbers."""
    run = load("polytope_acceptance")
    if not run:
        return ""
    tight = [r for r in run["records"] if not r.get("loose")]
    loose = [r for r in run["records"] if r.get("loose")]
    # basis="auto" on the same problems (polytope_basis_auto.json, "--" where it did not run)
    auto = {r["d"]: r["auto"]["acceptance"] for r in (load("polytope_basis_auto") or {}).get("records", [])
            if r["family"] == "convex" and r["bound"] == 0.5 and not r.get("loose") and not r.get("prior")}
    rows = []
    for r in tight:
        cols = {"lin": r["linear"]["acceptance"], "def": r["default"]["acceptance"],
                "curv": r["second_differences_reversed"]["acceptance"], "fold": r["folded"]["acceptance"]}
        if r["d"] in auto:
            cols["auto"] = auto[r["d"]]
        top = max(cols, key=cols.get)
        cell = {k: (best(_acc(v)) if k == top else _acc(v)) for k, v in cols.items()}
        pieces = lambda v: max(v["max_pieces_lower"], v["max_pieces_upper"])
        rows.append(" & ".join([str(r["d"]), cell["lin"], f"${sci(r['linear']['pass_rate'], 2)}$",
                                _acc(r["linear"]["acceptance_subset"]), cell["def"], cell["curv"],
                                cell.get("auto", "--"), cell["fold"],
                                sig(r["second_differences_reversed"]["setup_warm_s"], 2),
                                f"{pieces(r['default'])} / {pieces(r['second_differences_reversed'])}"]) + r" \\")
        for k, v in cols.items():
            define(f"poly-{k}-d{r['d']}", _acc(v).strip("$") if v < 0.01 else _acc(v))
        define(f"poly-setup-d{r['d']}", sig(r["second_differences_reversed"]["setup_warm_s"], 2))
    if loose:
        acc = [v["acceptance"] for r in loose for v in (r["linear"], r["default"], r["second_differences_reversed"],
                                                        r["folded"])]
        spread = max(max(a) / min(a) - 1 for a in ([v["acceptance"] for v in (r["linear"], r["default"],
                     r["second_differences_reversed"], r["folded"])] for r in loose))
        define("poly-loose-spread", f"{100 * spread:.0f}")
        define("poly-loose-min", f"{min(acc):.2f}")
        define("poly-loose-max", f"{max(acc):.2f}")
        define("poly-loose-dmax", str(max(r["d"] for r in loose)))
    define("poly-dmax", str(max(r["d"] for r in tight)))
    return "\n".join(rows) + "\n"


def saturation(define, name="saturation", prefix="sat"):
    """saturation.json: throughput of one call against its size on the GPU, up to the end of device memory; the same
    sweep on other GPUs (saturation_<gpu>.json) under prefix sat-<gpu>."""
    run = load(name)
    if not run:
        return
    groups = defaultdict(list)
    for r in run["records"]:
        groups[(r["task"], r["d"], r["dtype"])].append(r)
    short = {"sample": "sample", "log_normalizer": "ln"}
    for (task, d, dtype), recs in groups.items():
        recs.sort(key=lambda r: r["n"])
        top = max(r["per_second"] for r in recs)
        tag = f"{prefix}-{short[task]}-d{d}-{'f32' if dtype == 'float32' else 'f64'}"
        define(f"{tag}-max", f"${sci(top, 2)}$")
        define(f"{tag}-n90", f"${sci(next(r['n'] for r in recs if r['per_second'] >= 0.9 * top), 1)}$")
        define(f"{tag}-nmax", f"${sci(recs[-1]['n'], 1)}$")
        if recs[-1].get("peak_bytes"):
            define(f"{tag}-peak", sig(recs[-1]["peak_bytes"] / 1e9, 2))
    for d in sorted({d for _, d, _ in groups}):
        f32, f64 = groups.get(("sample", d, "float32")), groups.get(("sample", d, "float64"))
        if f32 and f64:
            define(f"{prefix}-sample-d{d}-f32-over-f64", sig(max(r["per_second"] for r in f32)
                                                            / max(r["per_second"] for r in f64), 2))
    if run["meta"].get("bytes_limit"):
        define(f"{prefix}-mem-gb", f"{run['meta']['bytes_limit'] / 1e9:.0f}")


def climate_extremes(define):
    """app_climate_extremes.json: compound heat extremes in the Pacific Northwest (CPC daily maxima)."""
    run = load("app_climate_extremes")
    if not run:
        return
    recs = run["records"]
    data = next(r for r in recs if r["kind"] == "data")
    define("clim-cells", str(data["cells"]))
    define("clim-days", str(data["days"]))
    tag = {"empirical": "gauss", "t": "t", "matern": "matern"}
    p10 = lambda x: f"10^{{{x:.1f}}}"
    for r in recs:
        if r["kind"] == "footprint" and r["q"] == 0.99 and r["region"] in ("core", "all"):
            t = f"clim-{r['region']}-{tag[r['model']]}"
            define(f"{t}-p", p10(r["log10_p"]))
            define(f"{t}-days", sig(r["expected_days"], 2))
            if r["region"] == "core":
                define("clim-core-cells", str(r["cells"]))
                define("clim-core-record-days", str(r["record_days"]))
    fp = {(r["region"], r["model"]): r["log10_p"] for r in recs if r["kind"] == "footprint" and r["q"] == 0.99}
    define("clim-all-spread", f"{fp[('all', 't')] - fp[('all', 'empirical')]:.1f}")
    for model in ("empirical", "t"):  # record days against expected days, summed over regions of 64-256 cells
        rs = [r for r in recs if r["kind"] == "footprint" and r["q"] == 0.99 and r["model"] == model
              and r["region"].startswith("nearest") and 64 <= r["cells"] <= 256]
        if rs:
            define(f"clim-{tag[model]}-record-ratio",
                   sig(sum(r["record_days"] for r in rs) / sum(r["expected_days"] for r in rs), 2))
    # How each model tracks the record over the regions of the nearest cells that the record has events for:
    # the t copula's largest factor either way, the Matern field's excess at 4-16 cells, the Gaussian copula's
    # shortfall from 32 cells on.
    near = defaultdict(dict)
    for r in recs:
        if r["kind"] == "footprint" and r["q"] == 0.99 and r["region"].startswith("nearest") and r["record_days"]:
            near[r["model"]][r["cells"]] = r["record_days"] / r["expected_days"]
    if near["t"]:
        define("clim-t-track", f"{max(max(x, 1 / x) for x in near['t'].values()):.1f}")
    over = [1 / x for c, x in near["matern"].items() if 4 <= c <= 16]
    if over:
        define("clim-matern-over-min", f"{min(over):.1f}")
        define("clim-matern-over-max", f"{max(over):.1f}")
    under = [x for c, x in near["empirical"].items() if c >= 32]
    if under:
        define("clim-gauss-under-min", f"{min(under):.1f}")
        define("clim-gauss-under-max", f"{max(under):.1f}")
    for model in ("empirical", "t"):
        for region in ("core", "all"):
            w = {r["delta"]: r["log10_p"] for r in recs if r["kind"] == "warming" and r["model"] == model
                 and r["region"] == region and r["margins"] == "empirical"}
            if 0.0 in w and 2.0 in w:
                define(f"clim-rr2-{region}-{tag[model]}", sig(10 ** (w[2.0] - w[0.0]), 2))
    g = next(r for r in recs if r["kind"] == "gradient")
    define("clim-grad", f"{g['dlogp_ddelta']:.3f}")
    define("clim-grad-fd", f"{g['finite_difference']:.3f}")
    for c in (r for r in recs if r["kind"] == "conditional"):
        t = f"clim-cond-{tag[c['model']]}"
        define(f"{t}-rank", f"{100 * c['observed_footprint_rank']:.0f}")
        if c["model"] == "empirical":
            define("clim-cond-draws", str(c["draws"]))
            define("clim-cond-time", sig(c["time"], 2))
            define("clim-cond-acc", f"{c['acceptance_rate']:.2f}")
            q = c["footprint_quantiles"]
            define("clim-cond-fp-median", f"{q['0.5']:.0f}")
            define("clim-cond-fp-q05", f"{q['0.05']:.0f}")
            define("clim-cond-fp-q95", f"{q['0.95']:.0f}")
            define("clim-obs-footprint", str(c["observed_footprint"]))
            define("clim-cond-violations", str(c["bound_violations"]))
    comp = [r for r in recs if r["kind"] == "comparison"]
    err = defaultdict(list)
    for r in comp:
        for z in r["results"]:
            if z.get("log10_p") is not None and math.isfinite(z["log10_p"]):
                err[z["method"]].append(abs(z["log10_p"] - r["log10_p_ref"]))
    short = {"tiltax": "tiltax", "mvtnorm::pmvnorm": "mvtnorm", "scipy (abseps = P/1000)": "scipy",
             "excursions::gaussint": "excursions"}
    for method, t in short.items():
        if err[method]:
            define(f"clim-err-{t}", f"{max(err[method]):.2g}" if max(err[method]) < 1 else f"{max(err[method]):.1f}")
            define(f"clim-err-{t}-min", sci(min(err[method]), 1))
    genz = err["mvtnorm::pmvnorm"] + err["scipy (abseps = P/1000)"]
    if genz:
        define("clim-err-genz-min", sci(min(genz), 1))
        define("clim-err-genz-max", f"{max(genz):.2g}")
    define("clim-comp-n", str(len(comp)))
    big = min((r for r in comp if r["cells"] == data["cells"]), key=lambda r: r["log10_p_ref"], default=None)
    if big:
        define("clim-comp-pmin", p10(big["log10_p_ref"]))
        tm = lambda m: sorted(z["time"] for z in big["results"] if z["method"] == m)
        for method, t in short.items():
            if tm(method):
                define(f"clim-time-{t}", sig(tm(method)[len(tm(method)) // 2], 2))
    define("clim-mc", f"10^{{{int(round(math.log10(run['meta']['mc'])))}}}")


CREDIT_TAGS = {"GKS-A-10": "A", "GKS-B-10": "B", "GKS-C-5": "Cfive", "GKS-C-10": "C", "GKS-D-10": "D", "dense-10": "dense"}


def credit_risk(define):
    """app_credit_risk.json: basket credit risk in the GKS 21-factor portfolio and the BJZ t-copula portfolio."""
    run = load("app_credit_risk")
    if not run:
        return
    recs = run["records"]
    p10 = lambda p: rf"{p / 10 ** math.floor(math.log10(p)):.1f}\cdot10^{{{math.floor(math.log10(p))}}}"
    ms_ = lambda s: sig(1e3 * s, 2)
    define("cr-obligors", "1000")
    define("cr-rest", "990")

    # --- basket joint defaults. On the GPU the time of an estimate hardly depends on its budget (tiltax about 1 ms for
    # 2^10 to 2^16 points, the importance samplers about 20 ms for 2^12 to 2^18 draws), so an interpolation at equal
    # time is meaningless: every method is compared at its largest budget, and the times are given with it. SciPy's
    # Genz algorithm runs on the host CPU.
    probs = {r["problem"]: r for r in recs if r["kind"] == "joint_problem"}
    ratios_gl = {}
    top = lambda rs: max(rs, key=lambda r: r["n"])
    for problem, tag in CREDIT_TAGS.items():
        pr = probs.get(problem)
        if pr is None:
            continue
        define(f"cr-{tag}-p", p10(math.exp(pr["log_ref"])))
        define(f"cr-{tag}-b", f"{pr['b_mean']:.2f}")
        by = lambda m, problem=problem: [r for r in recs if r["kind"] == "joint" and r.get("problem") == problem
                                         and r["method"] == m]
        ref = top(by("tiltax"))
        define(f"cr-{tag}-time", ms_(ref["time"]))
        define(f"cr-{tag}-tiltax", sci(ref["median_error"], 2))
        for m, key in (("GL-CMC-QMC", "glqmc"), ("GL", "gl"), ("genz", "genz")):
            if by(m):
                e = top(by(m))
                define(f"cr-{tag}-{key}", sci(e["median_error"], 2))
                define(f"cr-{tag}-{key}-time", ms_(e["time"]))
                define(f"cr-{tag}-{key}-ratio", sig(e["median_error"] / ref["median_error"], 2))
                if key == "gl" and problem.endswith("-10"):  # the ten-name baskets
                    ratios_gl[tag] = e["median_error"] / ref["median_error"]
        naive = top(by("naive"))
        define(f"cr-{tag}-naive", sig(naive["median_error"], 2))
        if pr.get("check"):
            define("cr-dense-check", sci(abs(pr["check"]["gl_vs_ref"]), 1))
    if ratios_gl:
        define("cr-gl-ratio-min", sig(min(ratios_gl.values()), 2))
        define("cr-gl-ratio-max", sig(max(ratios_gl.values()), 2))
    joint = [r for r in recs if r["kind"] == "joint"]
    genz_bd = []  # Genz against tiltax, each at its largest budget, in cases B to D (ten names)
    for problem in ("GKS-B-10", "GKS-C-10", "GKS-D-10"):
        g = [r for r in joint if r.get("problem") == problem and r["method"] == "genz"]
        t = [r for r in joint if r.get("problem") == problem and r["method"] == "tiltax"]
        if g and t:
            genz_bd.append(top(g)["median_error"] / top(t)["median_error"])
    if genz_bd:
        define("cr-genz-bd-min", sig(min(genz_bd), 2))
        define("cr-genz-bd-max", sig(max(genz_bd), 2))
    for m, key in (("tiltax", "tiltax"), ("GL-CMC-QMC", "glqmc")):
        ts = [r["time"] for r in joint if r["method"] == m]
        if ts:
            define(f"cr-{key}-time-min", ms_(min(ts)))
            define(f"cr-{key}-time-max", ms_(max(ts)))
    gz = [r for r in joint if r["method"] == "genz" and r["n"] == max(x["n"] for x in joint if x["method"] == "genz")]
    if gz:
        define("cr-genz-n", rf"10^{{{round(math.log10(gz[0]['n']))}}}")
        define("cr-genz-time-min", ms_(min(r["time"] for r in gz)))
        define("cr-genz-time-max", ms_(max(r["time"] for r in gz)))
    naive = [r for r in recs if r["kind"] == "joint" and r["method"] == "naive"]
    nmax = max(r["n"] for r in naive)
    define("cr-naive-n", rf"2^{{{int(math.log2(nmax))}}}")
    define("cr-naive-time", ms_(max(r["time"] for r in naive if r["n"] == nmax)))

    # --- at least k of the 10 names
    kp = next((r for r in recs if r["kind"] == "kth_problem"), None)
    if kp:
        define("cr-k-pmax", sig(kp["tail"][1], 2))
        define("cr-k-pmin", p10(kp["tail"][9]))
        define("cr-k-pieces-max", str(max(kp["pieces"].values())))
    for case in ("A", "B"):
        rs = [r for r in recs if r["kind"] == "kth_all" and r.get("case") == case]
        for m, key in (("tiltax-disjoint", "tiltax"), ("GL-CMC-QMC", "glqmc")):
            err = [r["median_error"] for r in rs if r["method"] == m]
            if err:
                define(f"cr-k{case}-{key}-min", sci(min(err), 1))
                define(f"cr-k{case}-{key}-max", sci(max(err), 1))
                tm = sorted(r["time"] for r in rs if r["method"] == m)
                define(f"cr-k{case}-{key}-time-max", ms_(tm[-1]))
        n = [r for r in rs if r["method"] == "tiltax-disjoint"]
        if n:
            define("cr-k-points", str(n[0]["n"]))
        g = [r for r in rs if r["method"] == "GL-CMC-QMC"]
        if g:
            define("cr-k-gl-points", rf"2^{{{int(math.log2(g[0]['n']))}}}")
    kth = [r for r in recs if r["kind"] == "kth"]
    for k in (2, 5, 8):  # each at its largest budget, as for the joint defaults
        t = [r for r in kth if r["k"] == k and r["method"] == "tiltax-disjoint"]
        g = [r for r in kth if r["k"] == k and r["method"] == "GL-CMC-QMC"]
        if not t or not g:
            continue
        t, g = top(t), top(g)
        define(f"cr-k{k}-pieces", str(t["pieces"]))
        define(f"cr-k{k}-points", str(t["n"]))
        define(f"cr-k{k}-tiltax", sci(t["median_error"], 2))
        define(f"cr-k{k}-time", ms_(t["time"]))
        define(f"cr-k{k}-glqmc", sci(g["median_error"], 2))
        define(f"cr-k{k}-glqmc-time", ms_(g["time"]))
        ratio = g["median_error"] / t["median_error"]
        define(f"cr-k{k}-ratio", sig(ratio, 2) if ratio >= 1 else sig(1 / ratio, 2))  # the larger over the smaller
        define("cr-k-gl-top", rf"2^{{{int(math.log2(g['n']))}}}")
    kl = [(r, s) for r in kth if r["method"] == "tiltax-KL" for s in kth
          if s["method"] == "tiltax-disjoint" and s["k"] == r["k"] and s["n"] == r["n"]]
    if kl:
        ratios = [r["median_error"] / s["median_error"] for r, s in kl]
        define("cr-kl-ratio-min", sig(min(ratios), 1))
        define("cr-kl-ratio-max", sig(max(ratios), 2))
    tw = [(r, s) for r in kth if r["method"] == "GL-twist" for s in kth
          if s["method"] == "GL-CMC" and s["k"] == r["k"] and s["n"] == r["n"]]
    if tw:
        ratios = [r["median_error"] / s["median_error"] for r, s in tw]
        define("cr-twist-ratio", sig(sorted(ratios)[len(ratios) // 2], 2))

    # --- sensitivities
    gr = [r for r in recs if r["kind"] == "greeks"]
    for m, key in (("tiltax-disjoint", "tiltax"), ("GL-CMC-QMC", "glqmc")):
        e = [x for r in gr if r["method"] == m for x in (r["c_rel_error"], r["s_rel_error"])]
        if e:
            define(f"cr-grad-{key}-min", sci(min(e), 1))
            define(f"cr-grad-{key}-max", sci(max(e), 1))
            define(f"cr-grad-{key}-time-max", ms_(max(r["time"] for r in gr if r["method"] == m)))

    # --- the t copula (BJZ portfolio)
    tp = {(r["nu"], r["basket"]): r for r in recs if r["kind"] == "t_problem"}
    if tp:
        any_ = next(iter(tp.values()))
        define("cr-bjz-corr", f"{any_['loading'] ** 2:.4f}")
        if (12.0, 5) in tp:
            define("cr-bjz-p", sci(tp[(12.0, 5)]["p"], 3))
    ratios = []
    for (nu, size), pr in tp.items():
        tag = f"cr-t{nu:.0f}-{size}"
        define(f"{tag}-p", p10(pr["tail"][-1]))
        define(f"{tag}-gauss", p10(pr["gauss_tail"][-1]))
        by = lambda m, nu=nu, size=size: [r for r in recs if r["kind"] == "t_joint" and r.get("nu") == nu
                                          and r.get("basket") == size and r["method"] == m]
        ref = top(by("tiltax"))  # each at its largest budget, as for the Gaussian copula
        define(f"{tag}-tiltax", sci(ref["median_error"], 2))
        define(f"{tag}-time", ms_(ref["time"]))
        e = top(by("IS-t"))
        define(f"{tag}-ist", sci(e["median_error"], 2))
        define(f"{tag}-ist-time", ms_(e["time"]))
        ratios.append(e["median_error"] / ref["median_error"])
        gz = [r for r in by("genz") if r["n"] == 10**5]
        if gz:
            define(f"{tag}-genz", sig(100 * gz[0]["median_error"], 2))
    if ratios:
        define("cr-t-ratio-min", sig(min(ratios), 2))
        define("cr-t-ratio-max", sig(max(ratios), 2))
    genz_t = [100 * r["median_error"] for r in recs if r["kind"] == "t_joint" and r["method"] == "genz"
              and r["n"] == 10**5]
    if genz_t:
        define("cr-t-genz-min", sig(min(genz_t), 1))
        define("cr-t-genz-max", sig(max(genz_t), 2))
    tk = [r for r in recs if r["kind"] == "t_kth"]
    if tk:
        t = top([r for r in tk if r["method"] == "tiltax-disjoint"])
        g = top([r for r in tk if r["method"] == "IS-t"])
        define("cr-tk-tiltax", sci(t["median_error"], 2))
        define("cr-tk-time", ms_(t["time"]))
        define("cr-tk-points", str(t["n"]))
        define("cr-tk-ist", sci(g["median_error"], 2))
        define("cr-tk-ist-time", ms_(g["time"]))
        define("cr-tk-ist-n", rf"2^{{{int(math.log2(g['n']))}}}")
        define("cr-tk-ratio", sig(g["median_error"] / t["median_error"], 2))
        define("cr-tk-nu", f"{t['nu']:.0f}")
        define("cr-tk-k", str(t["k"]))
        define("cr-tk-pieces", str(t["pieces"]))

    # --- stress scenario
    sp = {r["copula"]: r for r in recs if r["kind"] == "scenario_problem"}
    sc = [r for r in recs if r["kind"] == "scenario"]
    for cop, tag in (("gauss", "sc"), ("t4", "sct")):
        r = sp.get(cop)
        if r is None:
            continue
        define(f"cr-{tag}-p", p10(math.exp(r["log_p_basket"])))
        define(f"cr-{tag}-acc", f"{r['acceptance_rate']:.2f}")
        define(f"cr-{tag}-mean-uncond", sig(r["unconditional"]["mean"], 3))
        define(f"cr-{tag}-mean-cond", rf"\num{{{round(r['reference']['mean'], -2):.0f}}}")
        define(f"cr-{tag}-q99-uncond", rf"\num{{{round(r['unconditional']['q99'], -1):.0f}}}")
        define(f"cr-{tag}-q99-cond", rf"\num{{{round(r['reference']['q99'], -2):.0f}}}")
        define(f"cr-{tag}-v", rf"\num{{{round(r['stress_level_v'], -1):.0f}}}")
        define(f"cr-{tag}-tail", f"{r['reference']['tail']:.3f}")
        define(f"cr-{tag}-zmean", f"{r['posterior_mean_Z'][0]:.1f}")
        define(f"cr-{tag}-zsd", f"{r['posterior_sd_Z'][0]:.1f}")
        define(f"cr-{tag}-ref-draws", rf"2^{{{int(math.log2(r['reference_draws']))}}}")
        if r.get("posterior_mean_W") is not None:
            define(f"cr-{tag}-w", f"{r['posterior_mean_W']:.2f}")
        t = next((s for s in sc if s["copula"] == cop and s["method"] == "tiltax" and s["n"] == 1024), None)
        if t:
            define(f"cr-{tag}-time", ms_(t["time"]))
        g = [s for s in sc if s["copula"] == cop and s["method"] == "GL"]
        if g:
            define(f"cr-{tag}-ess", f"{100 * min(s['ess'] / s['n'] for s in g):.0f}")
            define(f"cr-{tag}-gl-time-min", ms_(min(s["time"] for s in g)))
            define(f"cr-{tag}-gl-time-max", ms_(max(s["time"] for s in g)))
            define(f"cr-{tag}-gl-nmax", rf"2^{{{int(math.log2(max(s['n'] for s in g)))}}}")
        ts = [s for s in sc if s["copula"] == cop and s["method"] == "tiltax"]
        if ts:
            define(f"cr-{tag}-time-max", ms_(max(s["time"] for s in ts)))
            define(f"cr-{tag}-nmax", rf"2^{{{int(math.log2(max(s['n'] for s in ts)))}}}")
        nv = next((s for s in sc if s["copula"] == cop and s["method"] == "naive-rejection"), None)
        if nv:
            define(f"cr-{tag}-naive", sig(nv["expected_time_per_scenario"], 2))
    if "gauss" in sp and "t4" in sp:
        define("cr-sct-ratio", sig(math.exp(sp["t4"]["log_p_basket"] - sp["gauss"]["log_p_basket"]), 2))
        define("cr-sc-mean-ratio", sig(sp["gauss"]["reference"]["mean"] / sp["gauss"]["unconditional"]["mean"], 2))

    # --- checks of the baselines on P(L > x), and the BJZ benchmark by quadrature
    for r in recs:
        if r["kind"] == "gl_loss" and r["portfolio"] == "GKS-A":
            x = r["x"]
            define(f"cr-glloss-{x // 1000}k", sci(sum(r["p"]) / len(r["p"]), 2))
            if r.get("published") is not None:
                define(f"cr-glloss-{x // 1000}k-pub", f"{r['published']:g}")
    bj = {(r["param"], r["value"]): r for r in recs if r["kind"] == "bjz_exact"}
    if ("nu", 12.0) in bj:
        define("cr-bjz-base", sci(bj[("nu", 12.0)]["exact_gt"], 5))
    if ("rho", 0.4) in bj:
        r = bj[("rho", 0.4)]
        define("cr-bjz-rho-exact", sci(r["exact_gt"], 5))
        define("cr-bjz-rho-ckten", sci(r["published"]["ck10"], 3))
        define("cr-bjz-rho-cktwelve", sci(r["published"]["ck12"], 3))
        define("cr-bjz-rho-cktwelve-dev", sig(100 * abs(r["published"]["ck12"] / r["exact_gt"] - 1), 2))
        define("cr-bjz-rho-bjz-a", sci(r["published"]["bjz"][0], 3))
        define("cr-bjz-rho-bjz-b", sci(r["published"]["bjz"][1], 3))
    if ("n", 100) in bj:
        define("cr-bjz-ge", sci(bj[("n", 100)]["exact_ge"], 4))
        define("cr-bjz-ge-a", sci(bj[("n", 100)]["published"]["bjz"][0], 3))
        define("cr-bjz-ge-b", sci(bj[("n", 100)]["published"]["bjz"][1], 3))
    times = [r["time"] for r in bj.values()]
    if times:
        define("cr-bjz-time", sig(max(times), 1))


TM_METHODS = [("ignore", "EM ignoring the box"), ("TruncatedGaussianMixtures.jl", "Lee--Scott EM, TGMM.jl"),
              ("pygmmis", "pygmmis"), ("rejection SGD", "rejection SGD"),
              ("tiltax Lee-Scott EM", "Lee--Scott EM, tiltax"), ("tiltax MLE", "exact MLE (Adam), tiltax"),
              ("oracle", "oracle (untruncated)")]
TM_AWARE = ["TruncatedGaussianMixtures.jl", "pygmmis", "rejection SGD", "tiltax Lee-Scott EM", "tiltax MLE"]
TM_KEEPS = {0.85: "85", 0.55: "55", 0.3: "30", 0.2: "20"}  # the fractions per coordinate in the bottom table


def truncated_mixture(define):
    """app_truncated_mixture.json: Gaussian mixtures from truncated samples; the two halves of tab:truncated-mixture
    (generated/tab_truncated_mixture_{dims,mass}.tex) and the numbers of the text (medians over the data sets)."""
    run = load("app_truncated_mixture")
    if not run:
        return
    recs = run["records"]
    ok = lambda r: r.get("status", "ok") == "ok" and "kl_box" in r

    def med(rs, field):
        xs = sorted(r[field] for r in rs)
        return xs[len(xs) // 2] if len(xs) % 2 else 0.5 * (xs[len(xs) // 2 - 1] + xs[len(xs) // 2])
    dims, mass = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    for r in recs:
        if r["part"] == "dims" and ok(r):
            dims[r["d"]][r["method"]].append(r)
        elif r["part"] == "mass" and ok(r):
            mass[round(r["keep"], 3)][r["method"]].append(r)
    def cell(x):  # small values with a centred dot, narrower than siunitx's times; 0.00998 as 0.010, not 1.0e-02
        return sig(x, 2) if x >= 0.00995 else sci(x, 2).replace(r"\num{", r"\num[exponent-product=\cdot]{")
    # a fit counts only where it ran all its iterations (TruncatedGaussianMixtures.jl ran out of time at d = 8)
    done = lambda rs: [r for r in rs if r.get("iterations", 0) >= r.get("max_iter", 0)]

    def rows_of(groups, cols, fields):
        rows = []
        for m, label in TM_METHODS:
            if m in ("tiltax Lee-Scott EM", "oracle"):
                rows.append(r"\cmidrule(lr){1-" + str(1 + len(cols) * len(fields)) + "}")
            cells = [label]
            have = False
            for c in cols:
                rs = done(groups[c].get(m, []))
                have |= bool(rs)
                cells += [cell(med(rs, f)) if rs else "--" for f in fields]
            if have:
                rows.append(" & ".join(cells) + r" \\")
        # bold: the smallest divergences (the oracle is a reference) and the fastest fit that accounts for the box
        k = len(fields)
        rows = bold_columns(rows, [1 + i * k + j for i in range(len(cols)) for j in range(2)],
                            eligible=lambda cs: not cs[0].startswith("oracle"))
        if "wall" in fields:
            rows = bold_columns(rows, [1 + i * k + 2 for i in range(len(cols))],
                                eligible=lambda cs: cs[0] not in ("oracle (untruncated)", "EM ignoring the box"))
        return rows

    (OUT / "tab_truncated_mixture_dims.tex").write_text(
        "\n".join(rows_of(dims, [2, 8, 32], ["kl_box", "kl_full", "wall"])) + "\n")
    (OUT / "tab_truncated_mixture_mass.tex").write_text(
        "\n".join(rows_of(mass, list(TM_KEEPS), ["kl_box", "kl_full"])) + "\n")
    p_fmt = lambda p: sci(p, 2) if p < 1e-3 else sig(p, 2)
    for keep, tag in TM_KEEPS.items():
        define(f"tm-p{tag}", p_fmt(med(mass[keep]["oracle"], "p_true")))
        if mass[keep].get("pygmmis"):
            define(f"tm-pyg-time-p{tag}", sig(med(mass[keep]["pygmmis"], "wall"), 2))
    define("tm-p-max", p_fmt(med(mass[max(mass)]["oracle"], "p_true")))
    define("tm-p-min", p_fmt(med(mass[min(mass)]["oracle"], "p_true")))
    p_none = min(k for k in mass if "pygmmis" in mass[k])
    define("tm-pyg-pmin", p_fmt(med(mass[p_none]["oracle"], "p_true")))

    # P = 0.2 sweep over d
    ign = [r for g in dims.values() for r in g["ignore"]]
    inside = [100 * math.exp(r["log_p_fit"]) for r in ign]
    define("tm-ignore-inside-min", f"{min(inside):.0f}")
    define("tm-ignore-inside-max", f"{max(inside):.0f}")
    under = [(1 - r["p_true"]) / (1 - math.exp(r["log_p_fit"])) for r in ign]  # the unobserved mass, truth over fit
    define("tm-ignore-under-min", f"{min(under):.2g}")
    define("tm-ignore-under-max", f"{max(under):.2g}")
    span = lambda tag, vals, fmt: (define(f"tm-{tag}-min", fmt(min(vals))), define(f"tm-{tag}-max", fmt(max(vals))))
    span("ignore-pop", [med(g["ignore"], "kl_full") for g in dims.values()], lambda x: sig(x, 2))
    span("ignore-win", [med(g["ignore"], "kl_box") for g in dims.values()], lambda x: sig(x, 2))
    span("mle-win", [med(g["tiltax MLE"], "kl_box") for g in dims.values()], lambda x: sig(x, 2))
    span("mle-oracle", [med(g["tiltax MLE"], "kl_box") / med(g["oracle"], "kl_box") for g in dims.values()],
         lambda x: f"{x:.2g}")
    define("tm-ignore-pop-pmin", sig(med(mass[min(mass)]["ignore"], "kl_full"), 3))
    lo_d, hi_d = min(dims), max(dims)
    define("tm-mle-time-dmin", sig(med(dims[lo_d]["tiltax MLE"], "wall"), 2))
    define("tm-mle-time-dmax", sig(med(dims[hi_d]["tiltax MLE"], "wall"), 2))
    times = [med(g["tiltax MLE"], "wall") for g in list(dims.values()) + list(mass.values())]
    span("mle-time", times, lambda x: sig(x, 2))
    span("mle-time-mass", [med(g["tiltax MLE"], "wall") for g in mass.values()], lambda x: sig(x, 2))
    span("em-time", [med(g["tiltax Lee-Scott EM"], "wall") for g in list(dims.values()) + list(mass.values())],
         lambda x: sig(x, 2))
    iters = run["meta"]["settings"]["em_iters"]
    span("em-iter-ms", [1e3 * med(g["tiltax Lee-Scott EM"], "wall") / iters for g in dims.values()],
         lambda x: sig(x, 2))
    span("sgd-step-ratio", [med(g["rejection SGD"], "wall") / med(g["tiltax MLE"], "wall")
                            for g in list(dims.values()) + list(mass.values())], lambda x: f"{x:.2f}")
    span("pyg-over-em", [med(g["pygmmis"], "wall") / med(g["tiltax Lee-Scott EM"], "wall")
                         for g in list(dims.values()) + list(mass.values()) if g.get("pygmmis")], lambda x: sig(x, 2))
    pyg = [r for g in list(dims.values()) + list(mass.values()) for r in g.get("pygmmis", [])]
    span("pyg-time", [r["wall"] for r in pyg], lambda x: sig(x, 2))
    span("pyg-iter", [r["iterations"] for r in pyg], str)
    timed_out = [r for r in recs if r["method"] == "pygmmis" and r.get("status") == "timeout"]
    if timed_out:
        define("tm-pyg-timeout", sig(timed_out[0]["timeout"], 2))
        define("tm-pyg-timeout-d", str(timed_out[0]["d"]))
        define("tm-pyg-d32-sets", str(len(dims[max(dims)].get("pygmmis", []))))
    imputed = [float(m.group(1)) for r in recs if r.get("status") == "not run"
               for m in [re.search(r"about ([0-9.e+]+) samples", r.get("reason", ""))] if m]
    define("tm-pyg-imputed-min", sci(min(imputed), 2))
    define("tm-pyg-imputed-max", sci(max(imputed), 2))
    for d in dims:
        if dims[d].get("pygmmis"):
            define(f"tm-pyg-win-d{d}", cell(med(dims[d]["pygmmis"], "kl_box")))
        define(f"tm-mle-win-d{d}", cell(med(dims[d]["tiltax MLE"], "kl_box")))
        if d >= 8:  # population errors where the box keeps most of each marginal
            if dims[d].get("pygmmis"):
                define(f"tm-pyg-pop-d{d}", sig(med(dims[d]["pygmmis"], "kl_full"), 2))
            define(f"tm-mle-pop-d{d}", sig(med(dims[d]["tiltax MLE"], "kl_full"), 2))

    # training log-likelihoods: the exact fit against every other method (not the oracle), per data set
    sets = [(part, k, rep) for part, groups in (("dims", dims), ("mass", mass)) for k, g in groups.items()
            for rep in {r["rep"] for r in g["tiltax MLE"]}]
    behind = []
    for part, k, rep in sets:
        g = (dims if part == "dims" else mass)[k]
        own = next(r["loglik_train"] for r in g["tiltax MLE"] if r["rep"] == rep)
        others = [r["loglik_train"] for m, rs in g.items() if m not in ("tiltax MLE", "oracle") for r in rs
                  if r["rep"] == rep]
        behind.append(max(others) - own)
    define("tm-sets", str(len(sets)))
    define("tm-mle-best", str(sum(b <= 0 for b in behind)))
    define("tm-mle-behind-max", sci(max(behind), 2))

    def gap(g, m):  # the median over the data sets of the exact fit's training log-likelihood minus that of m
        own = {r["rep"]: r["loglik_train"] for r in g["tiltax MLE"]}
        return med([dict(x=own[r["rep"]] - r["loglik_train"]) for r in g[m] if r["rep"] in own], "x")
    span("sgd-gap", [gap(g, "rejection SGD") for g in dims.values()], lambda x: sci(x, 2))
    span("em-gap", [gap(dims[d], "tiltax Lee-Scott EM") for d in dims if d != hi_d], lambda x: sci(x, 2))
    define("tm-em-gap-dmax", f"{gap(dims[hi_d], 'tiltax Lee-Scott EM'):.2f}")
    define("tm-sgd-gap-pmax", sci(gap(mass[max(mass)], "rejection SGD"), 2))
    define("tm-sgd-gap-pmin", f"{gap(mass[min(mass)], 'rejection SGD'):.2g}")
    k4 = p_none  # the smallest P at which pygmmis ran
    define("tm-pyg-gap-plast", f"{gap(mass[k4], 'pygmmis'):.2g}")
    define("tm-pyg-win-plast", f"{med(mass[k4]['pygmmis'], 'kl_box'):.2g}")
    define("tm-mle-win-plast", f"{med(mass[k4]['tiltax MLE'], 'kl_box'):.2g}")

    # the mass sweep at d = 8
    span("mle-win-mass", [med(g["tiltax MLE"], "kl_box") for g in mass.values()], lambda x: f"{x:.2g}")
    define("tm-mle-pop-pmax", f"{med(mass[max(mass)]['tiltax MLE'], 'kl_full'):.2g}")
    define("tm-mle-pop-pmin", f"{med(mass[min(mass)]['tiltax MLE'], 'kl_full'):.2g}")
    define("tm-oracle-pop-mass", f"{med(mass[max(mass)]['oracle'], 'kl_full'):.2g}")
    sgd = {k: g["rejection SGD"] for k, g in mass.items()}
    acc = lambda k: med(sgd[k], "accepted_median")
    define("tm-sgd-acc-pmax", sci(acc(max(mass)), 2))
    define("tm-sgd-acc-p30", f"{acc(0.3):.0f}")
    define("tm-sgd-acc-pmin", f"{acc(min(mass)):.0f}")
    none = [r["steps_without_acceptance"] for r in sgd[min(mass)]]
    define("tm-sgd-none-min", str(min(none)))
    define("tm-sgd-none-max", str(max(none)))
    define("tm-sgd-relerr", f"{100 / math.sqrt(acc(min(mass))):.0f}")
    define("tm-sgd-nats", rf"\num{{{round(run['meta']['settings']['n_obs'] / math.sqrt(acc(min(mass))), -2):.0f}}}")
    define("tm-sgd-win-pmin", cell(med(sgd[min(mass)], "kl_box")))
    define("tm-mle-win-pmin", f"{med(mass[min(mass)]['tiltax MLE'], 'kl_box'):.2g}")

    # TruncatedGaussianMixtures.jl and R tmvtnorm
    tg = [r for r in recs if r["part"] == "dims" and r["method"] == "TruncatedGaussianMixtures.jl"]
    for d in sorted({r["d"] for r in tg}):
        rs = [r for r in tg if r["d"] == d and r.get("iter_time_median")]
        if rs:
            t = med(rs, "iter_time_median")
            ms_ = f"{1e3 * t:#.2g}".rstrip(".")
            define(f"tm-tgmm-iter-d{d}", rf"\num{{{ms_}}}\,ms" if t < 0.1 else rf"{sig(t, 2)}\,s")
            if all(r["iterations"] == r["max_iter"] for r in rs):
                define(f"tm-tgmm-win-d{d}", cell(med(rs, "kl_box")))
                define(f"tm-em-win-d{d}", cell(med(dims[d]["tiltax Lee-Scott EM"], "kl_box")))
            else:
                define(f"tm-tgmm-iters-d{d}", str(min(r["iterations"] for r in rs)))
    st = run["meta"]["settings"]
    define("tm-tgmm-limit", sig(st["tgmm_time_limit"], 2))
    define("tm-tgmm-long", sig(st["tgmm_long_timeout"], 2))
    mo = {(r["method"].split()[0], r["d"]): r for r in recs if r["part"] == "moments"}
    for d in (8, 16, 32):
        define(f"tm-r-time-d{d}", sig(mo[("R", d)]["time"], 2))
    define("tm-r-em-min", f"{st['K'] * mo[('R', 32)]['time'] / 60:.0f}")  # minutes per EM iteration, K components
    define("tm-tiltax-mom-ms", sig(1e3 * mo[("tiltax", 32)]["time"], 2))
    define("tm-r-cov-err", sci(mo[("R", 32)]["cov_err"], 2))
    define("tm-tiltax-cov-err", sig(mo[("tiltax", 32)]["cov_err"], 2))
    ep = [r for r in recs if r["part"] == "em_points" and r["n_qmc"] == 8192]
    if ep:
        define("tm-em8192-win", f"{med(ep, 'kl_box'):.2g}")
        define("tm-em8192-time", sig(med(ep, "wall"), 2))
    define("tm-mle-win-dmax", f"{med(dims[hi_d]['tiltax MLE'], 'kl_box'):.2g}")

    # standard errors of the divergences, and what the data cannot tell
    aware = [r for r in recs if r["method"] in TM_AWARE and ok(r) and r["part"] in ("dims", "mass")]
    define("tm-se-small", f"{100 * max(r['kl_box_se'] / r['kl_box'] for r in aware if r['kl_box'] < 1e-2):.0f}")
    define("tm-se-large", f"{100 * max(r['kl_box_se'] / r['kl_box'] for r in aware if r['kl_box'] >= 1e-2):.0f}")
    comp = [r["compile"] for r in recs if r.get("compile")]
    define("tm-compile-min", sig(min(comp), 2))
    define("tm-compile-max", sig(max(comp), 2))
    low = [r for r in aware if r["part"] == "dims" and r["d"] <= 4]
    high = [r for r in aware if r["part"] == "dims" and r["d"] >= 8]
    span("keep-low", [100 * r["keep"] for r in low], lambda x: f"{x:.0f}")
    span("keep-high", [100 * r["keep"] for r in high], lambda x: f"{x:.0f}")
    span("pop-low", [r["kl_full"] for r in low], lambda x: f"{x:.2g}")
    span("pop-high-median", [med(g[m], "kl_full") for d, g in dims.items() if d >= 8 for m in TM_AWARE
                             if done(g.get(m, []))], lambda x: f"{x:.2g}")
    span("pop-high-outlier", [r["kl_full"] for r in high if r["kl_full"] > 1], lambda x: f"{x:.2g}")
    il = {r["method"]: r for r in recs if r["part"] == "illustration"}
    define("tm-ill-pyg-iter", str(il["pygmmis"]["iterations"]))
    define("tm-ill-pyg-pop", f"{il['pygmmis']['kl_full']:.2g}")
    long_ = next(r for m, r in il.items() if m.startswith("pygmmis ("))
    define("tm-ill-pyglong-iter", str(long_["iterations"]))
    define("tm-ill-pyglong-pop", f"{long_['kl_full']:.2g}")
    define("tm-ill-pyglong-time", sig(long_["wall"], 2))
    define("tm-ill-mle-pop", f"{il['tiltax MLE']['kl_full']:.2g}")


def multi_gpu(define):
    """multi_gpu.json: sample and log_normalizer split over 1, 2 and 4 H100s of one node with `devices=`."""
    run = load("multi_gpu")
    if not run:
        return
    groups = defaultdict(dict)
    for r in run["records"]:
        groups[(r["task"], r["d"], r["dtype"], r["backend"])][(r["devices"], r["n"])] = r["time"]
    gains, gains_long, peaks = [], [], []
    for (task, d, dtype, backend), t in groups.items():
        common = [n for (D, n) in t if D == 1 and (2, n) in t and (4, n) in t]
        if not common:
            continue
        n = max(common)
        gains.append(t[(1, n)] / t[(4, n)])
        if t[(1, n)] >= 1.0:
            gains_long.append(t[(1, n)] / t[(4, n)])
        if task == "sample":
            peaks += [(n4 / t[(4, n4)], d) for (D, n4) in t if D == 4]
    if gains_long:
        define("mgpu-gain-min", sig(min(gains_long), 2))
        define("mgpu-gain-max", sig(max(gains_long), 2))
    define("mgpu-gain-all-max", sig(max(gains), 2))
    for d in sorted({d for _, d in peaks}):
        define(f"mgpu-peak-d{d}", f"${sci(max(v for v, dd in peaks if dd == d), 2)}$")
    define("mgpu-device", run["environment"].get("device", "?"))


def setup_speed(define):
    """The setup on the GPU before and after its rewrite (2026-10-22), both on the campaign's H100: float64 setup of the
    orthant problem at n = 10^4 from prev_library_sampling_gpu.json (the library before) and sampling_gpu.json, and the
    stages of the new setup from setup_gpu_gpu.json (each timed alone): rows of tab:setup. The report quotes the gain
    from ablation_setup (one job, create alone); these macros are context."""
    old, new, prof = load("prev_library_sampling_gpu"), load("sampling_gpu"), load("setup_gpu_gpu")
    if not (old and new):
        return ""

    def setups(run):
        out = {}
        for x in run["records"]:
            if x["method"] == "tiltax-gpu" and x["dtype"] == "float64" and x["n"] == 10**4:
                out[x["d"]] = min(out.get(x["d"], math.inf), x["setup"])
        return out

    before, after = setups(old), setups(new)
    stages = {x["d"]: x for x in (prof or {}).get("records", []) if x["dtype"] == "float64"}
    rows = []
    for d in sorted(set(before) & set(after)):
        define(f"setup-before-d{d}", sig(1e3 * before[d], 2))
        define(f"setup-after-d{d}", sig(1e3 * after[d], 2))
        define(f"setup-gain-d{d}", sig(before[d] / after[d], 2))
        st = stages.get(d)
        if st:
            cells = [str(d), sig(1e3 * st["factorize"], 2), f"{sig(1e3 * st['newton'], 2)} ({st['newton_steps']})",
                     sig(1e3 * st["pilot"], 2), sig(1e3 * st["host"], 2)]
            rows.append(" & ".join(cells) + r" \\")
    define("setup-device", new["environment"].get("device", "?"))
    return "\n".join(rows) + "\n"


ORDER_SEARCH_NAMES = {"probit": "probit {n}$\\times${p}", "agrell2019_ex1": "Agrell Ex.~1",
                      "mcqmc2018_alpha0.5_noisefree": r"MCQMC, $\alpha=0.5$"}


def order_search(define):
    """ordering.json (benchmarks/speed/ordering.py): the acceptance rate in the greedy order and after the default
    search (16 rounds of 64 transpositions), the gain of a longer search (64 rounds of 256), the time of the search and
    the time to 10^4 exact draws (setup, search and float32 sampling, compilation excluded). Rows of
    tab_order_search.tex. The gain exp(psi*_greedy - psi*_search) is exact; alpha also needs log P, which is left out
    where its estimate is poor (relative error above 0.5), and so is a time to 10^4 draws that max_rounds cut off."""
    run = load("ordering")
    if not run:
        return ""
    recs = {(r["problem"], r["ordering"]): r for r in run["records"]}
    names = list(dict.fromkeys(r["problem"] for r in run["records"]))

    def label(name):
        if name.startswith("probit"):
            n, p = name.split()[1].split("x")
            return ORDER_SEARCH_NAMES["probit"].format(n=n, p=p)
        if name.startswith("GP classification, moons"):
            return "GPC, moons $n=" + name.split("=")[1] + "$"
        if name.startswith("GP classification, Ionosphere"):
            return "GPC, Ionosphere $" + name.split("=")[1].replace(".0", "").replace(" ", "") + "$"
        if name.startswith("additive2022"):
            return "additive, $D=" + name.split("_")[1][1:] + "$"
        return ORDER_SEARCH_NAMES.get(name, name)

    def alpha(r):
        return "--" if r["log_p_rel_err"] > 0.5 else (sci(r["acceptance"], 2) if r["acceptance"] < 0.01
                                                      else sig(r["acceptance"], 2))

    def done(r):  # the run reached 10^4 draws within max_rounds = 10^4 rounds
        return r["log_p_rel_err"] <= 0.5 and r["acceptance"] * 1e4 * min(2**26 // r["d"], 10**8) >= 1e4

    rows, family, gains = [], None, {}
    for name in names:
        g, s_, big = recs[(name, "greedy")], recs[(name, "search")], recs[(name, "search-large")]
        if family is not None and g["family"] != family:
            rows.append(r"\midrule")
        family = g["family"]
        gains.setdefault(family, []).append(s_["gain"])
        gains.setdefault("large", []).append(big["gain"])
        times = (f"{sig(g['total'], 2)} $\\to$ {sig(s_['total'], 2)}" if done(g) and done(s_) else "--")
        rows.append(" & ".join([label(name), str(g["d"]), alpha(g), alpha(s_), sig(s_["gain"], 2) + r"$\times$",
                                sig(big["gain"], 2) + r"$\times$", sig(s_["setup"], 2), times]) + r" \\")
        if name == "probit 100x50":
            define("osearch-probit100-greedy-total", sig(g["total"], 2))
            define("osearch-probit100-search-total", sig(s_["total"], 2))
    for fam, tag in (("probit", "probit"), ("gpc", "gpc"), ("constrained GP", "cgp"), ("large", "large")):
        define(f"osearch-{tag}-gain-min", sig(min(gains[fam]), 2))
        define(f"osearch-{tag}-gain-max", sig(max(gains[fam]), 2))
    setups = [r["setup"] for r in run["records"] if r["ordering"] == "search"]
    define("osearch-setup-min", sig(min(setups), 2))
    define("osearch-setup-max", sig(max(setups), 2))
    define("osearch-ks-min", sig(min(c["ks_min_p_bonferroni"] for c in run["meta"]["checks"]), 2))
    define("osearch-ks-problems", str(len(run["meta"]["checks"])))
    define("osearch-device", run["environment"].get("device", "?"))
    return "\n".join(rows) + "\n"


def ablation_setup(define):
    """ablation_setup.json (benchmarks/speed/ablation_setup.py): the float64 setup of the orthant problem from the
    library before its rewrite (ae5af61) to the current one, one change at a time, and jit(vmap(create)) on a batch.
    Rows of tab_ablation_setup.tex, columns: d (or d and B for a batch) & before & + reordering in place & + Warp
    factorization & + Schur-complement Newton & + pilot on Warp & + one-loop line search & + checks on the device (now)
    & gain & kernels per create (before -> now); times in ms."""
    run = load("ablation_setup")
    if not run:
        return ""
    recs = run["records"]
    chain = ["legacy", "+reorder", "+kernel", "+schur", "+pilot", "+linesearch", "current"]
    names = dict(zip(chain, ["before", "reorder", "kernel", "schur", "pilot", "linesearch", "now"]))
    if not any(r["config"] == "legacy" for r in recs):  # without the legacy library: from all changes off
        chain[0] = "old"
    at = {(r["kind"], r["config"], r["d"], r.get("B")): r for r in recs}
    rows = []
    for kind in ("single", "batch"):
        keys = sorted({(r["d"], r.get("B")) for r in recs if r["kind"] == kind})
        if kind == "batch" and keys:
            rows.append(r"\midrule")
        for d, B in keys:
            got = [at.get((kind, c, d, B)) for c in chain]
            if any(g is None for g in got):
                continue
            tag = f"d{d}" if kind == "single" else f"batch-d{d}"
            for c, g in zip(chain, got):
                define(f"abl-setup-{names.get(c, 'before')}-{tag}", sig(1e3 * g["time"], 2))
            gain = got[0]["time"] / got[-1]["time"]
            define(f"abl-setup-gain-{tag}", sig(gain, 2))
            cells = [str(d) if kind == "single" else f"{d} ($B={B}$)"] + [sig(1e3 * g["time"], 2) for g in got]
            cells.append(sig(gain, 2) + r"$\times$")
            if "kernels" in got[0] and "kernels" in got[-1]:
                cells.append(rf"{got[0]['kernels']:.0f} $\to$ {got[-1]['kernels']:.0f}")
                define(f"abl-setup-kernels-before-{tag}", f"{got[0]['kernels']:.0f}")
                define(f"abl-setup-kernels-now-{tag}", f"{got[-1]['kernels']:.0f}")
            else:
                cells.append("--")
            rows.append(" & ".join(cells) + r" \\")
    # Each change off alone, against the configuration with it on (reorder: both with the Warp kernel off)
    alone = [("kernel", "no kernel", "current"), ("reorder", "no kernel, no reorder", "no kernel"),
             ("schur", "no schur", "current"), ("pilot", "no pilot", "current"),
             ("linesearch", "no linesearch", "current"), ("checks", "+linesearch", "current")]
    for feature, without, base in alone:
        for d in sorted({r["d"] for r in recs if r["kind"] == "single"}):
            off, on = at.get(("single", without, d, None)), at.get(("single", base, d, None))
            if off and on:
                define(f"abl-setup-off-{feature}-d{d}", sig(off["time"] / on["time"], 2))
    # The reconstruction of the old library in the current one, against the old library itself
    pairs = [(at.get(("single", "old", d, None)), at.get(("single", "legacy", d, None)))
             for d in sorted({r["d"] for r in recs if r["kind"] == "single"})]
    ratios = [a["time"] / b["time"] for a, b in pairs if a and b]
    if ratios:
        define("abl-setup-old-over-before-min", sig(min(ratios), 2))
        define("abl-setup-old-over-before-max", sig(max(ratios), 2))
    bounds = {}
    for r in recs:
        if r["kind"] == "single":
            bounds.setdefault(r["d"], []).append(r)
    same = all(len({r["order"] for r in rs}) == 1 for rs in bounds.values())
    spread = max(max(r["log_bound"] for r in rs) - min(r["log_bound"] for r in rs) for rs in bounds.values())
    define("abl-setup-same-order", "yes" if same else "no")
    define("abl-setup-bound-spread", f"{spread:.0e}")
    define("abl-setup-device", run["meta"].get("device", "?"))
    return "\n".join(rows) + "\n"


def ablation_walk(define):
    """ablation_walk.json (benchmarks/speed/ablation_walk.py): the walk alone on given uniforms, JAX against the Warp
    kernel before its rewrite (e1cb500, float32 only), the fused and the per-block Warp walk, and the gain of drawing
    the uniforms in the kernel. Rows of tab_ablation_walk.tex, columns: dtype & d & n & JAX & kernel before & fused &
    per-block & speed-up of the default walk over JAX & gain of the uniforms in the kernel; times in ms. Macros for the
    design choices (block size, rows of Z loaded at a time, one launch under vmap)."""
    run = load("ablation_walk")
    if not run:
        return ""
    recs = run["records"]
    short = {"float32": "f32", "float64": "f64"}

    def exp10(n):
        e = len(str(n)) - 1
        return rf"$10^{{{e}}}$" if n == 10**e else rf"\num{{{n}}}"

    back = {}
    for r in recs:
        if r["part"] == "backend":
            back.setdefault((r["dtype"], r["d"], r["n"]), {})[r["variant"]] = r
    unif = {(r["dtype"], r["d"]): {} for r in recs if r["part"] == "uniforms"}
    for r in recs:
        if r["part"] == "uniforms":
            unif[r["dtype"], r["d"]][r["variant"]] = r["time"]
    rows = []
    for dtype in ("float32", "float64"):
        keys = sorted(k for k in back if k[0] == dtype)
        if keys and rows:
            rows.append(r"\midrule")
        for _, d, n in keys:
            v = back[dtype, d, n]
            jax_t = v["jax"]["time"]
            default = v["jax"]["default"]
            best = v.get(default, v["fused"])["time"]
            cells = [dtype if (d, n) == keys[0][1:] else "", str(d), exp10(n), ms(jax_t)]
            cells += [ms(v[k]["time"]) if k in v else "--" for k in ("fused", "per-block")]
            cells.append(sig(jax_t / best, 2) + r"$\times$")
            # n4 for n = 10^4, n6 for the largest n (10^6, or 2^27 / d below it)
            tag = f"{short[dtype]}-d{d}-n{4 if n == min(k[2] for k in keys if k[1] == d) else 6}"
            define(f"abl-walk-warp-{tag}", sig(jax_t / best, 2))
            if "legacy" in v:
                define(f"abl-walk-legacy-{tag}", sig(jax_t / v["legacy"]["time"], 2))
                define(f"abl-walk-now-over-legacy-{tag}", sig(v["legacy"]["time"] / best, 2))
            u = unif.get((dtype, d), {})
            if n == max(k[2] for k in keys if k[1] == d) and "passed" in u and "in-kernel" in u:
                cells.append(sig(u["passed"] / u["in-kernel"], 2) + r"$\times$")
                define(f"abl-walk-uniforms-{short[dtype]}-d{d}", sig(u["passed"] / u["in-kernel"], 2))
            else:
                cells.append("")
            rows.append(" & ".join(cells) + r" \\")

    def gain(part, slow, fast, value="time", **match):
        t = {r["variant"]: r[value] for r in recs if r["part"] == part and all(r.get(k) == x for k, x in match.items())}
        return t[slow] / t[fast] if slow in t and fast in t else None

    for dtype in ("float32", "float64"):
        s = short[dtype]
        for key, g in [(f"abl-walk-block32-d1000-{s}", gain("block", "b16", "b32", d=1000, dtype=dtype)),
                       (f"abl-walk-block16-d100-{s}",
                        gain("block", "b32", "b16", d=100, dtype=dtype, walk="per-block")),
                       (f"abl-walk-block16-fused-d100-{s}",
                        gain("block", "b32", "b16", d=100, dtype=dtype, walk="fused")),
                       (f"abl-walk-unroll-d100-{s}", gain("unroll", "u1", "u4", d=100, dtype=dtype)),
                       (f"abl-walk-unroll-d192-{s}", gain("unroll", "u1", "u4", d=192, dtype=dtype)),
                       (f"abl-walk-unroll-d256-{s}", gain("unroll", "u1", "u4", d=256, dtype=dtype))]:
            if g is not None:
                define(key, sig(g, 2))
        for B in sorted({r["B"] for r in recs if r["part"] == "vmap"}):
            for value in ("walk", "sample"):
                g = gain("vmap", "per problem", "one launch", value, B=B, dtype=dtype)
                if g is not None:
                    define(f"abl-walk-vmap-{value}-B{B}-{s}", sig(g, 2))
                g = gain("vmap", "per problem", "jax", value, B=B, dtype=dtype)
                if g is not None:
                    define(f"abl-walk-vmap-{value}-perproblem-over-jax-B{B}-{s}", sig(g, 2))
    define("abl-walk-device", run["meta"].get("device", "?"))
    return "\n".join(rows) + "\n"


def energy(define):
    """Energy per 10^6 exact draws (orthant, n = 10^6 on the GPU): the GPU's board energy from NVML (sampling_gpu.json)
    against the CPU samplers on all cores of a CPU node, charged at the rated power of its CPUs (cpu_parallel.json)."""
    gpu, cpu = load("sampling_gpu"), load("cpu_parallel")
    if not (gpu and cpu):
        return
    tags = {("tiltax-gpu-warp", "float32"): "warp32", ("tiltax-gpu", "float32"): "gpu32", ("tiltax-gpu", "float64"): "gpu64"}
    for d in (10, 100):
        vals = {}
        for (method, dtype), tag in tags.items():
            r = next((x for x in gpu["records"] if x["method"] == method and x["dtype"] == dtype and x["d"] == d
                      and x["n"] == 10**6 and x.get("energy")), None)
            if r:
                vals[tag] = 1e6 * r["energy"]["joules"] / r["n"]
                define(f"en-{tag}-d{d}", sig(vals[tag], 2))
                define(f"en-{tag}-d{d}-watts", f"{r['energy']['watts']:.0f}")
        best = {}
        for r in cpu["records"]:
            if r["d"] == d and (r["method"] not in best or r["throughput"] > best[r["method"]]["throughput"]):
                best[r["method"]] = r
        third = {m: r for m, r in best.items() if not m.startswith("tiltax")}
        if third and vals:
            low = min(1e6 * r["joules_per_sample"] for r in third.values())
            define(f"en-cpu-best-d{d}", sig(low, 2))
            for tag, v in vals.items():
                define(f"en-cpu-over-{tag}-d{d}", sig(low / v, 2))
    define("en-cpu-watts", f"{cpu['meta']['cpu_watts']:.0f}")
    idle = [x["energy"]["idle_watts"] for x in gpu["records"] if x.get("energy")]
    if idle:
        define("en-gpu-idle-watts", f"{sorted(idle)[len(idle) // 2]:.0f}")


def polytope_basis_auto(define):
    """polytope_basis_auto.json: basis="auto" against the default basis on convexity, monotonicity and random
    polytopes."""
    run = load("polytope_basis_auto")
    if not run:
        return
    recs = run["records"]
    convex = {r["d"]: r for r in recs if r["family"] == "convex" and not r.get("loose") and not r.get("prior")}
    prior = {r["d"]: r for r in recs if r.get("prior")}
    random = [r for r in recs if r["family"] == "random"]
    if 100 in convex:
        r = convex[100]
        define("auto-curv-over-auto-d100", sig(r["curvatures_first"]["acceptance"] / r["auto"]["acceptance"], 2))
        define("auto-setup-ratio-d100", sig(r["setup_ratio_warm"], 2))
    if prior:
        d = max(prior)
        define("auto-prior-d", str(d))
        define("auto-prior-auto", _acc(prior[d]["auto"]["acceptance"]).strip("$"))
        define("auto-prior-def", _acc(prior[d]["default"]["acceptance"]).strip("$"))
        define("auto-prior-curv", _acc(prior[d]["curvatures_first"]["acceptance"]).strip("$"))
    others = [r for r in recs if r["family"] in ("monotone", "random") or r.get("loose")]
    if others:
        define("auto-other-gain-max", sig(max(r["gain"] for r in others), 2))
        ratios = sorted(r["setup_ratio_warm"] for r in recs)
        define("auto-setup-ratio-median", sig(ratios[len(ratios) // 2], 2))
        define("auto-setup-ratio-max", sig(ratios[-1], 2))
    if random:
        define("auto-random-dmax", str(max(r["d"] for r in random)))
        define("auto-random-default-wins", str(sum(r["winner"] == "default" for r in random)))
        define("auto-random-n", str(len(random)))
        define("auto-random-pieces-max", str(max(max(r["default"]["max_pieces_lower"], r["default"]["max_pieces_upper"])
                                                 for r in random)))
        define("auto-random-all-projected", "yes" if all(r["default"]["projected"] for r in random) else "no")


def method_numbers(define):
    """Numbers of the method sections from their result files: the blocked walk, the warm start, order constraints, the
    acceptance wall, Agrell's robot arm in seconds, and the pass rate of the convexity rows."""
    block = load("ablation_block")
    if block:
        r = {(x["d"], x["n"], x["b"]): x["time"] for x in block["records"]}
        if (1000, 100000, 16) in r and (1000, 100000, 1000) in r:
            define("abl-block-d1000", sig(r[(1000, 100000, 1000)] / r[(1000, 100000, 16)], 2))
    newton = load("ablation_newton")
    if newton:
        at = {(x["problem"], x["start"]): x for x in newton["records"] if x["tol"] == 1e-10}
        for d in (100, 250, 500):
            z, w = at.get((f"matern d={d}", "zero")), at.get((f"matern d={d}", "warm"))
            if z:
                define(f"newton-zero-d{d}", str(z["iterations"]))
                define(f"newton-zero-d{d}-converged", "yes" if z["converged"] else "no")
            if w:
                define(f"newton-warm-d{d}", str(w["iterations"]))
        warm = sorted({x["iterations"] for (prob, start), x in at.items() if prob.startswith("matern") and start == "warm"})
        if warm:
            define("newton-warm-matern", str(warm[0]) if len(warm) == 1 else f"{warm[0]}--{warm[-1]}")
    papers = load("constrained_gp_papers")
    if papers:
        robot = next((x for x in papers["records"] if x.get("part") == "agrell-robot"), None)
        if robot:
            define("agp-robot-total", sig(robot["total"], 2))
    poly = load("polytope_acceptance")
    if poly:
        r = next((x for x in poly["records"] if x["d"] == 100 and not x.get("loose")), None)
        if r:
            define("poly-pass-d100", sci(r["linear"]["pass_rate"], 2))
    order = load("order_acceptance")
    if order:
        two = [x for x in order["records"] if x["kind"] == "2-d"]
        mild = [x for x in order["records"] if x["kind"] == "2-d mild"]
        gains = [x["order_search"] / x["linear"] for x in two]
        define("ord-2d-gain-min", sig(min(gains), 2))
        define("ord-2d-gain-max", sig(max(gains), 2))
        lin = [x["rel_err"] for x in two if x["d"] >= 25]
        define("ord-lin-relerr-min", f"{100 * min(lin):.0f}")
        define("ord-lin-relerr-max", f"{100 * max(lin):.0f}")
        define("ord-relerr-max", f"{100 * max(max(x['order_greedy_rel_err'], x['order_search_rel_err']) for x in two):.0f}")
        if mild:
            g = [x["order_search"] / x["linear"] for x in mild]
            define("ord-mild-gain-min", sig(min(g), 2))
            define("ord-mild-gain-max", sig(max(g), 2))
    rand = load("random_acceptance")
    if rand:
        acc = sorted(x["acceptance"] for x in rand["records"] if x["d"] == 200)
        if acc:
            define("wall-random-d200", f"{acc[len(acc) // 2]:.2g}")


def _acc(x):
    """An acceptance probability: two significant digits, scientific below 0.01."""
    return f"{x:#.2g}" if x >= 0.01 else f"${sci(x, 2)}$"


def _baseline_cell(rec, budget):
    """A table cell for one baseline run of bench_paper_baselines.py ("--": not run on this instance)."""
    if rec is None:
        return "--"
    status = rec.get("status")
    if status == "ok":
        cell = sig(rec["time"], 2)
        if rec.get("warnings"):
            cell += r"$^\ddagger$"
        if rec.get("max_mean_diff_sd", 0.0) > 1.0 or not rec.get("feasible", True):  # as in the figures
            cell += r"$^\dagger$"
        return cell
    if status == "timeout":
        return rf"$>${budget:.0f}" if budget else "timeout"
    if status and status.startswith("skipped"):
        return "--"
    return "fail"


def tn_setup_check(define):
    """tn_setup_check.json: does R TruncatedNormal's zero-start Broyden solve converge on the Matern grids?"""
    run = load("tn_setup_check")
    if not run:
        return
    define("tnsetup-version", run["version"])
    for r in run["records"]:
        tag = f"tnsetup-d{r['d']}-{'frozen' if r['source'].startswith('frozen') else 'built'}"
        define(f"{tag}-grad", sci(r["max_abs_grad"], 1))
        define(f"{tag}-iter", str(r["iterations"]))
        define(f"{tag}-converged", "yes" if r["converged"] else "no")
        if "max_abs_diff" in r:
            define(f"{tag}-diff", sci(r["max_abs_diff"], 1))
    failing = sorted({r["d"] for r in run["records"] if not r["converged"]})
    always = [d for d in failing if all(not x["converged"] for x in run["records"] if x["d"] == d)]
    if always:
        define("tnsetup-dfail", str(min(always)))


def constrained_gp_papers(define):
    """constrained_gp_papers.json (tiltax) and paper_baselines.json (published samplers): macros and the table."""
    run = load("constrained_gp_papers")
    recs = run["records"] if run else []
    meta = run["meta"] if run else {}
    pb = load("paper_baselines")
    budget = pb["meta"].get("budget") if pb else None
    if budget:
        define("pb-budget", f"{budget:.0f}")
    base = {(r["instance"], r["method"]): r for r in pb["records"]} if pb else {}

    def cells(instance):
        return [_baseline_cell(base.get((instance, m)), budget) if pb else MISSING
                for m in ("tn", "tmg", "vecc", "original")]

    for (instance, method), r in base.items():
        tag = f"pb-{instance}-{method}"
        define(f"{tag}-status", r.get("status", "?"))
        if r.get("status") == "ok":
            define(f"{tag}-time", sig(r["time"], 2))
            if "max_mean_diff_sd" in r:
                x = r["max_mean_diff_sd"]
                define(f"{tag}-maxdiff", f"{x:.2g}" if x < 10 else f"{x:.0f}")
    # The largest mean difference of R TruncatedNormal and tmg, which share no code with tiltax, wherever they finished.
    agree = [r["max_mean_diff_sd"] for r in base.values() if r["method"] in ("tn", "tmg") and r.get("status") == "ok"
             and "max_mean_diff_sd" in r]
    if agree:
        define("pb-agree-maxdiff", f"{max(agree):.2g}")
    # How far each baseline gets within a family of growing dimension: the largest d it ran and agreed (within 1 sd),
    # and the first d at which it failed, ran out of budget, or disagreed.
    if pb:
        for part in sorted({r["part"] for r in pb["records"]}):
            for method in sorted({r["method"] for r in pb["records"] if r["part"] == part}):
                rs = sorted((r for r in pb["records"] if r["part"] == part and r["method"] == method),
                            key=lambda r: r["d"])
                good = [r["d"] for r in rs if r["status"] == "ok" and r.get("max_mean_diff_sd", 0) <= 1.0]
                bad = [r for r in rs if not (r["status"] == "ok" and r.get("max_mean_diff_sd", 0) <= 1.0)
                       and not r["status"].startswith("skipped")]
                tag = f"pb-{part}-{method}"
                define(f"{tag}-dmax", str(max(good)) if good else "none")
                if bad:
                    why = "wrong" if bad[0]["status"] == "ok" else bad[0]["status"]
                    define(f"{tag}-dfail", str(bad[0]["d"]))
                    define(f"{tag}-why", why)
                    if part == "additive":  # d = 5 D: the number of inputs, as the text counts them
                        define(f"{tag}-Dfail", str(bad[0]["d"] // 5))

    def fmt_time(x):
        return sig(x, 2) if x is not None else "--"

    rows = []
    # Maatouk, Rullière & Bay (2026): ell = 0.4.
    table = meta.get("maatouk_table", {})
    dims = meta.get("maatouk_dims", [50, 100, 250, 500, 1000, 2000, 5000])
    mt = {r["d"]: r for r in recs if r["part"] == "maatouk" and r["ell"] == 0.4}
    for r in mt.values():
        tag = f"mt-d{r['d']}"
        define(f"{tag}-acc", f"{r['acceptance']:.2f}")
        define(f"{tag}-logp", f"{r['log_p']:.2f}")
        for key in ("create", "sample", "total"):
            define(f"{tag}-{key}", sig(r[key], 2))
    if mt:
        acc = [r["acceptance"] for r in mt.values()]
        lp = [r["log_p"] for r in mt.values()]
        define("mt-acc-min", f"{min(acc):.2f}")
        define("mt-acc-max", f"{max(acc):.2f}")
        define("mt-logp-min", f"{min(lp):.2f}")
        define("mt-logp-max", f"{max(lp):.2f}")
        define("mt-dmax", str(max(mt)))
        define("mt-create-max", sig(max(r["create"] for r in mt.values()), 2))
        define("mt-total-max", sig(max(r["total"] for r in mt.values()), 2))
    small = {r["d"]: r for r in recs if r["part"] == "maatouk" and r["ell"] != 0.4}
    for r in small.values():
        define(f"mt-small-d{r['d']}-acc", f"{r['acceptance']:.2f}")
        define(f"mt-small-d{r['d']}-total", sig(r["total"], 2))
    pub_ess = table.get("their ESS (approximate)", [None] * len(dims))
    pub_hmc = table.get("HMC", [None] * len(dims))
    for i, d in enumerate(dims):
        pub = f"{fmt_time(pub_ess[i])} / {fmt_time(pub_hmc[i])}" if table else MISSING
        r = mt.get(d)
        rows.append(" & ".join([r"\cite{maatouk2026truncated}" if i == 0 else "", str(d), r"$2\times10^4$", pub,
                                f"{r['acceptance']:.2f}" if r else MISSING, sig(r["total"], 2) if r else MISSING,
                                *cells(f"maatouk2026_d{d}")]) + r" \\")
    rows.append(r"\midrule")

    # López-Lopera, Bachoc & Roustant (2022): additive GP, d = 5 D.
    add_table = meta.get("additive_table", {})
    additive = {}
    for r in recs:
        if r["part"] == "additive":
            additive.setdefault(r["D"], []).append(r)
    for D, rs in sorted(additive.items()):
        acc = sorted(r["acceptance"] for r in rs)
        tag = f"add-D{D}"
        define(f"{tag}-acc", _acc(acc[len(acc) // 2]))  # median over designs
        e = math.floor(math.log10(1 / acc[len(acc) // 2]))  # proposals per exact draw, one significant digit
        define(f"{tag}-proposals", rf"{round(1 / acc[len(acc) // 2] / 10 ** e):.0f}\times10^{{{e}}}")
        define(f"{tag}-acc-min", f"{min(acc):.2g}")
        define(f"{tag}-acc-max", f"{max(acc):.2g}")
        define(f"{tag}-q2gp", f"{100 * sum(r['q2_gp'] for r in rs) / len(rs):.1f}")
        define(f"{tag}-q2mean", f"{100 * sum(r['q2_cgp_mean'] for r in rs) / len(rs):.1f}")
        define(f"{tag}-total", sig(sorted(r["total"] for r in rs)[len(rs) // 2], 2))
        define(f"{tag}-complete", "yes" if all(r["complete"] for r in rs) else "no")
        define(f"{tag}-reps", str(len(rs)))
    for D, pub in add_table.items():
        tag = f"add-pub-D{D}"
        define(f"{tag}-q2gp", f"{pub['q2_gp']:.1f}")
        define(f"{tag}-q2mean", f"{pub['q2_mean']:.1f}")
        define(f"{tag}-time", sig(pub["mean_time"], 2))
        define(f"{tag}-draws", str(pub["draws"]))
    for i, D in enumerate([10, 100, 250, 500, 1000]):
        rs = additive.get(D)
        pub = add_table.get(str(D))
        n = 1000 if D < 500 else 50
        pub_cell = (sig(pub["mean_time"], 2) + ("" if pub["draws"] == n else r"$^{\ast}$")) if pub else MISSING
        acc = _acc(sorted(r["acceptance"] for r in rs)[len(rs) // 2]) if rs else MISSING
        tot = sig(sorted(r["total"] for r in rs)[len(rs) // 2], 2) if rs else MISSING
        if rs and rs[0]["n"] != n:  # tiltax drew more than the published and baseline runs
            tot += r"$^{\ast}$"
            define("add-tiltax-draws-large", str(rs[0]["n"]))
        label = (r"\cite{lopezlopera2022high}, " if i == 0 else "") + f"$D={D}$"
        rows.append(" & ".join([label, str(5 * D), str(n), pub_cell, acc,
                                tot, *cells(f"additive2022_D{D}_rep0")]) + r" \\")
    rows.append(r"\midrule")

    # Agrell (2019), Example 1.
    ag = next((r for r in recs if r["part"] == "agrell"), None)
    if ag:
        define("agrell-acc", sci(ag["acceptance"], 2))
        define("agrell-acc-pct", f"{100 * ag['acceptance']:.1f}")
        define("agrell-total", sig(ag["total"], 2))
        define("agrell-sample", sig(ag["sample"], 2))
        define("agrell-pub", sig(ag["published_time"], 3))
    rows.append(" & ".join([r"\cite{agrell2019gaussian}, Ex.~1", "19", r"$10^4$", sig(ag["published_time"], 3) if ag else MISSING,
                            f"{ag['acceptance']:.3f}" if ag else MISSING, sig(ag["total"], 2) if ag else MISSING,
                            *cells("agrell2019_ex1")]) + r" \\")
    # Agrell (2019), Examples 3 (pipeline) and 2 (robot arm): our seeded data and search, so d differs from the paper's.
    for name, label in (("pipeline", "Ex.~3, pipeline"), ("robot", "Ex.~2, robot arm")):
        r = next((x for x in recs if x["part"] == f"agrell-{name}"), None)
        if not r:
            continue
        pub = r["published"]
        tag = f"agp-{name}"
        for key in ("num_virtual", "iterations"):
            define(f"{tag}-{key}", str(r[key]))
        define(f"{tag}-pmin", f"{r['p_min']:.2f}")
        define(f"{tag}-search", sig(r["search"], 2))
        define(f"{tag}-search-first", sig(r["search_first"], 2))
        define(f"{tag}-acc", _acc(r["acceptance"]))
        define(f"{tag}-log10p", f"{r['log_p'] / math.log(10):.0f}")
        define(f"{tag}-total-ms", sig(1e3 * r["total"], 2))
        define(f"{tag}-n", str(r["n"]))
        for which in ("unconstrained", "constrained"):
            w = which[:2]
            define(f"{tag}-q2-{w}", f"{r[which]['q2']:.3f}")
            define(f"{tag}-awoci-{w}", sig(r[which]["awoci"], 3))
            define(f"{tag}-cov-{w}", f"{100 * r[which]['coverage']:.0f}")
        define(f"{tag}-pub-nvirt", str(pub["num_virtual"]))
        define(f"{tag}-pub-search", sig(pub["search"], 2))
        define(f"{tag}-pub-time", sig(pub["sample_time"], 2))
        define(f"{tag}-pub-q2", f"{pub['q2'][0]:.3f}/{pub['q2'][1]:.3f}")
        define(f"{tag}-pub-awoci", f"{pub['awoci'][0]:.3g}/{pub['awoci'][1]:.3g}")
        n_cell = r"$10^4$" if r["n"] == 10_000 else r"$10^3$"
        rows.append(" & ".join([rf"{label} (pub.\ $d={pub['num_virtual']}$)", str(r["d"]), n_cell,
                                sig(pub["sample_time"], 2), _acc(r["acceptance"]), sig(r["total"], 2),
                                *cells(f"agrell2019_{name}")]) + r" \\")
    rows.append(r"\midrule")

    # López-Lopera et al. (MCQMC 2018), noise-free, 100 knots.
    mc_table = meta.get("mcqmc_table", {})
    mcq = {r["alpha"]: r for r in recs if r["part"] == "mcqmc"}
    for a, r in mcq.items():
        tag = f"mcqmc-a{a:g}"
        define(f"{tag}-acc", f"{r['acceptance']:.2f}")
        define(f"{tag}-total", sig(r["total"], 2))
        define("mcqmc-ell", f"{r['ell']:.3f}")
        define("mcqmc-tau2", sci(r["noise_var"], 1) if r["noise_var"] > 0 else "0")
    for i, a in enumerate([1.0, 0.75, 0.6, 0.5]):
        r, pub = mcq.get(a), mc_table.get(str(a))
        pub_cell = f"{fmt_time(pub['ExpT'])} / {fmt_time(pub['HMC'])}" if pub else MISSING
        label = (r"\cite{lopezlopera2020approximating}, " if i == 0 else "") + rf"box $[-{a:g}, {a:g}]$"
        rows.append(" & ".join([label, "100", r"$10^4$", pub_cell,
                                f"{r['acceptance']:.2f}" if r else MISSING, sig(r["total"], 2) if r else MISSING,
                                *cells(f"mcqmc2018_alpha{a}_noisefree")]) + r" \\")
    # the fastest of the runs on our machines (tiltax and the rerun samplers; not the published times)
    return "\n".join(bold_rows(rows, [range(5, 10)])) + "\n"


# Third-party baselines (bench_baselines.py), by family; the labels are those of the table.
BASELINE_SAMPLERS = [("r-truncatednormal", "R TruncatedNormal"), ("julia-truncatedmvn", "Julia TruncatedMVN.jl"),
                     ("r-tmvtnorm-rejection", "R tmvtnorm (rejection)"), ("r-vecctmvn", "R VeccTMVN")]
BASELINE_PROBS = [("r-truncatednormal-qmc", "R TruncatedNormal (QMC)"), ("r-mvtnorm-genzbretz", "R mvtnorm (Genz--Bretz)"),
                  ("r-mvtnorm-lpmvnorm", "R mvtnorm (lpmvnorm)"), ("r-tlrmvnmvt-genz", "R tlrmvnmvt (Genz)"),
                  ("r-tlrmvnmvt-tlrqmc", "R tlrmvnmvt (TLR QMC)"), ("r-vecctmvn-pmvn", "R VeccTMVN (pmvn)")]
BASELINE_MCMC = [("r-tmvtnorm-gibbs", "R tmvtnorm (Gibbs)"), ("r-tmg", "R tmg (exact HMC)"),
                 ("r-hdtg-harmonic", "R hdtg (harmonic HMC)"), ("r-hdtg-zigzag", "R hdtg (zigzag HMC)"),
                 ("tmg-hmc", "Python tmg-hmc"), ("blackjax-ess-float64", "BlackJAX ESS (float64)"),
                 ("blackjax-ess-float32", "BlackJAX ESS (float32)")]


def baselines(define):
    """Third-party baselines (baselines_{sampling,probability,mcmc,check}.json, probability_scipy.json, related.json):
    macros and one table with three blocks; tiltax rows come from our own result files."""
    sampling, probability, mcmc, check = (load(f"baselines_{p}") for p in ("sampling", "probability", "mcmc", "check"))
    scipy_run, related = load("probability_scipy"), load("related")
    srecs = sampling["records"] if sampling else []
    ours = [r for name in ("sampling_cpu", "sampling_gpu", "sampling_original") for r in (load(name) or {}).get("records", [])]

    def find(recs, method, d, n, dtype=None):
        return next((r for r in recs if r["method"] == method and r["d"] == d and r["n"] == n
                     and (dtype is None or r.get("dtype") == dtype)), None)

    # Exact samplers: macros for the text.
    for (method, dtype, short) in [("julia-truncatedmvn", None, "julia"), ("r-truncatednormal", None, "rtn"),
                                   ("r-vecctmvn", None, "vecc"), ("r-tmvtnorm-rejection", None, "rej"),
                                   ("original", None, "orig"), ("tiltax-cpu", "float64", "cpu64"),
                                   ("tiltax-cpu", "float32", "cpu32"), ("tiltax-gpu", "float64", "gpu64"),
                                   ("tiltax-gpu", "float32", "gpu32"), ("tiltax-gpu-warp", "float32", "warp32")]:
        for d, n in [(10, 10**4), (100, 10**4), (100, 10**5), (100, 10**6), (1000, 10**4), (10, 10**6), (2000, 10**4)]:
            r = find(srecs + ours, method, d, n, dtype)
            if r:
                tag = f"bl-{short}-d{d}-n{len(str(n)) - 1}"
                define(f"{tag}-sample", sig(r["sample"], 2))
                define(f"{tag}-setup", sig(r["setup"], 2))
                define(f"{tag}-total", sig(r["setup"] + r["sample"], 2))
    jl = find(srecs, "julia-truncatedmvn", 100, 10**6)
    for short, (method, dtype) in [("gpu64", ("tiltax-gpu", "float64")), ("gpu32", ("tiltax-gpu", "float32")),
                                   ("cpu64", ("tiltax-cpu", "float64")), ("cpu32", ("tiltax-cpu", "float32")),
                                   ("orig", ("original", None))]:
        r = find(ours, method, 100, 10**6, dtype)
        if jl and r:
            define(f"bl-julia-over-{short}-d100-n6", sig(jl["sample"] / r["sample"], 2))
            define(f"bl-julia-over-{short}-total-d100-n6",  # setups included
                   sig((jl["setup"] + jl["sample"]) / (r["setup"] + r["sample"]), 2))
    # All cores (speed/cpu_parallel.py): P pinned single-threaded copies at once (TruncatedMVN.jl does not use threads);
    # 10^6 draws at the best throughput over P, against tiltax on the GPU, and every CPU sampler's gain over one copy.
    parallel = load("cpu_parallel")
    gpu32 = find(ours, "tiltax-gpu", 100, 10**6, "float32")
    if parallel and gpu32:
        def at_d100(method):
            return [r for r in parallel["records"] if r["method"] == method and r["d"] == 100]
        julia = at_d100("julia-truncatedmvn")
        best = max(julia, key=lambda r: r["throughput"])
        one = next(r for r in julia if r["copies"] == 1)
        define("bl-julia-par-cores", str(best["copies"]))
        define("bl-julia-par-d100-n6-sample", sig(10**6 / best["throughput"], 2))
        define("bl-julia-par-speedup", sig(best["throughput"] / one["throughput"], 2))
        define("bl-julia-par-over-gpu32-d100-n6", sig(10**6 / best["throughput"] / gpu32["sample"], 2))
        # with tiltax's setup included (the Julia copies' setups are part of their run and not separated)
        gpu_total = gpu32["setup"] + gpu32["sample"]
        define("bl-julia-par-over-gpu32-total-d100-n6", sig(10**6 / best["throughput"] / gpu_total, 2))
        define("gpu32-total-d100-n6", ms(gpu_total))
        define("bl-julia-one-d100-n6-sample", sig(10**6 / one["throughput"], 2))
        cpu32 = find(ours, "tiltax-cpu", 100, 10**6, "float32")
        if cpu32:  # tiltax on the CPU against the fastest CPU sampler, both totals on the same machine
            define("cpu32-over-julia-par-d100-n6", sig((cpu32["setup"] + cpu32["sample"]) * best["throughput"] / 10**6, 2))
        gains = []
        for method in sorted({r["method"] for r in parallel["records"]}):
            rs = at_d100(method)
            gains.append(max(r["throughput"] for r in rs) / next(r for r in rs if r["copies"] == 1)["throughput"])
        define("cpu-par-gain-min", sig(min(gains), 2))
        define("cpu-par-gain-max", sig(max(gains), 2))

    # Probabilities: macros.
    precs = (probability["records"] if probability else []) + (scipy_run["records"] if scipy_run else [])
    pours = [r for name in ("probability_cpu", "probability_gpu") for r in (load(name) or {}).get("records", [])]
    genz_family = ["scipy-genz", "r-mvtnorm-genzbretz", "r-mvtnorm-lpmvnorm", "r-tlrmvnmvt-genz", "r-tlrmvnmvt-tlrqmc"]
    for d in (100, 1000):
        errs = [r["rel_err"] for r in precs if r["method"] in genz_family and r["d"] == d and r["budget"] <= 10**6]
        if errs:
            define(f"bl-genz-d{d}-minerr", f"{min(errs):.2g}")
            define(f"bl-genz-d{d}-maxerr", f"{max(errs):.2g}")
        for method, short in [("r-truncatednormal-qmc", "rtnqmc"), ("r-vecctmvn-pmvn", "veccp")]:
            rs = sorted((r for r in precs if r["method"] == method and r["d"] == d), key=lambda r: r["budget"])
            if rs:
                best = min(rs, key=lambda r: r["rel_err"])
                define(f"bl-{short}-d{d}-besterr", "$" + sci(best["rel_err"], 1) + "$")
                define(f"bl-{short}-d{d}-besttime", sig(best["time"], 2))
                define(f"bl-{short}-d{d}-minerr", f"{min(r['rel_err'] for r in rs):.2g}")
    vecc50 = [r["rel_err"] for r in precs if r["method"] == "r-vecctmvn-pmvn" and r["d"] == 50]
    if vecc50:
        define("bl-veccp-d50-minerr", f"{min(vecc50):.2g}")

    # MCMC: macros; tiltax and BoTorch LinESS from related.json. A method ran with several budgets (draws, chains):
    # every macro and table cell takes its best one, the largest effective samples per second.
    def best_runs(recs):
        out = {}
        for r in recs:
            key = (r["method"], r["d"])
            if key not in out or r["ess_per_s_min"] > out[key]["ess_per_s_min"]:
                out[key] = r
        return list(out.values())

    mrecs = best_runs(mcmc["records"] if mcmc else [])
    rrecs = best_runs([r for r in (related["records"] if related else []) if r.get("part") == "sampling"])
    for r in mrecs + rrecs:
        define(f"bl-ess-{r['method']}-d{r['d']}", "$" + sci(r["ess_per_s_min"], 2) + "$")
    for d in (10, 50, 100, 200):
        cands = [r for r in mrecs + rrecs if r["d"] == d and not r["method"].startswith("tiltax")]
        if cands:
            best = max(cands, key=lambda r: r["ess_per_s_min"])
            define(f"bl-ess-best-d{d}", "$" + sci(best["ess_per_s_min"], 2) + "$")
            define(f"bl-ess-best-d{d}-method", {"r-tmg": "R \\code{tmg} (exact HMC)",
                                                "r-tmvtnorm-gibbs": "R \\code{tmvtnorm} (Gibbs)",
                                                "r-hdtg-harmonic": "R \\code{hdtg} (harmonic HMC)",
                                                "blackjax-ess-float64": "BlackJAX elliptical slice sampling (float64)",
                                                "blackjax-ess-float32": "BlackJAX elliptical slice sampling (float32)",
                                                "botorch-liness-float64": "BoTorch LinESS (float64)",
                                                "botorch-liness-float32": "BoTorch LinESS (float32)"}.get(
                best["method"], best["method"]))
            ti = next((r for r in rrecs if r["method"] == "tiltax-gpu" and r["d"] == d), None)
            if ti:
                define(f"bl-ess-ratio-d{d}", sig(ti["ess_per_s_min"] / best["ess_per_s_min"], 2))

    # Correctness checks of the baselines.
    if check:
        m = check["meta"].get("mtmvnorm", {})
        if "mtmvnorm_max_rel_dev_var" in m:
            define("bl-mtmvnorm-var-dev", f"{100 * m['mtmvnorm_max_rel_dev_var']:.1f}")
        crec = {(r["part"], r["method"], r["d"]): r for r in check["records"]}
        v = crec.get(("sampling", "r-vecctmvn", 100))
        if v:
            define("bl-vecc-d100-ks", "$" + sci(max(v["ks_min_p"], 1e-300), 1) + "$" if v["ks_min_p"] > 0 else "0")
            define("bl-vecc-d100-maxz", f"{v['max_abs_z_mean']:.1f}")
        g, t = crec.get(("probability", "r-tlrmvnmvt-genz", 100)), crec.get(("probability", "r-tlrmvnmvt-tlrqmc", 100))
        if g and t:
            define("bl-tlr-equal-d100", "yes" if abs(g["log_p"] - t["log_p"]) < 1e-9 else "no")

    # related.json: BoTorch MVNXPB, the batch of P(best) problems, and the tilting ablation.
    for r in related["records"] if related else []:
        if r["part"] == "probability" and r["method"] == "botorch-mvnxpb":
            define(f"rel-mvnxpb-d{r['d']}-err", f"{r['rel_err']:.2g}")
            define(f"rel-mvnxpb-d{r['d']}-time", sig(r["time"], 2))
        elif r["part"] == "probability-batch":
            tag = f"rel-batch-{'mvnxpb' if 'mvnxpb' in r['method'] else 'tiltax'}"
            define(f"{tag}-time", sig(r["time"], 2))
            if r["median_rel_dev"] == r["median_rel_dev"]:  # not NaN
                define(f"{tag}-median", "$" + sci(r["median_rel_dev"], 1) + "$")
                define(f"{tag}-max", f"{r['max_rel_dev']:.2g}")
            else:
                define(f"{tag}-median", "NaN")
        elif r["part"] == "ablation":
            tag = f"abl-{'tilted' if r['method'] == 'tilted' else 'genz'}-d{r['d']}-n{len(str(r['n'])) - 1}"
            define(tag, "$" + sci(r["rel_err"], 1) + "$" if r["rel_err"] < 0.01 else f"{r['rel_err']:.2g}")

    # The table: three blocks with five columns.
    rows = [r"\multicolumn{5}{@{}l}{\emph{Exact samplers: total time of setup and sampling} \hunit{(s)}}\\",
            r"& $d=10$, $n=10^4$ & $d=100$, $n=10^4$ & $d=1000$, $n=10^4$ & $d=100$, $n=10^6$ \\"]

    def total(method, d, n, dtype=None):
        r = find(srecs + ours, method, d, n, dtype)
        return sig(r["setup"] + r["sample"], 2) if r else "--"

    sampler_rows = [("julia-truncatedmvn", None, "Julia TruncatedMVN.jl"), ("r-truncatednormal", None, "R TruncatedNormal"),
                    ("r-vecctmvn", None, "R VeccTMVN$^*$"), ("r-tmvtnorm-rejection", None, "R tmvtnorm (rejection)"),
                    ("original", None, "truncated-mvn-sampler (NumPy)"), ("tiltax-cpu", "float64", "tiltax CPU (float64)"),
                    ("tiltax-cpu", "float32", "tiltax CPU (float32)"), ("tiltax-gpu", "float64", "tiltax GPU (float64)"),
                    ("tiltax-gpu", "float32", "tiltax GPU (float32)")]
    start = len(rows)
    for method, dtype, label in sampler_rows:
        rows.append(" & ".join([label] + [total(method, d, n, dtype) for d, n in
                                          [(10, 10**4), (100, 10**4), (1000, 10**4), (100, 10**6)]]) + r" \\")
    rows[start:] = ours_below(bold_columns(rows[start:], range(1, 5), eligible=exact))
    rows += [r"\midrule",
             r"\multicolumn{5}{@{}l}{\emph{Orthant probabilities with $10^5$ points}}\\",
             r"& \multicolumn{2}{c}{$d=100$, $a=3$} & \multicolumn{2}{c}{$d=1000$, $a=2$}\\",
             r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
             r"& time \hunit{(s)} & rel.\ error & time \hunit{(s)} & rel.\ error\\"]

    def prob_cells(recs, method, d, dtype=None):
        r = next((r for r in recs if r["method"] == method and r["d"] == d and r["budget"] == 10**5
                  and (dtype is None or r.get("dtype") == dtype)), None)
        if r is None:
            return ["--", "--"]
        return [sig(r["time"], 2), "$" + sci(r["rel_err"], 1) + "$" if r["rel_err"] < 0.01 else sig(r["rel_err"], 2)]

    prob_rows = [("scipy-genz", None, "SciPy (Genz)", precs), ("r-mvtnorm-genzbretz", None, "R mvtnorm (Genz--Bretz)", precs),
                 ("r-mvtnorm-lpmvnorm", None, "R mvtnorm (lpmvnorm)", precs),
                 ("r-tlrmvnmvt-genz", None, "R tlrmvnmvt (dense)", precs),
                 ("r-tlrmvnmvt-tlrqmc", None, "R tlrmvnmvt (TLR)", precs),
                 ("r-vecctmvn-pmvn", None, "R VeccTMVN$^*$", precs),
                 ("r-truncatednormal-qmc", None, "R TruncatedNormal (tilting)", precs),
                 ("tiltax-cpu", "float64", "tiltax CPU (float64)", pours),
                 ("tiltax-gpu", "float32", "tiltax GPU (float32)", pours)]
    start = len(rows)
    for method, dtype, label, recs in prob_rows:
        rows.append(" & ".join([label] + prob_cells(recs, method, 100, dtype) + prob_cells(recs, method, 1000, dtype))
                    + r" \\")
    # the smallest error, and the fastest estimate among those within 1% of the exact value
    within = lambda cells, c: (_value(cells[c + 1]) or 1.0) < 0.01
    block = bold_columns(rows[start:], (2, 4), eligible=exact)
    rows[start:] = ours_below(bold_columns(block, (1, 3), eligible=exact, keep=within))
    rows += [r"\midrule", r"\multicolumn{5}{@{}l}{\emph{MCMC against iid draws}}\\",
             r"& \multicolumn{3}{c}{slowest coordinate \hunit{(ESS/s)}} & \\",
             r"\cmidrule(lr){2-4}",
             r"& $d=10$ & $d=100$ & $d=200$ & max $|z|$ \\"]
    mcmc_rows = [("r-tmvtnorm-gibbs", "R tmvtnorm (Gibbs)", mrecs), ("r-tmg", "R tmg (exact HMC)", mrecs),
                 ("r-hdtg-harmonic", "R hdtg (harmonic HMC)", mrecs), ("r-hdtg-zigzag", "R hdtg (zigzag HMC)", mrecs),
                 ("tmg-hmc", "Python tmg-hmc", mrecs), ("blackjax-ess-float32", "BlackJAX ESS, GPU (float32)", mrecs),
                 ("botorch-liness-float64", "BoTorch LinESS, GPU (float64)", rrecs),
                 ("tiltax-gpu", "tiltax GPU, iid (float32)", rrecs)]
    for method, label, recs in mcmc_rows:
        vals = []
        for d in (10, 100, 200):
            r = next((r for r in recs if r["method"] == method and r["d"] == d), None)
            vals.append(("$" + sci(r["ess_per_s_min"], 2) + "$") if r else "--")
        zs = [r["max_abs_z"] for r in recs if r["method"] == method and r.get("max_abs_z") is not None]
        rows.append(" & ".join([label] + vals + [f"{max(zs):.1f}" if zs else "--"]) + r" \\")
    block = rows[-len(mcmc_rows):]
    rows[-len(mcmc_rows):] = ours_below(bold_columns(block, range(1, 4), pick=max))
    return "\n".join(rows) + "\n"


def extras(define):
    """Profile, sampling overhead, memory limits, and derived application totals."""
    prof = {p: load(f"profile_{p}") for p in ("gpu", "cpu", "original")}
    orig = {r["d"]: r for r in prof["original"]["records"]} if prof["original"] else {}
    for r in orig.values():
        for key in ("colperm", "tilting_solve", "mvnrnd", "total"):
            define(f"prof-orig-d{r['d']}-{key.replace('_', '')}", sig(r[key], 2))
    if prof["cpu"]:
        for r in prof["cpu"]["records"]:
            for key in ("cholperm", "tilting_solve", "sample_total", "walk"):
                define(f"prof-cpu-d{r['d']}-{key.replace('_', '')}", sig(r[key], 2))
    spd, compiles = [], []
    if prof["gpu"]:
        for r in prof["gpu"]["records"]:
            o = orig.get(r["d"])
            tag = f"prof-gpu-{r['backend']}-d{r['d']}"
            define(f"{tag}-walk-ms", sig(1e3 * r["walk"], 2))
            if o:
                define(f"{tag}-walkspd", sig(o["mvnrnd"] / r["walk"], 2))
                spd.append(o["mvnrnd"] / r["walk"])
            if r["backend"] == "jax":
                c = r["compile_create"] + r["compile_sample"] + r.get("compile_log_normalizer", 0.0)
                compiles.append(c)
                define(f"{tag}-compile", sig(c, 2))
                define(f"{tag}-run-ms", sig(1e3 * (r["setup_total"] + r["sample_total"]), 2))
    if spd:
        define("prof-walkspd-min", sig(min(spd), 2))
        define("prof-walkspd-max", sig(max(spd), 2))
    if compiles:
        define("prof-compile-min", sig(min(compiles), 2))
        define("prof-compile-max", sig(max(compiles), 2))

    ov = load("sample_overhead")
    if ov:
        us = [1e6 * r["overhead"] for r in ov["records"]]
        define("overhead-min-us", f"{min(us):.0f}")
        define("overhead-max-us", f"{max(us):.0f}")

    cg = load("app_censored_gp")
    if cg:
        chk = {(r["method"], r["points"]): r for r in cg["records"] if r["part"] == "real-likelihood-check"}
        ref = chk.get(("tiltax", 1048576))
        for pts in (10**5, 10**6):
            g = chk.get(("genz", pts))
            if g and ref and g.get("log_p") is not None:
                define(f"cens-genz-{_points_tag(pts)}-factor", f"{math.exp(abs(g['log_p'] - ref['log_p'])):.2f}")

    cgp = load("constrained_gp_papers")
    pb = load("paper_baselines")
    if cgp and pb:
        # Speedup of tiltax (total) over every rerun published sampler that finished and agreed (within 1 sd).
        ours = {}
        for r in cgp["records"]:
            if r["part"] == "maatouk" and r["ell"] == 0.4:
                ours[f"maatouk2026_d{r['d']}"] = r["total"]
            elif r["part"] == "additive" and r["rep"] == 0:
                ours[f"additive2022_D{r['D']}_rep0"] = r["total"]
            elif r["part"] == "agrell":
                ours["agrell2019_ex1"] = r["total"]
            elif r["part"] == "mcqmc":
                ours[f"mcqmc2018_alpha{r['alpha']}_noisefree"] = r["total"]
        ratios = [b["time"] / ours[b["instance"]] for b in pb["records"]
                  if b["instance"] in ours and b["method"] in ("tn", "tmg", "vecc") and b.get("status") == "ok"
                  and b.get("max_mean_diff_sd", 0) <= 1.0]
        if ratios:
            define("pb-speedup-min", sig(min(ratios), 2))
            define("pb-speedup-max", r"\num{" + f"{float(f'{max(ratios):.2g}'):.0f}" + "}")  # 2 significant digits


if __name__ == "__main__":
    main()
