# SPDX-License-Identifier: MIT
# Copyright (c) 2021-2026 Paul Brunzema
"""The headline figure of the report's introduction (docs/figures/headline.pdf and .png): speed and accuracy at d = 100.

    uv run python docs/make_headline_figure.py

Both panels use Botev's equicorrelated test problem in d = 100 and only the results in benchmarks/results/:
(a) the time for n exact iid draws (sampling only, after the setup) of X ~ N(0, (I + 11^T) / 2) truncated to X_i >= 1,
for tiltax on the GPU and the CPU (float64 setup, float32 sampling), the original NumPy implementation, R
TruncatedNormal and Julia TruncatedMVN.jl on one core (sampling_gpu.json, sampling_cpu.json, sampling_original.json,
baselines_sampling.json), and Julia on all cores: concurrent single-threaded copies, one per core, at the best
throughput over the numbers of copies, as in docs/report/make_numbers.py (cpu_parallel.json);
(b) the relative error against the time per estimate (setup included) of P(X_i >= 3 for all i), about 1e-10, for
tiltax, R TruncatedNormal's QMC estimator, the Genz-type estimators of SciPy, R mvtnorm and R tlrmvnmvt, R VeccTMVN and
BoTorch's MVNXPB (probability_gpu.json, probability_cpu.json, probability_scipy.json, baselines_probability.json,
related.json).
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import benchmarks.plotstyle as ps
from benchmarks.common import RESULTS
from benchmarks.plots import legend_top, log_axes, powers_of_ten, sci, seconds, table

D, A_PROBABILITY = 100, 3.0
GPU, CPU = ("tiltax-gpu", "float32"), ("tiltax-cpu", "float32")
ORIGINAL, JULIA, TN = ("original", "float64"), ("julia-truncatedmvn", "float64"), ("r-truncatednormal", "float64")
SAMPLERS = [GPU, CPU, ORIGINAL, JULIA, TN]
GENZ = [("scipy-genz", None), ("r-mvtnorm-genzbretz", None), ("r-tlrmvnmvt-tlrqmc", None)]
VECC, MVNXPB = ("r-vecctmvn-pmvn", None), ("botorch-mvnxpb", None)
ESTIMATORS = [GPU, CPU, ("r-truncatednormal-qmc", None), *GENZ, VECC]
LABELS = {GPU: "tiltax GPU", CPU: "tiltax CPU", ORIGINAL: "NumPy truncated-mvn-sampler", JULIA: "Julia TruncatedMVN.jl",
          TN: "R TruncatedNormal", ("scipy-genz", None): "SciPy (Genz)",
          ("r-mvtnorm-genzbretz", None): "R mvtnorm (Genz-Bretz)",
          ("r-tlrmvnmvt-tlrqmc", None): "R tlrmvnmvt (TLR-QMC)", VECC: "R VeccTMVN (approx.)",
          MVNXPB: "BoTorch MVNXPB (GPU)"}


def load_json(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def records(*names):
    return [r for name in names for r in load_json(name)["records"]]


def julia_all_cores(n=10**6):
    """n, the time for n draws at the best throughput over the numbers of concurrent single-threaded copies (one per
    core, speed/cpu_parallel.py), and that number."""
    parallel = load_json("cpu_parallel")
    best = max((r for r in parallel["records"] if r["method"] == "julia-truncatedmvn" and r["d"] == 100),
               key=lambda r: r["throughput"])
    return n, n / best["throughput"], best["copies"]


def julia_all_style(size=5.0):
    return ps.style(*JULIA, size=size) | dict(marker="*", markersize=ps.marker_size("*", size), markerfacecolor="white")


def main():
    ps.apply()
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(ps.TEXT, 2.0))

    # (a) time for n exact draws, and the ratio to Julia on all cores at its n
    srecs = records("sampling_gpu", "sampling_cpu", "sampling_original", "baselines_sampling")
    for key in SAMPLERS:
        ax0.plot(*table(srecs, "n", "sample", method=key[0], dtype=key[1], d=D), **ps.style(*key))
    n_all, t_all, cores = julia_all_cores()
    ax0.plot([n_all], [t_all], linestyle="none", **julia_all_style())
    n_gpu, t_gpu = table(srecs, "n", "sample", method=GPU[0], dtype=GPU[1], d=D)
    t_gpu_all = t_gpu[n_gpu == n_all][0]
    x = n_all * 0.72
    ax0.annotate("", (x, t_gpu_all), xytext=(x, t_all),
                 arrowprops=dict(arrowstyle="<->", color="0.3", lw=0.7, shrinkA=1.5, shrinkB=1.5))
    ax0.text(x / 1.12, np.sqrt(t_gpu_all * t_all), f"{t_all / t_gpu_all:.0f}$\\times$", ha="right", va="center",
             fontsize=ps.NOTE, color="0.2")
    log_axes(ax0, "exact draws $n$", "sampling time")
    ax0.xaxis.set_major_formatter(FuncFormatter(powers_of_ten))
    ax0.yaxis.set_major_formatter(FuncFormatter(seconds))
    ax0.set_ylim(4e-4, 2e3)
    ps.panel(ax0, f"(a) sampling, $d = {D}$", "lower right")

    # (b) relative error against time for a probability of about 1e-10
    precs = records("probability_gpu", "probability_cpu", "probability_scipy", "baselines_probability")
    for key in ESTIMATORS:
        match = dict(method=key[0], d=D, a=A_PROBABILITY) | ({"dtype": key[1]} if key[1] else {})
        ax1.plot(table(precs, "budget", "time", **match)[1], table(precs, "budget", "rel_err", **match)[1],
                 **ps.style(*key))
    xpb = next(r for r in load_json("related")["records"]
               if r.get("method") == MVNXPB[0] and r.get("d") == D and r.get("a") == A_PROBABILITY)
    ax1.plot([xpb["time"]], [xpb["rel_err"]], linestyle="none", **ps.style(*MVNXPB, size=5.5))
    truth = next(r["log_prob_true"] for r in precs if r["d"] == D and r["a"] == A_PROBABILITY)
    log_axes(ax1, "time per estimate", "relative error")
    ax1.xaxis.set_major_formatter(FuncFormatter(seconds))
    ax1.yaxis.set_major_formatter(FuncFormatter(powers_of_ten))
    ax1.set_ylim(1e-6, 4)
    ps.panel(ax1, f"(b) probability, $d = {D}$, $P = {sci(np.exp(truth))}$", "lower left")

    fig.tight_layout(w_pad=1.2)
    handles = [Line2D([], [], label=LABELS[k], **ps.style(*k)) for k in [GPU, CPU, ORIGINAL, JULIA]]
    handles.append(Line2D([], [], ls="none", label=f"Julia TruncatedMVN.jl, {cores} cores", **julia_all_style()))
    handles += [Line2D([], [], label=LABELS[k], **ps.style(*k)) for k in [TN, *GENZ, VECC]]
    handles.append(Line2D([], [], ls="none", label=LABELS[MVNXPB], **ps.style(*MVNXPB, size=5.5)))
    legend_top(fig, handles, [h.get_label() for h in handles], ncol=6)
    ps.save(fig, ROOT / "docs" / "figures" / "headline")


if __name__ == "__main__":
    main()
