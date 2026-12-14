# Benchmarks

The speed, accuracy and application results reported for tiltax (in the README and the report) are produced
by the scripts in [`benchmarks/`](https://github.com/brunzema/tiltax/tree/main/benchmarks) of the repository. Their
[README](https://github.com/brunzema/tiltax/blob/main/benchmarks/README.md) documents what each script measures, the
timing protocol (warm-up calls, medians, separate compilation times), how probabilities are compared with exact
values, how energy is measured, and the hardware of the published results. The baselines (R, Julia and other Python
packages) are compared on the same problems.

## Reproducing

From a clone of the repository:

```bash
uv sync --all-groups                                # tiltax, SciPy, matplotlib, NVML bindings, BoTorch
uv run python -m benchmarks.speed.sampling gpu      # one benchmark; writes a JSON file to benchmarks/results/
uv run python -m benchmarks.campaign list           # every job of the full campaign and its status
uv run python -m benchmarks.plots                   # all report and README figures, from the results
uv run python docs/report/make_numbers.py           # all report numbers and tables, from the results
```

Each script is a module of the `benchmarks` package, runs from the repository root, and writes one JSON file with its
environment, settings and one record per measurement. The third-party baselines need R and Julia environments, which
`benchmarks/baselines/setup_envs.sh` creates in user space. GPU results depend on the GPU, the driver, and the JAX and
CUDA versions, which every result file records.

Short, standalone usage examples (not benchmarks) are in
[`examples/`](https://github.com/brunzema/tiltax/tree/main/examples).
