# Benchmarks

Everything behind the numbers, tables and figures of the report (`docs/report/`) and the README. The scripts are modules of
the `benchmarks` package and run from the repository root with `python -m`; each writes one JSON file to
`benchmarks/results/` (environment, settings and one record per measurement).

```bash
uv sync --all-groups                                   # tiltax, SciPy, matplotlib, NVML bindings, BoTorch
uv run python -m benchmarks.speed.sampling gpu         # one benchmark
uv run python -m benchmarks.campaign list              # every job and its status
uv run python -m benchmarks.plots                      # the report's and README's figures, from the results
uv run python docs/report/make_numbers.py             # numbers and tables of the report
```

| Directory | Contents |
|---|---|
| [`speed/`](speed) | sampling and setup time against n and d (`sampling`), many problems at once (`batch`), accuracy against time for probabilities (`probability`), GPU saturation across n (`saturation`), multi-GPU throughput (`multi_gpu`), stages of setup and sampling (`profile`), all-core CPU throughput for the energy comparison (`cpu_parallel`), orders chosen by the bound (`ordering`), ablations of the defaults (`ablations`, `ablation_setup`, `ablation_walk`), and checks of the sample-check overhead and the Warp kernel |
| [`baselines/`](baselines) | third-party software on the same problems: R (TruncatedNormal, mvtnorm, tmvtnorm, tmg, hdtg, VeccTMVN, tlrmvnmvt), Julia (TruncatedMVN.jl), BlackJAX and tmg-hmc (`orthant`, via `baselines.R`, `baselines.jl`, `py_mcmc.py`), BoTorch on the GPU (`gpu`), ellipsoid samplers (`ellipsoid`, `ellipsoid_baselines.R`), the truncated Student-t against R TruncatedNormal (`tmvt`), the published samplers on the constrained-GP instances (`constrained_gp`), LTFHPlus (`ltfhplus.R`) |
| [`applications/`](applications) | GP classification and its hyperparameters (`gp_classification`, `gpc_hyperparameters`), Bayesian probit regression (`probit`), censored GP regression of a Fermi-LAT light curve (`censored_gp`), batch max-value entropy search (`batch_mes`, `batch_mes_suite`), the probability of maximality (`prob_best`), joint chance-constrained planning (`chance_squeeze`, `drone_gates`, `chance_constraints`), constrained state estimation (`state_estimation`), a liability-threshold cohort from statistical genetics (`liability`), spatial climate extremes (`climate_extremes`), Gaussian-copula credit portfolio risk (`credit_risk`), random walks above a hard wall (`hard_wall`), maximum-likelihood Gaussian mixtures from truncated samples against TruncatedGaussianMixtures.jl, pygmmis and rejection SGD (`truncated_mixture`, `truncated_mixture_examples`) |
| [`papers/`](papers) | frozen instances of published constrained-GP experiments (`instances`), tiltax on them (`run`), Agrell's virtual-point searches (`agrell_examples`) |
| [`checks/`](checks) | rare-event acceptance and relative variance across constraint families (`rare_event_efficiency`), acceptance under hard orders, polytopes, random problems and scale mixtures (`order_acceptance`, `polytope_acceptance`, `polytope_basis_auto`, `random_acceptance`, `scale_mixture`), stress tests (`stress_*`), the smoothing temperature (`smoothing_temperature`), GP-classification expectations (`gpc_expectation`), the effective sample size of the weighted estimator (`expectation_gain`), more constraints than dimensions (`more_constraints`), the test suite on the GPU (`run_tests`) |
| [`figures/`](figures) | standalone figure modules (`ablation_speed`, `chance_squeeze`, `credit_risk`, `drone_gates`, `rare_event`, `truncated_mixture`, `truncated_mixture_examples`), also invoked by `python -m benchmarks.plots` |
| [`data/`](data) | the Fermi-LAT light curve, Ionosphere, Agrell's designs |
| [`slurm/`](slurm) | Slurm batch scripts for multi-core CPU and H100 GPU runs |

## Protocol

- Times are medians of five calls after an untimed warm-up call (`common.median_time`; one timed call if it takes
  longer than 2 s), for tiltax and for every baseline (the R and Julia drivers implement the same rule). Compilation
  is measured separately; the constrained-GP reproductions also report the cold first call.
- Probabilities are repeated over 10 independent seeds per budget (independent lattice shifts at every n); records
  hold the median relative error against exact values (one-dimensional integrals for the equicorrelated test
  problems, `common.exact_log_prob`, `common.exact_t_log_prob`).
- MCMC chains are 4000 draws long after burn-in, so that the effective sample size estimator is reliable; MCMC means
  are compared with the exact marginal law (`common.exact_marginal`).
- GPU energy is the board energy from NVML's cumulative counter over at least 3 s of repeated calls
  (`common.gpu_energy`). CPU package power is not readable without root on the benchmark machine, so CPU samplers are
  run as pinned parallel copies (`speed/cpu_parallel.py`) and charged the CPU's rated TDP.

## Running the campaign

`campaign.py` lists every job; `python -m benchmarks.campaign run --lane gpu` and `--lane cpu` run the GPU and CPU lanes.
On a shared workstation, each job can go through `run_when_idle.sh` (waits until no other user has a process on the GPU
or uses more than two CPU cores) and `run_guarded.sh` (the lane's lock, a final GPU check, and CPU pinning; `LANE=all`
jobs get the machine to themselves). Status lines go to `benchmarks/logs/campaign.log`. For cluster nodes, batch scripts
are in [`slurm/`](slurm).

The third-party baselines live in user-space environments created by `baselines/setup_envs.sh` (R 4.5 from
conda-forge with CRAN packages, Julia via juliaup, a separate Python venv for BlackJAX and tmg-hmc).

## Hardware of the results

The main speed, baseline and application results were recorded on an NVIDIA H100 (96 GB) and a 96-core Intel Xeon
Platinum 8468 node. The multi-GPU throughput (`multi_gpu`) was recorded on H100 80GB HBM3 GPUs with an AMD EPYC 9535
node; the GPU saturation on an NVIDIA GeForce RTX 5090 (`saturation_rtx5090`) and an NVIDIA RTX PRO 6000 Blackwell
Workstation Edition (`saturation_rtx6000`); climate extremes, the higher-dimensional truncated-mixture examples, the GP
classification expectation check and most of the ellipsoid baselines on the RTX 5090 with an AMD Ryzen 9 9950X (16
cores). The CPU-only acceptance and stress checks (`rare_event_efficiency`, `polytope_acceptance`,
`polytope_basis_auto`, `random_acceptance`, `smoothing_temperature`, `stress_*`) ran on an Apple M2 laptop CPU (8
cores), as did one part of the ellipsoid baselines. Each result file in `benchmarks/results/` records its exact hardware
and software environment.
