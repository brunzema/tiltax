#!/usr/bin/env bash
# Installs the third-party baselines of benchmarks/bench_baselines.py in user space (no sudo, nothing system-wide):
#   R 4.5 from conda-forge via micromamba (~/micromamba, env "rbench") plus CRAN packages that conda-forge lacks,
#   Julia via juliaup (~/.juliaup, PATH and shell rc files untouched) with the project in benchmarks/baselines/julia,
#   a separate Python venv (~/venvs/tiltax-baselines) for BlackJAX and tmg-hmc, so the project .venv stays as it is.
# Source builds run single-threaded; on the shared workstation run this under the benchmark lock:
#   flock benchmarks/logs/bench.lock benchmarks/baselines/setup_envs.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export MAMBA_ROOT_PREFIX=~/micromamba
M=~/micromamba/bin/micromamba
if [ ! -x $M ]; then
    mkdir -p ~/micromamba && (cd ~/micromamba && curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj bin/micromamba)
fi
if [ ! -d ~/micromamba/envs/rbench ]; then
    $M create -y -q -n rbench -c conda-forge "r-base=4.5" r-tmvtnorm r-mvtnorm r-jsonlite r-rcpp r-rcpparmadillo \
        r-rcppeigen r-nleqslv r-qrng r-alabama r-spacefillr r-bh r-fnn r-truncnorm r-sparseinv r-fields \
        r-rcppparallel r-mgcv r-rdpack compilers make "libblas=*=*openblas"
fi
# Not on conda-forge: TruncatedNormal (Botev), VeccTMVN (+ GpGp, GPvecchia), tlrmvnmvt, hdtg from CRAN; tmg (Pakman &
# Paninski) from the CRAN archive.
MAKEFLAGS=-j1 $M run -n rbench Rscript -e '
options(repos = c(CRAN = "https://cloud.r-project.org"))
pkgs <- c("TruncatedNormal", "GpGp", "GPvecchia", "VeccTMVN", "tlrmvnmvt", "hdtg")
todo <- setdiff(pkgs, rownames(installed.packages()))
if (length(todo)) install.packages(todo, type = "source", Ncpus = 1)
if (!requireNamespace("tmg", quietly = TRUE))
  install.packages("https://cran.r-project.org/src/contrib/Archive/tmg/tmg_0.3.tar.gz", repos = NULL, type = "source")
for (p in c(pkgs, "tmg")) cat(p, as.character(packageVersion(p)), "\n")'
if [ ! -x ~/.juliaup/bin/julia ]; then
    curl -fsSL https://install.julialang.org | sh -s -- --yes --add-to-path no --startup-selfupdate 0 -p ~/.juliaup
fi
JULIA_NUM_PRECOMPILE_TASKS=4 ~/.juliaup/bin/julia --project=benchmarks/baselines/julia \
    -e 'using Pkg; isfile(joinpath(dirname(Base.active_project()), "Manifest.toml")) ? Pkg.instantiate() : Pkg.add(["TruncatedMVN", "JSON"]); Pkg.precompile(); Pkg.status()'
if [ ! -x ~/venvs/tiltax-baselines/bin/python ]; then
    ${UV:-~/.local/bin/uv} venv -q --python 3.12 ~/venvs/tiltax-baselines
    ${UV:-~/.local/bin/uv} pip install -q --python ~/venvs/tiltax-baselines/bin/python "jax[cuda13]==0.11.2" "numpy==2.5.4" \
        "scipy==1.18.1" "blackjax==1.7.1" "tmg-hmc==1.0.4"
fi
# LTFHPlus (LT-FH++, the baseline of benchmarks/applications/liability.py via baselines/ltfhplus.R) from CRAN, with its
# heavier dependencies from conda-forge where available (r-base stays at 4.5); CRAN builds whatever is missing.
$M install -y -q -n rbench -c conda-forge "r-base=4.5" r-dplyr r-future r-future.apply r-purrr r-rlang r-stringr \
    r-tibble r-tidyselect r-tidyr r-igraph r-xgboost r-ggplot2 || echo "conda-forge install failed; CRAN builds the rest"
MAKEFLAGS=-j1 $M run -n rbench Rscript -e '
options(repos = c(CRAN = "https://cloud.r-project.org"))
if (!requireNamespace("LTFHPlus", quietly = TRUE)) install.packages("LTFHPlus", type = "source", Ncpus = 1)
cat("LTFHPlus", as.character(packageVersion("LTFHPlus")), "\n")'
