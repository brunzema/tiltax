#!/usr/bin/env bash
#SBATCH --job-name=tiltax-cpu
#SBATCH --exclusive
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --output=benchmarks/logs/slurm-%x-%j.out
# The CPU lane of the benchmark campaign (and its all-core jobs) on a whole cluster CPU node: the same two Xeon
# Platinum 8468 (96 cores) as the GPU nodes, so the CPU baselines run on the GPU job's CPU model. Submit from the
# repository root:   sbatch -A <account> -p <partition> benchmarks/slurm/campaign_cpu.sbatch
set -euo pipefail
export TILTAX_CAMPAIGN_HOST=all UV=${UV:-$WORK/tools/uv} UV_CACHE_DIR=${UV_CACHE_DIR:-$WORK/.cache/uv}
cd "$SLURM_SUBMIT_DIR"
lscpu | grep -E "Model name|^CPU\(s\)|Socket"
exec "$UV" run --no-sync python -m benchmarks.campaign run --lane cpu
