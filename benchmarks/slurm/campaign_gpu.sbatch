#!/usr/bin/env bash
#SBATCH --job-name=tiltax-gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --time=24:00:00
#SBATCH --output=benchmarks/logs/slurm-%x-%j.out
# The GPU lane of the benchmark campaign (benchmarks/campaign.py) on one H100 of a cluster GPU node, with the
# quarter of the node's 96 cores (two Xeon Platinum 8468) that comes with it. Submit from the repository root, with the
# account to charge:   sbatch -A <account> -p <partition> benchmarks/slurm/campaign_gpu.sbatch
# The runner skips finished jobs, so a second submission (--dependency=afterany:<id>) continues after the time limit.
set -euo pipefail
export TILTAX_CAMPAIGN_HOST=all UV=${UV:-$WORK/tools/uv} UV_CACHE_DIR=${UV_CACHE_DIR:-$WORK/.cache/uv}
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total,driver_version,power.limit --format=csv
exec "$UV" run --no-sync python -m benchmarks.campaign run --lane gpu
