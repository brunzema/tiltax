#!/usr/bin/env bash
# Runs one benchmark (python arguments, e.g. `-m benchmarks.speed.sampling gpu`) on a shared workstation without a
# scheduler. Two lanes run side by side on the two CCDs of the Ryzen 9 9950X, so they share no L3 cache:
#   LANE=gpu (default): GPU benchmarks, pinned to CPUs 0-7,16-23; refuses to start if any process uses the GPU.
#   LANE=cpu: CPU-only benchmarks (JAX on the CPU, R, Julia, NumPy), pinned to CPUs 8-15,24-31.
#   LANE=all: exclusive use of the machine (both locks, no pinning), e.g. for all-core CPU throughput.
# Each lane takes its lock first, so benchmarks of one lane never overlap.
# Under Slurm (SLURM_JOB_ID set) each lane is its own job, with its own GPU and cores: no locks and no pinning.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p benchmarks/logs
lane=${LANE:-gpu}
slurm=${SLURM_JOB_ID:+1}
if [ -z "${TILTAX_LOCKED:-}" ] && [ -z "$slurm" ]; then
    export TILTAX_LOCKED=1
    case $lane in
        gpu|cpu) exec flock "benchmarks/logs/$lane.lock" "$0" "$@" ;;
        all) exec flock benchmarks/logs/gpu.lock flock benchmarks/logs/cpu.lock "$0" "$@" ;;
        *) echo "unknown LANE=$lane" >&2; exit 2 ;;
    esac
fi
if [ "$lane" != cpu ] && command -v nvidia-smi > /dev/null; then
    apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
    mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    if [ "$apps" -gt 0 ] || [ "$mem" -gt 1000 ]; then
        echo "GPU busy ($apps processes, $mem MiB used); not starting." >&2
        nvidia-smi
        exit 1
    fi
fi
pin=()
case $lane in
    gpu) pin=(taskset -c 0-7,16-23); export JAX_PLATFORMS=cuda ;;  # fail rather than fall back to the CPU
    cpu) pin=(taskset -c 8-15,24-31); export JAX_PLATFORMS=cpu ;;
esac
[ -n "$slurm" ] && pin=()
echo "lane $lane: GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | head -1) used. users logged in:" \
     "$(who | wc -l). load: $(cut -d' ' -f1-3 /proc/loadavg)"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
exec "${pin[@]}" "${UV:-$HOME/.local/bin/uv}" run --group bench python -W ignore "$@"
