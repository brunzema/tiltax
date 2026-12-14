#!/usr/bin/env bash
# Waits until no other user has a process on the GPU or uses more than two CPU cores (two checks in a row, 10 s apart;
# gives up after 6 hours), then runs `benchmarks/run_guarded.sh "$@"`, which checks the GPU once more under the
# benchmark lock. The workstation is shared without a scheduler: never compete with someone else's workload. Only
# other users count, so this machine's own previous benchmark (still in the load average) does not delay the next.
cd "$(dirname "$0")/.."
# Under Slurm the allocation (its GPU and cores) is this job's alone: no waiting.
[ -n "${SLURM_JOB_ID:-}" ] && exec benchmarks/run_guarded.sh "$@"
me=$(id -u)
quiet=0
for _ in $(seq 2160); do
    others=0
    for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
        [ "$(ps -o uid= -p "$pid" | tr -d ' ')" != "$me" ] && others=$((others + 1))
    done
    # %CPU of other users' processes (system accounts below uid 1000 excluded), summed over processes
    cpu=$(ps -eo uid=,pcpu= | awk -v me="$me" '$1 != me && $1 >= 1000 {s += $2} END {printf "%d", s}')
    if [ "$others" -eq 0 ] && [ "$cpu" -lt 200 ]; then quiet=$((quiet + 1)); else quiet=0; fi
    echo "$(date -Is) $* others=$others other_cpu=$cpu% quiet=$quiet" >> benchmarks/logs/wait.log
    [ "$quiet" -ge 2 ] && exec benchmarks/run_guarded.sh "$@"
    sleep 10
done
echo "gave up waiting for an idle machine" >&2
exit 1
