#!/bin/bash
# Run one ablation arm on one seed, inside the container:  bash run_seed.sh <arm> <seed>
# Each seed gets its own Julia process under a wall-clock limit. Outcomes:
#   seed<s>.jld2    finished
#   seed<s>.failed  "weight collapse ..."  written by run_ablations.jl (ESS < 2 at some step)
#                   "timeout ..."          the process exceeded its limit and was killed here
#                   "crash ..."            the process died (e.g. MParT aborts on NaN)
# Finished and failed seeds are skipped, so reruns resume.
set -uo pipefail
arm=$1; seed=$2
dir=/root/figs/diffusion_single/ablations/$arm
log=/root/figs/diffusion_single/ablations/logs/${arm}_seed$seed.log
mkdir -p "$dir" "$(dirname "$log")"
[[ -f $dir/seed$seed.jld2 || -f $dir/seed$seed.failed ]] && exit 0
case $arm in  # a normal seed with 25 evaluations per step takes 7-35 min depending on load
  n100) limit=4h ;; n50) limit=2h ;; front|back) limit=90m ;; *) limit=1h ;;
esac
cd /root/examples/diffusion_single
timeout --kill-after=60 $limit julia --threads=1 run_ablations.jl "$arm" "$seed" >> "$log" 2>&1
status=$?
[[ -f $dir/seed$seed.jld2 || -f $dir/seed$seed.failed ]] && exit 0
if (( status == 124 || status == 137 )); then
  reason="timeout after $limit"
else
  reason="crash (exit $status): $(grep -E "what\(\)|ERROR" "$log" | tail -1)"
fi
printf '%s\n%s\n' "$(date +%FT%T)" "$reason" > "$dir/seed$seed.failed"
echo "$(date +%T) $arm seed $seed failed: $reason" >&2
