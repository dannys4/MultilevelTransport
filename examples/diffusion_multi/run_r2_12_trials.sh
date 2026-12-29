#!/bin/bash
# R2-12 trials for §5.3: multi-fidelity (diffusion_multi) vs. finest-fidelity-only
# (diffusion_multi_hf), seeds 1..10 plus the published seed, one Julia process per run under a
# 1 h limit. Inside the container:  bash run_r2_12_trials.sh [seeds] [jobs]
# Results: figs/<example>/trials/<example>_seed<s>.{jld2,failed}. Then: python r2_12_summary.py
set -uo pipefail
SEEDS=${1:-"original $(seq -s ' ' 1 10)"}
JOBS=${2:-6}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_PROC_BIND=false
for ex in diffusion_multi diffusion_multi_hf; do for s in $SEEDS; do echo "$ex $s"; done; done |
xargs -P $JOBS -L1 bash -c '
  ex=$0; s=$1; dir=/root/figs/$ex/trials; mkdir -p $dir/logs
  seed=$s; [[ $s == original ]] && seed=204820152
  [[ -f $dir/${ex}_seed$seed.jld2 || -f $dir/${ex}_seed$seed.failed ]] && exit 0
  cd /root/examples
  timeout --kill-after=60 1h julia --threads=1 run_multi_trial.jl $ex $s >> $dir/logs/${ex}_seed$seed.log 2>&1
  status=$?
  if [[ ! -f $dir/${ex}_seed$seed.jld2 && ! -f $dir/${ex}_seed$seed.failed ]]; then
    if (( status == 124 || status == 137 )); then reason="timeout after 1h"; else reason="crash (exit $status)"; fi
    printf "%s\n%s\n" "$(date +%FT%T)" "$reason" > $dir/${ex}_seed$seed.failed
  fi
  echo "$(date +%T) done $ex seed $seed (exit $status)"'
