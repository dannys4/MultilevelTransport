#!/bin/bash
# All §5.2 ablation arms (see run_ablations.jl) over seeds 1..10, one Julia process per
# (arm, seed) under a time limit (see run_seed.sh). Inside the container:
#   bash /root/examples/diffusion_single/run_ablations.sh [arms] [seeds] [jobs]
# Finished and failed seeds are skipped, so reruns resume. Then:  conda run -n mpart python ablations_summary.py
set -euo pipefail
ARMS=${1:-"baseline noreuse sobol grid mc L2_0 L2_1e-6 L2_1e-2 n10 n50 n100 front back"}
SEEDS=${2:-$(seq -s ' ' 1 10)}
JOBS=${3:-10}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_PROC_BIND=false
for arm in $ARMS; do
  case $arm in sobol|grid) s=${SEEDS%% *} ;; *) s=$SEEDS ;; esac  # deterministic: one run
  for seed in $s; do echo "$arm $seed"; done
done | xargs -P $JOBS -L1 bash -c 'bash /root/examples/diffusion_single/run_seed.sh $0 $1; echo "$(date +%T) done $0 seed $1"'
