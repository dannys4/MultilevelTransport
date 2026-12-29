#!/bin/bash
# Repeated trials for Table 5 (Helmholtz): transport map, SMC and MCMC, one seed per job.
# Run inside the container:  bash /root/examples/helmholtz/run_table5_trials.sh [methods] [seeds] [jobs]
#   methods: comma list of tm,smc,mcmc (default all)   seeds: e.g. "1 2 3" (default 1..10)
#   jobs: concurrent processes (default 8; each Julia process needs ~1.5 GB of memory)
# Results go to /root/figs/helmholtz/trials; finished seeds are skipped, so reruns resume.
# Then summarize with:  conda run -n mpart python table5_summary.py
set -euo pipefail
METHODS=${1:-tm,smc,mcmc}
SEEDS=${2:-$(seq -s ' ' 1 10)}
JOBS=${3:-8}
OUT=/root/figs/helmholtz/trials
mkdir -p $OUT/logs
# One thread per job: the jobs themselves are the parallelism.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_PROC_BIND=false

jobs=()
# The transport map also reruns the published seed, as a check against the notebook run.
[[ $METHODS == *tm* ]] && jobs+=("tm original")
for s in $SEEDS; do
  [[ $METHODS == *tm* ]] && jobs+=("tm $s")
  [[ $METHODS == *mcmc* ]] && jobs+=("mcmc $s")
  [[ $METHODS == *smc* ]] && jobs+=("smc $s")
done

run_one() {
  local method=$1 seed=$2 log=/root/figs/helmholtz/trials/logs/$1_seed$2.log
  cd /root/examples/helmholtz
  if [[ $method == tm ]]; then
    julia --threads=1 /root/examples/run_multi_trial.jl helmholtz $seed > $log 2>&1
  else
    /opt/conda/bin/conda run --no-capture-output -n mpart python helmholtz_baselines.py $method --seed $seed > $log 2>&1
  fi
  echo "$(date +%T) done $method $seed (exit $?)"
}
export -f run_one
printf '%s\n' "${jobs[@]}" | xargs -P $JOBS -L 1 bash -c 'run_one $0 $1'
