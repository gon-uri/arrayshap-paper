#!/bin/bash
# A pool job that first starts the cluster check of the shared kADD-SHAP-3 kernel solver
# (shared/validate.py --part cluster, then --part record) in the background with 8 BLAS threads,
# and runs the pool with correspondingly lower limits.
# Usage as job_pool.sh:
#   sbatch --parsable experiments/rev/cluster/job_pool_gate.sh ITEM [ITEM ...] -- --tiers 2,3 --speed 1.2
#SBATCH --job-name=rev-pool
#SBATCH --account=<your-account>
#SBATCH --partition=cpu_large
#SBATCH --time=24:00:00
#SBATCH --output=experiments/rev/cluster/logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "job ${SLURM_JOB_ID:-none} on $(hostname), ${SLURM_CPUS_ON_NODE:-?} cores, $(date)"
if [ "${SLURM_CPUS_ON_NODE:-32}" -lt 32 ]; then
  echo "REFUSED: this node has ${SLURM_CPUS_ON_NODE} cores"; exit 2
fi
export PYTHONPATH="$PWD/experiments/vendor:$PWD/experiments${PYTHONPATH:+:$PYTHONPATH}"
export REV_LOCAL_TMP="${TMPDIR:-/tmp}"
GATE_LOG="experiments/rev/cluster/logs/kadd-gate-${SLURM_JOB_ID:-local}.out"
if [ ! -f experiments/rev/shared/validation/cluster_gate.done ]; then
  ( export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
    env/bin/python experiments/rev/shared/validate.py --part cluster \
      && env/bin/python experiments/rev/shared/validate.py --part record \
      && date > experiments/rev/shared/validation/cluster_gate.done
    echo "gate exit $?" ) > "$GATE_LOG" 2>&1 &
  GATE=1
else
  GATE=0
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
items=(); extra=()
while [ "$#" -gt 0 ]; do
  if [ "$1" = "--" ]; then shift; extra=("$@"); break; fi
  items+=("$1"); shift
done
if [ "$GATE" = 1 ]; then
  env/bin/python experiments/rev/cluster/pool_runner.py "${items[@]}" "${extra[@]}" --max-threads 24 --max-mem-gb 90
else
  env/bin/python experiments/rev/cluster/pool_runner.py "${items[@]}" "${extra[@]}"
fi
wait || true
echo "done $(date)"
