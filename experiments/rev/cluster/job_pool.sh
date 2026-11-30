#!/bin/bash
# One pool job: a whole 32-core node runs the units of the items given as arguments.
# Submit from the project folder on the cluster, e.g.
#   sbatch --parsable experiments/rev/cluster/job_pool.sh A_design_weights C_kernel_large -- --tiers 2
#   sbatch --parsable --partition=cpu --nodelist=<node> experiments/rev/cluster/job_pool.sh D_baselines_large
# Everything after "--" is passed to pool_runner.py (--tiers, --max-mem-gb, --speed, ...).
# The runner stops admitting units 15 min before the time limit and ends running ones 5 min before.
#SBATCH --job-name=rev-pool
#SBATCH --account=<your-account>
#SBATCH --partition=cpu_large
#SBATCH --time=24:00:00
#SBATCH --output=experiments/rev/cluster/logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "job ${SLURM_JOB_ID:-none} on $(hostname), ${SLURM_CPUS_ON_NODE:-?} cores, $(date)"
if [ "${SLURM_CPUS_ON_NODE:-32}" -lt 32 ]; then
  echo "REFUSED: this node has ${SLURM_CPUS_ON_NODE} cores (a toy node of the cpu partition?)"; exit 2
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/experiments/vendor:$PWD/experiments${PYTHONPATH:+:$PYTHONPATH}"
export REV_LOCAL_TMP="${TMPDIR:-/tmp}"
items=(); extra=()
while [ "$#" -gt 0 ]; do
  if [ "$1" = "--" ]; then shift; extra=("$@"); break; fi
  items+=("$1"); shift
done
env/bin/python experiments/rev/cluster/pool_runner.py "${items[@]}" "${extra[@]}"
echo "done $(date)"
