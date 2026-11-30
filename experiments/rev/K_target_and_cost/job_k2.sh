#!/bin/bash
# Item K, part K2 (cost table): ONE sequential job on one idle, exclusive node (tier 4).  Not a pool job: the pool runner never
# admits K2 units (their manifest says where = cluster_exclusive).
# Submit from the project folder on the cluster (conventions of experiments/rev/cluster/job_pool.sh):
#   sbatch --parsable experiments/rev/K_target_and_cost/job_k2.sh
# Continue where a job stopped (finished units are skipped; same node by --nodelist):
#   sbatch --parsable --dependency=afterany:<jobid> experiments/rev/K_target_and_cost/job_k2.sh
# Item C's SVM units are blocked (and reported) until item C's inputs and validation exist.
# Cap: at most 72 h of node time in total, then the rest is "not run: compute cap".
#SBATCH --job-name=rev-k2
#SBATCH --account=<your-account>
#SBATCH --partition=cpu_large
#SBATCH --exclusive
#SBATCH --time=24:00:00
#SBATCH --output=experiments/rev/cluster/logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "job ${SLURM_JOB_ID:-none} on $(hostname), ${SLURM_CPUS_ON_NODE:-?} cores, $(date)"
if [ "${SLURM_CPUS_ON_NODE:-32}" -lt 32 ]; then
  echo "REFUSED: this node has ${SLURM_CPUS_ON_NODE} cores, not a whole big node"; exit 2
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$PWD/experiments/vendor:$PWD/experiments${PYTHONPATH:+:$PYTHONPATH}"
export K_CONCURRENT=1                      # one process at a time on the node (K6)
export REV_HOST_LABEL=cluster-cpu03
others=$(ps -eo user=,pcpu= | awk -v me="$(id -un)" '$1 != me && $2 > 5' | wc -l)
echo "other users' busy processes on the node: ${others}"
env/bin/python experiments/rev/K_target_and_cost/run_units.py --k2-sequential
echo "done $(date)"
