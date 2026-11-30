#!/bin/bash
# One job on a whole node, replacing job_d0_and_gp_setup.sh so that the node is not left idle:
#   (1) item D0 (KernelSHAP with the stable solve, 23 short units) through the pool runner;
#   (2) the environment of item I (Gaussian-process estimator);
#   (3) in the background, the general pool on the items given as arguments (limits 22 threads and
#       105 GB), which shares the queue of any other pool job through the claim files;
#   (4) in the foreground, item I's validation and calibration units (8 single-thread units, timing on a
#       loaded node, which is the condition of the later runs) and the calibration's decision;
#   (5) wait for the general pool, which stops admitting units 15 min before the time limit.
# The two runners select disjoint items and use separate lock folders (--local-tmp), because a
# runner treats a claim of another runner process of the same job as stale.
# Usage:
#   sbatch --parsable experiments/rev/cluster/job_d0_gp_then_pool.sh ITEM [ITEM ...] -- --tiers 2,3
#SBATCH --job-name=rev-d0-gp
#SBATCH --account=<your-account>
#SBATCH --partition=cpu_large
#SBATCH --time=06:00:00
#SBATCH --output=experiments/rev/cluster/logs/%x-%j.out

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "job ${SLURM_JOB_ID:-none} on $(hostname), ${SLURM_CPUS_ON_NODE:-?} cores, $(date)"
if [ "${SLURM_CPUS_ON_NODE:-32}" -lt 32 ]; then
  echo "REFUSED: this node has ${SLURM_CPUS_ON_NODE} cores"; exit 2
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/experiments/vendor:$PWD/experiments${PYTHONPATH:+:$PYTHONPATH}"
BASE_TMP="${TMPDIR:-/tmp}"
export REV_LOCAL_TMP="$BASE_TMP"
items=(); extra=()
while [ "$#" -gt 0 ]; do
  if [ "$1" = "--" ]; then shift; extra=("$@"); break; fi
  case "$1" in I_gp|D0_kernelshap) echo "REFUSED: $1 is run by this script itself"; exit 2;; esac
  items+=("$1"); shift
done

echo "== D0"
env/bin/python experiments/rev/cluster/pool_runner.py D0_kernelshap --tiers 2 --speed 1.5

echo "== environment of item I"
GP_OK=1
bash experiments/rev/I_gp/setup_env_gp_cluster.sh || { echo "environment of item I failed"; GP_OK=0; }

POOL_PID=""
if [ "${#items[@]}" -gt 0 ]; then
  echo "== general pool in the background: ${items[*]} ${extra[*]}"
  mkdir -p "$BASE_TMP/rev_general"
  env/bin/python experiments/rev/cluster/pool_runner.py "${items[@]}" "${extra[@]}" \
    --max-threads 22 --max-mem-gb 105 --local-tmp "$BASE_TMP/rev_general" &
  POOL_PID=$!
fi

if [ "$GP_OK" = 1 ]; then
  echo "== item I: validation and calibration"
  mkdir -p "$BASE_TMP/rev_gp"
  env/bin/python experiments/rev/cluster/pool_runner.py I_gp --tiers 4 --speed 1.5 --max-hours 4 \
    --max-threads 8 --max-mem-gb 36 --local-tmp "$BASE_TMP/rev_gp"
  echo "== item I: decision"
  experiments/rev/I_gp/.venv_gp/bin/python experiments/rev/I_gp/decide_pilot.py --source cluster || echo "decision failed"
  env/bin/python experiments/rev/I_gp/run_units.py --list 2>/dev/null | tail -5
  du -sh experiments/rev/I_gp/.venv_gp 2>/dev/null
fi

if [ -n "$POOL_PID" ]; then
  echo "== waiting for the general pool (pid $POOL_PID)"
  wait "$POOL_PID" || true
fi
echo "done $(date)"
