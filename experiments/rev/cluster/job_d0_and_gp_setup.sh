#!/bin/bash
# One job, in sequence: (1) item D0 (KernelSHAP with the stable solve, 23 short units) through the
# pool runner; (2) the environment of item I (Gaussian-process estimator); (3) item I's validation
# and calibration units (timing only) through the pool runner; (4) the calibration's decision, which makes the
# primary units of item I appear in its manifest for a later pool job.
#SBATCH --job-name=rev-d0-gp
#SBATCH --account=<your-account>
#SBATCH --partition=cpu_large
#SBATCH --time=06:00:00
#SBATCH --output=experiments/rev/cluster/logs/%x-%j.out

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "job ${SLURM_JOB_ID:-none} on $(hostname), ${SLURM_CPUS_ON_NODE:-?} cores, $(date)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/experiments/vendor:$PWD/experiments${PYTHONPATH:+:$PYTHONPATH}"
export REV_LOCAL_TMP="${TMPDIR:-/tmp}"
echo "== D0"; env/bin/python experiments/rev/cluster/pool_runner.py D0_kernelshap --tiers 2 --speed 1.5
echo "== environment of item I"; bash experiments/rev/I_gp/setup_env_gp_cluster.sh || { echo "environment of item I failed"; exit 0; }
echo "== item I: validation and calibration"; env/bin/python experiments/rev/cluster/pool_runner.py I_gp --tiers 4 --speed 1.5 --max-hours 4
echo "== item I: decision"; experiments/rev/I_gp/.venv_gp/bin/python experiments/rev/I_gp/decide_pilot.py --source cluster || echo "decision failed"
env/bin/python experiments/rev/I_gp/run_units.py --list 2>/dev/null | tail -5
du -sh experiments/rev/I_gp/.venv_gp 2>/dev/null
echo "done $(date)"
