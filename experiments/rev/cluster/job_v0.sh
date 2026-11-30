#!/bin/bash
# V0 on one cpu_large node: tests of the cluster tools on Linux, the reproduction of 12 stored
# E2/E3 rows, and the speed calibration (one copy alone, then 32 concurrent single-thread copies).
# Submit from the project folder on the cluster:
#   cd ~/arrayshap-paper && sbatch --parsable experiments/rev/cluster/job_v0.sh
#SBATCH --job-name=rev-v0
#SBATCH --account=<your-account>
#SBATCH --partition=cpu_large
#SBATCH --time=00:40:00
#SBATCH --output=experiments/rev/cluster/logs/%x-%j.out

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "job ${SLURM_JOB_ID:-none} on $(hostname), ${SLURM_CPUS_ON_NODE:-?} cores, $(date)"
lscpu | grep -E "Model name|^CPU\(s\)|Thread|MHz" || true
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/experiments/vendor:$PWD/experiments"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl_$SLURM_JOB_ID"
status=0

echo "== tests of the cluster tools"
env/bin/python -m pytest experiments/rev/cluster/tests -q -p no:cacheprovider || status=1
echo "== smoke (instance 30)"
env/bin/python experiments/rev/cluster/validate_v0.py --smoke || status=1
echo "== reproduction of stored rows"
env/bin/python experiments/rev/cluster/validate_v0.py --reproduce || status=1
echo "== diagnosis: same coalitions? estimates? second LAPACK driver"
env/bin/python experiments/rev/cluster/validate_v0.py --diagnose cluster || status=1
echo "== calibration: 1 copy, then 32 concurrent copies"
env/bin/python experiments/rev/cluster/validate_v0.py --calibrate 32 || status=1
echo "done $(date), status $status"
exit $status
