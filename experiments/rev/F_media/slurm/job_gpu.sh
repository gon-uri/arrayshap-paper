#!/bin/bash
# Item F: the long GPU job (F1-image, then the run list of F2 in the order; resumable).
# Submit from the item's folder on the cluster:
#   sbatch --parsable proj/experiments/rev/F_media/slurm/job_gpu.sh
# and, if the plan needs more than one job, chain (one at a time counts against the 6-submitted cap):
#   sbatch --parsable --dependency=afterany:<previous job id> proj/experiments/rev/F_media/slurm/job_gpu.sh
# Each job starts only units whose estimate x 1.3 ends 15 min before its own deadline (JOB_HOURS).
#SBATCH --job-name=f-gpu
#SBATCH --account=<your-account>
#SBATCH --partition=gpu_rtx_2000
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
source proj/experiments/rev/F_media/slurm/common_env.sh
JOB_HOURS="${JOB_HOURS:-24}"
python3 "$F/slurm/gpu_runner.py" run --hours "$JOB_HOURS"
python3 "$F/slurm/fetch.py" status
du -sh env hf proj 2>/dev/null || true
quota -s | tail -2 || true
