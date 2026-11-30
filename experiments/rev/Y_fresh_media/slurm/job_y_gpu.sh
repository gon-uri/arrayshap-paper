#!/bin/bash
# Item Y: the GPU job. Selection of the fresh photographs (download, sha256, positions 1-3 against F,
# extract positions 1-9, record names and hashes, delete the archive), G0 on F's image game 0, then the
# 60 fresh photographs x 4 chunks of 16,384 coalitions. Resumable: finished units are skipped, so a
# resubmission continues (one more job slot).
# Submit from the folder that holds the synced copy of the repository (proj/) and the environments:
#   sbatch --parsable proj/experiments/rev/Y_fresh_media/slurm/job_y_gpu.sh
# Units start only if their estimate x 1.3 ends 15 min before the job's own time limit (read from Slurm).
#SBATCH --job-name=y-gpu
#SBATCH --account=<your-account>
#SBATCH --partition=gpu_rtx_2000
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
source proj/experiments/rev/Y_fresh_media/slurm/y_env.sh
JOB_HOURS="${JOB_HOURS:-$(squeue -h -j "$SLURM_JOB_ID" -o %l | python3 -c '
import sys
s = sys.stdin.read().strip(); d = 0
if "-" in s: d, s = s.split("-"); d = int(d)
p = [int(x) for x in s.split(":")]; p = [0] * (3 - len(p)) + p
print(round(d * 24 + p[0] + p[1] / 60 + p[2] / 3600, 4))')}"
echo "JOB_HOURS=$JOB_HOURS"
python3 "$Y/slurm/gpu_runner_y.py" run --hours "$JOB_HOURS"
python3 "$F/slurm/fetch.py" status
du -sh env env_y hf proj 2>/dev/null || true
echo "done $(date)"
