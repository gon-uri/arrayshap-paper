#!/bin/bash
# Item F: the F2 games on the L40S of partition gpu, both Qwen models in float32, in the
# order text games of the run list (priority order) -> delete the language model's cache -> fetch the
# vision-language model -> image games of the run list (priority order). The run list and rates come from
# results/units/calib/calib_l40s.json (F_CALIB=l40s). Resumable: finished units are skipped, so a chained
# job continues:  sbatch --parsable --dependency=afterany:<id> proj/experiments/rev/F_media/slurm/job_gpu_f2.sh
# The 22 GPU-hour F2 cap is kept in results/units/gpu/state/f2_ledger.json (plus both calibrations).
# Units start only if estimate x 1.3 ends 15 min before the job's own time limit (read from Slurm).
# No F1-image unit runs here (the RTX 2000 job enumerates F1-image).
# Submit from ~/arrayshap-paper/F_media_gpu:   sbatch --parsable --time=HH:MM:SS proj/experiments/rev/F_media/slurm/job_gpu_f2.sh
#SBATCH --job-name=f-gpu-f2
#SBATCH --account=<your-account>
#SBATCH --partition=gpu
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
source proj/experiments/rev/F_media/slurm/common_env.sh
source "$F/slurm/env_check_l40s.sh"
export F_CALIB=l40s F_ORDER=text_first
unset F_ONLY_F1 F_HOLD_TEXT
# the job's own time limit in hours (squeue %l: [D-]HH:MM:SS or MM:SS)
JOB_HOURS="${JOB_HOURS:-$(squeue -h -j "$SLURM_JOB_ID" -o %l | python3 -c '
import sys
s = sys.stdin.read().strip(); d = 0
if "-" in s: d, s = s.split("-"); d = int(d)
p = [int(x) for x in s.split(":")]; p = [0] * (3 - len(p)) + p
print(round(d * 24 + p[0] + p[1] / 60 + p[2] / 3600, 4))')}"
echo "JOB_HOURS=$JOB_HOURS"
python3 "$F/slurm/gpu_runner.py" run --hours "$JOB_HOURS"
python3 "$F/slurm/fetch.py" status
du -sh env env_l40s hf proj 2>/dev/null || true
