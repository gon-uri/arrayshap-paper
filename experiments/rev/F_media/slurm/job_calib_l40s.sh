#!/bin/bash
# Item F: the calibration unit on the L40S of partition gpu. Rates of F2-image (float32;
# also 256 coalitions in bfloat16 for the timing switch) and F2-text (float32) on 1,024
# coalitions each, values discarded unseen; anchor checks (float32); run list. The VLM is fetched,
# measured and deleted, then the language model is fetched, measured and deleted (never both on disk).
# The venv is checked on this node first (env_check_l40s.sh). Nothing here touches the RTX 2000 job.
# Submit from ~/arrayshap-paper/F_media_gpu:   sbatch --parsable proj/experiments/rev/F_media/slurm/job_calib_l40s.sh
#SBATCH --job-name=f-calib-l40s
#SBATCH --account=<your-account>
#SBATCH --partition=gpu
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
source proj/experiments/rev/F_media/slurm/common_env.sh
source "$F/slurm/env_check_l40s.sh"
export F_MANAGE_MODELS=1 F_CALIB=l40s
python3 "$F/run_units.py" --unit calib__l40s
python3 "$F/slurm/gpu_runner.py" runlist || true
python3 "$F/slurm/fetch.py" status
free -g | head -2 || true
du -sh env env_l40s hf proj 2>/dev/null || true
