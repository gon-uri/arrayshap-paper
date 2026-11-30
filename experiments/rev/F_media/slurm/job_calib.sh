#!/bin/bash
# Item F: the calibration unit (rates of the three GPU set-ups on 1,024 coalitions each, values
# discarded unseen; anchor checks; run list). Deletes the VLM before fetching the language model and
# deletes the language model at the end.
# Submit from ~/arrayshap-paper/F_media_gpu:   sbatch --parsable proj/experiments/rev/F_media/slurm/job_calib.sh
#SBATCH --job-name=f-calib
#SBATCH --account=<your-account>
#SBATCH --partition=gpu_rtx_2000
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
source proj/experiments/rev/F_media/slurm/common_env.sh
export F_MANAGE_MODELS=1
python3 "$F/run_units.py" --unit calib__gpu
python3 "$F/slurm/gpu_runner.py" runlist || true
python3 "$F/slurm/fetch.py" status
du -sh env hf proj 2>/dev/null || true
quota -s | tail -2 || true
