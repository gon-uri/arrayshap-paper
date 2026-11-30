# Sourced by job_y_gpu.sh, from item F's GPU work folder (~/arrayshap-paper/F_media_gpu = $SLURM_SUBMIT_DIR):
#   env/  F's venv      hf/  the model cache      proj/  the synced code      logs/  Slurm logs
# Uses F's venv if it still has F's recorded versions (slurm/env_check_y.py); otherwise builds env_y/ once
# from the same exact versions (requirements_gpu_y.txt + constraints_gpu_f.txt = F's pip freeze). env/ is
# never modified.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HOME="$PWD/hf"
export HF_HUB_DISABLE_XET=1 HF_XET_CHUNK_CACHE_SIZE_BYTES=0 HF_HUB_DISABLE_TELEMETRY=1
export TRANSFORMERS_VERBOSITY=error TOKENIZERS_PARALLELISM=false PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_ON_NODE:-8}" MKL_NUM_THREADS="${SLURM_CPUS_ON_NODE:-8}"
F="proj/experiments/rev/F_media"
Y="proj/experiments/rev/Y_fresh_media"
mkdir -p logs
echo "job ${SLURM_JOB_ID:-?} on $(hostname), ${SLURM_CPUS_ON_NODE:-?} cores, $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
picked=""
for e in env env_y; do
  if [ -x "$e/bin/python" ]; then
    if "$e/bin/python" "$Y/slurm/env_check_y.py"; then picked="$e"; break; fi
  fi
done
if [ -z "$picked" ]; then
  if [ -x env_y/bin/python ]; then echo "STOP: env_y exists but does not match F's versions"; exit 2; fi
  echo "F's venv missing or changed: building env_y/ from F's recorded versions (PyPI, no cache)"
  python3 -m venv --system-site-packages env_y
  env_y/bin/pip install --no-cache-dir -r "$Y/slurm/requirements_gpu_y.txt" -c "$Y/slurm/constraints_gpu_f.txt"
  env_y/bin/pip install --no-cache-dir --no-deps torchvision==0.25.0
  env_y/bin/pip list --format=freeze > logs/y_pip_freeze_gpu.txt
  env_y/bin/python "$Y/slurm/env_check_y.py" || { echo "STOP: env_y does not match F's versions"; exit 2; }
  picked=env_y
fi
source "$picked/bin/activate"
echo "venv: $picked"
