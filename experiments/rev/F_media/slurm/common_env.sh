# Sourced by the F job scripts, from the GPU work folder (~/arrayshap-paper/F_media_gpu = $SLURM_SUBMIT_DIR):
#   env/  the venv      hf/  the model cache      proj/  the synced code      logs/  Slurm logs
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source env/bin/activate
export HF_HOME="$PWD/hf"
export HF_HUB_DISABLE_XET=1 HF_XET_CHUNK_CACHE_SIZE_BYTES=0 HF_HUB_DISABLE_TELEMETRY=1
export TRANSFORMERS_VERBOSITY=error TOKENIZERS_PARALLELISM=false PIP_NO_CACHE_DIR=1
export OMP_NUM_THREADS="${SLURM_CPUS_ON_NODE:-8}" MKL_NUM_THREADS="${SLURM_CPUS_ON_NODE:-8}"
export PYTHONUNBUFFERED=1
F="proj/experiments/rev/F_media"
echo "job ${SLURM_JOB_ID:-?} on $(hostname), ${SLURM_CPUS_ON_NODE:-?} cores, $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
