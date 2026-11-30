#!/bin/bash
# Build the Python 3.12 environment of the follow-up experiments on a cpu_large node.
# Submit from the project folder on the cluster (after sync_up.sh):
#   cd ~/arrayshap-paper && mkdir -p experiments/rev/cluster/logs && \
#     sbatch --parsable experiments/rev/cluster/setup_env.sh
#
# 1. a small bootstrap venv from the system Python 3.11 with pip, then uv (pinned to the laptop's);
# 2. uv installs CPython 3.12.15 (the laptop's interpreter) into .uv-python/ in the project folder;
# 3. uv creates env/ and installs exactly the pins of requirements.lock with --no-deps;
# 4. import check (LightGBM surrogate of OddSHAP, xgboost, the frozen shapcub), the frozen library's
#    content hash, the exact versions installed, and the comparison with the laptop's.
# Idempotent: rerunning reuses boot/ and .uv-python/ and reinstalls env/ from scratch.
#SBATCH --job-name=rev-env
#SBATCH --account=<your-account>
#SBATCH --partition=cpu_large
#SBATCH --time=00:30:00
#SBATCH --output=experiments/rev/cluster/logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "job ${SLURM_JOB_ID:-none} on $(hostname), $(date)"
UV_VERSION=0.13.5
PY_VERSION=3.12.15
export UV_NO_CACHE=1 PIP_NO_CACHE_DIR=1
export UV_PYTHON_INSTALL_DIR="$PWD/.uv-python" UV_PYTHON_INSTALL_BIN=0   # nothing in ~/.local/bin
OUT=experiments/rev/cluster/results/env
mkdir -p "$OUT"

if [ ! -x boot/bin/uv ]; then
  python3 -m venv boot
  boot/bin/pip install --no-cache-dir --quiet "uv==$UV_VERSION"
fi
boot/bin/uv --version
boot/bin/uv python install --no-bin "$PY_VERSION"
rm -rf env
boot/bin/uv venv env --python "$PY_VERSION" --python-preference only-managed
boot/bin/uv pip install --python env/bin/python --no-deps -r experiments/rev/cluster/requirements.lock
boot/bin/uv pip check --python env/bin/python || echo "WARNING: uv pip check reported problems"
boot/bin/uv pip freeze --python env/bin/python > "$OUT/cluster_freeze.txt"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH="$PWD/experiments/vendor:$PWD/experiments" env/bin/python - <<'EOF'
import sys, platform
import numpy, scipy, pandas, sklearn, xgboost, lightgbm, shapiq, joblib, shap
from shapiq import approximator as A
import shapcub, e3_blackbox as E3
sur = type(A.OddSHAP(10, random_state=0)._surrogate_template).__name__
assert sur == "LGBMRegressor", sur
import os
assert os.path.abspath(shapcub.__file__).startswith(os.path.abspath(E3.VENDOR)), shapcub.__file__
assert E3.vendor_sha256() == E3.VENDOR_SHA256, E3.vendor_sha256()
print("python", platform.python_version(), "| OddSHAP surrogate", sur, "| shapcub frozen copy, hash ok")
print("e3 cache key", E3.spec_hash())
import threadpoolctl; print([(d["internal_api"], d.get("version"), d.get("architecture")) for d in threadpoolctl.threadpool_info()])
EOF
env/bin/python experiments/rev/cluster/compare_versions.py \
  experiments/rev/cluster/laptop_versions.json "$OUT/cluster_freeze.txt" > "$OUT/version_comparison.txt" \
  && echo "versions: identical to the laptop" || echo "versions: DIFFERENCES, see $OUT/version_comparison.txt"
cat "$OUT/version_comparison.txt"
du -sh boot .uv-python env
(quota -s 2>/dev/null | tail -1) || true    # quota exists on the login node only
echo "done $(date)"
# keep the login name out of logs that are synced back
sed -i "s#$HOME#~#g" "experiments/rev/cluster/logs/${SLURM_JOB_NAME:-rev-env}-${SLURM_JOB_ID:-x}.out" 2>/dev/null || true
