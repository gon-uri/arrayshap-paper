#!/bin/bash
# Build the item-I environment (ShaplEIG: torch, botorch, gpytorch, linear_operator) on a Linux x86-64
# CPU node, with CPU-only torch. Run through the cluster folder's uv bootstrap, after
# experiments/rev/cluster/setup_env.sh has created boot/ (uv) and .uv-python/ (CPython 3.12.15):
#   cd <project folder on the cluster> && sbatch --parsable experiments/rev/I_gp/setup_env_gp_cluster.sh
#
# 1. uv from boot/ (created here the same way as setup_env.sh if missing);
# 2. CPython 3.12.15 managed by uv in .uv-python/ of the project folder;
# 3. experiments/rev/I_gp/.venv_gp (the same relative path as on the laptop, so that run_units.py
#    re-executes itself with it) with torch==2.15.0+cpu from the PyTorch project's CPU index (no
#    CUDA libraries, about 0.2 GB) and every other package from PyPI, exact pins, --no-deps;
# 4. checks: imports, one tiny ShaplEIG call, the frozen shapcub copy, versions against the laptop lock.
# Idempotent: rerunning rebuilds .venv_gp from scratch. No caches are kept (quota).
#SBATCH --job-name=rev-env-gp
#SBATCH --account=<your-account>
#SBATCH --partition=cpu_large
#SBATCH --time=00:30:00
#SBATCH --output=experiments/rev/cluster/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
echo "job ${SLURM_JOB_ID:-none} on $(hostname), $(date)"
UV_VERSION=0.13.5
PY_VERSION=3.12.15
TORCH="torch==2.15.0+cpu"
TORCH_INDEX=https://download.pytorch.org/whl/cpu
ITEM=experiments/rev/I_gp
ENV="$ITEM/.venv_gp"
export UV_NO_CACHE=1 PIP_NO_CACHE_DIR=1
export UV_PYTHON_INSTALL_DIR="$PWD/.uv-python" UV_PYTHON_INSTALL_BIN=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

if [ ! -x boot/bin/uv ]; then
  python3 -m venv boot
  boot/bin/pip install --no-cache-dir --quiet "uv==$UV_VERSION"
fi
boot/bin/uv --version
boot/bin/uv python install --no-bin "$PY_VERSION"
rm -rf "$ENV"
boot/bin/uv venv "$ENV" --python "$PY_VERSION" --python-preference only-managed
# torch alone from the PyTorch CPU index (the only package not taken from PyPI), without dependencies
boot/bin/uv pip install --python "$ENV/bin/python" --no-deps --index-url "$TORCH_INDEX" "$TORCH"
# everything else from PyPI, exact pins of the laptop lock, without dependencies
boot/bin/uv pip install --python "$ENV/bin/python" --no-deps --index-url https://pypi.org/simple \
  -r "$ITEM/requirements_gp_linux.lock"
boot/bin/uv pip check --python "$ENV/bin/python" || echo "WARNING: uv pip check reported problems (torch's CUDA extras are deliberately absent)"
mkdir -p "$ITEM/results/env"
boot/bin/uv pip freeze --python "$ENV/bin/python" > "$ITEM/results/env/cluster_freeze_gp.txt"
# versions identical to the laptop lock apart from the +cpu local tag of torch
if diff <(grep -v '^#' "$ITEM/requirements_gp.lock" | sort) \
        <(sed 's/^torch==2.15.0+cpu$/torch==2.15.0/' "$ITEM/results/env/cluster_freeze_gp.txt" | sort) \
        > "$ITEM/results/env/version_comparison_gp.txt"; then
  echo "versions: identical to the laptop lock (torch +cpu)"
else
  echo "versions: DIFFERENCES"; cat "$ITEM/results/env/version_comparison_gp.txt"
fi
"$ENV/bin/python" - <<'EOF'
import os, sys, platform
sys.path.insert(0, os.path.join("experiments", "rev", "I_gp"))
import gp_common as G
import torch, botorch, gpytorch, linear_operator
assert G.have_gp_stack()
G.check_vendor()
assert not torch.cuda.is_available()
import numpy as np
n = 5
m = np.arange(1 << n); bits = (m[:, None] >> np.arange(n)) & 1
w = np.arange(1.0, n + 1.0); t = (bits @ w).astype(float)
out, _ = G.run_shapleig(t, n, w, 32, seed=0)
assert out["status"] == "ok" and out["n_distinct"] == 32 and out["nmse"] < 1e-4, out
print("python", platform.python_version(), "| torch", torch.__version__, "| botorch", botorch.__version__,
      "| tiny ShaplEIG call ok, nmse %.1e, %.1f s" % (out["nmse"], out["seconds"]))
EOF
"$ENV/bin/python" "$ITEM/run_units.py" --list
du -sh "$ENV"
echo "done $(date)"
