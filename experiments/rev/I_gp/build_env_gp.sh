#!/bin/bash
# Laptop (macOS arm64): (re)build the item-I environment .venv_gp from requirements_gp.lock.
# The project's .venv is not touched. Run from anywhere:  bash experiments/rev/I_gp/build_env_gp.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
uv --version
uv venv .venv_gp --python 3.12.15
uv pip install --python .venv_gp/bin/python --no-deps -r requirements_gp.lock
uv pip check --python .venv_gp/bin/python
OMP_NUM_THREADS=1 .venv_gp/bin/python -c "from shapiq.approximator import ShaplEIG; import botorch, gpytorch, linear_operator, torch; print('ok', torch.__version__, botorch.__version__)"
