#!/bin/bash
# One unit of item I on the laptop (from the repository root); results go to results/units_ext/.
exec /usr/bin/env REV_GP_UNITS_DIR=experiments/rev/I_gp/results/units_ext \
  OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=experiments/vendor:experiments \
  experiments/rev/I_gp/.venv_gp/bin/python experiments/rev/I_gp/run_units.py --unit "$1"
