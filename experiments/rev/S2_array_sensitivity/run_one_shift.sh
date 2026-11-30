#!/bin/bash
# Run one unit of item S2 on the laptop (from the repository root). The xgboost library path is set
# here because caffeinate, bash and xargs drop DYLD_* variables.
exec /usr/bin/env DYLD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/sklearn/.dylibs \
  OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  PYTHONPATH=experiments/vendor:experiments \
  .venv/bin/python experiments/rev/S2_array_sensitivity/run_units.py --unit "$1"
