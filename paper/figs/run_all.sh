#!/bin/sh
# Rebuild the figures of the article that are drawn from files of this repository (run from the
# repository root or from here). One thread; on macOS, xgboost's OpenMP library path is set as for the
# experiments (harmless for these scripts).
# Not run here: running_example.py (it rewrites running_example.json from the black-box benchmark's model
# cache, which experiments/run_e3.sh creates) and fig_card_image.py (Figure 7; it reads the saved
# explanations of the image example, which are not included).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
PY="$ROOT/.venv/bin/python"
export DYLD_LIBRARY_PATH="$ROOT/.venv/lib/python3.12/site-packages/sklearn/.dylibs"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$HERE"
"$PY" fig_explanation_price.py    # Figure 1
"$PY" fig_profile.py              # Figure 2
"$PY" fig_glance.py               # Figure 3
"$PY" fig_worked.py               # Figure 4
"$PY" fig_accuracy.py             # Figure 5 (and fig_accuracy_cells.csv)
"$PY" fig_headline.py             # Figure 6
"$PY" fig_example_text.py         # Figure 8
"$PY" fig_controlled.py           # Figure 9 (and the wide variant)
