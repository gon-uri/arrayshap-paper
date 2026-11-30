#!/bin/bash
# Item F, laptop part F1-text: for each of the 30 games, the enumeration unit, then the methods unit
# (frozen library) and the live-check unit; 3 single-threaded processes at most; resumable (finished
# units are skipped). Start detached, e.g.
#   nohup caffeinate -is /usr/bin/env bash experiments/rev/F_media/laptop_f1text.sh > experiments/rev/F_media/results/laptop_f1text.log 2>&1 &
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
PY="$ROOT/.venv/bin/python"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_LIBRARY_PATH="$ROOT/.venv/lib/python3.12/site-packages/sklearn/.dylibs"
one() {
  g=$(printf "%02d" "$1")
  for u in "enum__f1_text__g${g}__c0" "methods__f1_text__g${g}" "live__f1_text__g${g}"; do
    "$PY" "$HERE/run_units.py" --unit "$u" || { echo "FAILED $u"; return 0; }
  done
}
export -f one; export HERE PY
echo "start $(date)"
seq 0 29 | xargs -P 3 -I{} bash -c 'one {}'
echo "end $(date)"
