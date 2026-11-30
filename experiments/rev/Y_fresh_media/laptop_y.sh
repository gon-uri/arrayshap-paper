#!/bin/bash
# Item Y, laptop part, one process at a time, resumable (finished units are skipped):
#   text   : the 30 fresh sentences: enumeration (2^14), methods (frozen library), live check
#   images : methods and live check of the 60 fresh photographs (after sync_down of the GPU chunks)
#   report : collect + analyze
# Every fresh unit refuses to run unless G0 passed.
# Start detached, e.g.
#   nohup caffeinate -is /usr/bin/env bash experiments/rev/Y_fresh_media/laptop_y.sh text > experiments/rev/Y_fresh_media/results/laptop_text.log 2>&1 &
# (caffeinate strips DYLD_LIBRARY_PATH; it is set again below, and run_units re-executes itself with it.)
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export DYLD_LIBRARY_PATH="$ROOT/.venv/lib/python3.12/site-packages/sklearn/.dylibs"
export PYTHONPATH="experiments/vendor:experiments"
run() { "$PY" "$HERE/run_units.py" --unit "$1" || echo "FAILED or BLOCKED $1"; }
echo "start $1 $(date)"
case "$1" in
  text)
    for g in $(seq 30 59); do
      for u in "enum__f1_text__g${g}__c0" "methods__f1_text__g${g}" "live__f1_text__g${g}"; do run "$u"; done
    done ;;
  images)
    for g in $(seq 30 89); do
      for u in "methods__f1_image__g${g}" "live__f1_image__g${g}"; do run "$u"; done
    done ;;
  report)
    "$PY" "$HERE/collect.py" && "$PY" "$HERE/analyze.py" ;;
  *) echo "usage: laptop_y.sh text|images|report"; exit 2 ;;
esac
echo "end $1 $(date)"
