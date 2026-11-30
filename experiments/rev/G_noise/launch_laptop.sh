#!/bin/bash
# Item G: blocks A and C on the laptop (89 units), 3 processes, one BLAS thread each, detached in
# its own session, under caffeinate -is (prevents idle/system sleep while it runs; it does NOT
# prevent sleep when the lid is closed).  Run from anywhere:
#     bash experiments/rev/G_noise/launch_laptop.sh
# Progress:  bash experiments/rev/G_noise/launch_laptop.sh --status
# Finished units are skipped, so the same command resumes after an interruption.
set -euo pipefail
cd "$(dirname "$0")/../../.."                    # project root
G=experiments/rev/G_noise
PY=.venv/bin/python
mkdir -p $G/results/units $G/results/logs
if [ "${1:-}" = "--status" ]; then
  na=$( (ls $G/results/units/A__*.csv 2>/dev/null || true) | wc -l | tr -d ' ')
  nc=$( (ls $G/results/units/C__*.csv 2>/dev/null || true) | wc -l | tr -d ' ')
  echo "block A: $na / 60 units, block C: $nc / 29 units"
  echo "running: $( (pgrep -f "^[^ ]*python[0-9.]* [^ ]*G_noise/run_units.py --unit" || true) | wc -l | tr -d ' ') processes"
  tail -n 3 $G/results/laptop_run.log 2>/dev/null || true
  exit 0
fi
$PY $G/run_units.py --manifest \
  | $PY -c "import sys, json; [print(u['unit']) for u in map(json.loads, sys.stdin) if u['where'] == 'laptop']" \
  > $G/results/laptop_units.txt
echo "$(wc -l < $G/results/laptop_units.txt | tr -d ' ') laptop units; log: $G/results/laptop_run.log"
# own session (setsid via Python; macOS has no setsid command), caffeinate through /usr/bin/env so
# that the thread settings reach every unit (run_units.py re-adds DYLD_LIBRARY_PATH itself).
nohup $PY -c '
import os, sys
os.setsid()
os.execv("/usr/bin/env", ["/usr/bin/env", "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1",
         "VECLIB_MAXIMUM_THREADS=1", "MKL_NUM_THREADS=1", "/usr/bin/caffeinate", "-is",
         "/usr/bin/xargs", "-P", "3", "-I{}", "/bin/sh", "-c",
         sys.argv[1] + " " + sys.argv[2] + "/run_units.py --unit {} > " + sys.argv[2] + "/results/logs/{}.log 2>&1; echo \"$(date +%H:%M:%S) {} exit $?\""])
' "$PY" "$G" < $G/results/laptop_units.txt > $G/results/laptop_run.log 2>&1 &
echo "started (pid $!)"
