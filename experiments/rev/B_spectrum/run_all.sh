#!/bin/bash
# Item B: run every unit (at most JOBS processes, one thread each; longest first), then collect.
# Run from anywhere; paths are resolved from this file's location.  Units whose result file exists
# are skipped, so the script can simply be started again after an interruption.
#
# Detached and protected against idle sleep (macOS), from the project root:
#   nohup /usr/bin/caffeinate -is /usr/bin/env JOBS=3 /bin/bash experiments/rev/B_spectrum/run_all.sh \
#       > experiments/rev/B_spectrum/results/run_all.log 2>&1 &
# (DYLD_LIBRARY_PATH is set inside the script, see below.)
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
cd "$ROOT" || exit 1
PY="${PY:-$ROOT/.venv/bin/python}"
JOBS="${JOBS:-3}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# macOS strips DYLD_* whenever a system binary (bash, xargs, caffeinate) is executed, so the value is
# carried in B_DYLD and set again by /usr/bin/env immediately before each Python process.
B_DYLD=""
if [ "$(uname)" = "Darwin" ]; then
  B_DYLD="$ROOT/.venv/lib/python3.12/site-packages/sklearn/.dylibs"
fi
export B_DYLD
mkdir -p "$HERE/results/logs"
echo "start $(date '+%F %T') jobs=$JOBS"
/usr/bin/env DYLD_LIBRARY_PATH="$B_DYLD" "$PY" "$HERE/run_units.py" --manifest \
  | "$PY" -c 'import json,sys; u=[json.loads(l) for l in sys.stdin]; [print(x["unit"]) for x in sorted(u, key=lambda x: -x["est_seconds"])]' \
  | xargs -P "$JOBS" -I{} /bin/bash -c '/usr/bin/env DYLD_LIBRARY_PATH="$B_DYLD" "$0" "$1" --unit "$2" >> "$3/$2.log" 2>&1 && echo "ok $2 $(date +%T)" || echo "FAILED $2 $(date +%T)"' \
      "$PY" "$HERE/run_units.py" {} "$HERE/results/logs"
echo "units finished $(date '+%F %T'); collecting"
/usr/bin/env DYLD_LIBRARY_PATH="$B_DYLD" "$PY" "$HERE/collect.py"
echo "end $(date '+%F %T') (collect exit $?)"
