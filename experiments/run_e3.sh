#!/bin/bash
# Full run of experiment E3 ("black-box block"): 4 datasets x 5 models x 30 instances = 600 games.
#
#   ./run_e3.sh                 start (or resume) the full run, detached, with $E3_WORKERS workers (default 7)
#   E3_WORKERS=4 ./run_e3.sh    the same with 4 workers (use this while another analysis job runs)
#   ./run_e3.sh --timeout 600   any extra argument is passed to e3_blackbox.py (later ones win)
#   ./run_e3.sh smoke           the smoke test (bike_sharing x mlp, knn, poly3 x 2 instances, 3 workers,
#                               then the summary), in the foreground, into results/e3/smoke
#   ./run_e3.sh stop            stop the driver AND its workers (checkpoints are kept)
#   ./run_e3.sh status          last lines of the log, number of checkpoints, and the processes of THIS run
#                               (the driver's process group plus its supervisor; other jobs' workers are not listed)
#
# As run_e2.sh:
#   * caffeinate -is     no idle / system sleep while the run is alive (no persistent power setting
#                        is changed).  It does NOT prevent sleep when the laptop lid is closed.
#   * /usr/bin/env ...   caffeinate strips DYLD_* variables; xgboost (RegressionMSR's proxy) needs
#                        DYLD_LIBRARY_PATH.  PYTHONPATH points at the FROZEN copy of shapcub in
#                        experiments/vendor; the driver refuses to run with any other shapcub.
#   * --detach           own session (os.setsid), log in results/e3/run.log, a second caffeinate
#                        bound to the driver, a supervisor that restarts a killed driver (<= 5 times).
#   * checkpoints        results/e3/games/<game>.csv (atomic, fsynced;
#                        file results/e3/gameinfo/<game>.csv); a restart resumes.  Coalition tables
#                        are cached as float64 .npy under results/e3/cache/<model-spec>/tables/, so a
#                        resumed game does not enumerate again.  results/e3/run_config.json records
#                        seeds, timeout, code hash (incl. the frozen shapcub), model specification;
#                        a resume with other settings is refused.  DONE is written when all 600
#                        games are finished, then e3_summarize.py runs.
#
# Cost, measured on this machine (3 workers, another analysis
# job running; one core per game):
#   enumeration of one game: breast_cancer (n = 16) svm 5.4-5.7 s, knn 2.5-2.8 s, poly3 4.2 s, poly2 0.9 s,
#   mlp 0.3 s; adult_census (n = 14) svm 17.7-18.5 s (1661 support vectors), knn 3.0 s; real_estate (n = 15)
#   svm 6.2 s; bike_sharing (n = 12) svm 7.6 s (3053 support vectors).
#   all methods on one game: 3 s (n = 12), 6.5 s (14), 8 s (15), 9 s (16); a complete n = 16 mlp game 9.5 s,
#   the most expensive game (adult_census svm) 25 s.
#   600 games: methods ~4000 + enumeration ~1800 + overhead ~600 core-s ~ 1.8 core-hours
#   -> about 20 to 30 minutes with 7 workers, 30 to 45 minutes with 4 (shared machine).
#   Memory: < 0.85 GB per worker.  With the current cache key every
#   table is enumerated once more (included above).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"   # project root: the folder above experiments/
DYLD="$ROOT/.venv/lib/python3.12/site-packages/sklearn/.dylibs"
PY="$ROOT/.venv/bin/python"
OUT="$ROOT/experiments/results/e3"
WORKERS="${E3_WORKERS:-7}"
mkdir -p "$OUT"

case "${1:-}" in
  stop)
    exec "$PY" "$ROOT/experiments/e3_blackbox.py" --stop
    ;;
  status)
    tail -n 5 "$OUT/run.log" 2>/dev/null || echo "no run.log yet"
    echo "checkpoints: $(ls "$OUT/games" 2>/dev/null | grep -c '\.csv$' || true) / 600    DONE: $([ -f "$OUT/DONE" ] && echo yes || echo no)"
    PID=$(head -n 1 "$OUT/driver.pid" 2>/dev/null || true)
    if [ -n "$PID" ] && kill -0 "$PID" 2>/dev/null; then
      PGID=$(ps -o pgid= -p "$PID" | tr -d ' ')
      SUP=$(ps -o ppid= -p "$PID" | tr -d ' ')
      PIDS=$( (echo "$SUP"; pgrep -g "$PGID") | sort -un | paste -sd, -)
      echo "driver $PID (process group $PGID, supervisor $SUP):"
      ps -o pid,ppid,pgid,etime,rss,command -p "$PIDS" | cut -c1-160
    else
      echo "no E3 driver running (driver.pid: ${PID:-none})"
    fi
    exit 0
    ;;
  smoke)
    shift
    exec caffeinate -is /usr/bin/env PYTHONPATH="$ROOT/experiments/vendor" DYLD_LIBRARY_PATH="$DYLD" OMP_NUM_THREADS=1 \
        VECLIB_MAXIMUM_THREADS=1 "$PY" "$ROOT/experiments/e3_blackbox.py" --smoke "$@"
    ;;
esac

nohup caffeinate -is /usr/bin/env PYTHONPATH="$ROOT/experiments/vendor" DYLD_LIBRARY_PATH="$DYLD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    "$PY" "$ROOT/experiments/e3_blackbox.py" \
    --datasets all --models all --instances 30 --workers "$WORKERS" --threads 1 \
    --detach --summarize "$@" \
    >> "$OUT/launch.log" 2>&1 &

echo "E3 started with $WORKERS workers (caffeinate pid $!)."
echo "log:    tail -f $OUT/run.log"
echo "status: $ROOT/experiments/run_e3.sh status"
echo "stop:   $ROOT/experiments/run_e3.sh stop"
echo "done:   $OUT/DONE"
