#!/bin/bash
# Full run of experiment E2 ("regime map"): 8 datasets x 5 models x 30 instances = 1200 games.
#
#   ./run_e2.sh                 start (or resume) the full run, detached
#   ./run_e2.sh --workers 6     any extra argument is passed to e2_regime_map.py (later ones win)
#   ./run_e2.sh stop            stop the driver AND its workers (checkpoints are kept)
#   ./run_e2.sh status          last lines of the log, number of checkpoints, processes
#
# What this does, for a long, unattended run:
#   * caffeinate -is     no idle / system sleep while the run is alive (it changes no persistent
#                        power setting).  It does NOT prevent sleep when the laptop lid is closed:
#                        keep the lid open, or the run pauses until it is opened again.
#   * /usr/bin/env ...   caffeinate strips DYLD_* variables; xgboost needs DYLD_LIBRARY_PATH.
#   * --detach           the driver runs in its own session (os.setsid: survives a closed
#                        terminal), writes to results/e2/run.log and holds a second caffeinate
#                        assertion bound to its own pid.  The launching process stays behind as
#                        a supervisor and restarts the driver (at most 5 times) if it is killed.
#   * checkpoints        one CSV per game under results/e2/games/, written atomically (fsync,
#                        then rename); running this script again resumes and skips finished
#                        games.  A dead worker does not end the run (the pool is rebuilt; a game
#                        that keeps killing its worker is quarantined and reported).  Calls that
#                        timed out are run again at the end, one at a time.  results/e2/DONE is
#                        written when all 1200 games are finished, then e2_summarize.py runs.
#   * settings           results/e2/run_config.json records seeds, reference, timeout and a hash
#                        of the code; a resume with other settings or edited code is refused
#                        (--allow-config-change overrides).
#
# Follow:  tail -f results/e2/run.log        Stop:  ./run_e2.sh stop   (NOT pkill: that would
# leave the workers running; if the supervisor is killed by hand, kill the driver in
# results/e2/driver.pid with SIGTERM as well).
#
# Cost, measured on a laptop CPU (smoke test; one n = 101 game:
# 190 s on one core, peak 4.6 GB; two n = 79 games: 90 s each; 80 games with n <= 15):
#   n <= 15   600 games x about 6 s          =  1 core-hour
#   n  = 30   150 games x 250 to 340 s       = 10 to 14 core-hours (PolySHAP-3 60%, kADD-SHAP-3 30%)
#   n  = 79   150 games x about 90 s         =  4 core-hours
#   n  = 101  150 games x 160 to 190 s       =  7 to 8 core-hours
# i.e. about 25 core-hours.  With 7 workers for n <= 30 and 5 for n > 30 that is about 5.5 hours
# of wall time; expect 5 to 7.5 hours when other jobs share the machine (concurrent
# workers were slowed down 1.3 to 1.5 times; n = 30 takes about 2.5 h, n >= 79 about 3 h).
# Memory: about 2.2 GB per worker at n = 30.  OddSHAP at n = 79 / 101 with about 40 000
# coalitions needs 3.9 / 4.6 GB; at most two such calls run at a time (--heavy-slots 2) and the
# other workers stay below about 2.7 GB, so 5 workers peak near 17 GB.  With the machine to
# itself, --workers-large 7 saves about half an hour.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"   # project root: the folder above experiments/
DYLD="$ROOT/.venv/lib/python3.12/site-packages/sklearn/.dylibs"
PY="$ROOT/.venv/bin/python"
OUT="$ROOT/experiments/results/e2"
mkdir -p "$OUT"

case "${1:-}" in
  stop)
    exec "$PY" "$ROOT/experiments/e2_regime_map.py" --stop
    ;;
  status)
    tail -n 5 "$OUT/run.log" 2>/dev/null || echo "no run.log yet"
    echo "checkpoints: $(ls "$OUT/games" 2>/dev/null | grep -c '\.csv$' || true) / 1200    DONE: $([ -f "$OUT/DONE" ] && echo yes || echo no)"
    ps -Ao pid,ppid,etime,rss,command | grep -E "e2_regime_map|LokyProcess" | grep -v grep | cut -c1-150 || true
    exit 0
    ;;
esac

nohup caffeinate -is /usr/bin/env PYTHONPATH="$ROOT/experiments/vendor" DYLD_LIBRARY_PATH="$DYLD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    "$PY" "$ROOT/experiments/e2_regime_map.py" \
    --datasets all --models all --instances 30 --workers 7 --workers-large 5 --threads 1 \
    --detach --summarize "$@" \
    >> "$OUT/launch.log" 2>&1 &

echo "E2 started (caffeinate pid $!)."
echo "log:    tail -f $OUT/run.log   (or <--out>/run.log)"
echo "status: $ROOT/experiments/run_e2.sh status"
echo "stop:   $ROOT/experiments/run_e2.sh stop"
echo "done:   $OUT/DONE"
