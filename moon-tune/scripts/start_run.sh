#!/usr/bin/env bash
# Start one Moon-Tune run in the background on the NanoChat PC. It restarts after a crash and resumes where it stopped.
#
#   bash scripts/start_run.sh <arm> [seed] [hours]
#     arm   : cma_es (Arm A, no LLM) | agent_fixed (Arm C) | agent_decide (Arm D)
#     seed  : default 0
#     hours : training-time budget, default 10
#
# Watch:  tail -f data/runs/<arm>/seed_<seed>/orchestrator.log
#         .venv/bin/python -m moon_tune.cli status data/runs/<arm>/seed_<seed>
# Stop:   touch data/runs/<arm>/seed_<seed>/STOP      (the current trial finishes first)
# Only ONE run at a time: each trial uses the whole GPU.
set -euo pipefail
ARM="${1:?usage: start_run.sh <cma_es|agent_fixed|agent_decide> [seed] [hours]}"
SEED="${2:-0}"
HOURS="${3:-10}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$REPO/.venv/bin/python"
RUN="$REPO/data/runs/$ARM/seed_$SEED"
mkdir -p "$RUN"

# Refuse a second copy of ANY Moon-Tune run (they would share the GPU and distort each other's timing).
for pidfile in "$REPO"/data/runs/*/seed_*/supervisor.pid; do
    [ -f "$pidfile" ] || continue
    if kill -0 "$(cat "$pidfile")" 2>/dev/null; then
        echo "ERROR: a run is already active: $(dirname "$pidfile") (pid $(cat "$pidfile"))"; exit 1
    fi
done
if [ "$ARM" != "cma_es" ]; then
    "$PY" -m moon_tune.cli check-llm || { echo "ERROR: LLM check failed (see above)"; exit 1; }
fi
rm -f "$RUN/STOP"

nohup bash -c "
  cd '$REPO'
  while true; do
    '$PY' -m moon_tune.cli run --arm '$ARM' --seed '$SEED' --hours '$HOURS' && code=0 || code=\$?
    [ -f '$RUN/DONE' ] && { echo \"\$(date) finished\"; break; }
    [ -f '$RUN/STOP' ] && { echo \"\$(date) stopped by STOP file\"; break; }
    echo \"\$(date) exited with code \$code; restarting in 60 s\"; sleep 60
  done
  rm -f '$RUN/supervisor.pid'
" >> "$RUN/supervisor.out" 2>&1 &
echo $! > "$RUN/supervisor.pid"
echo "started $ARM seed $SEED (${HOURS} h budget), supervisor pid $(cat "$RUN/supervisor.pid")"
echo "log: $RUN/orchestrator.log"
