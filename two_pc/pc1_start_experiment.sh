#!/usr/bin/env bash
# =============================================================================
# RUN THIS ON PC-1 (the 48 GB training machine). It starts an HPO experiment.
# NanoChat training happens here; the LLM part is sent to PC-2 over the network.
#
#   bash two_pc/pc1_start_experiment.sh [backend] [seed] [hours]
#
#   backend : centaur (CMA-ES + LLM on PC-2, default)  or  cma_es (no LLM, PC-2 not needed)
#   seed    : random seed, default 0
#   hours   : TRAINING-time budget in hours, default 10 (same as the finished seed-0 runs)
#
# Examples
#   bash two_pc/pc1_start_experiment.sh                    # centaur, seed 0, 10 h
#   bash two_pc/pc1_start_experiment.sh centaur 1 10       # centaur, seed 1
#   bash two_pc/pc1_start_experiment.sh cma_es 1 10        # plain CMA-ES, seed 1
#
# The run is started in the background ("detached"): you may close the terminal.
# Watch it:   tail -f <results_dir>/supervisor.log
# Stop it:    touch <results_dir>/STOP
# =============================================================================

# Stop on errors, undefined variables and failed pipes.
set -euo pipefail

# ---- 1. Read the command-line arguments (or use the defaults) ----
BACKEND="${1:-centaur}"
SEED="${2:-0}"
HOURS="${3:-10}"

# Folder of this script, and the repository root one level above it.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"

# ---- 2. Load the shared settings (PC2_IP, VLLM_PORT, API_KEY, MODEL) ----
if [ ! -f "$HERE/two_pc.env" ]; then
    echo "ERROR: $HERE/two_pc.env not found. Copy two_pc.env.example to two_pc.env and edit it."
    exit 1
fi
source "$HERE/two_pc.env"

# Address the training code uses to call the LLM on PC-2 (OpenAI-compatible API).
BASE_URL="http://$PC2_IP:$VLLM_PORT/v1"

# ---- 3. The two Python environments on PC-1 ----
# OUTER_PY  : has the HPO code (autoresearch_automl, optuna, openai).
# TRAIN_BIN : its 'python' has torch; the runner launches every train.py trial with it.
OUTER_PY="$REPO/.venv/bin/python"
TRAIN_BIN="$REPO/autoresearch/.venv/bin"
for p in "$OUTER_PY" "$TRAIN_BIN/python"; do
    [ -x "$p" ] || { echo "ERROR: missing $p (see TWO_PC_SETUP.md, PC-1 setup)"; exit 1; }
done

# ---- 4. Choose a results folder ----
# A NEW folder per setup, so these runs never mix with the finished single-PC runs.
# e.g. results/centaur_qwen3_5_0_8b_twopc/seed_0   or   results/cma_es_twopc/seed_1
# The model slug turns "Qwen/Qwen3.5-0.8B" into "qwen3_5_0_8b".
MODEL_SLUG="$(echo "${MODEL##*/}" | tr 'A-Z' 'a-z' | tr '.-' '__')"
if [ "$BACKEND" = "centaur" ]; then
    RESULTS="$REPO/results/centaur_${MODEL_SLUG}_twopc/seed_${SEED}"
elif [ "$BACKEND" = "cma_es" ]; then
    RESULTS="$REPO/results/cma_es_twopc/seed_${SEED}"
else
    echo "ERROR: backend must be 'centaur' or 'cma_es', got '$BACKEND'"; exit 1
fi
mkdir -p "$RESULTS"

# ---- 5. Refuse to start a second copy on the same folder ----
# The supervisor writes its process id (pid) into supervisor_state.json.
# 'kill -0 PID' only tests whether that process is still alive.
STATE="$RESULTS/supervisor_state.json"
if [ -f "$STATE" ]; then
    OLD_PID="$("$OUTER_PY" -c "import json,sys;print(json.load(open(sys.argv[1])).get('pid',''))" "$STATE")"
    if [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" 2>/dev/null; then
        echo "ERROR: a supervisor (pid $OLD_PID) is already running for $RESULTS"; exit 1
    fi
fi
# An old STOP file would make the new supervisor exit at once, so remove it.
rm -f "$RESULTS/STOP"

# ---- 6. For centaur, make sure PC-2 answers before spending GPU time ----
if [ "$BACKEND" = "centaur" ]; then
    bash "$HERE/pc1_check_vllm.sh"
fi

# ---- 7. Start the supervisor in the background ----
# nohup        : keep running after the terminal closes.
# setsid       : own process group, so Ctrl+C in this terminal does not reach it.
# --mem-fraction 0.72 : SAME training-memory cap as all earlier runs. Do not change it,
#                       or the new results are no longer comparable to the old ones.
# Training time counts only train.py's own training seconds (LLM time is free),
# so HOURS h of training takes a few more hours of wall-clock time.
TIME_BUDGET=$(( HOURS * 3600 ))
cd "$REPO"
nohup setsid "$OUTER_PY" "$REPO/centaur_supervisor.py" \
    --repo "$REPO" \
    --results-dir "$RESULTS" \
    --python "$OUTER_PY" \
    --train-venv-bin "$TRAIN_BIN" \
    --backend "$BACKEND" \
    --seed "$SEED" \
    --time-budget "$TIME_BUDGET" \
    --base-url "$BASE_URL" \
    --api-key "$API_KEY" \
    --model "$MODEL" \
    --llm-ratio 0.3 \
    --mem-fraction 0.72 \
    > "$RESULTS/supervisor.out" 2>&1 < /dev/null &

# ---- 8. Tell the user where everything is ----
echo "Started $BACKEND seed $SEED (${HOURS} h training budget), supervisor pid $!"
echo "  results : $RESULTS"
echo "  watch   : tail -f $RESULTS/supervisor.log      (supervisor events)"
echo "            tail -f $RESULTS/run.log             (trial-by-trial output)"
echo "  stop    : touch $RESULTS/STOP"
