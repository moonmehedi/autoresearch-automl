#!/usr/bin/env bash
# =============================================================================
# RUN THIS ON PC-1 (the 48 GB training machine). It starts an HPO experiment.
# NanoChat training happens here; the LLM part is sent to PC-2 over the network.
#
#   bash two_pc/pc1_start_experiment.sh [backend] [seed] [hours]
#
#   backend : moon_tune (proposed method: CMA-ES + LLM on PC-2, default)
#             cma_es    (plain CMA-ES, the baseline; no LLM, PC-2 not needed)
#             centaur   (the paper's method; kept for reference)
#   seed    : random seed, default 0
#   hours   : TRAINING-time budget in hours, default 10 (same as the finished seed-0 runs)
#
# Examples
#   bash two_pc/pc1_start_experiment.sh                    # moon_tune, seed 0, 10 h
#   bash two_pc/pc1_start_experiment.sh moon_tune 1 10     # moon_tune, seed 1
#   bash two_pc/pc1_start_experiment.sh cma_es 0 10        # plain CMA-ES, seed 0
# Only ONE experiment at a time: each one uses the whole GPU.
#
# The run is started in the background ("detached"): you may close the terminal.
# Watch it:   tail -f <results_dir>/supervisor.log
# Stop it:    touch <results_dir>/STOP
# =============================================================================

# Stop on errors, undefined variables and failed pipes.
set -euo pipefail

# ---- 1. Read the command-line arguments (or use the defaults) ----
BACKEND="${1:-moon_tune}"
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
# e.g. results/moon_tune_qwen3_5_0_8b_twopc/seed_0   or   results/cma_es_twopc/seed_1
# The model slug turns "Qwen/Qwen3.5-0.8B" into "qwen3_5_0_8b" (the LLM is part of the method's name).
MODEL_SLUG="$(echo "${MODEL##*/}" | tr 'A-Z' 'a-z' | tr '.-' '__')"
case "$BACKEND" in
    moon_tune|centaur) RESULTS="$REPO/results/${BACKEND}_${MODEL_SLUG}_twopc/seed_${SEED}"; USES_LLM=1 ;;
    cma_es)            RESULTS="$REPO/results/cma_es_twopc/seed_${SEED}";                   USES_LLM=0 ;;
    *) echo "ERROR: backend must be moon_tune, cma_es or centaur, got '$BACKEND'"; exit 1 ;;
esac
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

# ---- 6. For the LLM methods, make sure PC-2 answers before spending GPU time ----
if [ "$USES_LLM" = "1" ]; then
    bash "$HERE/pc1_check_vllm.sh"
fi

# ---- 6b. Tell Moon-Tune's prompt which GPU it is tuning for ----
# The LLM uses this to judge out-of-memory risk. Read from nvidia-smi now, so it is always accurate.
#   MOON_TUNE_GPU  : e.g. "NVIDIA RTX PRO 5000 Blackwell (48 GB)"
#   AVAILABLE_VRAM : free memory right now, e.g. "~40GB" (other programs on the PC use the rest)
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
GPU_TOTAL_GB=$(( $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1) / 1024 ))
GPU_FREE_GB=$(( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) / 1024 ))
export MOON_TUNE_GPU="$GPU_NAME (${GPU_TOTAL_GB} GB)"
export AVAILABLE_VRAM="~${GPU_FREE_GB}GB"
echo "GPU: $MOON_TUNE_GPU, $AVAILABLE_VRAM free"

# ---- 7. Start the supervisor in the background ----
# nohup        : keep running after the terminal closes.
# setsid       : own process group, so Ctrl+C in this terminal does not reach it.
# --mem-fraction 1.0  : no memory cap, training may use the whole GPU (vLLM is on PC-2 now).
#                       Every compared run (moon_tune AND cma_es) must use the same value.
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
    --mem-fraction 1.0 \
    > "$RESULTS/supervisor.out" 2>&1 < /dev/null &

# ---- 8. Tell the user where everything is ----
echo "Started $BACKEND seed $SEED (${HOURS} h training budget), supervisor pid $!"
echo "  results : $RESULTS"
echo "  watch   : tail -f $RESULTS/supervisor.log      (supervisor events)"
echo "            tail -f $RESULTS/run.log             (trial-by-trial output)"
echo "  stop    : touch $RESULTS/STOP"
