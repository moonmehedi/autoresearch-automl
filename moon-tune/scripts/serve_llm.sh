#!/usr/bin/env bash
# =============================================================================
# RUN ON THE vLLM PC (the Linux PC with the 48 GB RTX PRO 5000). Starts the vLLM server
# that the NanoChat PC's agents (Arms C and D) call. Arm A (CMA-ES) does not need it.
#
#   bash scripts/serve_llm.sh                 # foreground; run it inside tmux
#   tmux new -s llm 'bash scripts/serve_llm.sh'
#
# Settings come from .env (LLM_SERVER_* lines, see .env.example). Ready when the log says
# "Application startup complete". Never change its settings between C and D (the two arms must see the same model).
#
# Normally you do not start it by hand: `moon_tune.cli start` starts it (unit moontune-llm) before Arms C/D and
# stops it afterwards, and a reaper stops it after 10 idle minutes, so its ~34 GB are free for others whenever no
# agent run is active (moon_tune/llm_server.py). By hand: `.venv/bin/python -m moon_tune.cli llm up|down|status`.
# =============================================================================
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
get() { # value of KEY from .env, else the default
    local v; v="$(grep -E "^$1=" "$REPO/.env" 2>/dev/null | tail -1 | cut -d= -f2- | sed -e 's/^["'\'']//' -e 's/["'\'']$//')"
    echo "${v:-$2}"
}
MODEL="$(get LLM_SERVER_MODEL Qwen/Qwen3.8-27B-FP8)"
NAME="$(get LLM_SERVER_NAME qwen3.8-27b-fp8)"
HOST="$(get LLM_SERVER_HOST "$(tailscale ip -4 2>/dev/null | head -1)")"
PORT="$(get LLM_SERVER_PORT 8000)"
KEY="$(get LLM_SERVER_API_KEY "")"
UTIL="$(get LLM_SERVER_GPU_UTIL 0.70)"
MAXLEN="$(get LLM_SERVER_MAX_LEN 49152)"
VENV="$(get LLM_SERVER_VENV "$HOME/vllm-env")"

[ -n "$KEY" ] || { echo "ERROR: set LLM_SERVER_API_KEY in $REPO/.env (e.g. openssl rand -hex 24)"; exit 1; }
[ -n "$HOST" ] || { echo "ERROR: no LLM_SERVER_HOST and no Tailscale IP found"; exit 1; }
[ -x "$VENV/bin/vllm" ] || { echo "ERROR: vLLM not found in $VENV"; exit 1; }

# This GPU is shared with other users' desktops and jobs. vLLM takes UTIL x total memory at start
# and fails if that much is not free, so check first and say how much there is.
read -r TOTAL USED < <(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | head -1 | tr -d ',')
# vLLM also needs about 1.5 GB more than that while it starts (warm-up; with less, the KV cache comes out too small
# for LLM_SERVER_MAX_LEN and the start fails after ~40 s), so ask for that margin up front.
NEED=$(python3 -c "print(int($UTIL*$TOTAL) + 1536)")
FREE=$((TOTAL-USED))
echo "GPU: ${FREE} MiB free of ${TOTAL}; vLLM needs ${NEED} MiB to start (LLM_SERVER_GPU_UTIL=$UTIL plus 1.5 GB)"
if [ "$FREE" -lt "$NEED" ]; then
    echo "ERROR: not enough free GPU memory. Lower LLM_SERVER_GPU_UTIL (and LLM_SERVER_MAX_LEN) or wait."; exit 1
fi

echo "Serving $MODEL as '$NAME' on http://$HOST:$PORT/v1  (max length $MAXLEN tokens)"
source "$VENV/bin/activate"
# --host            : the Tailscale IP only, so the server is not open to the whole LAN
# --language-model-only : the model also has a vision part; we never send images, so do not load it
# --attention-backend FLASH_ATTN : FlashInfer (the default) JIT-compiles kernels and needs nvcc, which this PC lacks.
#                   It cannot read FP8 caches on this GPU, so the cache is bf16 (the checkpoint asks for FP8) (3 GB for 49k tokens; only 16 of the 64 layers keep a KV cache).
# --max-num-seqs 4  : one experiment at a time sends one request at a time
# --reasoning-parser qwen3 : the model's thinking goes to a separate field, which Moon-Tune logs
# --tool-call-parser qwen3_xml : as the model card says, for the agents' tool calls
exec vllm serve "$MODEL" \
    --host "$HOST" --port "$PORT" --api-key "$KEY" \
    --served-model-name "$NAME" \
    --max-model-len "$MAXLEN" \
    --gpu-memory-utilization "$UTIL" \
    --attention-backend FLASH_ATTN --kv-cache-dtype bfloat16 \
    --language-model-only \
    --max-num-seqs 4 \
    --enable-auto-tool-choice --tool-call-parser qwen3_xml \
    --reasoning-parser qwen3 \
    --generation-config auto
