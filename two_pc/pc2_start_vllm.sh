#!/usr/bin/env bash
# =============================================================================
# RUN THIS ON PC-2 (the 32 GB vLLM machine). It starts the LLM server.
#
#   bash two_pc/pc2_start_vllm.sh
#
# Keep the terminal open (or run it inside tmux). When you see
# "Application startup complete" the server is ready for PC-1.
# =============================================================================

# Stop immediately if any command fails (-e), if a variable is undefined (-u),
# or if any part of a pipe fails (-o pipefail).
set -euo pipefail

# Folder this script lives in, so it works no matter where you call it from.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---- 1. Load the shared settings (PC2_IP, VLLM_PORT, API_KEY, MODEL, ...) ----
if [ ! -f "$HERE/two_pc.env" ]; then
    echo "ERROR: $HERE/two_pc.env not found."
    echo "Create it first:  cp $HERE/two_pc.env.example $HERE/two_pc.env  and edit it."
    exit 1
fi
# 'source' runs the file, so every NAME=value line becomes a shell variable.
source "$HERE/two_pc.env"

# ---- 2. Activate the Python environment that has vLLM installed ----
# Default location is ~/vllm-env. Override with:  VLLM_VENV=/other/path bash two_pc/pc2_start_vllm.sh
VLLM_VENV="${VLLM_VENV:-$HOME/vllm-env}"
if [ ! -x "$VLLM_VENV/bin/vllm" ]; then
    echo "ERROR: vLLM not found in $VLLM_VENV. Install it (see TWO_PC_SETUP.md, step 2)."
    exit 1
fi
source "$VLLM_VENV/bin/activate"

# ---- 3. Print what is about to start (useful when reading old terminal logs) ----
echo "Starting vLLM on PC-2"
echo "  model     : $MODEL"
echo "  listening : 0.0.0.0:$VLLM_PORT   (PC-1 connects to http://$PC2_IP:$VLLM_PORT/v1)"
echo "  GPU share : $VLLM_GPU_UTIL"

# ---- 4. Start the server ----
# exec replaces this shell with vLLM, so Ctrl+C stops the server directly.
#   --host 0.0.0.0              listen on the network, not only on this PC (127.0.0.1 would block PC-1)
#   --port                      the port PC-1 connects to
#   --api-key                   reject requests that do not send this key
#   --served-model-name         the name PC-1 must send; we keep it equal to $MODEL
#   --dtype bfloat16            same precision as the earlier runs
#   --max-model-len             longest prompt + answer in tokens
#   --gpu-memory-utilization    share of this GPU vLLM may take
#   --default-chat-template-kwargs  turn Qwen's "thinking" mode off, as in the paper and the earlier runs
exec vllm serve "$MODEL" \
    --host 0.0.0.0 \
    --port "$VLLM_PORT" \
    --api-key "$API_KEY" \
    --served-model-name "$MODEL" \
    --tensor-parallel-size 1 \
    --dtype bfloat16 \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$VLLM_GPU_UTIL" \
    --default-chat-template-kwargs '{"enable_thinking": false}'
