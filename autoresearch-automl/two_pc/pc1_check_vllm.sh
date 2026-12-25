#!/usr/bin/env bash
# =============================================================================
# RUN THIS ON PC-1 (the training machine) BEFORE starting an experiment.
# It checks, step by step, that PC-1 can really talk to the vLLM server on PC-2.
#
#   bash two_pc/pc1_check_vllm.sh
#
# Each check prints OK or FAIL with a hint about what to fix.
# =============================================================================

# Stop on undefined variables and failed pipes. No -e: we want to report each failure ourselves.
set -uo pipefail

# Folder this script lives in.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---- Load the shared settings (must be the same file contents as on PC-2) ----
if [ ! -f "$HERE/two_pc.env" ]; then
    echo "ERROR: $HERE/two_pc.env not found. Copy two_pc.env.example to two_pc.env and edit it."
    exit 1
fi
source "$HERE/two_pc.env"

# Root address of the server, e.g. http://192.168.1.50:8000
ROOT="http://$PC2_IP:$VLLM_PORT"

# --noproxy '*'  : talk to PC-2 directly, even if this PC has an HTTP proxy configured.
# -s             : no progress bar.
# --max-time     : give up after N seconds instead of hanging.
CURL=(curl --noproxy '*' -s --max-time 60)

# ---- Check 1: can PC-1 reach PC-2 at all? (/health needs no API key) ----
code=$("${CURL[@]}" -o /dev/null -w "%{http_code}" "$ROOT/health")
if [ "$code" = "200" ]; then
    echo "OK   1/3  vLLM server is reachable at $ROOT"
else
    echo "FAIL 1/3  no answer from $ROOT/health (HTTP code '$code')."
    echo "          Is vLLM running on PC-2 and finished starting? Is PC2_IP right? Is port $VLLM_PORT open in PC-2's firewall?"
    exit 1
fi

# ---- Check 2: does the API key work, and is the expected model loaded? ----
models=$("${CURL[@]}" -H "Authorization: Bearer $API_KEY" "$ROOT/v1/models")
if echo "$models" | grep -q "\"$MODEL\""; then
    echo "OK   2/3  API key accepted and model '$MODEL' is served"
else
    echo "FAIL 2/3  model list did not contain '$MODEL'. Server replied:"
    echo "          $models"
    echo "          Check that API_KEY and MODEL are identical in two_pc.env on both PCs."
    exit 1
fi

# ---- Check 3: ask the model one tiny question (proves generation works end to end) ----
reply=$("${CURL[@]}" -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
    -d "{\"model\": \"$MODEL\", \"max_tokens\": 8, \"messages\": [{\"role\": \"user\", \"content\": \"Say OK\"}]}" \
    "$ROOT/v1/chat/completions")
if echo "$reply" | grep -q '"choices"'; then
    echo "OK   3/3  the model answered a test prompt"
    echo "All checks passed. You can start the experiment with:  bash two_pc/pc1_start_experiment.sh"
else
    echo "FAIL 3/3  chat request failed. Server replied:"
    echo "          $reply"
    exit 1
fi
