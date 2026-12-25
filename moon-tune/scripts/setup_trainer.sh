#!/usr/bin/env bash
# =============================================================================
# RUN ON THE NANOCHAT PC, inside WSL2 Ubuntu (not in Windows PowerShell). One-time setup.
#
#   bash scripts/setup_trainer.sh
#
# It is safe to run again: every step skips what is already done. It
#   1. checks the GPU is visible inside WSL2,
#   2. installs the system tools (bubblewrap for the agents' sandbox, tmux, git, curl),
#   3. installs uv and creates two Python environments:
#        .venv           orchestrator, agents, tests
#        nanochat/.venv  torch 2.9.1 (CUDA 12.8) for training
#   4. downloads the training data and builds the tokenizer (~1 GB, in ~/.cache/autoresearch),
#   5. creates .env from .env.example with this PC's GPU filled in,
#   6. runs the tests and a 20-second GPU training smoke test,
#   7. checks the connection to the vLLM PC if .env already has its address and key.
# =============================================================================
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
step() { echo; echo "=== $* ==="; }

step "1. GPU"
if ! command -v nvidia-smi >/dev/null; then
    echo "ERROR: nvidia-smi not found. Install the NVIDIA driver on WINDOWS (not inside WSL), then run 'wsl --shutdown' in PowerShell and reopen Ubuntu."; exit 1
fi
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
case "$REPO" in /mnt/*) echo "WARNING: the repo is on the Windows disk ($REPO). Clone it inside WSL (e.g. ~/auto_research): /mnt/c is many times slower.";; esac

step "2. System tools"
need=""
for p in bubblewrap tmux git curl build-essential; do dpkg -s "$p" >/dev/null 2>&1 || need="$need $p"; done
if [ -n "$need" ]; then sudo apt-get update && sudo apt-get install -y $need; else echo "all present"; fi
bwrap --ro-bind / / --dev /dev --unshare-net true && echo "bubblewrap sandbox works" \
    || echo "WARNING: bubblewrap cannot create a sandbox here; run_python will fall back to a plain subprocess"

step "3. Python environments"
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
[ -x .venv/bin/python ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
(cd nanochat && uv sync --python 3.12)
nanochat/.venv/bin/python -c "import torch; print('torch', torch.__version__, 'cuda ok' if torch.cuda.is_available() else 'NO CUDA'); assert torch.cuda.is_available()"

step "4. Data and tokenizer"
if [ -f "$HOME/.cache/autoresearch/tokenizer/tokenizer.pkl" ] && [ "$(ls "$HOME/.cache/autoresearch/data" 2>/dev/null | wc -l)" -ge 11 ]; then
    echo "already prepared"
else
    (cd nanochat && .venv/bin/python prepare.py --num-shards 10)
fi

step "5. .env"
if [ ! -f .env ]; then
    cp .env.example .env && chmod 600 .env
    GPU="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits | head -1 | awk -F', ' '{printf "%s (%d GB)", $1, $2/1024}')"
    sed -i "s|^MOON_TUNE_GPU=.*|MOON_TUNE_GPU=$GPU|" .env
    echo "created .env for $GPU. Fill in VLLM_BASE_URL and VLLM_API_KEY (see docs/TWO_PC_SETUP.md)."
else
    echo ".env exists, not touched"
fi

step "6. Tests and GPU smoke test"
.venv/bin/python -m pytest -q
SMOKE="data/preflight/smoke_$(date +%Y%m%d_%H%M%S)"
.venv/bin/python -m moon_tune.cli run --arm cma_es --max-trials 1 --run-dir "$SMOKE" --test-budget-seconds 20 --no-checkpoints
.venv/bin/python - "$SMOKE" <<'PY'
import json, sys
r = json.loads(open(sys.argv[1] + "/trials.jsonl").readline())
print({k: r.get(k) for k in ("status", "val_bpb", "num_steps", "peak_vram_gb", "tok_per_sec")})
assert r["status"] == "ok", "the smoke trial failed: see " + sys.argv[1]
PY

step "7. vLLM PC"
if grep -qE '^VLLM_API_KEY=(change-me)?$' .env || ! grep -q '^VLLM_API_KEY=' .env; then
    echo "skipped: VLLM_API_KEY not set yet (Arm A does not need it)"
else
    .venv/bin/python -m moon_tune.cli check-llm || echo "WARNING: LLM check failed (needed only for Arms C and D)"
fi
echo; echo "Setup finished. Next: bash scripts/preflight_trial.sh, then bash scripts/start_run.sh cma_es 0 10"
