#!/usr/bin/env bash
# One full 300 s baseline trial with the recorder on, in a throwaway folder. Run it on a QUIET machine
# before the real runs: it reports val_bpb, steps, peak memory, the recorder's extra wall time (by part)
# and the machine load, so you can check that recording costs no training budget and little wall time.
#   bash scripts/preflight_trial.sh
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$REPO/data/preflight/$(date +%Y%m%d_%H%M%S)"
"$REPO/.venv/bin/python" -m moon_tune.cli run --arm cma_es --max-trials 1 --run-dir "$OUT"
"$REPO/.venv/bin/python" - "$OUT" <<'PY'
import json, sys
r = json.loads(open(sys.argv[1] + "/trials.jsonl").readline())
print("\n=== preflight ===")
for k in ("status", "val_bpb", "training_seconds", "wall_seconds", "num_steps", "peak_vram_gb", "tok_per_sec"):
    print(f"{k:18s} {r.get(k)}")
print("recorder          ", r["recorder"])
print("machine           ", r["machine"])
PY
