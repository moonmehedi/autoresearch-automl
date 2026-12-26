"""Watches the running experiment and EXITS (printing why) when something needs attention, or after a heartbeat.

    .venv/bin/python scripts/watch_run.py [--heartbeat-h 4]

Exit reasons: a run finished, no supervisor running, worker silent > 20 min, 3 failed trials in a row,
2 agent fallbacks in a row, LLM server down (agent arms), free disk < 100 GB, heartbeat.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "data" / "runs"


def env():
    out = {}
    for line in (REPO / ".env").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def records(run):
    f = run / "trials.jsonl"
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


def status(run):
    rec = records(run)
    ok = [r for r in rec if r["status"] == "ok"]
    best = min(ok, key=lambda r: r["val_bpb"]) if ok else None
    used = sum(r.get("budget_cost") or 0 for r in rec) / 3600
    src = {}
    for r in rec:
        src[r["source"]] = src.get(r["source"], 0) + 1
    return (f"{run.parent.name}/{run.name}: {len(rec)} trials, budget {used:.2f} h, "
            f"best {best['val_bpb'] if best else '-'} (trial {best['trial_id'] if best else '-'}), sources {src}, "
            f"DONE={'yes' if (run / 'DONE').exists() else 'no'}")


def active_run():
    for pid in RUNS.glob("*/seed_*/supervisor.pid"):
        return pid.parent
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heartbeat-h", type=float, default=4.0)
    a = ap.parse_args()
    e = env()
    t0 = time.time()
    done_before = {p.parent for p in RUNS.glob("*/seed_*/DONE")}
    while True:
        reasons = []
        done_now = {p.parent for p in RUNS.glob("*/seed_*/DONE")}
        for r in done_now - done_before:
            reasons.append(f"RUN FINISHED: {r.parent.name}/{r.name}")
        run = active_run()
        sup = subprocess.run(["pgrep", "-f", "moon_tune.cli start"], capture_output=True).returncode == 0
        if not sup:
            reasons.append("NO SUPERVISOR RUNNING (chain finished or crashed)")
        w = REPO / "data" / "queue" / "worker.json"
        if w.exists():
            age = time.time() - json.loads(w.read_text()).get("seen", 0)
            if age > 1200:
                reasons.append(f"WORKER SILENT for {age / 60:.0f} min (NanoChat PC off or worker stopped?)")
        if run is not None:
            rec = records(run)
            if len(rec) >= 3 and all(r["status"] != "ok" for r in rec[-3:]):
                reasons.append("3 FAILED TRIALS IN A ROW: " + ", ".join(f"{r['trial_id']}:{r['status']}" for r in rec[-3:]))
            if len(rec) >= 2 and all(r["source"] == "cma_fallback" for r in rec[-2:]):
                reasons.append("2 AGENT FALLBACKS IN A ROW (LLM or agent problem)")
            if run.parent.name != "cma_es":
                try:
                    req = urllib.request.Request(e.get("VLLM_BASE_URL", "") + "/models",
                                                 headers={"Authorization": "Bearer " + e.get("VLLM_API_KEY", "")})
                    urllib.request.urlopen(req, timeout=20).read()
                except Exception as ex:   # noqa: BLE001
                    reasons.append(f"LLM SERVER NOT ANSWERING: {ex}")
        for c in (REPO / "data" / "queue" / "claimed").glob("*.json"):
            if time.time() - c.stat().st_mtime > 1500:
                reasons.append(f"TRIAL RUNNING > 25 MIN: {c.stem}")
        free = shutil.disk_usage(REPO).free / 2**30
        if free < 100:
            reasons.append(f"DISK LOW: {free:.0f} GB free")
        if not reasons and time.time() - t0 > a.heartbeat_h * 3600:
            reasons.append("HEARTBEAT")
        if reasons:
            print(time.strftime("%Y-%m-%d %H:%M:%S"), "|", " | ".join(reasons))
            for r in sorted(RUNS.glob("*/seed_*")):
                print("  " + status(r))
            print(f"  free disk {free:.0f} GB")
            return 0
        time.sleep(120)


if __name__ == "__main__":
    sys.exit(main())
