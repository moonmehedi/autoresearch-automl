"""Command line: python -m moon_tune.cli <command> ...

  run          run one arm for one seed (resumes automatically)
  start        same as run, but restarts after a crash until the run is DONE or a STOP file appears
  smoke        20-second training test on the GPU (is the setup able to train NanoChat at all?)
  preflight    one full 300 s trial with the recorder, in a throwaway folder; prints its numbers
  check-llm    check the LLM endpoint: reachable, model exists, tool calling works
  check-worker check the remote training PC (TRAINER=remote): reachable over SSH, same code, GPU, disk
  status       short status of a run
  feasibility  Stage 2 offline check on a finished run
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if os.name == "nt" and not sys.flags.utf8_mode and os.environ.get("MOONTUNE_UTF8") != "1":
        # Windows defaults to a legacy text encoding; the code, prompts and notes are UTF-8.
        env = {**os.environ, "MOONTUNE_UTF8": "1", "PYTHONUTF8": "1"}
        return subprocess.call([sys.executable, "-X", "utf8", "-m", "moon_tune.cli", *argv], env=env)
    ap = argparse.ArgumentParser(prog="moon_tune")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run one arm for one seed")
    r.add_argument("--arm", required=True, choices=["cma_es", "agent_fixed", "agent_decide"])
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--hours", type=float, default=10.0, help="training-time budget (sum of training seconds)")
    r.add_argument("--warmup", type=int, default=10)
    r.add_argument("--fixed-every", type=int, default=3)
    r.add_argument("--max-trials", type=int)
    r.add_argument("--run-dir", type=Path, help="default data/runs/<arm>/seed_<seed>")
    r.add_argument("--reference-run", action="append", default=[], metavar="NAME=PATH",
                   help="give the agents read access to another run's live data (off by default: it gives the arm "
                        "extra free trials, so do not use it for the A/C/D comparison)")
    r.add_argument("--test-budget-seconds", type=int, help="TESTS ONLY: shorter trials")
    r.add_argument("--no-checkpoints", action="store_true")

    st = sub.add_parser("start", help="run with automatic restart after a crash (foreground; keep the terminal open)")
    st.add_argument("--arm", required=True, choices=["cma_es", "agent_fixed", "agent_decide"])
    st.add_argument("--seed", type=int, default=0)
    st.add_argument("--hours", type=float, default=10.0)

    sub.add_parser("smoke", help="20-second GPU training test")
    sub.add_parser("preflight", help="one full recorded 300 s trial in data/preflight/")
    sub.add_parser("check-llm", help="test the LLM endpoint configured in .env")
    lm = sub.add_parser("llm", help="vLLM PC: start/stop the LLM server (it also starts and stops by itself)")
    lm.add_argument("action", choices=["up", "down", "status", "reaper"])
    sub.add_parser("check-worker", help="test the remote training worker configured in .env (TRAINER=remote|queue)")
    wl = sub.add_parser("worker-loop", help="NanoChat PC: pull trials from the vLLM PC and train them (TRAINER=queue)")
    wl.add_argument("--once", action="store_true", help="train one trial, then exit")
    sub.add_parser("queue-gate", help="vLLM PC: sshd forced command for the worker's key (not for people)")
    # Worker side, called over SSH by RemoteTrainer on the orchestrator's PC (not for people):
    sub.add_parser("worker-info")
    sub.add_parser("worker-trial")
    for name in ("worker-fetch", "worker-clean"):
        w = sub.add_parser(name)
        w.add_argument("--job", required=True)
        w.add_argument("--trial", required=True)
        if name == "worker-fetch":
            w.add_argument("--part", choices=["dynamics", "checkpoints"], required=True)

    s = sub.add_parser("status")
    s.add_argument("run_dir", type=Path)

    f = sub.add_parser("feasibility")
    f.add_argument("run_dir", type=Path)
    f.add_argument("--early", type=float, default=0.3)
    f.add_argument("--pairs", type=int, default=40)
    f.add_argument("--no-llm", action="store_true")

    a = ap.parse_args(argv)
    if a.cmd == "run":
        from moon_tune.orchestrator import Orchestrator, RunConfig
        refs = {}
        for item in a.reference_run:
            name, _, path = item.partition("=")
            refs[name] = Path(path)
        cfg = RunConfig(arm=a.arm, seed=a.seed, hours=a.hours, warmup=a.warmup, fixed_every=a.fixed_every,
                        max_trials=a.max_trials, run_dir=a.run_dir, reference_runs=refs,
                        test_budget_s=a.test_budget_seconds, checkpoints=not a.no_checkpoints)
        print(json.dumps(Orchestrator(cfg).run(), indent=1))
        return 0
    if a.cmd == "start":
        return start(a.arm, a.seed, a.hours)
    if a.cmd in ("smoke", "preflight"):
        return one_trial(a.cmd)
    if a.cmd == "check-llm":
        return check_llm()
    if a.cmd == "check-worker":
        return check_worker()
    if a.cmd == "worker-loop":
        from moon_tune.core.jobqueue import worker_loop
        return worker_loop(once=a.once)
    if a.cmd == "queue-gate":
        from moon_tune.core.jobqueue import gate
        return gate(os.environ.get("SSH_ORIGINAL_COMMAND", ""))
    if a.cmd.startswith("worker-"):
        from moon_tune.core import remote
        if a.cmd == "worker-info":
            return remote.worker_info()
        if a.cmd == "worker-trial":
            return remote.worker_trial()
        if a.cmd == "worker-fetch":
            return remote.worker_fetch(a.job, a.trial, a.part)
        return remote.worker_clean(a.job, a.trial)
    if a.cmd == "llm":
        from moon_tune import llm_server
        if a.action == "up":
            return 0 if llm_server.ensure_up() else 1
        if a.action == "down":
            llm_server.stop("asked by hand")
            return 0
        if a.action == "reaper":
            return llm_server.reaper()
        print(f"managed here: {llm_server.managed()}; server answering: {llm_server.is_up()}; "
              f"agent run active: {llm_server.agent_run_active()}")
        return 0
    if a.cmd == "status":
        return status(a.run_dir)
    if a.cmd == "feasibility":
        from moon_tune import feasibility
        rep = feasibility.run(a.run_dir, early=a.early, pairs=a.pairs, use_llm=not a.no_llm)
        print((a.run_dir / "feasibility" / "report.md").read_text())
        return 0
    return 1


def _cli(*args: str) -> list[str]:
    return [sys.executable, "-X", "utf8", "-m", "moon_tune.cli", *args]


def one_trial(kind: str) -> int:
    """smoke: 20 s of training, no checkpoints. preflight: one full 300 s trial. Both in a throwaway folder."""
    from moon_tune.settings import DATA_DIR
    out = DATA_DIR / "preflight" / f"{kind}_{time.strftime('%Y%m%d_%H%M%S')}"
    extra = ["--test-budget-seconds", "20", "--no-checkpoints"] if kind == "smoke" else []
    code = subprocess.call(_cli("run", "--arm", "cma_es", "--max-trials", "1", "--run-dir", str(out), *extra))
    path = out / "trials.jsonl"
    if not path.exists():
        print(f"FAIL: no trial was recorded (exit code {code}); see {out / 'orchestrator.log'}")
        return 1
    r = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    print(f"\n=== {kind} ===  ({out})")
    for k in ("status", "val_bpb", "training_seconds", "wall_seconds", "num_steps", "peak_vram_gb", "tok_per_sec", "error"):
        print(f"{k:18s} {r.get(k)}")
    print("recorder          ", r.get("recorder"))
    print("machine           ", r.get("machine"))
    if r["status"] != "ok":
        print(f"FAIL: see {out / 'raw'} (train.log of the trial)")
        return 1
    return 0


def start(arm: str, seed: int, hours: float) -> int:
    """Supervisor: one run at a time; restarts the run after a crash (it resumes from the last finished trial)."""
    import psutil
    from moon_tune.settings import DATA_DIR
    run = DATA_DIR / "runs" / arm / f"seed_{seed}"
    run.mkdir(parents=True, exist_ok=True)
    for pidfile in (DATA_DIR / "runs").glob("*/seed_*/supervisor.pid"):
        try:
            pid = int(pidfile.read_text())
        except ValueError:
            continue
        if pid != os.getpid() and psutil.pid_exists(pid):
            print(f"ERROR: a run is already active: {pidfile.parent} (pid {pid}). One run at a time.")
            return 1
    from moon_tune import llm_server
    if arm != "cma_es":
        # The LLM server runs only while an agent arm runs (its GPU memory is freed for others otherwise).
        # If the shared GPU has no room for it now, wait and try again instead of giving up.
        while not llm_server.ensure_up():
            print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} LLM server could not start (GPU busy?); "
                  f"trying again in 5 min", flush=True)
            time.sleep(300)
        if check_llm() != 0:
            print("ERROR: LLM check failed (see above)")
            llm_server.stop("LLM check failed")
            return 1
    else:
        llm_server.stop("Arm A does not use the LLM")
    import signal
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))   # so `finally` below runs when the run is stopped
    (run / "STOP").unlink(missing_ok=True)
    (run / "supervisor.pid").write_text(str(os.getpid()))
    log = run / "supervisor.out"
    try:
        while True:
            code = subprocess.call(_cli("run", "--arm", arm, "--seed", str(seed), "--hours", str(hours)))
            stamp = time.strftime("%Y-%m-%d %H:%M:%S")
            if (run / "DONE").exists():
                msg = f"{stamp} finished"
            elif (run / "STOP").exists():
                msg = f"{stamp} stopped by STOP file"
            else:
                msg = f"{stamp} exited with code {code}; restarting in 60 s"
            print(msg)
            with open(log, "a", encoding="utf-8") as f:
                f.write(msg + "\n")
            if "restarting" not in msg:
                return 0
            time.sleep(60)
    finally:
        (run / "supervisor.pid").unlink(missing_ok=True)
        if arm != "cma_es":
            llm_server.stop(f"run {arm} seed {seed} ended")


def check_worker() -> int:
    from moon_tune.core.remote import RemoteTrainer
    from moon_tune.settings import load_env
    env = load_env()
    mode = env.get("TRAINER", "local").strip().lower()
    if mode == "queue":
        from moon_tune.core.jobqueue import QueueTrainer
        q = QueueTrainer("check")
        info = q.info()
        print(f"queue {q.queue}: {len(list(q.pending.glob('*.json')))} pending, "
              f"{len(list(q.claimed.glob('*.json')))} running")
        if not info:
            print("FAIL: no worker has connected yet (start `python -m moon_tune.cli worker-loop` on the NanoChat PC)")
            return 1
        from moon_tune.core.remote import code_hashes
        same = info.get("hashes") == code_hashes()
        print(f"{'OK  ' if same and info['age_s'] < 300 else 'WARN'} worker {info.get('hostname')} last seen "
              f"{info['age_s']} s ago; GPU {info.get('gpu')}, {info.get('free_disk_gb')} GB free, "
              f"{'same' if same else 'DIFFERENT'} training code")
        return 0 if same else 1
    if mode != "remote":
        print("TRAINER is not 'remote' or 'queue' in .env: training runs on this PC")
        return 0
    t = RemoteTrainer.from_env(env, "check", {}, 60)
    print(f"worker {t.host}, interpreter {t.remote_python}")
    try:
        info = t.info()
    except Exception as e:
        print(f"FAIL: {e}")
        return 1
    print(f"OK   reachable, same training code; GPU {info['gpu']}, {info['free_disk_gb']} GB free, "
          f"platform {info['platform']}")
    return 0


def check_llm() -> int:
    import time
    from openai import OpenAI
    from moon_tune.settings import llm_settings
    llm = llm_settings()
    print(f"provider {llm.provider}, endpoint {llm.base_url}, model {llm.model}")
    client = OpenAI(base_url=llm.base_url, api_key=llm.api_key, timeout=60)
    try:
        ids = [m.id for m in client.models.list().data]
    except Exception as e:
        print(f"FAIL 1/3: cannot list models: {type(e).__name__}: {e}")
        return 1
    if llm.model not in ids:
        similar = [i for i in ids if llm.model.split("/")[-1].split("-")[0].lower() in i.lower()]
        print(f"FAIL 2/3: model {llm.model!r} not offered. Similar: {similar}")
        return 1
    print("OK   1/3 endpoint reachable\nOK   2/3 model available")
    tool = {"type": "function", "function": {"name": "get_val_bpb", "description": "val_bpb of a trial",
            "parameters": {"type": "object", "properties": {"trial_id": {"type": "integer"}}, "required": ["trial_id"]}}}
    t0 = time.time()
    try:
        r = client.chat.completions.create(model=llm.model, messages=[{"role": "user", "content":
                                           "Use the tool to look up the val_bpb of trial 7."}],
                                           tools=[tool], tool_choice="auto", max_tokens=1024,
                                           temperature=llm.temperature, extra_body=llm.extra_body or None)
    except Exception as e:
        print(f"FAIL 3/3: tool-call request failed: {type(e).__name__}: {e}")
        return 1
    calls = r.choices[0].message.tool_calls or []
    if not calls or calls[0].function.name != "get_val_bpb":
        print(f"FAIL 3/3: the model did not call the tool. Answer: {r.choices[0].message.content!r:.300}")
        return 1
    print(f"OK   3/3 tool calling works ({time.time() - t0:.1f} s): {calls[0].function.arguments}")
    return 0


def status(run_dir: Path) -> int:
    from moon_tune.core.trials import TrialStore
    recs = TrialStore(run_dir / "trials.jsonl").load()
    if not recs:
        print("no trials yet")
        return 0
    ok = [r for r in recs if r["status"] == "ok"]
    used = sum(r.get("budget_cost") or 0 for r in recs) / 3600
    by_src = {}
    for r in recs:
        by_src[r["source"]] = by_src.get(r["source"], 0) + 1
    print(f"{len(recs)} trials ({len(ok)} ok), budget used {used:.2f} h, sources {by_src}")
    if ok:
        b = min(ok, key=lambda r: r["val_bpb"])
        print(f"best val_bpb {b['val_bpb']:.5f} at trial {b['trial_id']} ({b['source']})")
    last = recs[-1]
    print(f"last: trial {last['trial_id']} {last['source']} {last['status']} val_bpb={last['val_bpb']}")
    for f in ("DONE", "STOP"):
        if (run_dir / f).exists():
            print(f"{f} file present")
    return 0


if __name__ == "__main__":
    sys.exit(main())
