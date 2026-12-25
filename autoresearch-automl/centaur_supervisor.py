#!/usr/bin/env python3
"""Crash-safe supervisor for the Centaur (CMA-ES + LLM) experiment.

Runs `python -m autoresearch_automl.cli run --backend centaur ... --resume` and keeps it alive.

Checkpointing / resume (what is persisted, and where)
  * results_dir/trials.jsonl  -- append-only, one line per FINISHED trial (written by the repo's ResultsDB).
    On every (re)start the repo replays it into the optimizer and restores the training-time counter as the
    SUM of wall_time_seconds over ALL saved trials (= the `training_seconds` train.py reports, so it excludes
    compile/startup/LLM time). Training time before and after a failure therefore adds up; it never resets.
  * This supervisor additionally
      - repairs a truncated/corrupt trials.jsonl before each start (a kill mid-write would crash the resume),
      - keeps trials.jsonl.bak (last good copy),
      - stops the run if vLLM goes away (otherwise the runner burns trial ids without recording anything),
        waits for vLLM to come back, then resumes,
      - restarts the run after a crash (with back-off) until the training-time budget is used up.
  * A trial that was running when the process died is NOT recorded and its partial time is NOT counted;
    it is simply run again from scratch.

Stop gracefully:  create the file  <results_dir>/STOP
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


# ----------------------------------------------------------------------------- helpers
#check if vLLM is reachable (health endpoint returns 200)
def vllm_ok(base_url: str, timeout: float = 5.0) -> bool:
    url = base_url.rstrip("/")
    url = (url[:-3] if url.endswith("/v1") else url) + "/health"
    try:
        with NO_PROXY_OPENER.open(url, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def repair_trials(path: Path) -> dict:
    """Drop unparseable lines (e.g. a half-written last line). Keeps a copy of the original if anything is dropped."""
    info = {"kept": 0, "dropped": 0}
    if not path.exists():
        return info
    good, dropped = [], 0
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            assert isinstance(rec, dict) and "trial_id" in rec and "config" in rec
            good.append(line)
        except Exception:
            dropped += 1
    if dropped:
        shutil.copy2(path, path.with_name(f"{path.name}.corrupt-{int(time.time())}"))
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text("\n".join(good) + ("\n" if good else ""))
        os.replace(tmp, path)
    info.update(kept=len(good), dropped=dropped)
    return info


def read_progress(path: Path) -> dict:
    """Same quantity the repo restores on resume: sum of wall_time_seconds over all saved trials."""
    n, total = 0, 0.0
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                rec = json.loads(line)
            except Exception:
                continue
            n += 1
            total += rec.get("wall_time_seconds") or 0.0
    return {"n_trials": n, "train_seconds": total}


def backup_trials(path: Path) -> None:
    if path.exists():
        tmp = path.with_name(path.name + ".bak.tmp")
        shutil.copy2(path, tmp)
        os.replace(tmp, path.with_name(path.name + ".bak"))


def kill_group(proc: subprocess.Popen, say) -> None:
    """Stop the CLI *and* the train.py child it spawned (same process group)."""
    if proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        return
    for sig, wait in ((signal.SIGINT, 20), (signal.SIGTERM, 10), (signal.SIGKILL, 5)):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return
        t0 = time.time()
        while time.time() - t0 < wait:
            if proc.poll() is not None:
                return
            time.sleep(0.5)
    say("process group did not exit cleanly")


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--python", required=True, help="interpreter that has autoresearch_automl installed")
    ap.add_argument("--train-venv-bin", required=True, help="bin/ dir whose `python` has torch (runner calls plain `python`)")
    # Where the vLLM server lives. Same PC: http://127.0.0.1:8000/v1. Two PCs: http://<PC-2 IP>:8000/v1
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    # Must equal vLLM's --api-key. "dummy" works for a local vLLM started without --api-key.
    ap.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY", "dummy"),
                    help="API key the vLLM server was started with (default: $VLLM_API_KEY or 'dummy')")
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    # moon_tune (proposed method) and centaur need vLLM; cma_es is the raw optimizer (no LLM, vLLM not needed)
    ap.add_argument("--backend", default="centaur", choices=["moon_tune", "centaur", "cma_es"],
                    help="moon_tune / centaur need vLLM; cma_es does not")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time-budget", type=float, required=True, help="training-time budget in seconds")
    ap.add_argument("--llm-ratio", type=float, default=0.3)
    # Share of the GPU memory train.py may use (CUDA_MEM_FRACTION). 1.0 = no cap: training may use the whole GPU.
    # (Earlier single-PC runs used 0.72 because vLLM shared the GPU.) Use the SAME value for all compared methods.
    ap.add_argument("--mem-fraction", type=float, default=1.0)
    ap.add_argument("--trials", type=int, default=9999)
    ap.add_argument("--max-no-progress", type=int, default=5, help="give up after this many restarts without a new trial")
    ap.add_argument("--cli-override", default=None, help="(testing) JSON list replacing the CLI command")
    args = ap.parse_args()

    repo, results = Path(args.repo), Path(args.results_dir)
    results.mkdir(parents=True, exist_ok=True)
    trials = results / "trials.jsonl"
    stop_file, state_file = results / "STOP", results / "supervisor_state.json"
    sup_log, run_log = results / "supervisor.log", results / "run.log"

    def say(msg: str) -> None:
        line = f"{time.strftime('%F %T')} [supervisor] {msg}"
        print(line, flush=True)
        with open(sup_log, "a") as f:
            f.write(line + "\n")

    state = {"status": "starting", "pid": os.getpid(), "restarts": 0, "last_event": "", "heartbeat": 0.0}

    def save(status: str | None = None, event: str | None = None) -> None:
        if status:
            state["status"] = status
        if event:
            state["last_event"] = f"{time.strftime('%F %T')} {event}"
        state.update(heartbeat=time.time(), budget_seconds=args.time_budget, **read_progress(trials))
        tmp = state_file.with_name(state_file.name + ".tmp")
        tmp.write_text(json.dumps(state, indent=2))
        os.replace(tmp, state_file)

    cache = repo / ".cache"
    # Hosts that must be reached directly, never through an HTTP proxy: this PC, plus the
    # vLLM host (PC-2 in the two-PC setup). Without this, the OpenAI client would send
    # requests for PC-2 to a proxy if one is configured, and they would fail.
    vllm_host = urllib.parse.urlparse(args.base_url).hostname or "127.0.0.1"
    no_proxy = ",".join(dict.fromkeys(["127.0.0.1", "localhost", vllm_host]))
    # Environment for the CLI and the train.py trials it starts.
    env = dict(os.environ)
    env.update(
        PATH=f"{args.train_venv_bin}{os.pathsep}{env.get('PATH', '')}",  # runner launches trials with plain `python`
        OPENAI_BASE_URL=args.base_url, OPENAI_API_KEY=args.api_key,  # the backend's OpenAI client reads these two
        no_proxy=no_proxy, NO_PROXY=no_proxy,
        CUDA_MEM_FRACTION=str(args.mem_fraction),
        TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"), TRITON_CACHE_DIR=str(cache / "triton"),  # persistent compile cache
        PYTHONUNBUFFERED="1",
    )
    uses_llm = args.backend in ("centaur", "moon_tune")  # these call the LLM, so they wait for vLLM
    cli = json.loads(args.cli_override) if args.cli_override else [
        args.python, "-m", "autoresearch_automl.cli", "run", "--backend", args.backend,
        "--trials", str(args.trials), "--budget-max", "300", "--seed", str(args.seed),
        "--results-dir", str(results), "--resume", "--time-budget", str(args.time_budget),
    ] + (["--llm-model", args.model, "--llm-ratio", str(args.llm_ratio)] if uses_llm else [])

    say(f"supervisor up. budget={args.time_budget:.0f}s results={results}")
    no_progress = 0
    while True:
        # ---- stop / finished?
        if stop_file.exists():
            save("stopped", "STOP file found"); say("STOP file found -> exiting"); return 0
        prog = read_progress(trials)
        if prog["train_seconds"] >= args.time_budget:
            save("finished", "training-time budget used up")
            say(f"FINISHED: {prog['train_seconds']:.0f}s >= {args.time_budget:.0f}s over {prog['n_trials']} trials")
            return 0

        # ---- wait for vLLM
        t0, last_note = time.time(), 0.0
        while uses_llm and not vllm_ok(args.base_url):
            if stop_file.exists():
                break
            save("waiting_for_vllm")
            if time.time() - last_note > 300 or last_note == 0:
                say(f"vLLM not reachable at {args.base_url} -- start it in your terminal (waiting {time.time()-t0:.0f}s)")
                last_note = time.time()
            time.sleep(10)
        if stop_file.exists():
            continue

        # ---- repair + back up checkpoint, then (re)start the run
        rep = repair_trials(trials)
        if rep["dropped"]:
            say(f"repaired trials.jsonl: dropped {rep['dropped']} corrupt line(s), kept {rep['kept']}")
        backup_trials(trials)
        n_before = read_progress(trials)["n_trials"]
        say(f"starting run (restart #{state['restarts']}): {n_before} trials saved, "
            f"{prog['train_seconds']/3600:.2f}h of {args.time_budget/3600:.2f}h training time already used")
        logf = open(run_log, "a")
        logf.write(f"\n===== {time.strftime('%F %T')} supervisor (re)start #{state['restarts']} =====\n"); logf.flush()
        log_pos = logf.tell()
        proc = subprocess.Popen(cli, cwd=repo, env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
        save("running", f"run started pid={proc.pid}")

        # ---- monitor
        reason, vllm_fail, last_n = "exited", 0, n_before
        while True:
            time.sleep(10)
            if proc.poll() is not None:
                break
            cur = read_progress(trials)
            if cur["n_trials"] != last_n:
                last_n = cur["n_trials"]; backup_trials(trials); no_progress = 0
            save("running")
            if stop_file.exists():
                reason = "stop"; break
            vllm_fail = 0 if (not uses_llm or vllm_ok(args.base_url)) else vllm_fail + 1
            if vllm_fail >= 3:
                reason = "vllm_down"; break
            # runner marks a trial FAILED without saving it when an LLM call raises; repeated -> LLM is broken
            with open(run_log, "r", errors="replace") as rf:
                rf.seek(log_pos); new = rf.read()
            if new.count("backend.suggest() raised") >= 3:
                reason = "llm_errors"; break

        if reason != "exited":
            say(f"stopping run: {reason}")
            kill_group(proc, say)
        code = proc.returncode
        logf.close()
        state["restarts"] += 1
        after = read_progress(trials)
        gained = after["n_trials"] - n_before
        say(f"run ended: reason={reason} exit_code={code} new_trials={gained} "
            f"train_time={after['train_seconds']/3600:.2f}h/{args.time_budget/3600:.2f}h")
        save(event=f"run ended reason={reason} code={code}")

        if reason == "stop":
            continue
        if reason == "vllm_down":
            continue  # loop top waits for vLLM; not counted as a crash
        if gained > 0:
            no_progress = 0
        else:
            no_progress += 1
            if no_progress >= args.max_no_progress:
                save("gave_up", f"{no_progress} restarts without a new trial")
                say(f"GIVING UP: {no_progress} restarts without progress. See {run_log}")
                return 1
            wait = min(300, 30 * no_progress)
            say(f"no progress; backing off {wait}s ({no_progress}/{args.max_no_progress})")
            time.sleep(wait)


if __name__ == "__main__":
    sys.exit(main())
