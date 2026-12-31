"""vLLM PC only: start the LLM server when an agent run needs it, and free its GPU memory when none does.

The GPU on the vLLM PC is shared. vLLM holds about 34 GB for as long as it runs, so it must not sit idle:

* `ensure_up()`  the supervisor (`cli start`) calls it before an agent arm (C or D). It starts the server as the
                 systemd user unit `moontune-llm` (scripts/serve_llm.sh; about 1 minute to load) and waits until
                 it answers. Arm A (CMA-ES) never starts it.
* `stop()`       the supervisor calls it when its run ends, is stopped or crashes for good.
* `reaper()`     safety net, its own unit `moontune-llm-reaper`, started with the server: every minute it looks
                 for a live agent run; after LLM_IDLE_STOP_MIN minutes (default 10) without one it stops the
                 server and exits. This also covers a supervisor killed with SIGKILL, an OOM kill or a reboot of
                 the session.

Only active when LLM_PROVIDER=vllm and this PC serves the model (LLM_SERVER_API_KEY is set in .env);
LLM_AUTO_SERVE=0 turns it off (then start and stop scripts/serve_llm.sh by hand, as before).
"""

from __future__ import annotations

import subprocess
import time
import urllib.request

from moon_tune.settings import DATA_DIR, REPO, llm_settings, load_env

UNIT = "moontune-llm"
REAPER_UNIT = "moontune-llm-reaper"
AGENT_MARKERS = ("agent_fixed", "agent_decide", "feasibility")


def managed(env: dict[str, str] | None = None) -> bool:
    env = env if env is not None else load_env()
    return (env.get("LLM_PROVIDER", "groq").lower() == "vllm" and bool(env.get("LLM_SERVER_API_KEY"))
            and env.get("LLM_AUTO_SERVE", "1").strip() != "0")


def _unit_active(unit: str) -> bool:
    return subprocess.run(["systemctl", "--user", "is-active", "--quiet", unit]).returncode == 0


def is_up() -> bool:
    llm = llm_settings()
    req = urllib.request.Request(llm.base_url.rstrip("/") + "/models",
                                 headers={"Authorization": f"Bearer {llm.api_key}"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


def _start_unit(unit: str, command: str) -> None:
    subprocess.run(["systemctl", "--user", "reset-failed", unit], capture_output=True)
    subprocess.run(["systemd-run", "--user", f"--unit={unit}", "--collect", "--quiet",
                    "-p", f"WorkingDirectory={REPO}", "bash", "-c", command], check=True)


def ensure_up(wait_s: float = 600) -> bool:
    """True when the server answers (started here if needed). False if it could not start, e.g. the GPU is full."""
    if not managed() or is_up():
        _ensure_reaper()
        return True
    log = DATA_DIR / "logs" / "llm_server.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    if not _unit_active(UNIT):
        print(f"LLM server not running: starting unit {UNIT} (log {log})", flush=True)
        _start_unit(UNIT, f"exec bash scripts/serve_llm.sh >> {log} 2>&1")
    _ensure_reaper()
    t0 = time.time()
    while time.time() - t0 < wait_s:
        if is_up():
            print(f"LLM server ready after {time.time() - t0:.0f} s", flush=True)
            return True
        if not _unit_active(UNIT):
            print(f"LLM server exited while starting; last lines of {log}:", flush=True)
            print("\n".join(log.read_text(errors="replace").splitlines()[-5:]), flush=True)
            return False
        time.sleep(5)
    print(f"LLM server did not answer within {wait_s:.0f} s", flush=True)
    return False


def stop(reason: str = "") -> None:
    if not managed():
        return
    if _unit_active(UNIT):
        print(f"stopping the LLM server to free its GPU memory{': ' + reason if reason else ''}", flush=True)
        subprocess.run(["systemctl", "--user", "stop", UNIT], capture_output=True)


def agent_run_active() -> bool:
    import psutil
    for p in psutil.process_iter(["cmdline"]):
        argv = p.info.get("cmdline") or []          # whole arguments, so a shell line that merely mentions
        if "moon_tune.cli" in argv and any(m in argv for m in AGENT_MARKERS):   # an agent arm does not count
            return True
    return False


def _ensure_reaper() -> None:
    if managed() and not _unit_active(REAPER_UNIT):
        _start_unit(REAPER_UNIT, f"exec {REPO}/.venv/bin/python -m moon_tune.cli llm reaper "
                                 f">> {DATA_DIR / 'logs' / 'llm_reaper.log'} 2>&1")


def reaper() -> int:
    idle_limit = float(load_env().get("LLM_IDLE_STOP_MIN", "10")) * 60
    idle_since = None
    print(f"{time.strftime('%F %T')} reaper started (stops {UNIT} after {idle_limit / 60:.0f} min without an "
          f"agent run)", flush=True)
    while _unit_active(UNIT):
        if agent_run_active():
            idle_since = None
        elif idle_since is None:
            idle_since = time.time()
        elif time.time() - idle_since >= idle_limit:
            print(f"{time.strftime('%F %T')} no agent run for {idle_limit / 60:.0f} min: stopping {UNIT}", flush=True)
            subprocess.run(["systemctl", "--user", "stop", UNIT], capture_output=True)
            break
        time.sleep(60)
    print(f"{time.strftime('%F %T')} reaper exits ({UNIT} not running)", flush=True)
    return 0
