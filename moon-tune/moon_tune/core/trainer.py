"""Run one NanoChat trial: inject the config into a working copy of train.py, train, parse the result.

Every trial runs with the training-dynamics recorder switched on (MOONTUNE_DYN_DIR), for every arm,
so all arms use exactly the same train.py and pay the same recording cost.
"""

from __future__ import annotations

import logging
import os
import re
import json
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from moon_tune.core.config_injector import ConfigInjector

logger = logging.getLogger(__name__)


@dataclass
class TrialResult:
    status: str                          # ok | oom | diverged | crash | timeout
    val_bpb: float | None = None
    training_seconds: float | None = None
    wall_seconds: float = 0.0
    peak_vram_gb: float | None = None
    num_steps: int | None = None
    tok_per_sec: float | None = None
    summary: dict = field(default_factory=dict)
    error: str | None = None
    machine: dict = field(default_factory=dict)      # load / free RAM before and after (shared PC-1)

    @property
    def ok(self) -> bool:
        return self.status == "ok" and self.val_bpb is not None

    @property
    def budget_cost(self) -> float:
        """Training-budget seconds this trial consumes.

        Successful trial: its training_seconds (startup, compile, recording and eval are not counted).
        Failed trial: its wall-clock time, the convention of the autoresearch-automl runner, so methods
        that propose many crashing configs pay for them.
        """
        if self.ok and self.training_seconds is not None:
            return self.training_seconds
        return self.wall_seconds

    def to_dict(self) -> dict:
        return asdict(self)


class Trainer:
    def __init__(self, nanochat_dir: Path, python: str, job_id: str, extra_env: dict[str, str] | None = None,
                 timeout_s: float = 1800.0):
        self.nanochat_dir = Path(nanochat_dir)
        self.python = python
        self.source = (self.nanochat_dir / "train.py").read_text(encoding="utf-8")
        self.work = self.nanochat_dir / f"train_{job_id}.py"
        self.extra_env = dict(extra_env or {})
        self.timeout_s = timeout_s

    def run(self, config: dict, dyn_dir: Path, log_path: Path) -> TrialResult:
        self.work.write_text(self.source, encoding="utf-8")
        ConfigInjector(self.work).inject_and_write(config)
        dyn_dir.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, **self.extra_env, "MOONTUNE_DYN_DIR": str(dyn_dir), "PYTHONUTF8": "1",
               "PYTHONIOENCODING": "utf-8"}
        if "MOONTUNE_TIME_BUDGET" not in self.extra_env:      # test-only override never leaks into real runs
            env.pop("MOONTUNE_TIME_BUDGET", None)
        machine_before = machine_snapshot()
        t0 = time.time()
        timed_out = False
        stall = None
        with open(log_path, "w", encoding="utf-8") as log:
            # gpu_guard.py: hard GPU-memory cap, so an oversized model fails with OOM instead of spilling to RAM (M20)
            proc = subprocess.Popen([self.python, "gpu_guard.py", self.work.name], cwd=self.nanochat_dir, env=env,
                                    stdout=log, stderr=subprocess.STDOUT)
            watch = StallWatch(dyn_dir / "steps.jsonl", t0)
            while True:
                try:
                    code = proc.wait(timeout=5)
                    break
                except subprocess.TimeoutExpired:
                    pass
                stall = watch.check()
                if stall or time.time() - t0 > self.timeout_s:
                    timed_out = stall is None
                    _kill_tree(proc)
                    code = -1
                    break
        wall = time.time() - t0
        text = log_path.read_text(encoding="utf-8", errors="replace")
        res = parse_output(text, code, wall, timed_out)
        if stall:
            res.status, res.error, res.val_bpb = "oom", f"GPU memory spill (stopped by watchdog): {stall}", None
        res.machine = {"before": machine_before, "after": machine_snapshot()}
        g = re.search(r"gpu_guard: cap_gb=([0-9.]+) total_gb=([0-9.]+) free_at_start_gb=([0-9.]+)", text)
        if g:
            res.machine["gpu_cap_gb"], res.machine["gpu_total_gb"], res.machine["gpu_free_at_start_gb"] = map(float, g.groups())
        pr = re.search(r"gpu_guard: priority cpu_high=(\d) gpu_high=(\d)", text)
        if pr:
            res.machine["priority_cpu_high"], res.machine["priority_gpu_high"] = int(pr.group(1)), int(pr.group(2))
        return res


class StallWatch:
    """Watchdog for the Windows memory spill (M22). The GPU-memory cap (M20) is computed once at start and cannot
    see memory another program (e.g. a WSL VM) takes later; the overflow then goes to system RAM and each step
    takes minutes instead of ~1 s. Normal trials: step 0 (compile) 10-12 s, later steps <= 1.1 s, eval ~20 s.
    Stops the trial when: a step after step 0 took > STEP_S; no new step for > QUIET_S during training;
    no first step after FIRST_S; or no exit EVAL_S after the last training step."""
    STEP_S, QUIET_S, FIRST_S, EVAL_S = 30.0, 120.0, 600.0, 600.0

    def __init__(self, steps_path: Path, t0: float):
        self.path, self.t0 = steps_path, t0
        self.size, self.last, self.last_seen = 0, None, t0

    def check(self, now: float | None = None) -> str | None:
        now = now or time.time()
        try:
            size = self.path.stat().st_size
        except OSError:
            size = 0
        if size != self.size:
            self.size, self.last_seen = size, now
            try:
                with open(self.path, "rb") as f:
                    f.seek(max(0, size - 8192))
                    lines = [l for l in f.read().decode("utf-8", "replace").splitlines() if l.strip()]
                self.last = json.loads(lines[-1])
            except Exception:
                pass
        if self.last is None:
            return f"no training step after {now - self.t0:.0f} s" if now - self.t0 > self.FIRST_S else None
        step, dt = self.last.get("step", 0), float(self.last.get("dt") or 0)
        if step >= 1 and dt > self.STEP_S:
            return f"step {step} took {dt:.0f} s (normal ~1 s)"
        quiet = now - self.last_seen
        done = float(self.last.get("progress") or 0) >= 0.95     # last step reports ~0.998, not 1.0
        if not done and quiet > self.QUIET_S:
            return f"no new step for {quiet:.0f} s after step {step}"
        if done and quiet > self.EVAL_S:
            return f"evaluation did not finish {quiet:.0f} s after the last step"
        return None


def _kill_tree(proc: subprocess.Popen) -> None:
    """Kill the launcher and its children (on Windows the venv python.exe starts the real interpreter as a child)."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.kill()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass


def machine_snapshot() -> dict:
    """CPU load and free RAM before/after a trial: other programs' load changes how much a 300 s trial trains."""
    snap = {}
    try:
        import psutil
        snap["cpu_percent"] = psutil.cpu_percent(interval=0.5)
        if hasattr(os, "getloadavg"):
            snap["load1"], snap["load5"], _ = os.getloadavg()
        snap["mem_available_gb"] = round(psutil.virtual_memory().available / 2**30, 1)
        snap["swap_free_gb"] = round(psutil.swap_memory().free / 2**30, 1)
    except Exception:
        pass
    return snap


_summary_re = re.compile(r"^(\w+):\s+([0-9.]+)\s*$", re.MULTILINE)


def parse_output(text: str, returncode: int, wall: float, timed_out: bool = False) -> TrialResult:
    summary = {k: float(v) for k, v in _summary_re.findall(text.split("\n---\n")[-1])} if "\n---\n" in text else {}
    res = TrialResult(status="ok", wall_seconds=round(wall, 2), summary=summary)
    res.val_bpb = summary.get("val_bpb")
    res.training_seconds = summary.get("training_seconds")
    res.peak_vram_gb = round(summary["peak_vram_mb"] / 1024, 2) if "peak_vram_mb" in summary else None
    res.num_steps = int(summary["num_steps"]) if "num_steps" in summary else None
    tps = re.findall(r"tok/sec:\s+([0-9,]+)", text)
    res.tok_per_sec = float(tps[-1].replace(",", "")) if tps else None

    lowered = text.lower()
    if timed_out:
        res.status, res.error = "timeout", "train.py did not finish within the timeout"
    elif "outofmemoryerror" in lowered or "out of memory" in lowered:
        res.status, res.error = "oom", "GPU out-of-memory"
    elif "\nFAIL" in text or text.startswith("FAIL"):
        res.status, res.error = "diverged", "loss became NaN or exploded (>100)"
    elif returncode != 0:
        tail = [l for l in text.strip().splitlines() if l.strip()][-3:]
        res.status, res.error = "crash", f"exit code {returncode}: " + " | ".join(tail)[-400:]
    elif res.val_bpb is None:
        res.status, res.error = "crash", "no val_bpb in output"
    if res.status != "ok":
        res.val_bpb = None
    return res
