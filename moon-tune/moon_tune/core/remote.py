"""Train on another PC (the NanoChat PC) while the orchestrator, the agents and ALL data stay on this PC.

Why: the NanoChat PC has the training GPU but little disk (~100 GB); the vLLM PC has the LLM and ~1 TB free.
So the NanoChat PC is only a training worker, reached over SSH:

  this PC (orchestrator)                         NanoChat PC (worker, same repo commit)
  RemoteTrainer.run(config) ── ssh ──► python -m moon_tune.cli worker-trial   (config as JSON on stdin)
                                       runs train.py with the recorder into data/remote_trials/<job>/<trial>/
                            ◄── stdout: one "MOONTUNE_RESULT {...}" line (status, val_bpb, timings, ...)
  fetch dynamics now ─────── ssh ──► worker-fetch --part dynamics     (tar.gz on stdout, a few MB)
  fetch checkpoints in the ─ ssh ──► worker-fetch --part checkpoints  (tar on stdout, ~0.5 GB at default size)
  background, then delete ── ssh ──► worker-clean                     (the NanoChat PC keeps nothing)

The result's timings are measured on the NanoChat PC, so transfers never touch the training budget; transfer
times are recorded in the trial's `machine` field. If the worker cannot be reached, the trial is retried; after
the retries `RemoteUnavailable` is raised, the run stops without recording the trial, and `cli start`
restarts it later (it resumes and asks for the same trial again).
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from moon_tune.core.trainer import TrialResult, Trainer
from moon_tune.settings import DATA_DIR, NANOCHAT_DIR, load_env, train_python

logger = logging.getLogger(__name__)

FROZEN = ("train.py", "dynrec.py", "prepare.py", "gpu_guard.py")      # must be identical on both PCs
RESULT_TAG = "MOONTUNE_RESULT "
WORK = DATA_DIR / "remote_trials"


class RemoteUnavailable(RuntimeError):
    pass


def code_hashes() -> dict[str, str]:
    """sha256 of the training code, line endings normalised (Git for Windows may check files out with CRLF)."""
    return {f: hashlib.sha256((NANOCHAT_DIR / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]
            for f in FROZEN}


# ---------------------------------------------------------------------------------------------------------------
# This PC: the client
# ---------------------------------------------------------------------------------------------------------------

class RemoteTrainer:
    """Same interface as Trainer (run(config, dyn_dir, log_path) -> TrialResult), but trains on the worker."""

    def __init__(self, host: str, remote_python: str, job_id: str, extra_env: dict[str, str] | None = None,
                 timeout_s: float = 1800.0, ssh_opts: list[str] | None = None, retries: int = 3,
                 retry_wait_s: float = 60.0):
        self.host, self.remote_python, self.job_id = host, remote_python, job_id
        self.extra_env = dict(extra_env or {})
        self.timeout_s, self.ssh_opts = timeout_s, list(ssh_opts or [])
        self.retries, self.retry_wait_s = retries, retry_wait_s
        self.python = f"{host}:{remote_python}"                 # shown in run_info.json
        self._pool = ThreadPoolExecutor(max_workers=1)          # checkpoint downloads, one at a time
        self._pending = []

    @classmethod
    def from_env(cls, env: dict[str, str], job_id: str, extra_env: dict, timeout_s: float) -> "RemoteTrainer":
        host = env.get("REMOTE_HOST", "").strip()
        py = env.get("REMOTE_PYTHON", "").strip()
        if not host or not py:
            raise ValueError("TRAINER=remote needs REMOTE_HOST and REMOTE_PYTHON in .env (see .env.example)")
        return cls(host, py, job_id, extra_env, timeout_s, env.get("REMOTE_SSH_OPTS", "").split())

    # -- commands
    def _cmd(self, *args: str) -> list[str]:
        if self.host == "local":                                # tests: the "worker" is this PC
            return [self.remote_python, "-X", "utf8", "-m", "moon_tune.cli", *args]
        # Windows OpenSSH runs this through cmd.exe: quote the interpreter path, keep the arguments simple.
        remote = " ".join([f'"{self.remote_python}"', "-X", "utf8", "-m", "moon_tune.cli", *args])
        return ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=10",
                "-o", "ConnectTimeout=20", *self.ssh_opts, self.host, remote]

    def info(self) -> dict:
        """GPU, free disk and code hashes of the worker; raises if unreachable or the code differs."""
        try:
            p = subprocess.run(self._cmd("worker-info"), capture_output=True, text=True, encoding="utf-8",
                               errors="replace", timeout=120)
        except subprocess.TimeoutExpired as e:
            raise RemoteUnavailable(f"worker-info timed out on {self.host}") from e
        line = next((l for l in p.stdout.splitlines() if l.startswith(RESULT_TAG)), None)
        if p.returncode != 0 or not line:
            raise RemoteUnavailable(f"worker {self.host} not reachable or not set up (exit {p.returncode}): "
                                    f"{(p.stderr or p.stdout).strip()[-600:]}")
        info = json.loads(line[len(RESULT_TAG):])
        if info.get("hashes") != code_hashes():
            raise RuntimeError(f"training code differs on {self.host}: {info.get('hashes')} vs {code_hashes()}. "
                               f"Run `git pull` there (both PCs must be on the same commit).")
        return info

    def run(self, config: dict, dyn_dir: Path, log_path: Path) -> TrialResult:
        trial = dyn_dir.name
        payload = json.dumps({"job": self.job_id, "trial": trial, "config": config, "extra_env": self.extra_env,
                              "hashes": code_hashes(), "timeout_s": self.timeout_s})
        last_err = ""
        for attempt in range(1, self.retries + 1):
            try:
                p = subprocess.run(self._cmd("worker-trial"), input=payload, capture_output=True, text=True,
                                   encoding="utf-8", errors="replace", timeout=self.timeout_s + 600)
                line = next((l for l in reversed(p.stdout.splitlines()) if l.startswith(RESULT_TAG)), None)
                if p.returncode == 0 and line:
                    break
                last_err = f"exit {p.returncode}: {(p.stderr or p.stdout).strip()[-600:]}"
                if "CODE MISMATCH" in p.stdout:
                    raise RuntimeError(f"worker refused: {p.stdout.strip()[-400:]}")
            except subprocess.TimeoutExpired:
                last_err = "no answer from the worker within the timeout"
            logger.warning("remote trial %s attempt %d/%d failed: %s", trial, attempt, self.retries, last_err)
            if attempt < self.retries:
                time.sleep(self.retry_wait_s)
        else:
            raise RemoteUnavailable(f"trial {trial} could not run on {self.host}: {last_err}")

        res = TrialResult(**json.loads(line[len(RESULT_TAG):]))
        t0 = time.time()
        dyn_dir.mkdir(parents=True, exist_ok=True)
        self._fetch(trial, "dynamics", dyn_dir)                 # the agents need these before the next trial
        res.machine["transfer_dynamics_s"] = round(time.time() - t0, 1)
        if log_path != dyn_dir / "train.log" and (dyn_dir / "train.log").exists():
            shutil.move(str(dyn_dir / "train.log"), log_path)
        self._pending = [f for f in self._pending if not f.done()]
        self._pending.append(self._pool.submit(self._fetch_checkpoints_and_clean, trial, dyn_dir))
        return res

    def _fetch(self, trial: str, part: str, dest: Path) -> None:
        cmd = self._cmd("worker-fetch", "--job", self.job_id, "--trial", trial, "--part", part)
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            try:
                with tarfile.open(fileobj=proc.stdout, mode="r|*") as tar:
                    tar.extractall(dest, filter="data")
            except tarfile.ReadError as e:
                err = proc.stderr.read().decode(errors="replace")[-600:]
                raise RemoteUnavailable(f"fetch {part} of {trial} failed: {e} {err}") from e
            if proc.wait() != 0:
                raise RemoteUnavailable(f"fetch {part} of {trial}: exit {proc.returncode}: "
                                        f"{proc.stderr.read().decode(errors='replace')[-600:]}")

    def _fetch_checkpoints_and_clean(self, trial: str, dyn_dir: Path) -> None:
        for attempt in range(1, 4):
            try:
                t0 = time.time()
                self._fetch(trial, "checkpoints", dyn_dir)
                subprocess.run(self._cmd("worker-clean", "--job", self.job_id, "--trial", trial),
                               capture_output=True, timeout=300, check=True)
                logger.info("checkpoints of %s copied (%.0f s) and removed from the worker", trial, time.time() - t0)
                return
            except Exception as e:                               # noqa: BLE001 - keep the run going
                logger.warning("checkpoints of %s, attempt %d: %s", trial, attempt, e)
                time.sleep(30)
        logger.error("checkpoints of %s stay on the worker (data/remote_trials/%s/%s); copy them later",
                     trial, self.job_id, trial)

    def close(self) -> None:
        """Wait for the checkpoint downloads still running."""
        self._pool.shutdown(wait=True)


# ---------------------------------------------------------------------------------------------------------------
# NanoChat PC: the worker side (called through `python -m moon_tune.cli worker-...`)
# ---------------------------------------------------------------------------------------------------------------

def _trial_dir(job: str, trial: str) -> Path:
    for part in (job, trial):
        if not part or any(c in part for c in "/\\:") or part in (".", ".."):
            raise ValueError(f"bad name {part!r}")
    return WORK / job / trial


def _print_result(obj: dict) -> None:
    sys.stdout.write(RESULT_TAG + json.dumps(obj) + "\n")
    sys.stdout.flush()


def worker_info() -> int:
    from moon_tune.settings import _nvidia_smi_name
    free = shutil.disk_usage(DATA_DIR.parent).free / 2**30
    _print_result({"gpu": _nvidia_smi_name(), "hashes": code_hashes(), "free_disk_gb": round(free, 1),
                   "train_python": train_python(load_env()), "platform": sys.platform})
    return 0


def worker_trial() -> int:
    payload = json.loads(sys.stdin.read())
    if payload.get("hashes") != code_hashes():
        print(f"CODE MISMATCH: this PC {code_hashes()} vs caller {payload.get('hashes')}. Run git pull.")
        return 3
    out = _trial_dir(payload["job"], payload["trial"])
    if out.exists():
        shutil.rmtree(out)                                       # a retried trial starts clean
    out.mkdir(parents=True)
    trainer = Trainer(NANOCHAT_DIR, train_python(load_env()), payload["job"], payload.get("extra_env"),
                      timeout_s=float(payload.get("timeout_s", 1800)))
    res = trainer.run(payload["config"], out, out / "train.log")
    res.machine["worker_free_disk_gb"] = round(shutil.disk_usage(out).free / 2**30, 1)
    _print_result(res.to_dict())
    return 0


def worker_fetch(job: str, trial: str, part: str) -> int:
    src = _trial_dir(job, trial)
    if not src.exists():
        sys.stderr.write(f"no such trial folder: {src}\n")
        return 2
    mode = "w|gz" if part == "dynamics" else "w|"            # checkpoints barely compress: do not spend CPU on them
    with tarfile.open(fileobj=sys.stdout.buffer, mode=mode) as tar:
        for p in sorted(src.iterdir()):
            is_ckpt = p.name == "checkpoints"
            if (part == "dynamics") != is_ckpt:
                tar.add(p, arcname=p.name)
    sys.stdout.buffer.flush()
    return 0


def worker_clean(job: str, trial: str) -> int:
    d = _trial_dir(job, trial)
    if d.exists():
        shutil.rmtree(d)
    return 0
