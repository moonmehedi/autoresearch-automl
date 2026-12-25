"""Pull-mode training worker: the NanoChat PC connects OUT to this PC (M17).

Why: the NanoChat PC has no admin rights, so it cannot run an SSH server or open a port. It can run Windows'
built-in ssh.exe client, and this PC (the vLLM PC) already runs an SSH server. So the worker pulls its work:

  this PC (orchestrator, agents, all data)            NanoChat PC (worker, same repo commit)
  QueueTrainer.run(config)                             python -m moon_tune.cli worker-loop   (runs for days)
    writes data/queue/pending/<job>__<trial>.json  ◄── ssh: next-job      (worker info on stdin; long poll)
                                                        trains train.py + recorder into data/remote_trials/
    dynamics land in the trial's live folder       ◄── ssh: put-files <job> <trial> dynamics     (tar.gz)
    result lands in data/queue/results/; run() returns  ssh: put-result <job> <trial>          (JSON)
    checkpoints land in the trial's folder         ◄── ssh: put-files <job> <trial> checkpoints  (tar)
                                                   ◄── ssh: finish <job> <trial>; the worker deletes its copy

On this PC the worker's key may run ONLY `queue-gate` (forced command in ~/.ssh/authorized_keys, plus
`restrict` and `from=`): no shell, no port forwarding. The gate accepts five verbs, checks every name, and takes
the destination folder from the job file it wrote itself, never from the worker. Tar files are unpacked with
tarfile's "data" filter (no absolute paths, no "..", no links out of the folder).

Timings are measured on the NanoChat PC, so transfers never count against the training budget. A trial whose
worker vanished (claimed, but silent for timeout + 30 min) is put back in the queue and trained again.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from moon_tune.core.remote import RESULT_TAG, WORK, code_hashes
from moon_tune.core.trainer import TrialResult, Trainer
from moon_tune.settings import DATA_DIR, NANOCHAT_DIR, load_env, train_python

logger = logging.getLogger(__name__)

QUEUE = Path(os.environ.get("MOONTUNE_QUEUE_DIR") or DATA_DIR / "queue")
_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,99}$")


def _job_name(job: str, trial: str) -> str:
    for part in (job, trial):
        if not _NAME.match(part or "") or ".." in part:
            raise ValueError(f"bad name {part!r}")
    return f"{job}__{trial}"


def _dirs(q: Path) -> tuple[Path, Path, Path]:
    p, c, r = q / "pending", q / "claimed", q / "results"
    for d in (p, c, r):
        d.mkdir(parents=True, exist_ok=True)
    return p, c, r


def _write_atomic(path: Path, obj: dict) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------------------------
# This PC: the orchestrator's side
# ---------------------------------------------------------------------------------------------------------------

class QueueTrainer:
    """Same interface as Trainer (run(config, dyn_dir, log_path) -> TrialResult); a worker pulls the trial."""

    def __init__(self, job_id: str, extra_env: dict[str, str] | None = None, timeout_s: float = 1800.0,
                 queue: Path | None = None, poll_s: float = 2.0, stale_grace_s: float = 1800.0):
        self.job_id, self.extra_env, self.timeout_s = job_id, dict(extra_env or {}), timeout_s
        self.queue = Path(queue or QUEUE)
        self.pending, self.claimed, self.results = _dirs(self.queue)
        self.poll_s, self.stale_s = poll_s, timeout_s + stale_grace_s
        self.python = "pull worker (TRAINER=queue)"            # shown in run_info.json

    def info(self) -> dict:
        """The last worker that asked for work: GPU, code hashes, free disk, and how long ago (age_s)."""
        f = self.queue / "worker.json"
        if not f.exists():
            return {}
        info = json.loads(f.read_text(encoding="utf-8"))
        info["age_s"] = round(time.time() - info.get("seen", 0))
        return info

    def run(self, config: dict, dyn_dir: Path, log_path: Path) -> TrialResult:
        trial = dyn_dir.name
        name = _job_name(self.job_id, trial)
        dyn_dir.mkdir(parents=True, exist_ok=True)
        pending, claimed, result = (self.pending / f"{name}.json", self.claimed / f"{name}.json",
                                    self.results / f"{name}.json")
        # After a restart the same trial may already be done, running or queued: keep it only if it is the same config.
        if result.exists() and json.loads(result.read_text(encoding="utf-8")).get("config") != config:
            result.unlink()
        if claimed.exists() and json.loads(claimed.read_text(encoding="utf-8")).get("config") != config:
            claimed.unlink()                                    # the worker's uploads for it will be refused
        if not result.exists() and not claimed.exists():
            _write_atomic(pending, {"job": self.job_id, "trial": trial, "config": config,
                                    "extra_env": self.extra_env, "hashes": code_hashes(),
                                    "timeout_s": self.timeout_s, "dest": str(dyn_dir.resolve()),
                                    "queued": time.time()})
        logger.info("trial %s queued for the worker", trial)
        t_wait, last_note = time.time(), time.time()
        while not result.exists():
            if claimed.exists() and time.time() - claimed.stat().st_mtime > self.stale_s:
                logger.warning("worker silent on %s for %.0f min: putting it back in the queue", trial,
                               (time.time() - claimed.stat().st_mtime) / 60)
                try:
                    os.replace(claimed, pending)
                    os.utime(pending)
                except FileNotFoundError:
                    pass
            if time.time() - last_note > 300:
                w = self.info()
                state = "running on the worker" if claimed.exists() else "waiting for a worker"
                logger.info("trial %s %s (%.0f min); worker last seen %s s ago", trial, state,
                            (time.time() - t_wait) / 60, w.get("age_s", "never"))
                last_note = time.time()
            time.sleep(self.poll_s)
        data = json.loads(result.read_text(encoding="utf-8"))
        result.unlink()
        res = TrialResult(**data["result"])
        res.machine["queue_wait_s"] = round(time.time() - t_wait, 1)
        if log_path != dyn_dir / "train.log" and (dyn_dir / "train.log").exists():
            shutil.move(str(dyn_dir / "train.log"), log_path)
        return res

    def close(self, wait_s: float = 900.0) -> None:
        """Give the worker time to upload the last trial's checkpoints (they arrive after its result)."""
        t0 = time.time()
        while list(self.claimed.glob(f"{self.job_id}__*.json")) and time.time() - t0 < wait_s:
            time.sleep(self.poll_s)


# ---------------------------------------------------------------------------------------------------------------
# This PC: the gate. Run by sshd as the worker key's forced command: `python -m moon_tune.cli queue-gate`.
# ---------------------------------------------------------------------------------------------------------------

def gate(command: str, stdin=None, stdout=None, queue: Path | None = None) -> int:
    stdin = stdin or sys.stdin.buffer
    stdout = stdout or sys.stdout.buffer
    q = Path(queue or QUEUE)
    pending, claimed, results = _dirs(q)

    def say(text: str) -> None:
        stdout.write((text + "\n").encode())
        stdout.flush()

    try:
        args = shlex.split(command or "")
    except ValueError:
        args = []
    verb, rest = (args[0], args[1:]) if args else ("", [])

    if verb == "ping" and not rest:
        say(RESULT_TAG + json.dumps({"hashes": code_hashes(), "server": socket.gethostname()}))
        return 0

    if verb == "next-job" and len(rest) <= 1:
        wait = min(max(int(rest[0]) if rest and rest[0].isdigit() else 30, 0), 60)
        info = json.loads(stdin.read(65536) or b"{}")
        _write_atomic(q / "worker.json", {**{k: info.get(k) for k in
                                            ("gpu", "hashes", "free_disk_gb", "platform", "hostname")},
                                          "seen": time.time()})
        if info.get("hashes") != code_hashes():
            say(f"MISMATCH this PC {code_hashes()} vs worker {info.get('hashes')}: git pull on both PCs")
            return 3
        t0 = time.time()
        while True:
            for f in sorted(pending.glob("*.json"), key=lambda p: p.stat().st_mtime):
                target = claimed / f.name
                try:
                    os.replace(f, target)                       # atomic: one worker gets each trial
                except FileNotFoundError:
                    continue
                os.utime(target)                                # claim time = start of the stale clock
                job = json.loads(target.read_text(encoding="utf-8"))
                job.pop("dest", None)                           # the worker never learns this PC's paths
                say(RESULT_TAG + json.dumps(job))
                return 0
            if time.time() - t0 >= wait:
                say("NONE")
                return 0
            time.sleep(1.0)

    if verb in ("put-files", "put-result", "finish") and len(rest) == (3 if verb == "put-files" else 2):
        try:
            name = _job_name(rest[0], rest[1])
        except ValueError as e:
            say(f"ERROR {e}")
            return 2
        claim = claimed / f"{name}.json"
        if not claim.exists():
            say(f"ERROR {name} is not claimed (re-queued or already finished): discard it")
            return 4
        job = json.loads(claim.read_text(encoding="utf-8"))
        if verb == "finish":
            claim.unlink()
            say("OK")
            return 0
        os.utime(claim)                                         # activity: not stale
        if verb == "put-result":
            res = json.loads(stdin.read(4 * 2**20))
            TrialResult(**res)                                  # refuse anything that is not a result
            _write_atomic(results / f"{name}.json", {"result": res, "config": job["config"]})
            say("OK")
            return 0
        part = rest[2]
        if part not in ("dynamics", "checkpoints"):
            say(f"ERROR unknown part {part!r}")
            return 2
        dest = Path(job["dest"])
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=stdin, mode="r|*") as tar:
            for m in tar:
                top = Path(m.name).parts[0] if m.name else ""
                if (top == "checkpoints") != (part == "checkpoints"):
                    continue                                    # each part writes only its own files
                tar.extract(m, dest, filter="data")
        os.utime(claim)
        say("OK")
        return 0

    say("ERROR allowed: ping | next-job [wait_s] | put-files JOB TRIAL dynamics|checkpoints | "
        "put-result JOB TRIAL | finish JOB TRIAL")
    return 2


# ---------------------------------------------------------------------------------------------------------------
# NanoChat PC: the worker loop (`python -m moon_tune.cli worker-loop`)
# ---------------------------------------------------------------------------------------------------------------

class Link:
    """Runs one gate verb on the vLLM PC: `ssh QUEUE_HOST <verb>` (or the gate in-process-ish for host=local)."""

    def __init__(self, host: str, ssh_opts: list[str] | None = None):
        self.host, self.ssh_opts = host, list(ssh_opts or [])

    def cmd(self, *args: str) -> tuple[list[str], dict | None]:
        command = " ".join(args)
        if self.host == "local":                                # tests: the gate runs on this PC
            return ([sys.executable, "-X", "utf8", "-m", "moon_tune.cli", "queue-gate"],
                    {**os.environ, "SSH_ORIGINAL_COMMAND": command})
        return (["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=10",
                 "-o", "ConnectTimeout=20", *self.ssh_opts, self.host, command], None)

    def call(self, *args: str, data: bytes = b"", timeout: float = 180) -> tuple[int, str]:
        cmd, env = self.cmd(*args)
        p = subprocess.run(cmd, input=data, capture_output=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout.decode(errors="replace") + p.stderr.decode(errors="replace")).strip()

    def send_tar(self, folder: Path, part: str, job: str, trial: str, timeout: float = 7200) -> None:
        cmd, env = self.cmd("put-files", job, trial, part)
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              env=env) as proc:
            with tarfile.open(fileobj=proc.stdin, mode="w|gz" if part == "dynamics" else "w|") as tar:
                for p in sorted(folder.iterdir()):
                    if (p.name == "checkpoints") == (part == "checkpoints"):
                        tar.add(p, arcname=p.name)
            proc.stdin.close()
            out = proc.stdout.read().decode(errors="replace").strip()
            if proc.wait(timeout=timeout) != 0 or not out.endswith("OK"):
                raise RuntimeError(f"upload {part} failed: {out[-400:]}")


def _retry(what: str, fn, tries: int = 10, wait_s: float = 60.0):
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except Exception as e:                                  # noqa: BLE001 - network hiccups
            if "not claimed" in str(e) or attempt == tries:
                raise
            print(f"[worker] {what} failed ({e}); retry {attempt}/{tries - 1} in {wait_s:.0f} s", flush=True)
            time.sleep(wait_s)


def worker_info_dict() -> dict:
    from moon_tune.settings import _nvidia_smi_name
    WORK.mkdir(parents=True, exist_ok=True)
    return {"gpu": _nvidia_smi_name(), "hashes": code_hashes(), "platform": sys.platform,
            "hostname": socket.gethostname(), "free_disk_gb": round(shutil.disk_usage(WORK).free / 2**30, 1)}


def process_job(link: Link, job: dict, trainer_factory=None, retry_wait_s: float = 60.0) -> TrialResult:
    """Train one pulled trial, upload dynamics, result and checkpoints, then delete the local copy."""
    out = WORK / job["job"] / job["trial"]
    _job_name(job["job"], job["trial"])
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    factory = trainer_factory or (lambda j: Trainer(NANOCHAT_DIR, train_python(load_env()), j["job"],
                                                    j.get("extra_env"), timeout_s=float(j.get("timeout_s", 1800))))
    res = factory(job).run(job["config"], out, out / "train.log")
    res.machine["worker_free_disk_gb"] = round(shutil.disk_usage(out).free / 2**30, 1)
    jt = (job["job"], job["trial"])
    t0 = time.time()
    _retry("dynamics upload", lambda: link.send_tar(out, "dynamics", *jt), wait_s=retry_wait_s)
    res.machine["transfer_dynamics_s"] = round(time.time() - t0, 1)

    def put_result():
        code, text = link.call("put-result", *jt, data=json.dumps(res.to_dict()).encode())
        if code != 0 or not text.endswith("OK"):
            raise RuntimeError(text[-400:])
    _retry("result upload", put_result, wait_s=retry_wait_s)
    if (out / "checkpoints").exists():
        t0 = time.time()
        _retry("checkpoint upload", lambda: link.send_tar(out, "checkpoints", *jt), wait_s=retry_wait_s)
        print(f"[worker] checkpoints sent in {time.time() - t0:.0f} s", flush=True)
    _retry("finish", lambda: link.call("finish", *jt), wait_s=retry_wait_s)
    shutil.rmtree(out, ignore_errors=True)
    return res


def worker_loop(once: bool = False, link: Link | None = None, trainer_factory=None) -> int:
    env = load_env()
    if link is None:
        host = env.get("QUEUE_HOST", "").strip()
        if not host:
            print("set QUEUE_HOST (user@vllm-pc) and QUEUE_SSH_OPTS (-i <key>) in moon-tune/.env")
            return 2
        link = Link(host, shlex.split(env.get("QUEUE_SSH_OPTS", ""), posix=os.name != "nt"))
    print(f"[worker] pulling trials from {link.host}; Ctrl+C stops (a running trial is re-queued later)",
          flush=True)
    idle_since = time.time()
    while True:
        try:
            code, text = link.call("next-job", "30", data=json.dumps(worker_info_dict()).encode(), timeout=150)
            line = next((l for l in text.splitlines() if l.startswith(RESULT_TAG)), None)
            if line:
                job = json.loads(line[len(RESULT_TAG):])
                print(f"[worker] {time.strftime('%H:%M:%S')} training {job['job']} {job['trial']}", flush=True)
                res = process_job(link, job, trainer_factory)
                print(f"[worker] {job['trial']}: {res.status} val_bpb={res.val_bpb} "
                      f"train={res.training_seconds}s", flush=True)
                idle_since = time.time()
                if once:
                    return 0
                continue
            if "NONE" in text:
                if once and time.time() - idle_since > 120:
                    return 1
                if time.time() - idle_since > 600:
                    print(f"[worker] {time.strftime('%H:%M:%S')} idle, still polling", flush=True)
                    idle_since = time.time()
                continue
            print(f"[worker] {text[-500:] or f'exit {code}'}; retrying in 120 s", flush=True)
            time.sleep(120)
        except KeyboardInterrupt:
            print("[worker] stopped")
            return 0
        except Exception as e:                                  # noqa: BLE001 - keep the worker alive
            print(f"[worker] error: {e!r}; retrying in 60 s", flush=True)
            time.sleep(60)
