"""run_python: lets an agent write and run its own pandas/numpy/scipy/sklearn analysis of the live data.

Isolation (bubblewrap, when available):
  - the whole filesystem is mounted READ-ONLY, so the code cannot change the dataset, notes or code;
  - no network; a private, empty /tmp is the only writable place;
  - its own process namespace, killed with the parent;
  - 60 s wall-clock timeout, memory and CPU-time limits, 4 threads (PC-1 is shared);
  - output is truncated before it goes back to the agent.
Without bubblewrap (always on Windows) it falls back to a plain subprocess with the timeout and output cap
(memory/CPU limits only on Linux; no read-only / no-network guarantee) and says so in the result. This guards against accidents (loops, huge outputs, stray
writes), which is what matters here: the code comes from our own model and reads our own data.

Every call (code, output, duration) is logged by the agent session, so analyses can be re-run later.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CHILD = Path(__file__).with_name("sandbox_child.py")


def _limits(mem_gb: float, cpu_s: int):
    if os.name == "nt":                  # Windows: no rlimits; the wall-clock timeout still applies
        return None
    import resource

    def apply():
        resource.setrlimit(resource.RLIMIT_AS, (int(mem_gb * 2**30),) * 2)
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
        resource.setrlimit(resource.RLIMIT_FSIZE, (64 * 2**20,) * 2)
        os.setsid()
    return apply


def run_python(code: str, run_dir: Path, reference_runs: dict[str, str] | None = None,
               timeout_s: int = 60, mem_gb: float = 6.0, max_output: int = 8000) -> dict:
    work = Path(tempfile.mkdtemp(prefix="moontune_sbx_"))
    try:
        code_path = work / "agent_code.py"
        refs_path = work / "refs.json"
        code_path.write_text(code, encoding="utf-8")
        refs_path.write_text(json.dumps({k: str(v) for k, v in (reference_runs or {}).items()}))
        py = sys.executable
        inner = [py, "-I", str(CHILD), str(REPO), str(Path(run_dir).resolve()), str(refs_path), str(code_path)]
        bwrap = shutil.which("bwrap")
        if bwrap and os.name != "nt":
            # Read-only system, but the whole project folder is hidden (tmpfs) and only the code, the venv and
            # THIS run's data are mounted back: no other run's dynamics or old results are reachable (M19).
            cmd = [bwrap, "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
                   "--tmpfs", str(REPO.parent),
                   "--ro-bind", str(REPO / "moon_tune"), str(REPO / "moon_tune"),
                   "--ro-bind", str(Path(sys.prefix)), str(Path(sys.prefix)),
                   "--ro-bind", str(work), str(work)]
            for d in {str(Path(run_dir).resolve()), *[str(Path(v).resolve()) for v in (reference_runs or {}).values()]}:
                cmd += ["--ro-bind", d, d]                       # also visible if they live under /tmp
            cmd += ["--unshare-net", "--unshare-pid", "--die-with-parent",
                   "--chdir", "/tmp", *inner]
            isolation = "bwrap (read-only filesystem, no network)"
        else:
            why = "Windows" if os.name == "nt" else "bubblewrap not found"
            cmd, isolation = inner, f"subprocess only ({why}: no read-only/no-network guarantee; timeout applies)"
        env = {"PATH": "/usr/bin:/bin", "HOME": "/tmp", "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4",
               "MKL_NUM_THREADS": "4", "MPLBACKEND": "Agg", "PYTHONHASHSEED": "0", "LANG": "C.UTF-8",
               "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
        if os.name == "nt":              # Python on Windows does not start without these
            env.update({k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR", "PATH", "PATHEXT", "COMSPEC")
                        if k in os.environ})
            env.update({"HOME": str(work), "TEMP": str(work), "TMP": str(work), "USERPROFILE": str(work)})
        t0 = time.time()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                  timeout=timeout_s, env=env, cwd=str(work),
                                  preexec_fn=_limits(mem_gb, timeout_s * 2))
            out, err, code_ = proc.stdout, proc.stderr, proc.returncode
            timed_out = False
        except subprocess.TimeoutExpired as e:
            out = (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            err, code_, timed_out = f"TIMEOUT after {timeout_s} s", -9, True
        dur = time.time() - t0
        text = out
        if err.strip():
            text += ("\n[stderr]\n" if text else "[stderr]\n") + _short_traceback(err)
        if len(text) > max_output:
            text = text[: max_output // 2] + f"\n... [{len(text) - max_output} chars cut] ...\n" + text[-max_output // 2:]
        if not text.strip():
            text = "(no output: use print() to show results)"
        return {"ok": code_ == 0 and not timed_out, "exit_code": code_, "seconds": round(dur, 2),
                "isolation": isolation, "output": text}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _short_traceback(err: str) -> str:
    """Keep the agent's own frames and the final error lines; drop library internals."""
    lines = err.rstrip().splitlines()
    if "Traceback" not in err:
        return "\n".join(lines[-25:])
    keep = []
    for i, l in enumerate(lines):
        if "<agent_code>" in l and "exec(compile" not in l:
            keep.append(l.strip())
    tail = [l for l in lines[-3:] if not l.startswith(" ")]
    return "\n".join(["Traceback (your code):", *keep, *tail])
