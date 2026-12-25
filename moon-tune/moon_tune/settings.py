"""Settings: paths, and the values from the git-ignored .env file (LLM provider, API keys, interpreter)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
NANOCHAT_DIR = REPO / "nanochat"
DATA_DIR = REPO / "data"


def load_env(path: Path | None = None) -> dict[str, str]:
    """Read KEY=VALUE lines from .env (no shell expansion); real environment variables win."""
    path = path or REPO / ".env"
    values: dict[str, str] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            values[k.strip()] = v.strip().strip('"').strip("'")
    for k, v in os.environ.items():               # real environment variables win, also for keys not in .env
        if k in values or k.startswith(_ENV_PREFIXES):
            values[k] = v
    return values


_ENV_PREFIXES = ("LLM_", "VLLM_", "GROQ_", "TRAINER", "REMOTE_", "QUEUE_", "TRAIN_PYTHON", "MOON_TUNE_",
                 "AVAILABLE_VRAM")


@dataclass
class LLMSettings:
    provider: str                 # "groq" or "vllm"
    base_url: str
    api_key: str
    model: str
    temperature: float = 0.6
    max_tokens: int = 8192
    extra_body: dict = field(default_factory=dict)
    timeout_s: float = 300.0

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.model}"


def llm_settings(env: dict[str, str] | None = None) -> LLMSettings:
    env = env if env is not None else load_env()
    provider = env.get("LLM_PROVIDER", "groq").lower()
    if provider == "groq":
        base_url = env.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
        api_key = env.get("GROQ_API_KEY", "")
        model = env.get("GROQ_MODEL", env.get("LLM_MODEL", "qwen/qwen3.8-27b"))
    elif provider == "vllm":
        base_url = env.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1")
        api_key = env.get("VLLM_API_KEY", "EMPTY")
        model = env.get("VLLM_MODEL", env.get("LLM_MODEL", ""))
    else:
        raise ValueError(f"LLM_PROVIDER must be 'groq' or 'vllm', got {provider!r}")
    if not api_key:
        raise ValueError(f"No API key for provider {provider!r}: set it in {REPO / '.env'}")
    extra = env.get("LLM_EXTRA_BODY", "").strip()
    return LLMSettings(
        provider=provider, base_url=base_url, api_key=api_key, model=model,
        temperature=float(env.get("LLM_TEMPERATURE", "0.6")),
        max_tokens=int(env.get("LLM_MAX_TOKENS", "8192")),
        extra_body=json.loads(extra) if extra else {},
        timeout_s=float(env.get("LLM_TIMEOUT_S", "300")),
    )


def train_python(env: dict[str, str] | None = None) -> str:
    """Interpreter that has torch (the NanoChat environment)."""
    env = env if env is not None else load_env()
    if env.get("TRAIN_PYTHON"):
        return env["TRAIN_PYTHON"]
    own = venv_python(NANOCHAT_DIR / ".venv")               # made by `cd nanochat && uv sync`
    if own.exists():
        return str(own)
    return str(venv_python(REPO.parent / "autoresearch-automl" / "autoresearch" / ".venv"))


def venv_python(venv: Path) -> Path:
    """Interpreter inside a virtual environment: Scripts\\python.exe on Windows, bin/python elsewhere."""
    return venv / "Scripts" / "python.exe" if os.name == "nt" else venv / "bin" / "python"


def gpu_description(env: dict[str, str] | None = None) -> str:
    env = env if env is not None else load_env()
    gpu = env.get("MOON_TUNE_GPU") or _nvidia_smi_name() or "unknown GPU"
    free = env.get("AVAILABLE_VRAM", "the whole GPU")
    return f"{gpu}; memory free for training: {free}. A config that needs more crashes with out-of-memory."


def _nvidia_smi_name() -> str:
    import subprocess
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        name, mib = out[0].rsplit(",", 1)
        return f"{name.strip()} ({round(int(mib) / 1024)} GB)"
    except Exception:
        return ""
