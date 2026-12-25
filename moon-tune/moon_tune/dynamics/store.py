"""The live training-dynamics dataset of one run, updated after every trial.

Layout of a run folder (data/runs/<arm>/seed_<N>/):

  trials.jsonl                     authoritative record of every finished trial (written by the orchestrator)
  raw/trial_0007/                  what train.py wrote: meta.json, steps/tensors/probes.jsonl, checkpoints/,
                                   train.log
  live/trials.parquet + .csv       ONE ROW PER TRIAL: source, status, val_bpb, every HP, dynamics features
  live/dynamics/trial_0007/        steps.parquet, tensors.parquet, probes.parquet, features.json
  live/DATA_DICTIONARY.md          what every column means
  notes/                           findings.md, scratchpad.md (+ history/ snapshot per trial)
  agent_logs/                      every agent session: brief, tool calls, results, decision, tokens

ingest(trial_id) turns raw/trial_N into live/dynamics/trial_N and rebuilds live/trials.parquet, so the
agents always see trials 0..n-1 the moment trial n-1 finishes. Reference runs (other runs' live folders)
can be attached read-only; off by default because it would give an arm extra free trials.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from moon_tune.dynamics.features import compute_features
from moon_tune.dynamics.schema import data_dictionary_markdown

logger = logging.getLogger(__name__)
THIS = "this"


def trial_dir_name(trial_id: int) -> str:
    return f"trial_{int(trial_id):04d}"


class LiveStore:
    def __init__(self, run_dir: Path, reference_runs: dict[str, Path] | None = None):
        self.run_dir = Path(run_dir)
        self.raw_dir = self.run_dir / "raw"
        self.live_dir = self.run_dir / "live"
        self.dyn_dir = self.live_dir / "dynamics"
        self.reference_runs = {k: Path(v) for k, v in (reference_runs or {}).items()}
        self._cache: dict[tuple, pd.DataFrame] = {}

    # ---- writing (orchestrator only) ---------------------------------------------------------------

    def raw_trial_dir(self, trial_id: int) -> Path:
        return self.raw_dir / trial_dir_name(trial_id)

    def ingest(self, trial_id: int, records: list[dict]) -> dict:
        """Convert one trial's raw dynamics to Parquet, compute its features, rebuild the trials table."""
        raw = self.raw_trial_dir(trial_id)
        out = self.dyn_dir / trial_dir_name(trial_id)
        out.mkdir(parents=True, exist_ok=True)
        tables = {}
        for name in ("steps", "tensors", "probes"):
            df = _read_jsonl(raw / f"{name}.jsonl")
            if not df.empty:
                df.insert(0, "trial_id", int(trial_id))
            df.to_parquet(out / f"{name}.parquet", index=False)
            tables[name] = df
        feats = compute_features(tables["steps"], tables["tensors"], tables["probes"])
        (out / "features.json").write_text(json.dumps(feats, default=_json_default, indent=1))
        self.rebuild_trials_table(records)
        self._cache.clear()
        return feats

    def rebuild_trials_table(self, records: list[dict]) -> pd.DataFrame:
        self.live_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for r in records:
            row = {k: r.get(k) for k in ("trial_id", "source", "status", "val_bpb", "training_seconds",
                                          "budget_cost", "peak_vram_gb", "num_steps", "tok_per_sec", "error")}
            row.update(r.get("config", {}))
            fpath = self.dyn_dir / trial_dir_name(r["trial_id"]) / "features.json"
            if fpath.exists():
                row.update(json.loads(fpath.read_text()))
            rows.append(row)
        df = pd.DataFrame(rows)
        df.to_parquet(self.live_dir / "trials.parquet", index=False)
        df.to_csv(self.live_dir / "trials.csv", index=False)
        (self.live_dir / "DATA_DICTIONARY.md").write_text(data_dictionary_markdown())
        return df

    # ---- reading (tools, sandbox, analysis) ---------------------------------------------------------

    def runs(self) -> list[str]:
        return [THIS] + sorted(self.reference_runs)

    def _live(self, run: str) -> Path:
        if run in (None, "", THIS):
            return self.live_dir
        if run not in self.reference_runs:
            raise KeyError(f"unknown run {run!r}; available: {self.runs()}")
        return self.reference_runs[run] / "live"

    def trials(self, run: str = THIS) -> pd.DataFrame:
        p = self._live(run) / "trials.parquet"
        df = pd.read_parquet(p) if p.exists() else pd.DataFrame()
        if not df.empty and "trial_id" in df:
            df = df.sort_values("trial_id").reset_index(drop=True)
        return df

    def all_trials(self) -> pd.DataFrame:
        """Trials of this run and all reference runs, with a 'run' column."""
        frames = []
        for run in self.runs():
            df = self.trials(run)
            if not df.empty:
                df.insert(0, "run", run)
                frames.append(df)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def table(self, name: str, trial_ids=None, run: str = THIS) -> pd.DataFrame:
        """steps | tensors | probes for the given trials (default: all trials of the run)."""
        assert name in ("steps", "tensors", "probes"), name
        base = self._live(run) / "dynamics"
        if trial_ids is None:
            dirs = sorted(base.glob("trial_*")) if base.exists() else []
        else:
            ids = [trial_ids] if isinstance(trial_ids, (int, np.integer)) else list(trial_ids)
            dirs = [base / trial_dir_name(t) for t in ids]
        frames = []
        for d in dirs:
            key = (run, name, d.name)
            if key not in self._cache:
                p = d / f"{name}.parquet"
                self._cache[key] = pd.read_parquet(p) if p.exists() else pd.DataFrame()
            if not self._cache[key].empty:
                frames.append(self._cache[key])
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def steps(self, trial_ids=None, run: str = THIS) -> pd.DataFrame:
        return self.table("steps", trial_ids, run)

    def tensors(self, trial_ids=None, run: str = THIS) -> pd.DataFrame:
        return self.table("tensors", trial_ids, run)

    def probes(self, trial_ids=None, run: str = THIS) -> pd.DataFrame:
        return self.table("probes", trial_ids, run)


def _read_jsonl(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    rows = []
    for line in path.read_text(errors="replace").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass                                   # a line cut short by a crash
    return pd.DataFrame(rows)


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if np.isnan(o) else float(o)
    return str(o)
