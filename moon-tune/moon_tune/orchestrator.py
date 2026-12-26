"""The Moon-Tune loop. One code path for all three arms, so they differ only in who picks configs.

  cma_es        Arm A: CMA-ES picks every config (baseline). No LLM.
  agent_fixed   Arm C: after the warm-up, the Analyst runs after every trial; on every 3rd trial the
                Strategist MUST propose the config (the other trials are CMA-ES's).
  agent_decide  Arm D: after the warm-up, the Analyst runs after every trial and the Strategist decides on
                EVERY trial whether CMA-ES's candidate or its own config is trained.

Per trial:  CMA-ES ask -> [Analyst studies trials so far] -> [Strategist decides] -> train (recorded)
            -> CMA-ES tell (with the config really trained) -> trials.jsonl -> live dataset -> notes snapshot

Resume: everything needed is in trials.jsonl (+ state.json for the agents). Restarting the same command
continues after the last finished trial; CMA-ES's state is rebuilt by ask/tell replay.
Stop: create the file STOP in the run folder; the current trial finishes first.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from moon_tune.agents.notes import Notes
from moon_tune.core.search_space import KARPATHY_STARTING_CONFIG, SearchSpaceBuilder, snap_to_power_of_2
from moon_tune.core.trainer import Trainer
from moon_tune.core.trials import TrialStore
from moon_tune.dynamics.store import LiveStore
from moon_tune.optim.cma import CMA
from moon_tune.settings import DATA_DIR, NANOCHAT_DIR, gpu_description, llm_settings, load_env, train_python

logger = logging.getLogger("moon_tune")
ARMS = {"cma_es": None, "agent_fixed": "fixed", "agent_decide": "decide"}


@dataclass
class RunConfig:
    arm: str
    seed: int = 0
    hours: float = 10.0
    warmup: int = 10                       # trials 0..warmup-1 are CMA-ES only (trial 0 = fixed baseline)
    fixed_every: int = 3                   # agent_fixed: Strategist turn every this many trials
    max_trials: int | None = None
    run_dir: Path | None = None
    reference_runs: dict[str, Path] = field(default_factory=dict)
    test_budget_s: int | None = None       # tests only: shorter trials (MOONTUNE_TIME_BUDGET)
    checkpoints: bool = True
    analyst_max_tools: int = 14
    strategist_max_tools: int = 10

    def resolved_run_dir(self) -> Path:
        return Path(self.run_dir) if self.run_dir else DATA_DIR / "runs" / self.arm / f"seed_{self.seed}"


class Orchestrator:
    def __init__(self, cfg: RunConfig):
        if cfg.arm not in ARMS:
            raise ValueError(f"arm must be one of {list(ARMS)}")
        self.cfg = cfg
        self.mode = ARMS[cfg.arm]
        self.run_dir = cfg.resolved_run_dir()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        _setup_logging(self.run_dir / "orchestrator.log")
        self.env = load_env()
        self.trials = TrialStore(self.run_dir / "trials.jsonl")
        self.store = LiveStore(self.run_dir, cfg.reference_runs)
        self.notes = Notes(self.run_dir)
        self.state_path = self.run_dir / "state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {
            "last_analyzed": -1, "analyst_summary": ""}
        extra_env = {"MOONTUNE_CHECKPOINTS": "1" if cfg.checkpoints else "0"}
        if cfg.test_budget_s:
            extra_env["MOONTUNE_TIME_BUDGET"] = str(cfg.test_budget_s)
        job, timeout = f"{cfg.arm}_seed{cfg.seed}", 1800 if not cfg.test_budget_s else 900
        mode = self.env.get("TRAINER", "local").strip().lower()
        if mode == "queue":
            # The NanoChat PC pulls trials over SSH (moon_tune/core/jobqueue.py); agents and all data stay here.
            from moon_tune.core.jobqueue import QueueTrainer
            self.trainer = QueueTrainer(job, extra_env, timeout)
            worker = self.trainer.info()
            if worker:
                logger.info("pull worker %s: %s, last seen %s s ago", worker.get("hostname"), worker.get("gpu"),
                            worker.get("age_s"))
            else:
                logger.warning("no pull worker has connected yet: the first trial waits until one does")
            if not self.env.get("MOON_TUNE_GPU"):
                self.env["MOON_TUNE_GPU"] = worker.get("gpu") or "unknown GPU"   # the agents see the WORKER's GPU
        elif mode == "remote":
            # Training on the NanoChat PC over SSH; agents and all data stay here (moon_tune/core/remote.py).
            from moon_tune.core.remote import RemoteTrainer
            self.trainer = RemoteTrainer.from_env(self.env, job, extra_env, timeout)
            worker = self.trainer.info()                     # fails early: unreachable, or different code
            logger.info("training on %s: %s, %.0f GB free", self.trainer.host, worker.get("gpu"),
                        worker.get("free_disk_gb") or 0)
            if not self.env.get("MOON_TUNE_GPU"):
                self.env["MOON_TUNE_GPU"] = worker.get("gpu") or "unknown GPU"   # the agents see the WORKER's GPU
        else:
            self.trainer = Trainer(NANOCHAT_DIR, train_python(self.env), job, extra_env, timeout_s=timeout)
        self.space = SearchSpaceBuilder(NANOCHAT_DIR / "train.py").build_configspace()
        self.cma = CMA(self.space, cfg.seed)
        self.llm = llm_settings(self.env) if self.mode else None
        self._write_run_info()

    # ---- main loop --------------------------------------------------------------------------------

    def run(self) -> dict:
        try:
            return self._run()
        finally:
            if hasattr(self.trainer, "close"):
                self.trainer.close()                       # remote: wait for checkpoint downloads

    def _run(self) -> dict:
        cfg = self.cfg
        records = self.trials.load()
        if records:
            self.cma.replay([(r["config"], r.get("val_bpb")) for r in records])
            self._ingest_missing(records)
            logger.info("resumed %s seed %d: %d trials done", cfg.arm, cfg.seed, len(records))
        analyst = strategist = None
        if self.mode:
            from moon_tune.agents.roles import Analyst, Strategist
            gpu = gpu_description(self.env)
            analyst = Analyst(self.llm, self.store, self.notes, self.cma.state, gpu, cfg.analyst_max_tools)
            strategist = Strategist(self.llm, self.store, self.notes, self.cma.state, gpu, self.space,
                                    self.mode, cfg.strategist_max_tools)

        if not records:
            baseline = snap_to_power_of_2(dict(KARPATHY_STARTING_CONFIG))
            rec = self._train(0, {"source": "baseline", "config": baseline}, candidate=None)
            self.cma.seed_baseline(baseline, rec["val_bpb"])
            records = self._finish_trial(rec)

        while True:
            if (self.run_dir / "STOP").exists():
                logger.info("STOP file found: stopping before trial %d", len(records))
                return self._summary(records, "stopped")
            used = sum(r.get("budget_cost") or 0 for r in records)
            if used >= cfg.hours * 3600:
                (self.run_dir / "DONE").write_text(time.ctime() + "\n")
                logger.info("training budget used up (%.2f h): done", used / 3600)
                return self._summary(records, "done")
            trial_id = len(records)
            if cfg.max_trials is not None and trial_id >= cfg.max_trials:
                return self._summary(records, "max_trials")

            candidate = self.cma.ask()
            decision = {"source": "cma", "config": candidate}
            agents = {}
            if self.mode and trial_id >= cfg.warmup:
                agents["analyst"] = self._run_analyst(analyst, trial_id, records)
                if self.mode == "decide" or (trial_id - cfg.warmup) % cfg.fixed_every == 0:
                    log = self.run_dir / "agent_logs" / f"trial_{trial_id:04d}_strategist.json"
                    res, dec = strategist.run(candidate, trial_id, cfg.hours, self.state.get("analyst_summary", ""), log)
                    agents["strategist"] = _session_info(res, log)
                    if dec is None:
                        logger.warning("strategist failed (%s): training CMA-ES's candidate as cma_fallback", res.error)
                        decision = {"source": "cma_fallback", "config": candidate, "reason": res.error or "no decision"}
                    else:
                        decision = dec
            rec = self._train(trial_id, decision, candidate, agents)
            self.cma.tell(rec["config"], rec["val_bpb"])
            records = self._finish_trial(rec)

    # ---- pieces -----------------------------------------------------------------------------------

    def _run_analyst(self, analyst, trial_id: int, records: list[dict]) -> dict:
        new_ids = [r["trial_id"] for r in records if r["trial_id"] > self.state["last_analyzed"]]
        if not new_ids:
            return {"skipped": "nothing new"}
        log = self.run_dir / "agent_logs" / f"trial_{trial_id:04d}_analyst.json"
        res = analyst.run(new_ids, trial_id, self.cfg.hours, log, self.state.get("analyst_summary", ""))
        if res.final_args and res.final_args.get("summary"):
            self.state["analyst_summary"] = res.final_args["summary"].strip()
            self.state["last_analyzed"] = max(new_ids)
            self._save_state()
        else:
            logger.warning("analyst session ended without a summary (%s); continuing", res.error)
        return _session_info(res, log)

    def _train(self, trial_id: int, decision: dict, candidate: dict | None, agents: dict | None = None) -> dict:
        config = snap_to_power_of_2(dict(decision["config"]))
        raw = self.store.raw_trial_dir(trial_id)
        raw.mkdir(parents=True, exist_ok=True)
        logger.info("trial %d [%s] %s", trial_id, decision["source"], json.dumps(config))
        result = self.trainer.run(config, raw, raw / "train.log")
        meta = _read_json(raw / "meta.json")
        rec = {
            "trial_id": trial_id, "arm": self.cfg.arm, "seed": self.cfg.seed, "source": decision["source"],
            "config": config, "cma_candidate": candidate,
            "requested_config": decision.get("requested_config"), "adjustments": decision.get("adjustments"),
            "reason": decision.get("reason"), "expected": decision.get("expected"),
            "status": result.status, "val_bpb": result.val_bpb, "training_seconds": result.training_seconds,
            "wall_seconds": result.wall_seconds, "budget_cost": round(result.budget_cost, 2),
            "peak_vram_gb": result.peak_vram_gb, "num_steps": result.num_steps, "tok_per_sec": result.tok_per_sec,
            "error": result.error, "machine": result.machine,
            "recorder": {k: meta.get(k) for k in ("status", "recorded_steps", "recorder_overhead_s",
                                                   "recorder_overhead_by_part_s")},
            "agents": agents or {}, "llm": self.llm.label if self.llm else None, "timestamp": time.time(),
        }
        logger.info("trial %d -> %s val_bpb=%s (%.0f s, budget %.0f s)", trial_id, result.status, result.val_bpb,
                    result.wall_seconds, result.budget_cost)
        return rec

    def _finish_trial(self, rec: dict) -> list[dict]:
        self.trials.append(rec)
        records = self.trials.load()
        try:
            self.store.ingest(rec["trial_id"], records)
        except Exception:
            logger.exception("ingest of trial %d failed (raw data kept in raw/)", rec["trial_id"])
            self.store.rebuild_trials_table(records)
        self.notes.snapshot(rec["trial_id"])
        return records

    def _ingest_missing(self, records: list[dict]) -> None:
        for r in records:
            if not (self.store.dyn_dir / f"trial_{r['trial_id']:04d}" / "features.json").exists():
                try:
                    self.store.ingest(r["trial_id"], records)
                except Exception:
                    logger.exception("could not ingest trial %d", r["trial_id"])
        self.store.rebuild_trials_table(records)

    def _summary(self, records: list[dict], why: str) -> dict:
        ok = [r for r in records if r["status"] == "ok"]
        best = min(ok, key=lambda r: r["val_bpb"]) if ok else None
        s = {"arm": self.cfg.arm, "seed": self.cfg.seed, "ended": why, "trials": len(records),
             "best_val_bpb": best["val_bpb"] if best else None, "best_trial": best["trial_id"] if best else None,
             "budget_used_h": round(sum(r.get("budget_cost") or 0 for r in records) / 3600, 3)}
        logger.info("summary: %s", s)
        return s

    def _save_state(self) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1))
        tmp.replace(self.state_path)

    def _write_run_info(self) -> None:
        info = {"arm": self.cfg.arm, "seed": self.cfg.seed, "hours": self.cfg.hours, "warmup": self.cfg.warmup,
                "fixed_every": self.cfg.fixed_every, "llm": self.llm.label if self.llm else None,
                "reference_runs": {k: str(v) for k, v in self.cfg.reference_runs.items()},
                "test_budget_s": self.cfg.test_budget_s, "checkpoints": self.cfg.checkpoints,
                "train_python": self.trainer.python, "search_space": {hp.name: str(hp) for hp in self.space.values()}}
        p = self.run_dir / "run_info.json"
        if p.exists():
            old = json.loads(p.read_text())
            changed = {k: (old.get(k), v) for k, v in info.items() if k in ("arm", "seed", "llm", "search_space", "warmup",
                                                                            "fixed_every") and old.get(k) != v}
            if changed:
                raise RuntimeError(f"run folder {self.run_dir} was started with different settings: {changed}. "
                                   f"Use a new run folder.")
        p.write_text(json.dumps(info, indent=1))


def _session_info(res, log: Path) -> dict:
    return {"log": log.name, "error": res.error, "final": res.final_name, "n_tool_calls": res.n_tool_calls,
            "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens, "seconds": res.seconds}


def _read_json(p: Path) -> dict:
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def _setup_logging(path: Path) -> None:
    root = logging.getLogger()
    if any(isinstance(h, logging.FileHandler) and h.baseFilename == str(path) for h in root.handlers):
        return
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    for h in (logging.FileHandler(path), logging.StreamHandler()):
        h.setFormatter(fmt)
        root.addHandler(h)
    for noisy in ("httpx", "openai", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
