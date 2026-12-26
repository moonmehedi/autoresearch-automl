"""The two LLM agents.

ANALYST    runs after every trial (from the end of the warm-up on). Studies the live dynamics with tools and
           its own code, keeps notes/findings.md and notes/scratchpad.md up to date, ends with a summary.
STRATEGIST runs on decision turns. Arm agent_fixed: every 3rd trial, must propose a config.
           Arm agent_decide: every trial, decides 'cma' (train CMA-ES's candidate) or 'llm' (its own config).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ConfigSpace.hyperparameters import (CategoricalHyperparameter, UniformFloatHyperparameter,
                                         UniformIntegerHyperparameter)

from moon_tune.agents import prompts
from moon_tune.agents.llm import AgentSession, SessionResult
from moon_tune.agents.notes import Notes
from moon_tune.agents.tools import Toolbox
from moon_tune.agents.tools import _schema as _schema_final
from moon_tune.core.search_space import snap_to_power_of_2
from moon_tune.dynamics.store import LiveStore
from moon_tune.settings import LLMSettings


class Analyst:
    def __init__(self, llm: LLMSettings, store: LiveStore, notes: Notes, cma_state, gpu_line: str,
                 max_tool_calls: int = 14):
        self.llm, self.store, self.notes = llm, store, notes
        self.toolbox = Toolbox(store, notes, cma_state, author="analyst")
        self.system = prompts.analyst_system(gpu_line)
        self.max_tool_calls = max_tool_calls

    MIN_SUMMARY_CHARS = 300

    def run(self, new_ids: list[int], next_trial: int, budget_h: float, log_path: Path,
            prev_summary: str = "") -> SessionResult:
        df = self.store.trials()
        brief = prompts.analyst_brief(df, new_ids, self.toolbox.t_read_notes("both"), next_trial, budget_h,
                                      prev_summary)
        final = _schema_final("finish_analysis", "End the session with a summary for the Strategist (as long as needed). "
                              "It replaces your previous summary, so it must be complete.",
                              {"summary": {"type": "string"}}, ["summary"])
        findings = self.notes.path("findings")
        before = findings.read_text()

        def check(args):                     # M23: no placeholder summaries; findings.md is the Analyst's memory
            s = (args.get("summary") or "").strip()
            if len(s) < self.MIN_SUMMARY_CHARS:
                return (f"summary has {len(s)} characters: write the complete summary (what is known with evidence, "
                        f"what is uncertain, what to try or avoid next).")
            if findings.read_text() == before:
                return "notes/findings.md was not updated in this session: call write_notes(file='findings') first."
            return None

        session = AgentSession(self.llm, self.system, self.toolbox.schemas() + [final], self.toolbox.call,
                               {"finish_analysis": check}, self.max_tool_calls, log_path,
                               forced_extra=("write_notes",))
        return session.run(brief)            # code + output of every run_python call are in the log


class Strategist:
    def __init__(self, llm: LLMSettings, store: LiveStore, notes: Notes, cma_state, gpu_line: str, space,
                 mode: str, max_tool_calls: int = 10):
        assert mode in ("fixed", "decide")
        self.llm, self.store, self.notes, self.space, self.mode = llm, store, notes, space, mode
        self.cma_state = cma_state
        self.toolbox = Toolbox(store, notes, cma_state, author="strategist")
        self.system = prompts.strategist_system(gpu_line, mode, prompts.space_text(space))
        self.max_tool_calls = max_tool_calls

    def run(self, cma_candidate: dict, next_trial: int, budget_h: float, analyst_summary: str,
            log_path: Path) -> tuple[SessionResult, dict | None]:
        """Returns (session result, decision). decision = {'source': 'cma'|'llm', 'config', 'reason', ...}."""
        df = self.store.trials()
        brief = prompts.strategist_brief(df, next_trial, budget_h, cma_candidate, self.cma_state(),
                                         analyst_summary, self.toolbox.t_read_notes("both"), self.mode)
        choices = ["cma", "llm"] if self.mode == "decide" else ["llm"]
        final = _schema_final(
            "submit", "Your decision for this trial. Exactly one call ends the session.",
            {"decision": {"type": "string", "enum": choices},
             "config": {"type": "object", "description": "decision='llm': hyperparameter name -> value"},
             "reason": {"type": "string", "description": "why, citing evidence (trials, findings), max 80 words"},
             "expected": {"type": "string", "description": "what you expect this trial to show"}},
            ["decision", "reason"])
        prepared: dict[str, Any] = {}

        def check(args):
            d = args.get("decision")
            if d not in choices:
                return f"decision must be one of {choices}."
            if d == "cma":
                prepared.clear()
                prepared.update({"source": "cma", "config": dict(cma_candidate)})
                return None
            cfg = args.get("config")
            if not isinstance(cfg, dict) or not cfg:
                return "decision='llm' needs a config object."
            final_cfg, notes = finalize_config(cfg, cma_candidate, self.space)
            prepared.clear()
            prepared.update({"source": "llm", "config": final_cfg, "requested_config": cfg, "adjustments": notes})
            return None

        session = AgentSession(self.llm, self.system, self.toolbox.schemas() + [final], self.toolbox.call,
                               {"submit": check}, self.max_tool_calls, log_path)
        res = session.run(brief)
        if res.final_name != "submit" or not prepared:
            return res, None
        decision = dict(prepared)
        decision.update({"reason": res.final_args.get("reason", ""), "expected": res.final_args.get("expected", "")})
        return res, decision


def finalize_config(cfg: dict, fallback: dict, space) -> tuple[dict, list[str]]:
    """Fill missing HPs from CMA-ES's candidate, clip to bounds, snap powers of two. Returns (config, notes)."""
    notes = []
    out = {}
    for hp in space.values():
        name = hp.name
        if name not in cfg:
            out[name] = fallback[name]
            notes.append(f"{name} missing -> CMA value {fallback[name]}")
            continue
        v = cfg[name]
        if isinstance(hp, CategoricalHyperparameter):
            if v not in hp.choices:
                notes.append(f"{name}={v!r} not allowed -> CMA value {fallback[name]!r}")
                v = fallback[name]
        elif isinstance(hp, (UniformIntegerHyperparameter, UniformFloatHyperparameter)):
            try:
                v = float(v)
            except (TypeError, ValueError):
                notes.append(f"{name}={v!r} not a number -> CMA value {fallback[name]}")
                v = fallback[name]
            clipped = min(max(v, hp.lower), hp.upper)
            if clipped != v:
                notes.append(f"{name} {v} clipped to {clipped}")
            v = int(round(clipped)) if isinstance(hp, UniformIntegerHyperparameter) else float(clipped)
        out[name] = v
    unknown = [k for k in cfg if k not in out]
    if unknown:
        notes.append(f"ignored unknown keys {unknown}")
    snapped = snap_to_power_of_2(out)
    for k in out:
        if snapped[k] != out[k]:
            notes.append(f"{k} {out[k]} -> {snapped[k]} (power of two / batch rule)")
    return snapped, notes

