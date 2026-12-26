"""End-to-end loop of all three arms with a fake trainer and a scripted fake LLM (no GPU, no API calls)."""

import json
import math
import shutil
import types
from pathlib import Path

import pytest

from moon_tune import orchestrator as orch
from moon_tune.agents.llm import AgentSession
from moon_tune.core.trainer import TrialResult

FIXTURE = Path(__file__).parent / "fixtures" / "smoke_trial"


def fake_train(self, config, dyn_dir, log_path):
    """Copy a real recorded trial's dynamics; val_bpb is a smooth function of the config."""
    for f in FIXTURE.glob("*"):
        if f.is_file():
            shutil.copy(f, dyn_dir / f.name)
    log_path.write_text("fake\n")
    if config["DEVICE_BATCH_SIZE"] >= 64 and config["DEPTH"] >= 16:
        return TrialResult(status="oom", wall_seconds=30.0, error="GPU out-of-memory")
    v = 1.15 + 0.05 * abs(math.log(config["MATRIX_LR"] / 0.04)) + 0.002 * abs(config["DEPTH"] - 10)
    return TrialResult(status="ok", val_bpb=round(v, 5), training_seconds=300.0, wall_seconds=380.0,
                       peak_vram_gb=19.0, num_steps=500, tok_per_sec=4e5)


class FakeLLM:
    """Plays the Analyst and the Strategist with a fixed script; records what it was shown."""

    def __init__(self, strategist_answers):
        self.answers = list(strategist_answers)
        self.briefs = []
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))

    def create(self, model, messages, tools, tool_choice, **kw):
        role = "analyst" if "You are the ANALYST" in messages[0]["content"] else "strategist"
        n_assistant = sum(1 for m in messages if m["role"] == "assistant")
        if n_assistant == 0:
            self.briefs.append((role, messages[1]["content"]))
            if role == "strategist":                         # one scripted answer per session
                self.current = self.answers.pop(0) if self.answers else {"decision": "cma", "reason": "default"}
        names = {t["function"]["name"] for t in tools}
        if role == "analyst":
            script = [("get_run_overview", {}),
                      ("run_python", {"code": "print(len(trials), trials['val_bpb'].min())\n"
                                              "print(steps(int(trials.trial_id.iloc[-1]))['smooth_loss'].iloc[-1])"}),
                      ("write_notes", {"file": "findings", "mode": "append",
                                       "text": f"- fake finding after {len(messages)} messages"}),
                      ("finish_analysis", {"summary": "MATRIX_LR near 0.04 looks best (fake). " + "evidence line. " * 25})]
        else:
            ans = self.current
            script = [("query_trials", {"sort_by": "val_bpb", "limit": 3})]
            if ans.get("bad_first"):
                script.append(("submit", {"decision": "llm", "reason": "missing config"}))
            script.append(("submit", ans))
        step = min(n_assistant, len(script) - 1)
        name, args = script[step]
        if name not in names:                                 # forced-final turn: only final tools offered
            name, args = script[-1]
        args = {k: v for k, v in args.items() if k != "bad_first"}
        call = types.SimpleNamespace(id=f"c{len(messages)}", function=types.SimpleNamespace(name=name, arguments=json.dumps(args)))
        msg = types.SimpleNamespace(content="", tool_calls=[call], model_extra={})
        usage = types.SimpleNamespace(model_dump=lambda: {"prompt_tokens": 100, "completion_tokens": 10})
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason="tool_calls")], usage=usage)


TEST_ENV = {"LLM_PROVIDER": "vllm", "VLLM_BASE_URL": "http://test.invalid/v1", "VLLM_API_KEY": "test",
            "VLLM_MODEL": "test-model", "TRAINER": "local"}


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setattr(orch.Trainer, "run", fake_train)
    # Independent of this machine's .env: no LLM key needed, and never the remote/queue trainer.
    monkeypatch.setattr(orch, "load_env", lambda *a, **k: dict(TEST_ENV))


def run_arm(tmp_path, monkeypatch, arm, answers=(), max_trials=8, warmup=4):
    fake = FakeLLM(answers)
    monkeypatch.setattr(AgentSession, "client", property(lambda self: fake))
    cfg = orch.RunConfig(arm=arm, seed=0, hours=10, warmup=warmup, fixed_every=2, max_trials=max_trials,
                         run_dir=tmp_path / arm)
    summary = orch.Orchestrator(cfg).run()
    recs = [json.loads(l) for l in (tmp_path / arm / "trials.jsonl").read_text().splitlines()]
    return summary, recs, fake


@pytest.mark.skipif(not FIXTURE.exists(), reason="fixture missing")
def test_cma_arm(tmp_path, monkeypatch, env):
    summary, recs, fake = run_arm(tmp_path, monkeypatch, "cma_es")
    assert [r["source"] for r in recs] == ["baseline"] + ["cma"] * 7
    assert not fake.briefs                                     # no LLM in arm A
    live = tmp_path / "cma_es" / "live"
    assert (live / "trials.parquet").exists() and (live / "dynamics" / "trial_0007" / "steps.parquet").exists()
    assert (tmp_path / "cma_es" / "notes" / "history" / "trial_0007_findings.md").exists()


@pytest.mark.skipif(not FIXTURE.exists(), reason="fixture missing")
def test_fixed_arm(tmp_path, monkeypatch, env):
    llm_cfg = {"decision": "llm", "config": {"MATRIX_LR": 0.04, "DEPTH": 10}, "reason": "near best", "bad_first": True}
    summary, recs, fake = run_arm(tmp_path, monkeypatch, "agent_fixed", answers=[llm_cfg, llm_cfg])
    sources = [r["source"] for r in recs]
    assert sources[:4] == ["baseline", "cma", "cma", "cma"]   # warm-up
    assert sources[4] == "llm" and sources[5] == "cma" and sources[6] == "llm"   # every 2nd after warm-up
    r4 = recs[4]
    assert r4["config"]["MATRIX_LR"] == 0.04 and r4["config"]["DEPTH"] == 10
    assert any("missing" in a for a in r4["adjustments"])     # unspecified HPs came from CMA-ES
    assert r4["agents"]["analyst"]["final"] == "finish_analysis"
    first_analyst = next(b for role, b in fake.briefs if role == "analyst")
    assert "NEW SINCE YOUR LAST SESSION: trials 0, 1, 2, 3" in first_analyst
    tool_out = json.loads((tmp_path / "agent_fixed" / "agent_logs" / "trial_0004_analyst.json").read_text())
    py = [m for m in tool_out["messages"] if m["role"] == "tool" and "[exit" in m["content"]]
    assert py and "[exit 0" in py[0]["content"], py              # run_python really ran in the sandbox
    assert "fake finding" in (tmp_path / "agent_fixed" / "notes" / "findings.md").read_text()
    strat_brief = next(b for role, b in fake.briefs if role == "strategist")
    assert "CMA-ES'S CANDIDATE" in strat_brief and "MATRIX_LR near 0.04" in strat_brief


@pytest.mark.skipif(not FIXTURE.exists(), reason="fixture missing")
def test_decide_arm_and_resume(tmp_path, monkeypatch, env):
    answers = [{"decision": "cma", "reason": "explore"}, {"decision": "llm", "config": {"MATRIX_LR": 0.05},
               "reason": "r"}]
    summary, recs, fake = run_arm(tmp_path, monkeypatch, "agent_decide", answers=answers, max_trials=7)
    assert [r["source"] for r in recs][4:] == ["cma", "llm", "cma"]
    # resume: a new orchestrator on the same folder continues at trial 7 with CMA-ES state rebuilt
    summary2, recs2, _ = run_arm(tmp_path, monkeypatch, "agent_decide", answers=[], max_trials=9)
    assert [r["trial_id"] for r in recs2] == list(range(9))
    state = json.loads((tmp_path / "agent_decide" / "state.json").read_text())
    assert state["last_analyzed"] == 7


@pytest.mark.skipif(not FIXTURE.exists(), reason="fixture missing")
def test_strategist_failure_falls_back_visibly(tmp_path, monkeypatch, env):
    def broken(*a, **k):
        raise RuntimeError("API down")
    fake = FakeLLM([])
    fake.chat.completions.create = broken
    monkeypatch.setattr(AgentSession, "client", property(lambda self: fake))
    cfg = orch.RunConfig(arm="agent_decide", seed=0, warmup=2, max_trials=4, run_dir=tmp_path / "d")
    orch.Orchestrator(cfg).run()
    recs = [json.loads(l) for l in (tmp_path / "d" / "trials.jsonl").read_text().splitlines()]
    assert [r["source"] for r in recs] == ["baseline", "cma", "cma_fallback", "cma_fallback"]
    assert recs[2]["config"] == {k: v for k, v in recs[2]["config"].items()}
    assert "API down" in recs[2]["agents"]["strategist"]["error"]
