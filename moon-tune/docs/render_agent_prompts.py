"""Writes docs/AGENT_PROMPTS.md: the exact prompts and tool definitions the agents get, rendered from the code.

    .venv/bin/python docs/render_agent_prompts.py [run_dir]      (default: the newest data/preflight run)
"""
import json
import sys
from pathlib import Path

from moon_tune.agents import prompts
from moon_tune.agents.notes import Notes
from moon_tune.agents.tools import Toolbox
from moon_tune.core.search_space import SearchSpaceBuilder
from moon_tune.dynamics.store import LiveStore
from moon_tune.optim.cma import CMA
from moon_tune.settings import DATA_DIR, NANOCHAT_DIR

run = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted((DATA_DIR / "preflight").glob("preflight_*"))[-1]
store, notes = LiveStore(run), Notes(run)
space = SearchSpaceBuilder(NANOCHAT_DIR / "train.py").build_configspace()
cma = CMA(space, 0)
records = [json.loads(l) for l in (run / "trials.jsonl").read_text().splitlines()]
cma.replay([(r["config"], r.get("val_bpb")) for r in records])
df = store.trials()
gpu = "NVIDIA GeForce RTX 5090 (32 GB)"
tb = Toolbox(store, notes, cma.state, author="analyst")
nxt = len(records)
cand = cma.ask()
notes_text = tb.t_read_notes("both")

fence = "~~~~"
out = [
    "# What the agents get: system prompts, briefs and tools",
    "",
    "Rendered from the code by `docs/render_agent_prompts.py` (do not edit by hand; run it again after a prompt",
    "change). Source: `moon_tune/agents/prompts.py`, `roles.py`, `tools.py`. Every session = the system prompt",
    "(fixed for the whole run) + one user message, the **brief** (rebuilt from the live data before every session).",
    "The agent then calls tools in a loop until it calls its final tool (Analyst: at most 14 calls, Strategist: 10).",
    "",
    f"The example briefs use the data of `{run.relative_to(DATA_DIR.parent)}` ({len(records)} trial(s)); in a real",
    "run the tables hold up to 15 recent and the 5 best trials, and the notes are whatever the agents wrote.",
    "",
    "## 1. Analyst: system prompt", "", fence, prompts.analyst_system(gpu), fence, "",
    "## 2. Analyst: brief (example)", "", fence,
    prompts.analyst_brief(df, [r["trial_id"] for r in records], notes_text, nxt, 10.0), fence, "",
    "## 3. Strategist: system prompt, Arm D (agent_decide)", "", fence,
    prompts.strategist_system(gpu, "decide", prompts.space_text(space)), fence, "",
    "## 4. Strategist: what differs in Arm C (agent_fixed)", "",
    "Only the YOUR JOB paragraph (the agent must propose a config):", "", fence,
    prompts.strategist_system(gpu, "fixed", "").split("YOUR JOB", 1)[1].split("Use the Analyst", 1)[0].strip(),
    fence, "",
    "## 5. Strategist: brief (example, Arm D)", "", fence,
    prompts.strategist_brief(df, nxt, 10.0, cand, cma.state(), "(the Analyst's summary of the last session)",
                             notes_text, "decide"), fence, "",
    "## 6. Tools (function definitions sent with every request)", "",
    "Both agents get these 11 tools. The Analyst also gets `finish_analysis(summary)`, the Strategist",
    "`submit(decision, config, reason, expected)`.", "",
]
for s in tb.schemas():
    f = s["function"]
    params = ", ".join(f["parameters"]["properties"]) or "-"
    out += [f"**`{f['name']}`**({params}): {f['description']}", ""]
(Path(__file__).parent / "AGENT_PROMPTS.md").write_text("\n".join(out))
print("wrote docs/AGENT_PROMPTS.md")
