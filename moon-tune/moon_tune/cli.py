"""Command line: python -m moon_tune.cli <command> ...

  run          run one arm for one seed (resumes automatically)
  check-llm    check the LLM endpoint: reachable, model exists, tool calling works
  status       short status of a run
  feasibility  Stage 2 offline check on a finished run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="moon_tune")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run one arm for one seed")
    r.add_argument("--arm", required=True, choices=["cma_es", "agent_fixed", "agent_decide"])
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--hours", type=float, default=10.0, help="training-time budget (sum of training seconds)")
    r.add_argument("--warmup", type=int, default=10)
    r.add_argument("--fixed-every", type=int, default=3)
    r.add_argument("--max-trials", type=int)
    r.add_argument("--run-dir", type=Path, help="default data/runs/<arm>/seed_<seed>")
    r.add_argument("--reference-run", action="append", default=[], metavar="NAME=PATH",
                   help="give the agents read access to another run's live data (off by default: it gives the arm "
                        "extra free trials, so do not use it for the A/C/D comparison)")
    r.add_argument("--test-budget-seconds", type=int, help="TESTS ONLY: shorter trials")
    r.add_argument("--no-checkpoints", action="store_true")

    sub.add_parser("check-llm", help="test the LLM endpoint configured in .env")

    s = sub.add_parser("status")
    s.add_argument("run_dir", type=Path)

    f = sub.add_parser("feasibility")
    f.add_argument("run_dir", type=Path)
    f.add_argument("--early", type=float, default=0.3)
    f.add_argument("--pairs", type=int, default=40)
    f.add_argument("--no-llm", action="store_true")

    a = ap.parse_args(argv)
    if a.cmd == "run":
        from moon_tune.orchestrator import Orchestrator, RunConfig
        refs = {}
        for item in a.reference_run:
            name, _, path = item.partition("=")
            refs[name] = Path(path)
        cfg = RunConfig(arm=a.arm, seed=a.seed, hours=a.hours, warmup=a.warmup, fixed_every=a.fixed_every,
                        max_trials=a.max_trials, run_dir=a.run_dir, reference_runs=refs,
                        test_budget_s=a.test_budget_seconds, checkpoints=not a.no_checkpoints)
        print(json.dumps(Orchestrator(cfg).run(), indent=1))
        return 0
    if a.cmd == "check-llm":
        return check_llm()
    if a.cmd == "status":
        return status(a.run_dir)
    if a.cmd == "feasibility":
        from moon_tune import feasibility
        rep = feasibility.run(a.run_dir, early=a.early, pairs=a.pairs, use_llm=not a.no_llm)
        print((a.run_dir / "feasibility" / "report.md").read_text())
        return 0
    return 1


def check_llm() -> int:
    import time
    from openai import OpenAI
    from moon_tune.settings import llm_settings
    llm = llm_settings()
    print(f"provider {llm.provider}, endpoint {llm.base_url}, model {llm.model}")
    client = OpenAI(base_url=llm.base_url, api_key=llm.api_key, timeout=60)
    try:
        ids = [m.id for m in client.models.list().data]
    except Exception as e:
        print(f"FAIL 1/3: cannot list models: {type(e).__name__}: {e}")
        return 1
    if llm.model not in ids:
        similar = [i for i in ids if llm.model.split("/")[-1].split("-")[0].lower() in i.lower()]
        print(f"FAIL 2/3: model {llm.model!r} not offered. Similar: {similar}")
        return 1
    print("OK   1/3 endpoint reachable\nOK   2/3 model available")
    tool = {"type": "function", "function": {"name": "get_val_bpb", "description": "val_bpb of a trial",
            "parameters": {"type": "object", "properties": {"trial_id": {"type": "integer"}}, "required": ["trial_id"]}}}
    t0 = time.time()
    try:
        r = client.chat.completions.create(model=llm.model, messages=[{"role": "user", "content":
                                           "Use the tool to look up the val_bpb of trial 7."}],
                                           tools=[tool], tool_choice="auto", max_tokens=1024,
                                           temperature=llm.temperature, extra_body=llm.extra_body or None)
    except Exception as e:
        print(f"FAIL 3/3: tool-call request failed: {type(e).__name__}: {e}")
        return 1
    calls = r.choices[0].message.tool_calls or []
    if not calls or calls[0].function.name != "get_val_bpb":
        print(f"FAIL 3/3: the model did not call the tool. Answer: {r.choices[0].message.content!r:.300}")
        return 1
    print(f"OK   3/3 tool calling works ({time.time() - t0:.1f} s): {calls[0].function.arguments}")
    return 0


def status(run_dir: Path) -> int:
    from moon_tune.core.trials import TrialStore
    recs = TrialStore(run_dir / "trials.jsonl").load()
    if not recs:
        print("no trials yet")
        return 0
    ok = [r for r in recs if r["status"] == "ok"]
    used = sum(r.get("budget_cost") or 0 for r in recs) / 3600
    by_src = {}
    for r in recs:
        by_src[r["source"]] = by_src.get(r["source"], 0) + 1
    print(f"{len(recs)} trials ({len(ok)} ok), budget used {used:.2f} h, sources {by_src}")
    if ok:
        b = min(ok, key=lambda r: r["val_bpb"])
        print(f"best val_bpb {b['val_bpb']:.5f} at trial {b['trial_id']} ({b['source']})")
    last = recs[-1]
    print(f"last: trial {last['trial_id']} {last['source']} {last['status']} val_bpb={last['val_bpb']}")
    for f in ("DONE", "STOP"):
        if (run_dir / f).exists():
            print(f"{f} file present")
    return 0


if __name__ == "__main__":
    sys.exit(main())
