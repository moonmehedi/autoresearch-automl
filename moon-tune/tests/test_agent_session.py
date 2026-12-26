"""M23: a session that hits its tool limit is told so, and the Analyst's final call is validated."""
import json
from types import SimpleNamespace as NS

from moon_tune.agents.llm import AgentSession
from moon_tune.settings import LLMSettings


class ScriptedClient:
    """Plays a fixed list of (tool_name, args) replies and records what it was sent."""
    def __init__(self, script):
        self.script, self.seen = list(script), []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kw):
        self.seen.append(kw)
        name, args = self.script.pop(0)
        call = NS(id=f"c{len(self.seen)}", function=NS(name=name, arguments=json.dumps(args)))
        msg = NS(content="", tool_calls=[call], model_extra={})
        return NS(choices=[NS(message=msg, finish_reason="tool_calls")], usage=None)


def _tool(name):
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": {}}}}


def test_forced_finish_is_announced_and_short_summary_rejected(tmp_path):
    notes = {"findings": "# old"}
    def dispatch(name, args):
        if name == "write_notes":
            notes["findings"] = args["text"]
        return "ok"
    def check(args):
        if len(args.get("summary", "")) < 300:
            return "summary too short."
        return None if notes["findings"] != "# old" else "findings.md not updated."
    script = [("look", {})] * 3 + [("finish_analysis", {"summary": "placeholder"}),
                                   ("write_notes", {"text": "pattern X, evidence trials 1-3"}),
                                   ("finish_analysis", {"summary": "full " * 80})]
    client = ScriptedClient(script)
    llm = LLMSettings(provider="vllm", model="m", base_url="http://x", api_key="k")
    s = AgentSession(llm, "sys", [_tool("look"), _tool("write_notes"), _tool("finish_analysis")], dispatch,
                     {"finish_analysis": check}, 3, tmp_path / "log.json", client=client, forced_extra=("write_notes",))
    res = s.run("brief")
    assert res.final_name == "finish_analysis" and res.final_args["summary"].startswith("full")
    forced_msgs = [m for m in client.seen[3]["messages"] if m["role"] == "user" and "used all 3 tool calls" in m["content"]]
    assert forced_msgs, "the model must be told that its tool budget is used up"
    assert {t["function"]["name"] for t in client.seen[3]["tools"]} == {"finish_analysis", "write_notes"}
    assert any("left in this session" in str(m.get("content")) for m in client.seen[3]["messages"] if m["role"] == "tool")
