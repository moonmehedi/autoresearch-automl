"""One agent session: system prompt + brief -> tool calls -> exactly one final tool call.

Works with any OpenAI-compatible endpoint (Groq or the vLLM server on PC-2). The full transcript (every
message, tool call, tool result, reasoning text, token counts and latency) is written to a JSON log.
"""

from __future__ import annotations

import json
import logging
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from moon_tune.settings import LLMSettings

logger = logging.getLogger(__name__)


@dataclass
class SessionResult:
    final_name: str | None = None
    final_args: dict | None = None
    error: str | None = None
    n_tool_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    transcript: list = field(default_factory=list)


class AgentSession:
    def __init__(self, llm: LLMSettings, system: str, tools: list[dict], dispatch: Callable[[str, dict], str],
                 final_tools: dict[str, Callable[[dict], str | None]], max_tool_calls: int, log_path: Path,
                 client=None, forced_extra: tuple[str, ...] = ()):
        """final_tools: name -> validator(args) returning None if valid, else an error message for the model."""
        self.llm = llm
        self.system = system
        self.tools = tools
        self.dispatch = dispatch
        self.final_tools = final_tools
        self.max_tool_calls = max_tool_calls
        self.forced_extra = tuple(forced_extra)
        self.log_path = Path(log_path)
        self._client = client

    @property
    def client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(base_url=self.llm.base_url, api_key=self.llm.api_key,
                                  timeout=self.llm.timeout_s, max_retries=0)
        return self._client

    def run(self, brief: str) -> SessionResult:
        res = SessionResult()
        t_start = time.time()
        messages = [{"role": "system", "content": self.system}, {"role": "user", "content": brief}]
        res.transcript = messages
        nudges = 0
        told_forced = False
        try:
            while True:
                forced = res.n_tool_calls >= self.max_tool_calls
                if res.n_tool_calls > self.max_tool_calls + 8:
                    res.error = "tool-call limit exceeded without an accepted final call"
                    break
                if forced and not told_forced:
                    told_forced = True                      # M23: a silent forced call produced "placeholder" summaries
                    finals = " or ".join(self.final_tools)
                    extra = (" You may still call " + ", ".join(self.forced_extra) + " first if needed."
                             if self.forced_extra else "")
                    messages.append({"role": "user", "content": f"You have used all {self.max_tool_calls} tool calls of "
                                     f"this session. No more analysis now.{extra} Then call {finals} with your COMPLETE "
                                     f"result: it is all that the next step receives, so write it out in full."})
                if forced:
                    allowed = set(self.final_tools) | set(self.forced_extra)
                    tools = [t for t in self.tools if t["function"]["name"] in allowed]
                    choice = ({"type": "function", "function": {"name": next(iter(self.final_tools))}}
                              if len(allowed) == 1 else "required")
                else:
                    tools, choice = self.tools, "auto"
                msg, usage, meta = self._complete(messages, tools, choice)
                res.prompt_tokens += usage.get("prompt_tokens", 0)
                res.completion_tokens += usage.get("completion_tokens", 0)
                calls = msg.get("tool_calls") or []
                messages.append({k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")})
                if meta:
                    messages[-1]["_meta"] = meta                   # reasoning + latency, stripped before sending
                if not calls:
                    nudges += 1
                    if nudges > 3:
                        res.error = "model kept answering without calling a tool"
                        break
                    finals = " or ".join(self.final_tools)
                    messages.append({"role": "user", "content": f"Please continue by calling a tool. When you "
                                     f"are done, call {finals}. Plain-text answers are not read."})
                    continue
                done = False
                for call in calls:
                    name = call["function"]["name"]
                    try:
                        args = json.loads(call["function"].get("arguments") or "{}")
                        if not isinstance(args, dict):
                            raise ValueError("arguments must be a JSON object")
                    except (json.JSONDecodeError, ValueError) as e:
                        messages.append(_tool_msg(call, f"ERROR: could not parse arguments as JSON ({e}). Try again."))
                        continue
                    if name in self.final_tools:
                        problem = self.final_tools[name](args)
                        if problem:
                            messages.append(_tool_msg(call, f"NOT ACCEPTED: {problem} Fix it and call {name} again."))
                            res.n_tool_calls += 1
                            if res.n_tool_calls > self.max_tool_calls + 4:
                                res.error = f"final call {name} rejected too often: {problem}"
                                done = True
                            continue
                        res.final_name, res.final_args = name, args
                        messages.append(_tool_msg(call, "accepted"))
                        done = True
                        break
                    t0 = time.time()
                    out = self.dispatch(name, args)
                    res.n_tool_calls += 1
                    left = self.max_tool_calls - res.n_tool_calls
                    if 0 <= left <= 3:
                        out = f"{out}\n[{left} tool call(s) left in this session; then you must finish]"
                    m = _tool_msg(call, out)
                    m["_meta"] = {"seconds": round(time.time() - t0, 2)}
                    messages.append(m)
                for call in calls[calls.index(call) + 1:] if done else []:
                    messages.append(_tool_msg(call, "skipped (session finished)"))
                if done:
                    break
        except Exception as e:                                     # transport errors after retries, etc.
            res.error = f"{type(e).__name__}: {e}"
            logger.error("agent session failed: %s", res.error)
        res.seconds = round(time.time() - t_start, 1)
        self._write_log(res)
        return res

    # ---- one completion with retries ---------------------------------------------------------------

    def _complete(self, messages, tools, tool_choice):
        from openai import APIConnectionError, APIStatusError, APITimeoutError, BadRequestError, RateLimitError
        clean = [{k: v for k, v in m.items() if not k.startswith("_")} for m in messages]
        delay, bad_requests = 5.0, 0
        for attempt in range(8):
            t0 = time.time()
            try:
                resp = self.client.chat.completions.create(
                    model=self.llm.model, messages=clean, tools=tools, tool_choice=tool_choice,
                    temperature=self.llm.temperature, max_tokens=self.llm.max_tokens,
                    extra_body=self.llm.extra_body or None)
                m = resp.choices[0].message
                msg = {"role": "assistant", "content": m.content or ""}
                if m.tool_calls:
                    msg["tool_calls"] = [{"id": c.id, "type": "function",
                                          "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                         for c in m.tool_calls]
                extra = getattr(m, "model_extra", None) or {}
                reasoning = extra.get("reasoning") or extra.get("reasoning_content") or ""
                usage = resp.usage.model_dump() if resp.usage else {}
                return msg, usage, {"latency_s": round(time.time() - t0, 2), "reasoning": reasoning,
                                    "finish_reason": resp.choices[0].finish_reason}
            except BadRequestError as e:
                # Groq answers 400 'tool_use_failed' when the model emitted a malformed tool call: retry.
                bad_requests += 1
                if bad_requests > 3:
                    raise
                logger.warning("LLM 400 (attempt %d): %s", attempt + 1, str(e)[:300])
                time.sleep(2)
            except RateLimitError as e:
                wait = _retry_after(e) or delay
                logger.warning("LLM rate limited; waiting %.0f s", wait)
                time.sleep(wait)
                delay = min(delay * 2, 120)
            except (APIConnectionError, APITimeoutError) as e:
                logger.warning("LLM connection problem (%s); retry in %.0f s", type(e).__name__, delay)
                time.sleep(delay + random.random())
                delay = min(delay * 2, 120)
            except APIStatusError as e:
                if e.status_code < 500:
                    raise
                logger.warning("LLM server error %s; retry in %.0f s", e.status_code, delay)
                time.sleep(delay)
                delay = min(delay * 2, 120)
        raise RuntimeError("LLM request failed after 8 attempts")

    def _write_log(self, res: SessionResult) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        data = {"model": self.llm.label, "final_name": res.final_name, "final_args": res.final_args,
                "error": res.error, "n_tool_calls": res.n_tool_calls, "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens, "seconds": res.seconds, "messages": res.transcript}
        self.log_path.write_text(json.dumps(data, indent=1, default=str))


def _tool_msg(call: dict, content: str) -> dict:
    return {"role": "tool", "tool_call_id": call["id"], "content": content}


def _retry_after(e) -> float | None:
    try:
        v = e.response.headers.get("retry-after")
        return float(v) + 1 if v else None
    except Exception:
        return None
