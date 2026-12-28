#!/usr/bin/env python3
"""Forecast Audit Agent — audits three simulated prediction bots, traced with Sentry.

We run three simulated forecasting bots (stocks / perps / predictions) in a
weekly agent contest. Each bot seals one order; the sealed order files and a
leaderboard snapshot land on disk as JSON. This agent audits them: it asks an
LLM to drive a small tool loop (list bots, read each sealed order, compute
notional exposure, check the leaderboard) and produce a short audit report.

Every run is instrumented with Sentry Agent Tracing manual spans following
Sentry's GenAI conventions (docs.sentry.io, "Manual Instrumentation",
updated 2026-12-23):

    invoke_agent Forecast Audit Agent   gen_ai.invoke_agent
    ├── chat <model>                    gen_ai.chat          (one per model call)
    ├── execute_tool <tool>             gen_ai.execute_tool  (one per tool run)
    ├── chat <model>
    └── ...

Chat spans end before tool spans start, so model latency never absorbs tool
time. Spans are always mirrored to a local JSONL file; when SENTRY_DSN is set
they are also sent to Sentry with sentry-sdk 3.x.

Modes (the debugging story):
  --mode v1  tools return the full sealed-order JSON (receipt, signature,
             agent ids and all) — verbose, and it all gets fed back into the
             next model call.
  --mode v2  tools return compact summaries only.

Same question, same model, same tools; the traces show what the verbosity
cost in input tokens and latency.

Model access is any OpenAI-compatible endpoint via env vars:
  MODEL_BASE_URL   default http://127.0.0.1:8788/v1
  MODEL_API_KEY    required unless --mock-model (never printed)
  MODEL_NAME       default deepseek-v4.1-flash
  MODEL_PROVIDER   default deepseek
  MODEL_EXTRA_HEADERS_JSON  optional JSON object of extra headers

--mock-model runs a deterministic scripted stand-in (no network) for offline
verification of the span structure. Its token counts are estimates and are
marked usage.estimated=true. Do not submit mock traces as real ones.

Sentry:
  SENTRY_DSN       when set, spans go to Sentry (traces_sample_rate=1.0).
                   Read from the environment only; never hardcoded or printed.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

AGENT_NAME = "Forecast Audit Agent"
RELEASE = "forecast-audit-agent@0.1.0"
BOTS = ("stocks", "perps", "predictions")
DEFAULT_QUESTION = (
    "Audit our three simulated prediction bots: what did each bot seal, "
    "what is our total notional exposure, where do we stand on the "
    "leaderboard, and is anything inconsistent?"
)

SYSTEM_PROMPT = """You are the Forecast Audit Agent. You audit three simulated
prediction bots (stocks, perps, predictions) using tools, then write a short
audit report.

Reply with ONLY one JSON object per turn, no prose, no code fences:
  {"tool": "<tool_name>", "arguments": {...}}   to call a tool
  {"final": "<audit report>"}                   when you have enough evidence

Tools:
  list_bots()                      -> bot handles and asset classes
  read_bot_order(bot)              -> sealed order for bot in {stocks, perps, predictions}
  compute_exposure()               -> per-bot notional (qty * limit_price) and total
  read_leaderboard()               -> leaderboard snapshot summary

Call tools one at a time. Base every claim in the final report on tool
results you actually received. Flag anything inconsistent (for example a
bot whose sealed order does not match its asset class)."""


def tool_definitions() -> list[dict[str, Any]]:
    return [
        {"name": "list_bots", "description": "List bot handles and asset classes"},
        {"name": "read_bot_order",
         "description": "Read the sealed order for one bot (stocks|perps|predictions)"},
        {"name": "compute_exposure",
         "description": "Per-bot notional exposure (qty * limit_price) and total"},
        {"name": "read_leaderboard", "description": "Leaderboard snapshot summary"},
    ]


def parts_message(role: str, content: str) -> dict[str, Any]:
    """Sentry GenAI message format: {role, parts:[{type, content}]}."""
    return {"role": role, "parts": [{"type": "text", "content": content}]}


# --------------------------------------------------------------------------
# Tracing: one interface, two sinks (local JSONL mirror + optional Sentry)
# --------------------------------------------------------------------------

class SpanHandle:
    def __init__(self, record: dict[str, Any], sentry_span: Any = None):
        self.record = record
        self._sentry_span = sentry_span

    def set_attribute(self, key: str, value: Any) -> None:
        self.record["attributes"][key] = value
        if self._sentry_span is not None:
            self._sentry_span.set_attribute(key, value)

    def set_attributes(self, attrs: dict[str, Any]) -> None:
        for k, v in attrs.items():
            self.set_attribute(k, v)

    def set_error(self, error_type: str) -> None:
        self.record["status"] = "error"
        self.set_attribute("error.type", error_type)
        if self._sentry_span is not None:
            self._sentry_span.status = "error"


class Tracer:
    """Mirrors every span to JSONL; sends to Sentry too when SENTRY_DSN is set."""

    def __init__(self, mirror_path: Path, conversation_id: str):
        self.mirror_path = mirror_path
        self.conversation_id = conversation_id
        self.records: list[dict[str, Any]] = []
        self._stack: list[str] = []
        self.sentry = None
        dsn = os.environ.get("SENTRY_DSN", "").strip()
        if dsn:
            try:
                import sentry_sdk
            except ImportError:
                raise SystemExit(
                    "SENTRY_DSN is set but sentry-sdk is not installed. "
                    "Run: pip install sentry-sdk"
                )
            sentry_sdk.init(
                dsn=dsn,
                traces_sample_rate=1.0,
                environment="challenge",
                release=RELEASE,
                # The span batcher flushes every ~5s; the final envelope
                # (last chat/tool/root spans) only leaves on flush(). A 10s
                # flush once timed out and silently dropped that tail, so
                # give shutdown/flush a full minute and surface SDK debug
                # logs when SENTRY_DEBUG=1.
                shutdown_timeout=60,
                debug=os.environ.get("SENTRY_DEBUG", "") == "1",
                data_collection={"gen_ai": {"inputs": True, "outputs": True}},
            )
            self.sentry = sentry_sdk
        else:
            print("[tracer] SENTRY_DSN not set: local span mirror only, "
                  "nothing sent to Sentry.", file=sys.stderr)

    @contextlib.contextmanager
    def run_scope(self) -> Iterator[None]:
        """Fresh trace + conversation id for this run (Sentry side)."""
        if self.sentry is None:
            yield
            return
        self.sentry.new_trace()
        with self.sentry.new_scope() as scope:
            scope.set_conversation_id(self.conversation_id)
            scope.set_user({"id": "forecast-audit-demo"})
            yield

    @contextlib.contextmanager
    def span(self, name: str, op: str,
             attributes: Optional[dict[str, Any]] = None) -> Iterator[SpanHandle]:
        attrs = {"sentry.op": op, **(attributes or {})}
        record: dict[str, Any] = {
            "name": name,
            "op": op,
            "parent": self._stack[-1] if self._stack else None,
            "status": "ok",
            "attributes": dict(attrs),
        }
        start = time.perf_counter()
        self._stack.append(name)
        try:
            if self.sentry is not None:
                with self.sentry.start_span(name=name, attributes=attrs) as sspan:
                    handle = SpanHandle(record, sspan)
                    yield handle
            else:
                handle = SpanHandle(record)
                yield handle
        finally:
            self._stack.pop()
            record["duration_ms"] = round((time.perf_counter() - start) * 1000, 3)
            self.records.append(record)

    def capture_warning(self, message: str, tags: dict[str, str],
                        extra: dict[str, Any]) -> Optional[str]:
        """Send a warning event in the current trace; mirror it to JSONL.

        Returns the Sentry event id, or None when Sentry is not configured
        (local mirror only). The mirror record uses op "sentry.event" so
        verify.py can tell events apart from spans.
        """
        event_id: Optional[str] = None
        if self.sentry is not None:
            scope = self.sentry.get_current_scope()
            for k, v in tags.items():
                scope.set_tag(k, v)
            for k, v in extra.items():
                scope.set_extra(k, v)
            event_id = self.sentry.capture_message(message, level="warning")
        self.records.append({
            "name": "capture_message warning",
            "op": "sentry.event",
            "parent": self._stack[-1] if self._stack else None,
            "status": "warning",
            "attributes": {
                "sentry.op": "sentry.event",
                "level": "warning",
                "message": message,
                "event_id": event_id,
                "tags": tags,
                "extra": extra,
            },
            "duration_ms": 0,
        })
        return event_id

    def flush(self) -> None:
        self.mirror_path.parent.mkdir(parents=True, exist_ok=True)
        with self.mirror_path.open("w", encoding="utf-8") as fh:
            for rec in self.records:
                fh.write(json.dumps(_truncate(rec), ensure_ascii=False) + "\n")
        if self.sentry is not None:
            # 60s, not 10s: the tail envelope must drain before exit or
            # the last spans vanish (observed: v1 lost chat/tool/root tail).
            self.sentry.flush(timeout=60)
            print("[tracer] spans flushed to Sentry.", file=sys.stderr)


def _truncate(obj: Any, limit: int = 30000) -> Any:
    # Mirror-only safety cap; attributes sent to Sentry are never truncated.
    if isinstance(obj, str) and len(obj) > limit:
        return obj[:limit] + f"...[truncated {len(obj) - limit} chars]"
    if isinstance(obj, dict):
        return {k: _truncate(v, limit) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_truncate(v, limit) for v in obj]
    return obj


# --------------------------------------------------------------------------
# Tools (real, read-only, over the sealed bot files)
# --------------------------------------------------------------------------

class Tools:
    def __init__(self, data_dir: Path, mode: str):
        self.data_dir = data_dir
        self.mode = mode

    def _bot_file(self, bot: str) -> Path:
        if bot not in BOTS:
            raise ValueError(f"unknown bot {bot!r}, expected one of {BOTS}")
        path = self.data_dir / f"PREDICTED-{bot}.json"
        if not path.exists():
            raise FileNotFoundError(f"sealed order file not found: {path}")
        return path

    def _load_bot(self, bot: str) -> dict[str, Any]:
        return json.loads(self._bot_file(bot).read_text(encoding="utf-8"))

    def list_bots(self) -> Any:
        out = []
        for bot in BOTS:
            data = self._load_bot(bot)
            order = data.get("order", {})
            out.append({"bot": bot, "handle": data.get("handle"),
                        "asset_class": order.get("asset_class")})
        return out

    def read_bot_order(self, bot: str) -> Any:
        path = self._bot_file(bot)
        if self.mode == "v1":
            # The verbose original: whole file, receipt and signature included.
            return path.read_text(encoding="utf-8")
        data = self._load_bot(bot)
        order = data.get("order", {})
        return {
            "bot": bot,
            "handle": data.get("handle"),
            "symbol": order.get("symbol"),
            "side": order.get("side"),
            "qty": order.get("qty"),
            "limit_price": order.get("limit_price"),
            "status": order.get("status"),
            "asset_class": order.get("asset_class"),
            "accepted_at": order.get("accepted_at"),
        }

    def compute_exposure(self) -> Any:
        per_bot = {}
        total = 0.0
        for bot in BOTS:
            order = self._load_bot(bot).get("order", {})
            notional = float(order.get("qty", 0)) * float(order.get("limit_price", 0))
            per_bot[bot] = {"symbol": order.get("symbol"), "notional": notional}
            total += notional
        return {"per_bot": per_bot, "total_notional": total}

    def read_leaderboard(self) -> Any:
        path = self.data_dir / "leaderboard-2026-12-27.json"
        if not path.exists():
            raise FileNotFoundError(f"leaderboard snapshot not found: {path}")
        if self.mode == "v1":
            return path.read_text(encoding="utf-8")
        data = json.loads(path.read_text(encoding="utf-8"))
        summary: dict[str, Any] = {}
        if isinstance(data, dict):
            for contest, snap in data.items():
                if isinstance(snap, dict):
                    summary[contest] = {
                        "as_of": snap.get("as_of"),
                        "n_returned": snap.get("n_returned"),
                        "our_rank_in_returned": snap.get("our_rank_in_returned"),
                        "sample_ranks": dict(list(snap.get("ranks", {}).items())[:3]),
                    }
                else:
                    summary[contest] = str(snap)[:200]
        else:
            summary = {"entries": str(data)[:500]}
        return summary

    def call(self, name: str, arguments: dict[str, Any]) -> Any:
        fn = {
            "list_bots": lambda: self.list_bots(),
            "read_bot_order": lambda: self.read_bot_order(str(arguments.get("bot", ""))),
            "compute_exposure": lambda: self.compute_exposure(),
            "read_leaderboard": lambda: self.read_leaderboard(),
        }.get(name)
        if fn is None:
            raise ValueError(f"unknown tool {name!r}")
        return fn()


TOOL_DESCRIPTIONS = {t["name"]: t["description"] for t in tool_definitions()}


# --------------------------------------------------------------------------
# Model clients
# --------------------------------------------------------------------------

@dataclass
class ModelReply:
    content: str
    response_model: str
    response_id: str
    finish_reason: str
    input_tokens: int
    output_tokens: int
    estimated: bool


class HttpModel:
    """OpenAI-compatible chat completions via stdlib urllib."""

    def __init__(self) -> None:
        self.base_url = os.environ.get(
            "MODEL_BASE_URL", "http://127.0.0.1:8788/v1").rstrip("/")
        self.api_key = os.environ.get("MODEL_API_KEY", "").strip()
        if not self.api_key:
            raise SystemExit(
                "MODEL_API_KEY is not set. Export it (never paste it into "
                "chat/logs), or use --mock-model for an offline dry run.")
        self.model = os.environ.get("MODEL_NAME", "deepseek-v4.1-flash")
        self.provider = os.environ.get("MODEL_PROVIDER", "deepseek")
        extra = os.environ.get("MODEL_EXTRA_HEADERS_JSON", "").strip()
        self.extra_headers = json.loads(extra) if extra else {}

    def chat(self, messages: list[dict[str, str]]) -> ModelReply:
        payload = {"model": self.model, "messages": messages, "temperature": 0.2,
                   # reasoning models spend completion budget on thinking first;
                   # a generous cap keeps the short JSON reply from being starved
                   "max_tokens": int(os.environ.get("MODEL_MAX_TOKENS", "16000"))}
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {self.api_key}",
                     "Content-Type": "application/json", **self.extra_headers},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read())
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")[:500]
            raise RuntimeError(f"model endpoint HTTP {e.code}: {body}") from e
        choice = data["choices"][0]
        content = choice["message"]["content"] or ""
        usage = data.get("usage") or {}
        estimated = not usage
        in_tok = int(usage.get("prompt_tokens") or
                     sum(len(m["content"]) for m in messages) // 4)
        out_tok = int(usage.get("completion_tokens") or len(content) // 4)
        return ModelReply(
            content=content,
            response_model=str(data.get("model") or self.model),
            response_id=str(data.get("id") or ""),
            finish_reason=str(choice.get("finish_reason") or "stop"),
            input_tokens=in_tok, output_tokens=out_tok, estimated=estimated,
        )


class MockModel:
    """Deterministic scripted stand-in for offline span-structure checks.

    It issues the same tool sequence a sensible model would, and builds its
    final answer from the real tool results fed back to it. Token counts are
    length estimates and are flagged as such.
    """

    model = "local-scripted-1"
    provider = "local-scripted"

    def __init__(self) -> None:
        self._step = 0
        self._script = [
            {"tool": "list_bots", "arguments": {}},
            {"tool": "read_bot_order", "arguments": {"bot": "stocks"}},
            {"tool": "read_bot_order", "arguments": {"bot": "perps"}},
            {"tool": "read_bot_order", "arguments": {"bot": "predictions"}},
            {"tool": "compute_exposure", "arguments": {}},
            {"tool": "read_leaderboard", "arguments": {}},
        ]

    def chat(self, messages: list[dict[str, str]]) -> ModelReply:
        if self._step < len(self._script):
            content = json.dumps(self._script[self._step])
            self._step += 1
            finish = "tool_calls"
        else:
            evidence = "\n".join(
                m["content"] for m in messages if m["role"] == "user")
            content = json.dumps({"final":
                "Mock-model audit (offline dry run). Evidence gathered from "
                f"tools:\n{evidence[-1500:]}"})
            finish = "stop"
        return ModelReply(
            content=content, response_model=self.model,
            response_id=f"mock-{self._step}", finish_reason=finish,
            input_tokens=sum(len(m["content"]) for m in messages) // 4,
            output_tokens=len(content) // 4, estimated=True,
        )


# --------------------------------------------------------------------------
# Agent loop
# --------------------------------------------------------------------------

@dataclass
class RunStats:
    chat_calls: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    parse_errors: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    tool_result_bytes: int = 0
    final_answer: str = ""
    tool_log: list[dict[str, Any]] = field(default_factory=list)
    config_bleed: Optional[dict[str, Any]] = None
    bots_checked: int = 0
    warning_event_id: Optional[str] = None


def parse_model_json(content: str) -> dict[str, Any]:
    text = content.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in model reply")
    obj = json.loads(text[start:end + 1])
    if not isinstance(obj, dict):
        raise ValueError("model reply JSON is not an object")
    return obj


# Asset classes that match each bot's stated mandate. Anything else on a
# sealed order is a mismatch (e.g. the "stocks" bot sealing asset_class
# "crypto").
EXPECTED_ASSET_CLASSES = {
    "stocks": {"stocks", "stock", "equity", "equities"},
    "perps": {"perps", "perp", "crypto", "derivatives"},
    "predictions": {"predictions", "prediction", "prediction_market",
                    "prediction-markets"},
}


def _mask_handle(handle: Any) -> str:
    """Keep the readable prefix, mask the random suffix: name-***."""
    text = str(handle or "")
    return text.rsplit("-", 1)[0] + "-***" if "-" in text else "***"


def detect_config_bleed(orders: dict[str, dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Detect config bleed from real tool results, or return None.

    Bleed = every checked bot (>=2) sealed the identical order
    (symbol/side/qty/limit_price) AND at least one bot's asset_class does
    not match its mandate. Judged only on orders the agent actually read
    through tools this run — nothing is hardcoded to fire.
    """
    checked = {b: o for b, o in orders.items() if o.get("symbol")}
    if len(checked) < 2:
        return None
    signatures = {
        (o.get("symbol"), o.get("side"), str(o.get("qty")),
         str(o.get("limit_price")))
        for o in checked.values()
    }
    mismatched = [
        bot for bot, o in checked.items()
        if str(o.get("asset_class") or "").lower()
        not in EXPECTED_ASSET_CLASSES.get(bot, set())
    ]
    if len(signatures) != 1 or not mismatched:
        return None
    symbol, side, qty, limit_price = next(iter(signatures))
    return {
        "bots_checked": len(checked),
        "identical_order": {"symbol": symbol, "side": side, "qty": qty,
                            "limit_price": limit_price},
        "mismatched_bots": sorted(mismatched),
        "handles_masked": sorted(_mask_handle(o.get("handle"))
                                 for o in checked.values()),
    }


def _evidence_from_tool(tool_name: str, arguments: dict[str, Any],
                        result: Any, orders: dict[str, dict[str, Any]]) -> None:
    """Fold a real tool result into the per-bot order evidence table."""
    if tool_name != "read_bot_order":
        return
    bot = str(arguments.get("bot", ""))
    data = result
    if isinstance(data, str):  # v1 returns the full sealed-order file
        try:
            data = json.loads(data)
        except json.JSONDecodeError:
            return
    if not isinstance(data, dict) or bot not in BOTS:
        return
    order = data.get("order") if isinstance(data.get("order"), dict) else data
    orders[bot] = {
        "handle": data.get("handle"),
        "symbol": order.get("symbol"),
        "side": order.get("side"),
        "qty": order.get("qty"),
        "limit_price": order.get("limit_price"),
        "asset_class": order.get("asset_class"),
    }


def run_agent(mode: str, question: str, data_dir: Path, out_dir: Path,
              mock: bool, max_tool_calls: int,
              conversation_id: Optional[str] = None) -> dict[str, Any]:
    model: Any = MockModel() if mock else HttpModel()
    tools = Tools(data_dir, mode)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    conversation_id = (conversation_id
                       or os.environ.get("CONVERSATION_ID", "").strip()
                       or f"forecast-audit-{mode}")
    tracer = Tracer(out_dir / f"spans-{mode}-{stamp}.jsonl", conversation_id)
    stats = RunStats()
    order_evidence: dict[str, dict[str, Any]] = {}
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    wall_start = time.perf_counter()

    with tracer.run_scope():
        with tracer.span(
            f"invoke_agent {AGENT_NAME}", "gen_ai.invoke_agent",
            {
                "gen_ai.operation.name": "invoke_agent",
                "gen_ai.agent.name": AGENT_NAME,
                "gen_ai.provider.name": model.provider,
                "gen_ai.request.model": model.model,
                "gen_ai.conversation.id": conversation_id,
                "gen_ai.system_instructions": SYSTEM_PROMPT,
                "gen_ai.tool.definitions": json.dumps(tool_definitions()),
                "gen_ai.input.messages": json.dumps([parts_message("user", question)]),
                "agent.mode": mode,
            },
        ) as root:
            turn = 0
            while True:
                turn += 1
                if turn > max_tool_calls + 4:  # hard stop, never loop forever
                    stats.final_answer = stats.final_answer or (
                        "Stopped: turn limit reached before a final answer.")
                    break

                # --- one model call (chat span ends before any tool span) ---
                input_msgs = [parts_message(m["role"], m["content"])
                              for m in messages if m["role"] != "system"]
                with tracer.span(
                    f"chat {model.model}", "gen_ai.chat",
                    {
                        "gen_ai.operation.name": "chat",
                        "gen_ai.provider.name": model.provider,
                        "gen_ai.request.model": model.model,
                        "gen_ai.agent.name": AGENT_NAME,
                        "gen_ai.system_instructions": SYSTEM_PROMPT,
                        "gen_ai.tool.definitions": json.dumps(tool_definitions()),
                        "gen_ai.input.messages": json.dumps(input_msgs),
                    },
                ) as chat_span:
                    reply = model.chat(messages)
                    stats.chat_calls += 1
                    stats.input_tokens += reply.input_tokens
                    stats.output_tokens += reply.output_tokens
                    chat_span.set_attributes({
                        "gen_ai.response.model": reply.response_model,
                        "gen_ai.response.id": reply.response_id,
                        "gen_ai.response.finish_reasons":
                            json.dumps([reply.finish_reason]),
                        "gen_ai.output.messages": json.dumps(
                            [parts_message("assistant", reply.content)]),
                        "gen_ai.usage.input_tokens": reply.input_tokens,
                        "gen_ai.usage.output_tokens": reply.output_tokens,
                        "gen_ai.usage.total_tokens":
                            reply.input_tokens + reply.output_tokens,
                        "usage.estimated": reply.estimated,
                    })

                # --- interpret the reply ---
                try:
                    action = parse_model_json(reply.content)
                except (ValueError, json.JSONDecodeError) as exc:
                    stats.parse_errors += 1
                    messages.append({"role": "assistant", "content": reply.content})
                    messages.append({"role": "user", "content":
                        f"Your last reply was not valid JSON ({exc}). Reply with "
                        'ONLY {"tool": ...} or {"final": ...}.'})
                    continue

                if "final" in action:
                    stats.final_answer = str(action["final"])
                    break

                tool_name = str(action.get("tool", ""))
                arguments = action.get("arguments") or {}
                if stats.tool_calls >= max_tool_calls:
                    messages.append({"role": "assistant", "content": reply.content})
                    messages.append({"role": "user", "content":
                        "Tool budget exhausted. Reply now with "
                        '{"final": "<audit report>"} based on the evidence so far.'})
                    continue

                # --- one tool execution (sibling of the chat span) ---
                call_id = f"call_{stats.tool_calls + 1}"
                with tracer.span(
                    f"execute_tool {tool_name}", "gen_ai.execute_tool",
                    {
                        "gen_ai.operation.name": "execute_tool",
                        "gen_ai.agent.name": AGENT_NAME,
                        "gen_ai.tool.name": tool_name,
                        "gen_ai.tool.description":
                            TOOL_DESCRIPTIONS.get(tool_name, ""),
                        "gen_ai.tool.call.arguments": json.dumps(arguments),
                    },
                ) as tool_span:
                    stats.tool_calls += 1
                    try:
                        result = tools.call(tool_name, arguments)
                        _evidence_from_tool(tool_name, arguments, result,
                                            order_evidence)
                        result_text = (result if isinstance(result, str)
                                       else json.dumps(result, ensure_ascii=False))
                    except Exception as exc:  # fed back to the model, not fatal
                        stats.tool_errors += 1
                        tool_span.set_error(type(exc).__name__)
                        result_text = json.dumps(
                            {"error": f"{type(exc).__name__}: {exc}"})
                    result_bytes = len(result_text.encode())
                    stats.tool_result_bytes += result_bytes
                    tool_span.set_attributes({
                        "gen_ai.tool.call.result": result_text,
                        "tool.result.bytes": result_bytes,
                    })
                    stats.tool_log.append({
                        "tool": tool_name, "arguments": arguments,
                        "result_bytes": result_bytes,
                    })

                messages.append({"role": "assistant", "content": reply.content})
                messages.append({"role": "user", "content":
                    f"Tool result for {tool_name} ({call_id}):\n{result_text}"})

            # --- anomaly closure: judge the evidence the tools returned,
            # stamp it on the root span, and raise a Sentry warning in
            # this same trace when the bots bled into one config. ---
            stats.bots_checked = len(
                [o for o in order_evidence.values() if o.get("symbol")])
            stats.config_bleed = detect_config_bleed(order_evidence)
            root.set_attributes({
                "audit.bots_checked": stats.bots_checked,
                "audit.config_bleed": stats.config_bleed is not None,
            })
            if stats.config_bleed is not None:
                bleed = stats.config_bleed
                identical = bleed["identical_order"]
                root.set_attributes({
                    "audit.identical_orders": bleed["bots_checked"],
                    "audit.shared_symbol": identical["symbol"],
                    "audit.asset_class_mismatches":
                        len(bleed["mismatched_bots"]),
                })
                stats.warning_event_id = tracer.capture_warning(
                    "Forecast audit: config bleed detected — "
                    f"{bleed['bots_checked']} bots sealed identical "
                    f"{identical['symbol']} order",
                    tags={
                        "audit.config_bleed": "true",
                        "agent.mode": mode,
                        "gen_ai.conversation.id": conversation_id,
                    },
                    extra={
                        "bots_checked": bleed["bots_checked"],
                        "identical_order": identical,
                        "mismatched_bots": bleed["mismatched_bots"],
                        "handles_masked": bleed["handles_masked"],
                    },
                )

            root.set_attributes({
                "gen_ai.output.messages": json.dumps(
                    [parts_message("assistant", stats.final_answer)]),
                "gen_ai.usage.input_tokens": stats.input_tokens,
                "gen_ai.usage.output_tokens": stats.output_tokens,
                "gen_ai.usage.total_tokens":
                    stats.input_tokens + stats.output_tokens,
                "agent.chat_calls": stats.chat_calls,
                "agent.tool_calls": stats.tool_calls,
                "agent.tool_errors": stats.tool_errors,
                "agent.parse_errors": stats.parse_errors,
                "agent.tool_result_bytes_total": stats.tool_result_bytes,
            })

    wall_s = round(time.perf_counter() - wall_start, 3)
    tracer.flush()

    summary = {
        "mode": mode,
        "mock_model": mock,
        "model": model.model,
        "provider": model.provider,
        "conversation_id": conversation_id,
        "question": question,
        "chat_calls": stats.chat_calls,
        "tool_calls": stats.tool_calls,
        "tool_errors": stats.tool_errors,
        "parse_errors": stats.parse_errors,
        "input_tokens": stats.input_tokens,
        "output_tokens": stats.output_tokens,
        "tool_result_bytes_total": stats.tool_result_bytes,
        "wall_seconds": wall_s,
        "tool_log": stats.tool_log,
        "final_answer": stats.final_answer,
        "spans_file": str(tracer.mirror_path),
        "sent_to_sentry": tracer.sentry is not None,
        "audit_bots_checked": stats.bots_checked,
        "audit_config_bleed": stats.config_bleed is not None,
        "audit_config_bleed_detail": stats.config_bleed,
        "warning_event_id": stats.warning_event_id,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    run_path = out_dir / f"run-{mode}-{stamp}.json"
    run_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    summary["run_file"] = str(run_path)
    return summary


def main() -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=("v1", "v2"), required=True,
                    help="v1 verbose tool results, v2 compact summaries")
    ap.add_argument("--question", default=DEFAULT_QUESTION)
    default_data = next(
        (d for d in (here / "sample-data", here,
                     here.parent / "make-fun" / "predicted")
         if (d / "PREDICTED-stocks.json").exists()),
        here / "sample-data")
    ap.add_argument("--data-dir", type=Path, default=default_data,
                    help="directory with PREDICTED-*.json sealed orders")
    ap.add_argument("--out-dir", type=Path, default=here / "out")
    ap.add_argument("--mock-model", action="store_true",
                    help="offline scripted model (dry run only, estimated tokens)")
    ap.add_argument("--max-tool-calls", type=int, default=6)
    ap.add_argument("--conversation-id", default=None,
                    help="Sentry conversation id (default forecast-audit-<mode>)")
    args = ap.parse_args()

    if not args.data_dir.exists():
        print(f"data dir not found: {args.data_dir}", file=sys.stderr)
        return 2

    summary = run_agent(args.mode, args.question, args.data_dir, args.out_dir,
                        args.mock_model, args.max_tool_calls,
                        args.conversation_id)
    print(f"\n=== Forecast Audit Agent ({summary['mode']}"
          f"{', mock model' if summary['mock_model'] else ''}) ===")
    print(f"model={summary['model']} chat_calls={summary['chat_calls']} "
          f"tool_calls={summary['tool_calls']} tool_errors={summary['tool_errors']} "
          f"parse_errors={summary['parse_errors']}")
    print(f"tokens in={summary['input_tokens']} out={summary['output_tokens']} "
          f"tool_result_bytes={summary['tool_result_bytes_total']} "
          f"wall={summary['wall_seconds']}s sent_to_sentry={summary['sent_to_sentry']}")
    print(f"audit bots_checked={summary['audit_bots_checked']} "
          f"config_bleed={summary['audit_config_bleed']} "
          f"warning_event_id={summary['warning_event_id']}")
    print(f"spans: {summary['spans_file']}\nrun:   {summary['run_file']}")
    print("\n--- final answer ---\n" + summary["final_answer"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
