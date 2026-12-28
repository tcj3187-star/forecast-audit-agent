#!/usr/bin/env python3
"""Verify a local span mirror (out/spans-*.jsonl) has the Sentry GenAI shape.

Checks, per Sentry's manual-instrumentation conventions:
  - exactly one gen_ai.invoke_agent root span, named "invoke_agent ..."
  - >=2 gen_ai.chat spans, named "chat <model>", with operation/provider/
    request-model attributes and integer usage token attributes
  - >=1 gen_ai.execute_tool span, named "execute_tool <tool>", with
    gen_ai.tool.name / arguments / result attributes
  - chat and tool spans are children of the root (siblings of each other)
  - root carries run totals (agent.chat_calls etc.)

Usage: python3 verify.py out/spans-v2-*.jsonl [more files...]
Exit code 0 only if every file passes.
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path


def check(path: Path) -> list[str]:
    errors: list[str] = []
    records = [json.loads(line) for line in
               path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        return ["no spans recorded"]

    roots = [r for r in records if r["op"] == "gen_ai.invoke_agent"]
    chats = [r for r in records if r["op"] == "gen_ai.chat"]
    tools = [r for r in records if r["op"] == "gen_ai.execute_tool"]
    events = [r for r in records if r["op"] == "sentry.event"]
    spans = [r for r in records if r["op"] != "sentry.event"]

    if len(roots) != 1:
        errors.append(f"expected 1 invoke_agent root, found {len(roots)}")
    if len(chats) < 2:
        errors.append(f"expected >=2 chat spans, found {len(chats)}")
    if len(tools) < 1:
        errors.append(f"expected >=1 execute_tool span, found {len(tools)}")

    for r in events:
        attrs = r["attributes"]
        if attrs.get("sentry.op") != "sentry.event":
            errors.append(f"{r['name']}: sentry.op != sentry.event")
        for key in ("level", "message", "tags", "extra"):
            if key not in attrs:
                errors.append(f"{r['name']}: event missing {key}")
        if roots and r["parent"] != roots[0]["name"]:
            errors.append(f"{r['name']}: event parent is {r['parent']!r}, "
                          f"expected root {roots[0]['name']!r}")

    for r in spans:
        attrs = r["attributes"]
        if attrs.get("sentry.op") != r["op"]:
            errors.append(f"{r['name']}: sentry.op != {r['op']}")
        if "gen_ai.operation.name" not in attrs:
            errors.append(f"{r['name']}: missing gen_ai.operation.name")
        if not isinstance(r.get("duration_ms"), (int, float)):
            errors.append(f"{r['name']}: missing duration_ms")

    if roots:
        root = roots[0]
        if not root["name"].startswith("invoke_agent "):
            errors.append(f"root name should start 'invoke_agent ': {root['name']}")
        if root["parent"] is not None:
            errors.append("root span should have no parent")
        for key in ("gen_ai.agent.name", "gen_ai.conversation.id",
                    "agent.chat_calls", "agent.tool_calls",
                    "gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens"):
            if key not in root["attributes"]:
                errors.append(f"root missing attribute {key}")
        if root["attributes"].get("audit.config_bleed") is True and not events:
            errors.append("root audit.config_bleed=true but no sentry.event "
                          "warning mirrored")
        for r in chats + tools:
            if r["parent"] != root["name"]:
                errors.append(f"{r['name']}: parent is {r['parent']!r}, "
                              f"expected root {root['name']!r} (siblings)")

    for r in chats:
        attrs = r["attributes"]
        if not r["name"].startswith("chat "):
            errors.append(f"chat span name should start 'chat ': {r['name']}")
        for key in ("gen_ai.provider.name", "gen_ai.request.model",
                    "gen_ai.response.model", "gen_ai.input.messages",
                    "gen_ai.output.messages"):
            if key not in attrs:
                errors.append(f"{r['name']}: missing {key}")
        for key in ("gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens",
                    "gen_ai.usage.total_tokens"):
            if not isinstance(attrs.get(key), int):
                errors.append(f"{r['name']}: {key} is not an int: {attrs.get(key)!r}")
        # input/output messages must be JSON strings in {role, parts} format
        for key in ("gen_ai.input.messages", "gen_ai.output.messages"):
            if "...[truncated" in attrs[key]:
                continue  # mirror cap hit; Sentry received the full value
            try:
                msgs = json.loads(attrs[key])
                assert isinstance(msgs, list) and msgs
                assert all("role" in m and "parts" in m for m in msgs)
            except Exception as exc:
                errors.append(f"{r['name']}: {key} not valid parts-format JSON ({exc})")

    for r in tools:
        attrs = r["attributes"]
        if not r["name"].startswith("execute_tool "):
            errors.append(f"tool span name should start 'execute_tool ': {r['name']}")
        for key in ("gen_ai.tool.name", "gen_ai.tool.call.arguments",
                    "gen_ai.tool.call.result", "tool.result.bytes"):
            if key not in attrs:
                errors.append(f"{r['name']}: missing {key}")

    return errors


def main() -> int:
    patterns = sys.argv[1:] or ["out/spans-*.jsonl"]
    paths: list[Path] = []
    for pat in patterns:
        paths.extend(Path(p) for p in sorted(glob.glob(pat)))
    if not paths:
        print("no span files matched", file=sys.stderr)
        return 2
    ok = True
    for path in paths:
        errors = check(path)
        if errors:
            ok = False
            print(f"FAIL {path}")
            for e in errors:
                print(f"  - {e}")
        else:
            n = len(path.read_text(encoding="utf-8").splitlines())
            print(f"PASS {path} ({n} records)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
