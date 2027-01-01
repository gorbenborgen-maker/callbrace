"""OpenAI Responses API (`/v1/responses`) <-> Chat Completions translator.

Allows clients such as Codex CLI and the OpenAI Agents SDK to route through
CallBrace's full schema-sanitization, tool-repair, reasoning-cache, and retry pipeline
against local backends (Ollama, llama.cpp, LM Studio, vLLM) with zero external dependencies.

v2.3.0 additions:
- Stateful `ResponseStore` (thread-safe LRU + optional SQLite backing) for `previous_response_id`
  conversation chaining (openai/codex#42787, #58497).
- Codex `type: "namespace"` MCP tool flattening (`mcp__<ns>__<tool>`) and `type: "custom"`
  (`apply_patch`) bidirectional translation (openai/codex#23186, #25034, vllm#46737).
"""

from __future__ import annotations

from collections import OrderedDict
import json
from pathlib import Path
import sqlite3
import threading
import time
import uuid
from typing import Any, Iterator


class ResponseStore:
    """Thread-safe LRU store (with optional SQLite persistence) for stateful `/v1/responses`."""

    def __init__(self, max_entries: int = 500, db_path: str | None = None) -> None:
        self._lock = threading.Lock()
        self._max_entries = max(16, max_entries)
        self._cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._db_path = db_path
        if db_path:
            self._init_db(db_path)

    def _init_db(self, db_path: str) -> None:
        if db_path != ":memory:" and not db_path.startswith("file:"):
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS responses (
                    id TEXT PRIMARY KEY,
                    created_at REAL NOT NULL,
                    payload TEXT NOT NULL
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

    def save(
        self,
        response_id: str,
        *,
        messages: list[dict[str, Any]],
        response_obj: dict[str, Any],
        custom_tool_names: set[str] | None = None,
    ) -> None:
        record = {
            "id": response_id,
            "created_at": time.time(),
            "messages": messages,
            "response": response_obj,
            "custom_tool_names": sorted(custom_tool_names or set()),
        }
        with self._lock:
            self._cache[response_id] = record
            self._cache.move_to_end(response_id)
            while len(self._cache) > self._max_entries:
                self._cache.popitem(last=False)
            if self._db_path:
                conn = sqlite3.connect(self._db_path)
                try:
                    conn.execute("PRAGMA busy_timeout=5000")
                    conn.execute(
                        "INSERT OR REPLACE INTO responses (id, created_at, payload) VALUES (?, ?, ?)",
                        (response_id, record["created_at"], json.dumps(record, ensure_ascii=False)),
                    )
                    conn.execute(
                        """
                        DELETE FROM responses
                        WHERE id NOT IN (
                            SELECT id FROM responses ORDER BY created_at DESC LIMIT ?
                        )
                        """,
                        (self._max_entries,),
                    )
                    conn.commit()
                finally:
                    conn.close()

    def get(self, response_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._cache.get(response_id)
            if rec is not None:
                self._cache.move_to_end(response_id)
                return rec
            if self._db_path:
                conn = sqlite3.connect(self._db_path)
                try:
                    row = conn.execute(
                        "SELECT payload FROM responses WHERE id = ?", (response_id,)
                    ).fetchone()
                finally:
                    conn.close()
                if row:
                    rec = json.loads(row[0])
                    self._cache[response_id] = rec
                    self._cache.move_to_end(response_id)
                    return rec
            return None

    def delete(self, response_id: str) -> bool:
        with self._lock:
            removed = self._cache.pop(response_id, None) is not None
            if self._db_path:
                conn = sqlite3.connect(self._db_path)
                try:
                    cur = conn.execute("DELETE FROM responses WHERE id = ?", (response_id,))
                    conn.commit()
                    removed = removed or (cur.rowcount > 0)
                finally:
                    conn.close()
            return removed


def _convert_content_parts(content: Any) -> Any:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        has_image = any(isinstance(i, dict) and i.get("type") in ("input_image", "image_url") for i in content)
        if has_image:
            out_parts: list[dict[str, Any]] = []
            for item in content:
                if isinstance(item, str):
                    out_parts.append({"type": "text", "text": item})
                elif isinstance(item, dict):
                    itype = item.get("type")
                    if itype == "input_image":
                        img_url = item.get("image_url")
                        if isinstance(img_url, str):
                            out_parts.append({"type": "image_url", "image_url": {"url": img_url}})
                        elif isinstance(img_url, dict):
                            out_parts.append({"type": "image_url", "image_url": img_url})
                    elif itype == "image_url":
                        out_parts.append(item)
                    elif isinstance(item.get("text"), str):
                        out_parts.append({"type": "text", "text": item["text"]})
            return out_parts
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                t = item.get("text")
                if isinstance(t, str):
                    parts.append(t)
        return "\n".join(parts)
    return ""


def _convert_single_function_tool(t: dict[str, Any], prefix: str = "") -> dict[str, Any] | None:
    if t.get("type") == "function" and isinstance(t.get("function"), dict):
        if not prefix:
            return t
        fn_copy = dict(t["function"])
        fn_copy["name"] = f"{prefix}{fn_copy.get('name', '')}"
        return {"type": "function", "function": fn_copy}
    if t.get("type") == "function" and isinstance(t.get("name"), str):
        fn: dict[str, Any] = {
            "name": f"{prefix}{t['name']}",
            "parameters": t.get("parameters") or {"type": "object", "properties": {}},
        }
        if t.get("description"):
            fn["description"] = t["description"]
        if "strict" in t:
            fn["strict"] = t["strict"]
        return {"type": "function", "function": fn}
    return None


def _convert_responses_tools(
    raw_tools: Any,
    rules: list[str],
) -> tuple[list[dict[str, Any]], set[str], dict[str, str]]:
    """Convert Responses API `tools` including Codex `namespace` and `custom` (`apply_patch`)."""
    if not isinstance(raw_tools, list):
        return [], set(), {}
    out: list[dict[str, Any]] = []
    custom_names: set[str] = set()
    ns_map: dict[str, str] = {}
    flattened_ns = False
    converted_custom = False

    for t in raw_tools:
        if not isinstance(t, dict):
            continue
        ttype = t.get("type")

        if ttype == "namespace" and isinstance(t.get("tools"), list):
            ns_name = str(t.get("name") or "ns").strip()
            prefix = f"mcp__{ns_name}__"
            for inner in t["tools"]:
                if isinstance(inner, dict):
                    raw_inner_name = (
                        inner.get("name")
                        if isinstance(inner.get("name"), str)
                        else (
                            inner.get("function", {}).get("name")
                            if isinstance(inner.get("function"), dict)
                            else None
                        )
                    )
                    conv = _convert_single_function_tool(inner, prefix=prefix)
                    if conv:
                        out.append(conv)
                        flattened_ns = True
                        if isinstance(raw_inner_name, str) and raw_inner_name:
                            flat_name = f"{prefix}{raw_inner_name}"
                            ns_map.setdefault(raw_inner_name, flat_name)
                            ns_map[f"{ns_name}.{raw_inner_name}"] = flat_name
                            ns_map[f"{ns_name}/{raw_inner_name}"] = flat_name
            continue

        if ttype == "custom" and isinstance(t.get("name"), str):
            cname = t["name"]
            custom_names.add(cname)
            desc = str(t.get("description") or f"Custom tool {cname}")
            fmt = t.get("format")
            if isinstance(fmt, dict) and fmt.get("definition"):
                desc = f"{desc} (format: {fmt.get('type', 'text')})"
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": cname,
                        "description": desc,
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "input": {
                                    "type": "string",
                                    "description": f"Raw input payload for {cname}",
                                }
                            },
                            "required": ["input"],
                        },
                    },
                }
            )
            converted_custom = True
            continue

        conv = _convert_single_function_tool(t)
        if conv:
            out.append(conv)

    if flattened_ns:
        rules.append("responses_flatten_namespace_tools")
    if converted_custom:
        rules.append("responses_convert_custom_tools")
    return out, custom_names, ns_map


def _convert_responses_tool_choice(choice: Any, ns_map: dict[str, str] | None = None) -> Any:
    if choice is None or isinstance(choice, str):
        return choice
    if isinstance(choice, dict):
        if choice.get("type") in ("function", "custom") and isinstance(choice.get("name"), str):
            raw_name = choice["name"]
            resolved = ns_map.get(raw_name, raw_name) if ns_map else raw_name
            return {"type": "function", "function": {"name": resolved}}
    return choice


def responses_output_to_chat_messages(output_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert stored `/v1/responses` output items back into assistant chat message(s) for chaining."""
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []

    for item in output_items or []:
        if not isinstance(item, dict):
            continue
        itype = item.get("type")
        if itype == "reasoning":
            for s in item.get("summary") or []:
                if isinstance(s, dict) and isinstance(s.get("text"), str):
                    reasoning_parts.append(s["text"])
        elif itype == "message":
            for part in item.get("content") or []:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    text_parts.append(part["text"])
        elif itype == "function_call":
            args = item.get("arguments", "{}")
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            tool_calls.append(
                {
                    "id": str(item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                    "type": "function",
                    "function": {
                        "name": str(item.get("name") or ""),
                        "arguments": args,
                    },
                }
            )
        elif itype == "custom_tool_call":
            raw_inp = item.get("input", "")
            args_str = json.dumps(
                {"input": raw_inp if isinstance(raw_inp, str) else json.dumps(raw_inp, ensure_ascii=False)},
                ensure_ascii=False,
            )
            tool_calls.append(
                {
                    "id": str(item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                    "type": "function",
                    "function": {
                        "name": str(item.get("name") or ""),
                        "arguments": args_str,
                    },
                }
            )

    if not text_parts and not tool_calls and not reasoning_parts:
        return []
    msg: dict[str, Any] = {
        "role": "assistant",
        "content": "\n".join(text_parts) if text_parts else None,
    }
    if reasoning_parts:
        msg["reasoning_content"] = "\n".join(reasoning_parts)
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return [msg]


def extract_custom_tool_names(body: dict[str, Any]) -> set[str]:
    """Return names of `type: "custom"` tools (e.g. Codex `apply_patch`) declared in a Responses request."""
    names: set[str] = set()
    raw_tools = body.get("tools")
    if isinstance(raw_tools, list):
        for t in raw_tools:
            if isinstance(t, dict) and t.get("type") == "custom" and isinstance(t.get("name"), str):
                names.add(t["name"])
    return names


def responses_request_to_chat(
    body: dict[str, Any],
    *,
    prior_messages: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Translate an OpenAI `/v1/responses` request payload into `/v1/chat/completions` format.

    Returns `(chat_payload, rules_applied)`.
    """
    rules: list[str] = ["adapter_responses_api"]
    messages: list[dict[str, Any]] = []

    if prior_messages:
        messages.extend(prior_messages)
        rules.append("responses_chain_previous_id")

    instructions = body.get("instructions")
    if isinstance(instructions, str) and instructions.strip():
        if messages and messages[0].get("role") == "system":
            messages[0] = {"role": "system", "content": instructions}
        else:
            messages.insert(0, {"role": "system", "content": instructions})

    raw_input = body.get("input")
    if isinstance(raw_input, str):
        messages.append({"role": "user", "content": raw_input})
    elif isinstance(raw_input, list):
        pending_assistant_calls: list[dict[str, Any]] = []

        def _flush_calls() -> None:
            nonlocal pending_assistant_calls
            if pending_assistant_calls:
                messages.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": pending_assistant_calls,
                    }
                )
                pending_assistant_calls = []

        for item in raw_input:
            if isinstance(item, str):
                _flush_calls()
                messages.append({"role": "user", "content": item})
                continue
            if not isinstance(item, dict):
                continue

            item_type = item.get("type")
            if item_type == "reasoning":
                continue
            if item_type == "function_call":
                call_id = str(item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:12]}")
                args = item.get("arguments", "{}")
                if not isinstance(args, str):
                    args = json.dumps(args, ensure_ascii=False)
                pending_assistant_calls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": str(item.get("name") or ""),
                            "arguments": args,
                        },
                    }
                )
                continue
            if item_type == "custom_tool_call":
                call_id = str(item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:12]}")
                raw_inp = item.get("input", "")
                args = json.dumps(
                    {"input": raw_inp if isinstance(raw_inp, str) else json.dumps(raw_inp, ensure_ascii=False)},
                    ensure_ascii=False,
                )
                pending_assistant_calls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": str(item.get("name") or ""),
                            "arguments": args,
                        },
                    }
                )
                continue

            _flush_calls()

            if item_type in ("function_call_output", "custom_tool_call_output"):
                call_id = str(item.get("call_id") or "")
                output = item.get("output", "")
                if not isinstance(output, str):
                    output = json.dumps(output, ensure_ascii=False)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": output,
                    }
                )
                continue

            role = str(item.get("role") or "user")
            if role == "developer":
                role = "system"
            content_text = _convert_content_parts(item.get("content"))
            messages.append({"role": role, "content": content_text})

        _flush_calls()

    chat_payload: dict[str, Any] = {
        "model": body.get("model", "unknown"),
        "messages": messages,
        "stream": False,
    }

    if "temperature" in body and body["temperature"] is not None:
        chat_payload["temperature"] = body["temperature"]
    if "top_p" in body and body["top_p"] is not None:
        chat_payload["top_p"] = body["top_p"]
    if "max_output_tokens" in body and body["max_output_tokens"] is not None:
        chat_payload["max_tokens"] = body["max_output_tokens"]
    elif "max_tokens" in body and body["max_tokens"] is not None:
        chat_payload["max_tokens"] = body["max_tokens"]
    if "parallel_tool_calls" in body and body["parallel_tool_calls"] is not None:
        chat_payload["parallel_tool_calls"] = body["parallel_tool_calls"]
    if isinstance(body.get("reasoning"), dict):
        chat_payload["reasoning"] = body["reasoning"]

    tools, custom_tool_names, ns_map = _convert_responses_tools(body.get("tools"), rules)
    if tools:
        chat_payload["tools"] = tools

    if "tool_choice" in body and body["tool_choice"] is not None:
        chat_payload["tool_choice"] = _convert_responses_tool_choice(body["tool_choice"], ns_map)

    text_cfg = body.get("text")
    if isinstance(text_cfg, dict) and isinstance(text_cfg.get("format"), dict):
        fmt = text_cfg["format"]
        fmt_type = fmt.get("type")
        if fmt_type == "json_object":
            chat_payload["response_format"] = {"type": "json_object"}
        elif fmt_type == "json_schema" and isinstance(fmt.get("schema"), dict):
            chat_payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": fmt.get("name", "response_schema"),
                    "schema": fmt["schema"],
                },
            }

    return chat_payload, list(dict.fromkeys(rules))


def chat_response_to_responses(
    chat_resp: dict[str, Any],
    *,
    req_model: str,
    parallel_tool_calls: bool = True,
    previous_response_id: str | None = None,
    store: bool = True,
    custom_tool_names: set[str] | None = None,
) -> dict[str, Any]:
    """Convert a repaired OpenAI ChatCompletion dict into an OpenAI `/v1/responses` object."""
    resp_id = f"resp_{uuid.uuid4().hex[:16]}"
    created_at = int(chat_resp.get("created") or time.time())
    model = str(chat_resp.get("model") or req_model)
    custom_set = custom_tool_names or set()

    choices = chat_resp.get("choices") or []
    choice = choices[0] if choices and isinstance(choices[0], dict) else {}
    msg = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    finish_reason = choice.get("finish_reason") or "stop"

    output: list[dict[str, Any]] = []
    output_text_parts: list[str] = []

    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    if isinstance(reasoning, str) and reasoning:
        output.append(
            {
                "id": f"rs_{uuid.uuid4().hex[:12]}",
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": reasoning}],
            }
        )

    content = msg.get("content")
    if isinstance(content, str) and content:
        output_text_parts.append(content)
        output.append(
            {
                "id": f"msg_{uuid.uuid4().hex[:12]}",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": content,
                        "annotations": [],
                    }
                ],
            }
        )

    for tc in msg.get("tool_calls") or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        fn_name = str(fn.get("name") or "")
        call_id = str(tc.get("id") or f"call_{uuid.uuid4().hex[:12]}")
        args = fn.get("arguments", "{}")
        if not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)

        if fn_name in custom_set:
            raw_input_val = args
            try:
                parsed = json.loads(args)
                if isinstance(parsed, dict) and isinstance(parsed.get("input"), str):
                    raw_input_val = parsed["input"]
            except json.JSONDecodeError:
                pass
            output.append(
                {
                    "id": f"ctc_{uuid.uuid4().hex[:12]}",
                    "type": "custom_tool_call",
                    "status": "completed",
                    "call_id": call_id,
                    "name": fn_name,
                    "input": raw_input_val,
                }
            )
        else:
            output.append(
                {
                    "id": f"fc_{uuid.uuid4().hex[:12]}",
                    "type": "function_call",
                    "status": "completed",
                    "call_id": call_id,
                    "name": fn_name,
                    "arguments": args,
                }
            )

    usage_in = chat_resp.get("usage") if isinstance(chat_resp.get("usage"), dict) else {}
    in_tok = int(usage_in.get("prompt_tokens") or 0)
    out_tok = int(usage_in.get("completion_tokens") or 0)
    tot_tok = int(usage_in.get("total_tokens") or (in_tok + out_tok))
    prompt_details = usage_in.get("prompt_tokens_details") if isinstance(usage_in.get("prompt_tokens_details"), dict) else {}
    comp_details = usage_in.get("completion_tokens_details") if isinstance(usage_in.get("completion_tokens_details"), dict) else {}
    cached_tok = int(prompt_details.get("cached_tokens") or 0)
    reasoning_tok = int(comp_details.get("reasoning_tokens") or 0)

    status = "incomplete" if finish_reason == "length" else "completed"
    incomplete_details = {"reason": "max_output_tokens"} if status == "incomplete" else None

    return {
        "id": resp_id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "error": None,
        "incomplete_details": incomplete_details,
        "store": bool(store),
        "previous_response_id": previous_response_id,
        "parallel_tool_calls": parallel_tool_calls,
        "model": model,
        "output": output,
        "output_text": "\n".join(output_text_parts),
        "usage": {
            "input_tokens": in_tok,
            "input_tokens_details": {"cached_tokens": cached_tok},
            "output_tokens": out_tok,
            "output_tokens_details": {"reasoning_tokens": reasoning_tok},
            "total_tokens": tot_tok,
        },
    }


def responses_to_sse_chunks(resp_obj: dict[str, Any]) -> Iterator[bytes]:
    """Emit spec-compliant OpenAI Responses API SSE lifecycle events."""

    seq = 0

    def _sse(event_name: str, payload: dict[str, Any]) -> bytes:
        nonlocal seq
        framed = {"sequence_number": seq, **payload}
        seq += 1
        return (
            f"event: {event_name}\n"
            f"data: {json.dumps(framed, ensure_ascii=False)}\n\n"
        ).encode("utf-8")

    in_progress_stub = dict(resp_obj)
    in_progress_stub["status"] = "in_progress"
    in_progress_stub["output"] = []

    yield _sse("response.created", {"type": "response.created", "response": in_progress_stub})
    yield _sse("response.in_progress", {"type": "response.in_progress", "response": in_progress_stub})

    for out_idx, item in enumerate(resp_obj.get("output") or []):
        item_type = item.get("type")
        item_id = item.get("id", f"item_{out_idx}")
        added_item = dict(item)
        if item_type == "message":
            added_item["status"] = "in_progress"
            added_item["content"] = []
        elif item_type == "function_call":
            added_item["status"] = "in_progress"
            added_item["arguments"] = ""
        elif item_type == "custom_tool_call":
            added_item["status"] = "in_progress"
            added_item["input"] = ""
        elif item_type == "reasoning":
            added_item["summary"] = []
        yield _sse(
            "response.output_item.added",
            {"type": "response.output_item.added", "output_index": out_idx, "item": added_item},
        )
        if item_type == "message":
            for c_idx, part in enumerate(item.get("content") or []):
                if part.get("type") == "output_text":
                    empty_part = {"type": "output_text", "text": "", "annotations": []}
                    yield _sse(
                        "response.content_part.added",
                        {
                            "type": "response.content_part.added",
                            "item_id": item_id,
                            "output_index": out_idx,
                            "content_index": c_idx,
                            "part": empty_part,
                        },
                    )
                    if part.get("text"):
                        yield _sse(
                            "response.output_text.delta",
                            {
                                "type": "response.output_text.delta",
                                "item_id": item_id,
                                "output_index": out_idx,
                                "content_index": c_idx,
                                "delta": part["text"],
                            },
                        )
                    yield _sse(
                        "response.output_text.done",
                        {
                            "type": "response.output_text.done",
                            "item_id": item_id,
                            "output_index": out_idx,
                            "content_index": c_idx,
                            "text": part.get("text", ""),
                        },
                    )
                    yield _sse(
                        "response.content_part.done",
                        {
                            "type": "response.content_part.done",
                            "item_id": item_id,
                            "output_index": out_idx,
                            "content_index": c_idx,
                            "part": part,
                        },
                    )
        elif item_type == "function_call":
            args = item.get("arguments", "{}")
            yield _sse(
                "response.function_call_arguments.delta",
                {
                    "type": "response.function_call_arguments.delta",
                    "item_id": item_id,
                    "output_index": out_idx,
                    "delta": args,
                },
            )
            yield _sse(
                "response.function_call_arguments.done",
                {
                    "type": "response.function_call_arguments.done",
                    "item_id": item_id,
                    "output_index": out_idx,
                    "arguments": args,
                },
            )
        elif item_type == "custom_tool_call":
            inp = item.get("input", "")
            yield _sse(
                "response.custom_tool_call_input.delta",
                {
                    "type": "response.custom_tool_call_input.delta",
                    "item_id": item_id,
                    "output_index": out_idx,
                    "delta": inp,
                },
            )
            yield _sse(
                "response.custom_tool_call_input.done",
                {
                    "type": "response.custom_tool_call_input.done",
                    "item_id": item_id,
                    "output_index": out_idx,
                    "input": inp,
                },
            )
        elif item_type == "reasoning":
            for s_idx, part in enumerate(item.get("summary") or []):
                if isinstance(part, dict) and part.get("type") == "summary_text":
                    empty_part = {"type": "summary_text", "text": ""}
                    yield _sse(
                        "response.reasoning_summary_part.added",
                        {
                            "type": "response.reasoning_summary_part.added",
                            "item_id": item_id,
                            "output_index": out_idx,
                            "summary_index": s_idx,
                            "part": empty_part,
                        },
                    )
                    if part.get("text"):
                        yield _sse(
                            "response.reasoning_summary_text.delta",
                            {
                                "type": "response.reasoning_summary_text.delta",
                                "item_id": item_id,
                                "output_index": out_idx,
                                "summary_index": s_idx,
                                "delta": part["text"],
                            },
                        )
                    yield _sse(
                        "response.reasoning_summary_text.done",
                        {
                            "type": "response.reasoning_summary_text.done",
                            "item_id": item_id,
                            "output_index": out_idx,
                            "summary_index": s_idx,
                            "text": part.get("text", ""),
                        },
                    )
                    yield _sse(
                        "response.reasoning_summary_part.done",
                        {
                            "type": "response.reasoning_summary_part.done",
                            "item_id": item_id,
                            "output_index": out_idx,
                            "summary_index": s_idx,
                            "part": part,
                        },
                    )
        yield _sse(
            "response.output_item.done",
            {"type": "response.output_item.done", "output_index": out_idx, "item": item},
        )

    terminal_event = "response.incomplete" if resp_obj.get("status") == "incomplete" else "response.completed"
    yield _sse(terminal_event, {"type": terminal_event, "response": resp_obj})
