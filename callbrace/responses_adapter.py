"""OpenAI Responses API (`/v1/responses`) <-> Chat Completions translator.

Allows clients such as Codex CLI and the OpenAI Agents SDK to route through
CallBrace's full schema-sanitization, tool-repair, reasoning-cache, and retry pipeline
against local backends (Ollama, llama.cpp, LM Studio, vLLM) with zero external dependencies.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Iterator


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


def _convert_responses_tools(raw_tools: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_tools, list):
        return []
    out: list[dict[str, Any]] = []
    for t in raw_tools:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function" and isinstance(t.get("function"), dict):
            out.append(t)
            continue
        if t.get("type") == "function" and isinstance(t.get("name"), str):
            fn: dict[str, Any] = {
                "name": t["name"],
                "parameters": t.get("parameters") or {"type": "object", "properties": {}},
            }
            if t.get("description"):
                fn["description"] = t["description"]
            if "strict" in t:
                fn["strict"] = t["strict"]
            out.append({"type": "function", "function": fn})
    return out


def _convert_responses_tool_choice(choice: Any) -> Any:
    if choice is None or isinstance(choice, str):
        return choice
    if isinstance(choice, dict):
        if choice.get("type") == "function" and isinstance(choice.get("name"), str):
            return {"type": "function", "function": {"name": choice["name"]}}
    return choice


def responses_request_to_chat(body: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Translate an OpenAI `/v1/responses` request payload into `/v1/chat/completions` format."""
    rules: list[str] = ["adapter_responses_api"]
    messages: list[dict[str, Any]] = []

    instructions = body.get("instructions")
    if isinstance(instructions, str) and instructions.strip():
        messages.append({"role": "system", "content": instructions})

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
                # Skip echoed reasoning summary items so they never turn into bogus empty user messages
                continue
            if item_type == "function_call":
                call_id = str(item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:12]}")
                if not item.get("id"):
                    item = {**item, "id": f"fc_{call_id}"}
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

            _flush_calls()

            if item_type == "function_call_output":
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

    tools = _convert_responses_tools(body.get("tools"))
    if tools:
        chat_payload["tools"] = tools

    if "tool_choice" in body and body["tool_choice"] is not None:
        chat_payload["tool_choice"] = _convert_responses_tool_choice(body["tool_choice"])

    # Map text.format (Structured Outputs in Responses API) -> response_format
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

    return chat_payload, rules


def chat_response_to_responses(
    chat_resp: dict[str, Any],
    *,
    req_model: str,
    parallel_tool_calls: bool = True,
    previous_response_id: str | None = None,
) -> dict[str, Any]:
    """Convert a repaired OpenAI ChatCompletion dict into an OpenAI `/v1/responses` object."""
    resp_id = f"resp_{uuid.uuid4().hex[:16]}"
    created_at = int(chat_resp.get("created") or time.time())
    model = str(chat_resp.get("model") or req_model)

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
        call_id = str(tc.get("id") or f"call_{uuid.uuid4().hex[:12]}")
        args = fn.get("arguments", "{}")
        if not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)
        output.append(
            {
                "id": f"fc_{uuid.uuid4().hex[:12]}",
                "type": "function_call",
                "status": "completed",
                "call_id": call_id,
                "name": str(fn.get("name") or ""),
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
        "store": False,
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
        yield _sse(
            "response.output_item.done",
            {"type": "response.output_item.done", "output_index": out_idx, "item": item},
        )

    terminal_event = "response.incomplete" if resp_obj.get("status") == "incomplete" else "response.completed"
    yield _sse(terminal_event, {"type": terminal_event, "response": resp_obj})
