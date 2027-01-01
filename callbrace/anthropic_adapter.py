"""Anthropic Messages API (`/v1/messages`) <-> OpenAI Chat Completions translator.

Zero-LiteLLM native adapter enabling Claude Code and Anthropic SDK clients to use
local models through CallBrace's full schema-sanitization, tool-repair, and retry pipeline:
- Translates Anthropic `system`, `messages` (`text`, `thinking`, `tool_use`, `tool_result`),
  `tools` (`input_schema`), and `tool_choice`.
- Strips Anthropic server-side tools without `input_schema` (web_search_*, web_fetch*,
  computer_*, text_editor_*, bash_*) that cause 400 on local backends (vllm#46790).
- Strips `x-anthropic-billing-header` lines from `system` text (vllm#70490).
- Forwards `thinking` (`enabled`/`adaptive`/`disabled`) and `output_config.effort` for
  per-backend translation.
- Re-roles embedded `role: "system"` reminders inside `messages[]` to `user` to preserve
  Ollama / llama.cpp KV prefix-cache stability (ollama/ollama#18431).
- Normalizes `cache_read_input_tokens` so `input_tokens` never double-counts cached tokens
  (lmstudio#2569).
- Emits stateful Anthropic SSE lifecycle events with non-empty thinking signature.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any, Iterator
from urllib.parse import urlparse

_ALLOWED_IMAGE_MIMES = frozenset({
    "image/jpeg",
    "image/png",
    "image/gif",
    "image/webp",
})


def _sanitize_image_url(url: str) -> str:
    """Allow only safe http(s) or allowlisted image data URIs."""
    raw = url.strip()
    if not raw:
        return ""
    lower = raw.lower()
    if lower.startswith("data:"):
        mime = lower[5:].split(";", 1)[0].split(",", 1)[0].strip()
        if mime in _ALLOWED_IMAGE_MIMES:
            return raw
        return ""
    parsed = urlparse(raw)
    if parsed.scheme.lower() in ("http", "https") and parsed.netloc:
        return raw
    return ""

_BILLING_HEADER_RE = re.compile(r"(?im)^[ \t]*x-anthropic-billing-header\s*:[^\n]*\n?")
_SERVER_TOOL_PREFIXES = (
    "web_search",
    "web_fetch",
    "computer_",
    "text_editor_",
    "bash_",
    "code_execution",
)


_ANTHROPIC_BETA_FIELDS = frozenset({
    "context_management",
    "compaction",
    "container",
    "betas",
    "anthropic_beta",
    "mcp_servers",
})


def _strip_cache_control(obj: Any, _depth: int = 0) -> Any:
    if _depth >= 32:
        return obj
    if isinstance(obj, dict):
        return {
            k: _strip_cache_control(v, _depth + 1)
            for k, v in obj.items()
            if k not in ("cache_control", "defer_loading")
        }
    if isinstance(obj, list):
        return [_strip_cache_control(i, _depth + 1) for i in obj]
    return obj


def _extract_system_text(system: Any) -> tuple[str, bool]:
    raw = ""
    if isinstance(system, str):
        raw = system
    elif isinstance(system, list):
        parts: list[str] = []
        for blk in system:
            if isinstance(blk, str):
                parts.append(blk)
            elif isinstance(blk, dict) and isinstance(blk.get("text"), str):
                parts.append(blk["text"])
        raw = "\n\n".join(parts)

    if not raw:
        return "", False
    cleaned, count = _BILLING_HEADER_RE.subn("", raw)
    return cleaned.strip(), count > 0


def _is_anthropic_server_tool(t: dict[str, Any]) -> bool:
    ttype = str(t.get("type") or "").strip().lower()
    if any(ttype.startswith(p) for p in _SERVER_TOOL_PREFIXES):
        return True
    if "input_schema" in t and isinstance(t.get("input_schema"), dict):
        return False
    return True


def _convert_anthropic_tools(raw_tools: Any, rules: list[str]) -> list[dict[str, Any]]:
    if not isinstance(raw_tools, list):
        return []
    out: list[dict[str, Any]] = []
    stripped_server = False
    for t in raw_tools:
        if not isinstance(t, dict):
            continue
        if _is_anthropic_server_tool(t):
            stripped_server = True
            continue
        if not isinstance(t.get("name"), str):
            continue
        fn: dict[str, Any] = {
            "name": t["name"],
            "parameters": _strip_cache_control(t.get("input_schema") or {"type": "object", "properties": {}}),
        }
        if t.get("description"):
            fn["description"] = t["description"]
        out.append({"type": "function", "function": fn})
    if stripped_server:
        rules.append("anthropic_strip_server_tools")
    return out


def _convert_anthropic_tool_choice(choice: Any) -> Any:
    if not isinstance(choice, dict):
        return None
    ctype = choice.get("type")
    if ctype == "auto":
        return "auto"
    if ctype == "any":
        return "required"
    if ctype == "none":
        return "none"
    if ctype == "tool" and isinstance(choice.get("name"), str):
        return {"type": "function", "function": {"name": choice["name"]}}
    return None


def anthropic_request_to_chat(body: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Translate an Anthropic `/v1/messages` request into `/v1/chat/completions` format."""
    rules: list[str] = ["adapter_anthropic_messages"]
    messages: list[dict[str, Any]] = []

    sys_text, stripped_billing = _extract_system_text(body.get("system"))
    if stripped_billing:
        rules.append("anthropic_strip_billing_header")
    if sys_text:
        messages.append({"role": "system", "content": sys_text})

    rerolled_embedded_sys = False
    raw_msgs = body.get("messages")
    for msg in (raw_msgs if isinstance(raw_msgs, list) else []):
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user")
        content = msg.get("content")

        if role == "system":
            role = "user"
            rerolled_embedded_sys = True

        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue

        if not isinstance(content, list):
            messages.append({"role": role, "content": ""})
            continue

        if role == "assistant":
            text_parts: list[str] = []
            thinking_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "text" and isinstance(blk.get("text"), str):
                    text_parts.append(blk["text"])
                elif btype == "thinking" and isinstance(blk.get("thinking"), str):
                    thinking_parts.append(blk["thinking"])
                elif btype == "tool_use":
                    tc_id = str(blk.get("id") or f"toolu_{uuid.uuid4().hex[:12]}")
                    inp = blk.get("input")
                    args_str = inp if isinstance(inp, str) else json.dumps(inp if inp is not None else {}, ensure_ascii=False)
                    tool_calls.append(
                        {
                            "id": tc_id,
                            "type": "function",
                            "function": {
                                "name": str(blk.get("name") or ""),
                                "arguments": args_str,
                            },
                        }
                    )
            out_msg: dict[str, Any] = {
                "role": "assistant",
                "content": "\n".join(text_parts) if text_parts else None,
            }
            if thinking_parts:
                out_msg["reasoning_content"] = "\n".join(thinking_parts)
            if tool_calls:
                out_msg["tool_calls"] = tool_calls
            messages.append(out_msg)
        else:
            user_text_parts: list[str] = []
            user_content_parts: list[dict[str, Any]] = []
            has_multimodal = False
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "tool_result":
                    tool_use_id = str(blk.get("tool_use_id") or "")
                    res_content = blk.get("content", "")
                    if isinstance(res_content, list):
                        tr_texts: list[str] = []
                        for p in res_content:
                            if not isinstance(p, dict):
                                continue
                            ptype = p.get("type")
                            if ptype == "text":
                                tr_texts.append(str(p.get("text", "")))
                            elif ptype == "image" and isinstance(p.get("source"), dict):
                                src = p["source"]
                                if src.get("type") == "base64" and src.get("data"):
                                    raw_mt = str(src.get("media_type") or "image/png").split(";", 1)[0].strip().lower()
                                    if raw_mt in _ALLOWED_IMAGE_MIMES:
                                        user_content_parts.append(
                                            {
                                                "type": "image_url",
                                                "image_url": {"url": f"data:{raw_mt};base64,{src['data']}"},
                                            }
                                        )
                                        has_multimodal = True
                                        tr_texts.append(f"[image attached: {raw_mt}]")
                                elif src.get("type") == "url" and src.get("url"):
                                    safe_u = _sanitize_image_url(str(src["url"]))
                                    if safe_u:
                                        user_content_parts.append(
                                            {
                                                "type": "image_url",
                                                "image_url": {"url": safe_u},
                                            }
                                        )
                                        has_multimodal = True
                                        tr_texts.append(f"[image attached: {safe_u}]")
                            elif ptype == "tool_reference":
                                tname = p.get("tool_name") or p.get("name") or ""
                                if tname:
                                    tr_texts.append(f"[tool_reference: {tname}]")
                                rules.append("anthropic_strip_tool_reference")
                        res_str = "\n".join(tr_texts)
                    elif isinstance(res_content, str):
                        res_str = res_content
                    else:
                        res_str = json.dumps(res_content, ensure_ascii=False)
                    if blk.get("is_error") and not res_str.startswith("Error:"):
                        res_str = f"Error: {res_str}" if res_str else "Error: Tool execution failed."
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_use_id,
                            "content": res_str,
                        }
                    )
                elif btype == "text" and isinstance(blk.get("text"), str):
                    user_text_parts.append(blk["text"])
                    user_content_parts.append({"type": "text", "text": blk["text"]})
                elif btype == "image" and isinstance(blk.get("source"), dict):
                    src = blk["source"]
                    if src.get("type") == "base64" and src.get("data"):
                        raw_mt = str(src.get("media_type") or "image/png").split(";", 1)[0].strip().lower()
                        if raw_mt in _ALLOWED_IMAGE_MIMES:
                            user_content_parts.append(
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:{raw_mt};base64,{src['data']}"},
                                }
                            )
                            has_multimodal = True
                    elif src.get("type") == "url" and src.get("url"):
                        safe_u = _sanitize_image_url(str(src["url"]))
                        if safe_u:
                            user_content_parts.append(
                                {
                                    "type": "image_url",
                                    "image_url": {"url": safe_u},
                                }
                            )
                            has_multimodal = True
            if has_multimodal and user_content_parts:
                messages.append({"role": "user", "content": user_content_parts})
            elif user_text_parts:
                messages.append({"role": "user", "content": "\n".join(user_text_parts)})

    if rerolled_embedded_sys:
        rules.append("anthropic_rerole_embedded_system")

    chat_payload: dict[str, Any] = {
        "model": body.get("model", "unknown"),
        "messages": messages,
        "stream": False,
    }
    if body.get("max_tokens") is not None:
        chat_payload["max_tokens"] = body["max_tokens"]
    if body.get("temperature") is not None:
        chat_payload["temperature"] = body["temperature"]
    if body.get("top_p") is not None:
        chat_payload["top_p"] = body["top_p"]
    if body.get("stop_sequences"):
        chat_payload["stop"] = body["stop_sequences"]
    if "thinking" in body and body["thinking"] is not None:
        chat_payload["thinking"] = body["thinking"]
    if isinstance(body.get("output_config"), dict):
        chat_payload["output_config"] = body["output_config"]

    tools = _convert_anthropic_tools(body.get("tools"), rules)
    if tools:
        chat_payload["tools"] = tools

    raw_tc = body.get("tool_choice")
    tc = _convert_anthropic_tool_choice(raw_tc)
    if tc is not None:
        chat_payload["tool_choice"] = tc
    if isinstance(raw_tc, dict) and raw_tc.get("disable_parallel_tool_use") is True:
        chat_payload["parallel_tool_calls"] = False

    if any(k in body for k in _ANTHROPIC_BETA_FIELDS):
        rules.append("anthropic_strip_beta_compaction")

    return chat_payload, list(dict.fromkeys(rules))


def chat_response_to_anthropic(
    chat_resp: dict[str, Any],
    *,
    req_model: str,
) -> dict[str, Any]:
    """Convert a repaired OpenAI ChatCompletion dict into an Anthropic `/v1/messages` response."""
    msg_id = f"msg_{uuid.uuid4().hex[:16]}"
    model = str(chat_resp.get("model") or req_model)

    choices = chat_resp.get("choices") or []
    choice = choices[0] if choices and isinstance(choices[0], dict) else {}
    msg = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    finish_reason = choice.get("finish_reason") or "stop"

    content_blocks: list[dict[str, Any]] = []

    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    if isinstance(reasoning, str) and reasoning:
        content_blocks.append(
            {
                "type": "thinking",
                "thinking": reasoning,
                "signature": "callbrace_local_thinking",
            }
        )

    text = msg.get("content")
    if isinstance(text, str) and text:
        content_blocks.append({"type": "text", "text": text})

    tool_calls = msg.get("tool_calls") or []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        tc_name = str(fn.get("name") or "").strip()
        if not tc_name:
            continue
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, dict):
            inp_obj = raw_args
        else:
            try:
                parsed = json.loads(str(raw_args))
                inp_obj = parsed if isinstance(parsed, dict) else {"value": parsed}
            except json.JSONDecodeError:
                inp_obj = {}
        content_blocks.append(
            {
                "type": "tool_use",
                "id": str(tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"),
                "name": tc_name,
                "input": inp_obj,
            }
        )

    if not content_blocks:
        content_blocks.append({"type": "text", "text": ""})

    if finish_reason == "length":
        stop_reason = "max_tokens"
    elif any(b.get("type") == "tool_use" for b in content_blocks):
        stop_reason = "tool_use"
    else:
        stop_reason = "end_turn"

    def _safe_int(val: Any) -> int:
        if val is None or isinstance(val, bool):
            return 0
        try:
            return max(0, int(val))
        except (TypeError, ValueError):
            return 0

    usage_in = chat_resp.get("usage") if isinstance(chat_resp.get("usage"), dict) else {}
    raw_in_tok = _safe_int(usage_in.get("prompt_tokens"))
    out_tok = _safe_int(usage_in.get("completion_tokens"))
    prompt_details = (
        usage_in.get("prompt_tokens_details")
        if isinstance(usage_in.get("prompt_tokens_details"), dict)
        else {}
    )
    openai_cached_tok = _safe_int(prompt_details.get("cached_tokens"))
    anthropic_cached_tok = _safe_int(usage_in.get("cache_read_input_tokens"))
    cached_tok = openai_cached_tok or anthropic_cached_tok
    cache_create_tok = _safe_int(usage_in.get("cache_creation_input_tokens"))

    # Normalize LM Studio / OpenAI prompt_tokens (which include cached_tokens) to Anthropic's
    # non-cached `input_tokens` so Claude Code doesn't double-count (lmstudio#2569).
    # Only subtract when cached tokens came from OpenAI prompt_tokens_details.cached_tokens,
    # not when the backend already emitted separate Anthropic cache_read_input_tokens.
    if openai_cached_tok > 0:
        in_tok = max(0, raw_in_tok - openai_cached_tok)
    else:
        in_tok = raw_in_tok

    return {
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content_blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cache_creation_input_tokens": cache_create_tok,
            "cache_read_input_tokens": cached_tok,
        },
    }


def anthropic_to_sse_chunks(msg_obj: dict[str, Any]) -> Iterator[bytes]:
    """Emit spec-compliant stateful Anthropic Messages SSE events."""

    def _sse(event_name: str, payload: dict[str, Any]) -> bytes:
        return (
            f"event: {event_name}\n"
            f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        ).encode("utf-8")

    usage = msg_obj.get("usage") or {"input_tokens": 0, "output_tokens": 0}
    start_msg = {
        "id": msg_obj.get("id"),
        "type": "message",
        "role": "assistant",
        "model": msg_obj.get("model"),
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": 0,
            "cache_creation_input_tokens": usage.get("cache_creation_input_tokens", 0),
            "cache_read_input_tokens": usage.get("cache_read_input_tokens", 0),
        },
    }
    yield _sse("message_start", {"type": "message_start", "message": start_msg})

    for idx, blk in enumerate(msg_obj.get("content") or []):
        btype = blk.get("type")
        if btype == "thinking":
            sig = str(blk.get("signature") or "callbrace_local_thinking")
            yield _sse(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": {"type": "thinking", "thinking": "", "signature": ""},
                },
            )
            if blk.get("thinking"):
                yield _sse(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": {"type": "thinking_delta", "thinking": blk["thinking"]},
                    },
                )
            yield _sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": {"type": "signature_delta", "signature": sig},
                },
            )
            yield _sse("content_block_stop", {"type": "content_block_stop", "index": idx})
        elif btype == "text":
            yield _sse(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": {"type": "text", "text": ""},
                },
            )
            if blk.get("text"):
                yield _sse(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": {"type": "text_delta", "text": blk["text"]},
                    },
                )
            yield _sse("content_block_stop", {"type": "content_block_stop", "index": idx})
        elif btype == "tool_use":
            yield _sse(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": {
                        "type": "tool_use",
                        "id": blk.get("id", f"toolu_{idx}"),
                        "name": blk.get("name", ""),
                        "input": {},
                    },
                },
            )
            partial_json = json.dumps(blk.get("input", {}), ensure_ascii=False)
            yield _sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": {"type": "input_json_delta", "partial_json": partial_json},
                },
            )
            yield _sse("content_block_stop", {"type": "content_block_stop", "index": idx})

    yield _sse(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {
                "stop_reason": msg_obj.get("stop_reason", "end_turn"),
                "stop_sequence": None,
            },
            "usage": {"output_tokens": usage.get("output_tokens", 0)},
        },
    )
    yield _sse("message_stop", {"type": "message_stop"})
