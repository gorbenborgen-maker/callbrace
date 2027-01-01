"""FastAPI OpenAI/Anthropic/Responses repair proxy for local LLM tool calling, MCP, and Structured Outputs."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import ipaddress
import json
import logging
import os
import posixpath
import unicodedata
import re
import secrets
import threading
import time
import uuid
from urllib.parse import unquote, urlparse
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Query, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from starlette.background import BackgroundTask
from rich.console import Console

from . import __version__
from .anthropic_adapter import (
    anthropic_request_to_chat,
    anthropic_to_sse_chunks,
    chat_response_to_anthropic,
)
from .config import ProxyConfig, ResolvedRoute, _is_blocked_ip, load_config_from_toml
from .inspector_ui import render_inspector_html
from .prompt_tools import (
    convert_payload_to_prompt_tools,
    is_no_tools_400,
    parse_tool_choice,
    should_default_prompt_tools,
)
from .request_normalizer import normalize_messages
from .response_repair import repair_chat_response
from .backend_compat import (
    apply_harmony_gbnf_bypass,
    is_no_thinking_400,
    normalize_reasoning_response,
    strip_thinking_fields,
    ollama_native_to_openai_chat,
    openai_chat_to_ollama_native,
    should_use_ollama_native_chat,
    strip_beta_compaction_fields,
    strip_ollama_fields_for_non_ollama,
    translate_thinking_params,
)
from .policy_firewall import (
    evaluate_tool_calls,
    neutralize_tool_tags,
    wrap_untrusted_tool_outputs,
)
from .vram_monitor import OllamaVRAMMonitor
from .context_guard import prune_tools_by_relevance, truncate_tool_results
from .responses_adapter import (
    ResponseStore,
    chat_response_to_responses,
    extract_custom_tool_names,
    responses_output_to_chat_messages,
    responses_request_to_chat,
    responses_to_sse_chunks,
)
from .schema_sanitizer import sanitize_tools
from .sse import StreamToolCallReindexer, _update_ws_count, completion_to_sse_chunks, guard_sse_line_stream
from .stats import RepairStats
from .structured_outputs import (
    has_json_response_format,
    repair_structured_response,
    sanitize_response_format,
)
from .traces import (
    TraceStore,
    build_trace_entry,
    detect_context_warning,
    estimate_prompt_tokens,
    print_rich_trace,
    redact_secrets,
    summarize_message_preview,
)

logger = logging.getLogger("callbrace")


class _QuietInternalAccessFilter(logging.Filter):
    """Suppress noisy uvicorn access logs from Web Inspector polling and favicon requests."""

    _MUTED_PREFIXES = (
        '"GET /_callbrace/',
        '"GET /favicon.ico',
    )

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:
            return True
        return not any(p in msg for p in self._MUTED_PREFIXES)


def _install_quiet_access_filter() -> None:
    access_logger = logging.getLogger("uvicorn.access")
    if not any(isinstance(f, _QuietInternalAccessFilter) for f in access_logger.filters):
        access_logger.addFilter(_QuietInternalAccessFilter())


class _ReasoningCache:
    """Thread-safe LRU cache mapping `(session_key, tool_call.id) -> reasoning_content`.

    Scopes entries to the conversation prefix (system + first user message hash) so
    deterministic backend IDs like `call_0` never collide or leak reasoning across
    unrelated sessions (open-webui#23175, opencode#24722).
    """

    def __init__(self, maxsize: int = 512) -> None:
        self._lock = threading.Lock()
        self._maxsize = max(1, maxsize)
        self._data: OrderedDict[tuple[str, str], str] = OrderedDict()

    @staticmethod
    def session_key(messages: Any) -> str:
        if not isinstance(messages, list):
            return "default"
        anchor: list[Any] = []
        user_count = 0
        for m in messages:
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            if role == "system":
                anchor.append(("system", m.get("content", "")))
            elif role == "user":
                anchor.append(("user", m.get("content", "")))
                user_count += 1
                if user_count >= 3:
                    break
            elif role == "assistant" and user_count > 0:
                break
        raw = json.dumps(anchor, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    _MAX_ENTRY_CHARS = 32768

    def remember_from_response(
        self,
        resp_json: dict[str, Any] | None,
        messages: Any = None,
    ) -> None:
        if not isinstance(resp_json, dict):
            return
        raw_choices = resp_json.get("choices")
        choices = raw_choices if isinstance(raw_choices, list) else []
        if not choices or not isinstance(choices[0], dict):
            return
        msg = choices[0].get("message")
        if not isinstance(msg, dict):
            return
        reasoning = msg.get("reasoning_content") or msg.get("reasoning")
        if not isinstance(reasoning, str) or not reasoning.strip():
            return
        if len(reasoning) > self._MAX_ENTRY_CHARS:
            reasoning = reasoning[: self._MAX_ENTRY_CHARS]
        tcs = msg.get("tool_calls") or []
        if not isinstance(tcs, list) or not tcs:
            return
        skey = self.session_key(messages)
        with self._lock:
            for tc in tcs:
                if isinstance(tc, dict) and isinstance(tc.get("id"), str) and tc["id"].strip():
                    key = (skey, tc["id"].strip())
                    self._data[key] = reasoning
                    self._data.move_to_end(key)
                    while len(self._data) > self._maxsize:
                        self._data.popitem(last=False)

    def reinject_into_messages(self, messages: Any) -> bool:
        if not isinstance(messages, list):
            return False
        skey = self.session_key(messages)
        reinjected = False
        with self._lock:
            for msg in messages:
                if not isinstance(msg, dict) or msg.get("role") != "assistant":
                    continue
                if msg.get("reasoning_content") or msg.get("reasoning"):
                    continue
                tcs = msg.get("tool_calls")
                if not isinstance(tcs, list) or not tcs:
                    continue
                for tc in tcs:
                    if isinstance(tc, dict) and isinstance(tc.get("id"), str):
                        key = (skey, tc["id"].strip())
                        cached = self._data.get(key)
                        if cached:
                            msg["reasoning_content"] = cached
                            self._data.move_to_end(key)
                            reinjected = True
                            break
        return reinjected


class _PrefixCacheTracker:
    """Proxy-side heuristic tracking KV-cache prefix stability (system prompt + tool schemas).

    Keeps a small per-model LRU set of recent prefixes (`max_slots=4`) so two concurrent
    clients hitting the same model do not cause false KV:MISS ping-pong.
    """

    def __init__(self, max_slots: int = 4, max_models: int = 256) -> None:
        self._lock = threading.Lock()
        self._max_slots = max(1, max_slots)
        self._max_models = max(16, max_models)
        self._recent: OrderedDict[str, OrderedDict[tuple[str, str], None]] = OrderedDict()

    @staticmethod
    def _hash_obj(obj: Any) -> str:
        raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def check(self, cache_key: str, payload: dict[str, Any]) -> tuple[str, str | None]:
        messages = payload.get("messages") if isinstance(payload.get("messages"), list) else []
        sys_msgs = [
            m.get("content", "")
            for m in messages
            if isinstance(m, dict) and m.get("role") == "system"
        ]
        sys_hash = self._hash_obj(sys_msgs)
        tools_hash = self._hash_obj(payload.get("tools") or [])
        pair = (sys_hash, tools_hash)

        with self._lock:
            slots = self._recent.get(cache_key)
            if slots is None:
                slots = OrderedDict()
                slots[pair] = None
                self._recent[cache_key] = slots
                self._recent.move_to_end(cache_key)
                while len(self._recent) > self._max_models:
                    self._recent.popitem(last=False)
                return "cold", None

            self._recent.move_to_end(cache_key)
            if pair in slots:
                slots.move_to_end(pair)
                return "hit", None

            prev_sys, prev_tools = next(reversed(slots))
            slots[pair] = None
            while len(slots) > self._max_slots:
                slots.popitem(last=False)

        sys_changed = prev_sys != sys_hash
        tools_changed = prev_tools != tools_hash

        if sys_changed and tools_changed:
            return "miss", "System prompt and tool schemas changed since previous request"
        if tools_changed:
            return "miss", "Tool schemas changed since previous request (KV prefix invalidated)"
        return "miss", "System prompt changed since previous request (KV prefix invalidated)"


def _canonical_call_signature(tool_calls: Any) -> tuple[tuple[str, str], ...]:
    """Return a deterministic sorted signature of `(name, canonical_args_json)` for loop detection."""
    if not isinstance(tool_calls, list) or not tool_calls:
        return ()
    sig: list[tuple[str, str]] = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function")
        if not isinstance(fn, dict):
            continue
        name = str(fn.get("name") or "").strip()
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args)
                norm_args = json.dumps(parsed, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            except json.JSONDecodeError:
                norm_args = raw_args.strip()
        else:
            norm_args = json.dumps(raw_args, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        sig.append((name, norm_args))
    return tuple(sorted(sig))


def _check_and_break_loop(
    messages: Any,
    resp_json: dict[str, Any] | None,
    loop_guard_max: int,
) -> str | None:
    """Detect N identical consecutive `(tool_name, args)` calls and break the loop cleanly."""
    if loop_guard_max <= 0 or not isinstance(resp_json, dict) or not isinstance(messages, list):
        return None
    choices = resp_json.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return None
    msg = choices[0].get("message")
    if not isinstance(msg, dict):
        return None
    tcs = msg.get("tool_calls")
    current_sig = _canonical_call_signature(tcs)
    if not current_sig:
        return None

    # Compare both (tool_name, args) AND intervening tool_result outputs so legitimate polling
    # (e.g. build status / logs changing between checks) is never falsely halted as an infinite loop.
    streak = 0
    last_tool_outputs: tuple[str, ...] | None = None
    cur_tool_outputs: list[str] = []
    for hist in reversed(messages):
        if not isinstance(hist, dict):
            continue
        role = hist.get("role")
        if role == "tool":
            c = hist.get("content")
            cur_tool_outputs.append(c if isinstance(c, str) else json.dumps(c, sort_keys=True, ensure_ascii=False))
            continue
        if role == "assistant" and hist.get("tool_calls"):
            hist_sig = _canonical_call_signature(hist.get("tool_calls"))
            if hist_sig == current_sig:
                out_sig = tuple(cur_tool_outputs)
                if last_tool_outputs is not None and out_sig != last_tool_outputs:
                    break
                last_tool_outputs = out_sig
                cur_tool_outputs = []
                streak += 1
                continue
        break

    total_attempts = streak + 1
    if total_attempts < loop_guard_max:
        return None

    names = ", ".join(sorted({name for name, _ in current_sig if name}))
    warning = (
        f"Loop detected: tool '{names}' called {total_attempts} times consecutively "
        f"with identical arguments (threshold: {loop_guard_max})."
    )
    msg.pop("tool_calls", None)
    msg["content"] = (
        f"[CallBrace Loop Guard] Stopped repeated identical call to '{names}' "
        f"({total_attempts} consecutive identical attempts). "
        "Inspect the previous tool output and try a different approach or ask the user."
    )
    choices[0]["finish_reason"] = "stop"
    return warning


_UPSTREAM_TOOL_PARSE_MARKERS = (
    "invalid arguments in call to tool",
    "invalid character",
    "looking for beginning of",
    "failed to parse tool",
    "error parsing tool",
    "unmarshal",
    "unexpected end of json",
)

_SMART_STREAM_TOOL_TRIGGERS = (
    "<tool_call",
    "<function",
    "[tool_calls]",
    "[args]",
    "```",
)


def _looks_like_tool_prefix(text: str) -> bool:
    """Return True if the buffered stream prefix could be an inline tool call or fenced JSON."""
    stripped = text.lstrip()
    if not stripped:
        return False
    if stripped[0] in ("<", "{", "[", "`"):
        return True
    low = stripped.lower()
    return any(tok in low for tok in _SMART_STREAM_TOOL_TRIGGERS)


def _is_retryable_tool_parse_500(status_code: int, body_text: str) -> bool:
    if status_code < 500:
        return False
    low = body_text.lower()
    return any(marker in low for marker in _UPSTREAM_TOOL_PARSE_MARKERS)


def _is_empty_response(resp_json: dict[str, Any]) -> bool:
    """Return True if upstream returned HTTP 200 with empty content AND no tool_calls."""
    choices = resp_json.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return False
    msg = choices[0].get("message")
    if not isinstance(msg, dict):
        return False
    raw_content = msg.get("content")
    if isinstance(raw_content, str):
        has_content = bool(raw_content.strip())
    elif isinstance(raw_content, list):
        has_content = bool(raw_content)
    else:
        has_content = bool(raw_content)
    has_calls = bool(msg.get("tool_calls"))
    return (not has_content) and (not has_calls)


def _extract_usage_tokens(
    resp_json: dict[str, Any] | None,
    est_prompt_tokens: int,
) -> tuple[int | None, int | None, bool]:
    """Return (prompt_tokens, completion_tokens, is_estimated) from upstream JSON or estimate."""
    if isinstance(resp_json, dict) and isinstance(resp_json.get("usage"), dict):
        usage = resp_json["usage"]
        pt = usage.get("prompt_tokens")
        ct = usage.get("completion_tokens")
        if isinstance(pt, int) and not isinstance(pt, bool) and pt > 0:
            valid_ct = ct if (isinstance(ct, int) and not isinstance(ct, bool) and ct >= 0) else None
            return pt, valid_ct, False
    if isinstance(est_prompt_tokens, int) and not isinstance(est_prompt_tokens, bool) and est_prompt_tokens > 0:
        return est_prompt_tokens, None, True
    return None, None, False


def _check_tool_choice_errors(
    resp_json: dict[str, Any],
    choice_mode: str,
    required_fn: str | None,
) -> list[str]:
    """Check whether response violated an explicit tool_choice constraint."""
    if choice_mode not in ("required", "function"):
        return []
    choices = resp_json.get("choices") or []
    msg = choices[0].get("message") if choices and isinstance(choices[0], dict) else None
    tcs = msg.get("tool_calls") if isinstance(msg, dict) else None
    if not isinstance(tcs, list) or not tcs:
        if choice_mode == "function" and required_fn:
            return [f"tool_choice requires calling function '{required_fn}', but no tool call was returned"]
        return ["tool_choice='required', but model returned no tool calls"]
    if choice_mode == "function" and required_fn:
        called = [
            tc.get("function", {}).get("name")
            for tc in tcs
            if isinstance(tc, dict) and isinstance(tc.get("function"), dict)
        ]
        if required_fn not in called:
            return [f"tool_choice requires calling function '{required_fn}', but model called {called!r}"]
    return []


def _build_upstream_headers(
    request: Request,
    route: ResolvedRoute,
    *,
    is_fallback: bool = False,
    forward_client_auth: bool = False,
) -> dict[str, str]:
    headers: dict[str, str] = {"content-type": "application/json"}
    if route.api_key:
        headers["authorization"] = f"Bearer {route.api_key}"
    elif forward_client_auth or (not is_fallback and route.backend_name == "default"):
        auth = request.headers.get("authorization")
        if auth:
            headers["authorization"] = auth
        elif request.headers.get("x-api-key"):
            headers["authorization"] = f"Bearer {request.headers['x-api-key']}"
    return headers


def _bump_retry_temperature(payload: dict[str, Any]) -> None:
    """Bump temperature slightly on retries so temp=0 models don't repeat the same broken token."""
    try:
        curr = float(payload.get("temperature") or 0.0)
    except (TypeError, ValueError):
        curr = 0.0
    if curr < 0.25:
        payload["temperature"] = 0.25


def _summarize_failed_calls(failed_msg: dict[str, Any], used_prompt_tools: bool) -> str:
    """Summarize a failed assistant turn cleanly without leaking raw OpenAI id/index envelopes."""
    parts: list[str] = []
    if failed_msg.get("content"):
        parts.append(neutralize_tool_tags(str(failed_msg["content"])[:400]))
    for tc in failed_msg.get("tool_calls") or []:
        if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
            fn = tc["function"]
            name = neutralize_tool_tags(str(fn.get("name", "unknown"))[:128])
            args = neutralize_tool_tags(str(fn.get("arguments", "{}"))[:600])
            if used_prompt_tools:
                parts.append(f'<tool_call>{{"name": {json.dumps(name, ensure_ascii=False)}, "arguments": {args}}}</tool_call>')
            else:
                parts.append(f"Called {name} with arguments: {args}")
    return "\n".join(parts) or "(invalid tool call)"


def _build_retry_payload(
    original_payload: dict[str, Any],
    failed_response: dict[str, Any],
    validation_errors: list[str],
    *,
    used_prompt_tools: bool = False,
) -> dict[str, Any]:
    """Append a terse schema-correction turn for 1-shot self-healing retry."""
    retry_payload = copy.deepcopy(original_payload)
    messages = list(retry_payload.get("messages") or [])

    choices = failed_response.get("choices") or []
    if choices and isinstance(choices[0], dict):
        if choices[0].get("finish_reason") == "length":
            curr_max = retry_payload.get("max_tokens")
            if isinstance(curr_max, int) and not isinstance(curr_max, bool) and curr_max > 0:
                retry_payload["max_tokens"] = max(curr_max, min(max(curr_max * 2, 2048), 4096))
        if isinstance(choices[0].get("message"), dict):
            failed_msg = choices[0]["message"]
            messages.append(
                {
                    "role": "assistant",
                    "content": _summarize_failed_calls(failed_msg, used_prompt_tools),
                }
            )

    err_lines = "\n".join(f"- {e}" for e in validation_errors[:5])
    if used_prompt_tools:
        instruction = (
            "Your previous response failed strict tool-call validation:\n"
            f"{err_lines}\n"
            'Emit a corrected <tool_call>{"name": "...", "arguments": {...}}</tool_call> '
            "block now with concrete values matching the schema."
        )
    else:
        instruction = (
            "Your previous response failed strict tool-call validation:\n"
            f"{err_lines}\n"
            "Call the required tool now with concrete JSON argument values matching the exact schema."
        )
    messages.append({"role": "user", "content": instruction})
    retry_payload["messages"] = messages
    retry_payload["stream"] = False
    _bump_retry_temperature(retry_payload)
    return retry_payload


def _build_structured_retry_payload(
    original_payload: dict[str, Any],
    failed_response: dict[str, Any],
    validation_errors: list[str],
) -> dict[str, Any]:
    """Append a terse JSON-correction turn for Structured Outputs 1-shot retry."""
    retry_payload = copy.deepcopy(original_payload)
    messages = list(retry_payload.get("messages") or [])
    choices = failed_response.get("choices") or []
    if choices and isinstance(choices[0], dict) and isinstance(choices[0].get("message"), dict):
        content = str(choices[0]["message"].get("content") or "")[:400]
        if content:
            messages.append({"role": "assistant", "content": content})

    err_lines = "\n".join(f"- {e}" for e in validation_errors[:5])
    messages.append(
        {
            "role": "user",
            "content": (
                "Your previous JSON output failed strict schema validation:\n"
                f"{err_lines}\n"
                "Return ONLY a single valid RFC-8259 JSON object matching the required schema with no markdown or prose."
            ),
        }
    )
    retry_payload["messages"] = messages
    retry_payload["stream"] = False
    _bump_retry_temperature(retry_payload)
    return retry_payload


def _build_upstream_500_prompt_fallback_payload(
    original_payload: dict[str, Any],
    upstream_error_text: str,
) -> dict[str, Any]:
    """Bypass a crashing upstream native tool parser by switching that retry to prompt-tools mode."""
    retry_payload = convert_payload_to_prompt_tools(original_payload)
    messages = list(retry_payload.get("messages") or [])
    snippet = upstream_error_text.strip().replace("\n", " ")[:180]
    messages.append(
        {
            "role": "user",
            "content": (
                f"Note: the previous attempt hit a JSON syntax error ({snippet}). "
                "Respond now with a <tool_call> block using strictly valid double-quoted JSON "
                'for every key and string value (e.g. {"key": "value"}).'
            ),
        }
    )
    retry_payload["messages"] = messages
    retry_payload["stream"] = False
    _bump_retry_temperature(retry_payload)
    return retry_payload


def _build_empty_response_retry_payload(
    original_payload: dict[str, Any],
    *,
    used_prompt_tools: bool,
) -> dict[str, Any]:
    """Retry once when a thinking/small model exhausts max_tokens or returns an empty message."""
    retry_payload = copy.deepcopy(original_payload)
    curr_max = retry_payload.get("max_tokens")
    if isinstance(curr_max, int) and not isinstance(curr_max, bool) and curr_max > 0:
        retry_payload["max_tokens"] = max(curr_max, min(max(curr_max * 2, 2048), 4096))
    messages = list(retry_payload.get("messages") or [])
    if used_prompt_tools:
        nudge = (
            "Your previous response was empty. Keep your reasoning to 1 short sentence and "
            "immediately output the <tool_call> block (or a direct 1-sentence answer if no tool is needed)."
        )
    else:
        nudge = (
            "Your previous response was empty. Keep any reasoning very brief and immediately "
            "emit the tool call (or a direct 1-sentence answer if no tool is needed)."
        )
    messages.append({"role": "user", "content": nudge})
    retry_payload["messages"] = messages
    retry_payload["stream"] = False
    _bump_retry_temperature(retry_payload)
    return retry_payload


def _assemble_sse_events(events: list[dict[str, Any]], fallback_model: str) -> dict[str, Any]:
    """Reassemble buffered OpenAI SSE JSON chunks into a standard chat.completion dict.

    Uses `StreamToolCallReindexer` so parallel tool calls that Ollama emits with
    duplicate `index: 0` are cleanly separated into distinct slots `0, 1, 2...`.
    """
    comp_id = "chatcmpl-callbrace-stream"
    model = fallback_model
    created = int(time.time())
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    tc_acc: dict[int, dict[str, Any]] = {}
    reindexer = StreamToolCallReindexer()

    for ev in events:
        if ev.get("id"):
            comp_id = str(ev["id"])
        if ev.get("model"):
            model = str(ev["model"])
        if isinstance(ev.get("created"), int):
            created = ev["created"]
        if isinstance(ev.get("usage"), dict):
            usage = ev["usage"]
        raw_choices = ev.get("choices")
        choices = raw_choices if isinstance(raw_choices, list) else []
        if not choices or not isinstance(choices[0], dict):
            continue
        ch = choices[0]
        if ch.get("finish_reason"):
            finish_reason = str(ch["finish_reason"])
        delta = ch.get("delta")
        if not isinstance(delta, dict):
            continue
        if isinstance(delta.get("content"), str):
            content_parts.append(delta["content"])
        if isinstance(delta.get("reasoning_content"), str):
            reasoning_parts.append(delta["reasoning_content"])
        elif isinstance(delta.get("reasoning"), str):
            reasoning_parts.append(delta["reasoning"])
        for tc in delta.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            idx = reindexer.assign_index(tc)
            slot = tc_acc.setdefault(
                idx,
                {"id": f"call_{idx}", "type": "function", "function": {"name": "", "arguments": ""}},
            )
            if tc.get("id"):
                slot["id"] = str(tc["id"])
            fn = tc.get("function")
            if isinstance(fn, dict):
                if fn.get("name"):
                    slot["function"]["name"] += str(fn["name"])
                if fn.get("arguments"):
                    slot["function"]["arguments"] += str(fn["arguments"])

    msg: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(content_parts) if content_parts else None,
    }
    if reasoning_parts:
        msg["reasoning_content"] = "".join(reasoning_parts)
    if tc_acc:
        msg["tool_calls"] = [tc_acc[i] for i in sorted(tc_acc)]

    result: dict[str, Any] = {
        "id": comp_id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "finish_reason": finish_reason or ("tool_calls" if tc_acc else "stop"),
                "message": msg,
            }
        ],
    }
    if usage:
        result["usage"] = usage
    return result


async def ssrf_connect_guard(req: httpx.Request) -> None:
    """Connect-time SSRF / DNS-rebinding guard for live network requests (fail-closed)."""
    host = (req.url.host or "").strip().lower().strip("[]").split("%", 1)[0]
    if not host or host == "localhost":
        return
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None
    if ip_obj is not None:
        if _is_blocked_ip(ip_obj):
            raise httpx.ConnectError(f"Blocked upstream IP {ip_obj} by SSRF policy")
        return
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(host, None)
    except OSError as exc:
        raise httpx.ConnectError(f"DNS resolution failed for upstream host '{host}': {exc}") from exc
    if not infos:
        raise httpx.ConnectError(f"DNS resolution returned no addresses for upstream host '{host}'")
    for info in infos:
        addr = str(info[4][0]).split("%", 1)[0]
        try:
            resolved = ipaddress.ip_address(addr)
        except ValueError as exc:
            raise httpx.ConnectError(f"Unparseable resolved IP {addr!r} for upstream host '{host}'") from exc
        if _is_blocked_ip(resolved):
            raise httpx.ConnectError(f"Blocked upstream host '{host}' resolving to {resolved} by SSRF policy")


def create_app(
    config: ProxyConfig | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """Create and configure the CallBrace FastAPI application."""
    cfg = config or ProxyConfig()
    stats = RepairStats(
        cloud_cost_input_per_1m=cfg.cloud_cost_input_per_1m,
        cloud_cost_output_per_1m=cfg.cloud_cost_output_per_1m,
    )
    traces = TraceStore(maxlen=cfg.trace_history_size)
    reasoning_cache = _ReasoningCache(maxsize=512)
    response_store = ResponseStore(max_entries=500, db_path=cfg.responses_db_path)
    prefix_tracker = _PrefixCacheTracker()
    trace_console = Console() if cfg.trace else None
    _MAX_MODEL_CACHE = 256
    prompt_tools_models: OrderedDict[str, None] = OrderedDict()
    no_thinking_models: OrderedDict[str, None] = OrderedDict()
    vram_monitor = OllamaVRAMMonitor()

    def _cache_model_flag(cache: OrderedDict[str, None], key: str) -> None:
        cache[key] = None
        cache.move_to_end(key)
        while len(cache) > _MAX_MODEL_CACHE:
            cache.popitem(last=False)
    _bg_close_tasks: set[asyncio.Task[Any]] = set()
    _client_timeouts: dict[str, float] = {}
    def _file_sig(path: str) -> tuple[int, int] | None:
        try:
            st = os.stat(path)
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    reload_state: dict[str, tuple[int, int] | None] = {
        "sig": _file_sig(cfg.config_path) if cfg.config_path else None
    }

    def _make_client(base_url: str, timeout: float) -> httpx.AsyncClient:
        client_kwargs: dict[str, Any] = {
            "base_url": base_url,
            "timeout": httpx.Timeout(timeout),
            "follow_redirects": False,
        }
        if transport is not None:
            client_kwargs["transport"] = transport
        else:
            client_kwargs["event_hooks"] = {"request": [ssrf_connect_guard]}
        return httpx.AsyncClient(**client_kwargs)

    _retired_clients: set[httpx.AsyncClient] = set()

    def _schedule_close_clients(retired: list[httpx.AsyncClient], *, grace_seconds: float = 60.0) -> None:
        async def _delayed_close(cli: httpx.AsyncClient) -> None:
            try:
                if grace_seconds > 0:
                    await asyncio.sleep(grace_seconds)
                await cli.aclose()
                _retired_clients.discard(cli)
            except asyncio.CancelledError:
                # Keep cli in _retired_clients so lifespan shutdown closes it cleanly.
                raise
            except (OSError, RuntimeError, httpx.HTTPError) as exc:
                logger.debug("Retired httpx client close error: %s", exc)
                _retired_clients.discard(cli)

        for old_cli in retired:
            _retired_clients.add(old_cli)
            try:
                task = asyncio.get_running_loop().create_task(_delayed_close(old_cli))
                _bg_close_tasks.add(task)
                task.add_done_callback(_bg_close_tasks.discard)
            except RuntimeError:
                logger.debug("No running event loop to schedule retired httpx client close; deferred to shutdown")

    def _sync_clients(app: FastAPI) -> None:
        clients: dict[str, httpx.AsyncClient] = getattr(app.state, "clients", {})
        if not clients:
            return
        retired: list[httpx.AsyncClient] = []
        retired_timeouts: list[float] = []
        invalidated_backends: set[str] = set()
        # Ensure default client points to current upstream & timeout
        if (
            str(clients["default"].base_url).rstrip("/") != cfg.normalized_upstream
            or _client_timeouts.get("default") != cfg.timeout
        ):
            if str(clients["default"].base_url).rstrip("/") != cfg.normalized_upstream:
                invalidated_backends.add("default")
            retired.append(clients["default"])
            old_def_t = _client_timeouts.get("default")
            if old_def_t is not None:
                retired_timeouts.append(float(old_def_t))
            clients["default"] = _make_client(cfg.normalized_upstream, cfg.timeout)
            _client_timeouts["default"] = cfg.timeout
            app.state.http = clients["default"]
        for name, target in cfg.backends.items():
            existing = clients.get(name)
            desired_timeout = target.timeout if target.timeout is not None else cfg.timeout
            if (
                existing is None
                or str(existing.base_url).rstrip("/") != target.normalized_url
                or _client_timeouts.get(name) != desired_timeout
            ):
                if existing is not None:
                    if str(existing.base_url).rstrip("/") != target.normalized_url:
                        invalidated_backends.add(name)
                    retired.append(existing)
                    old_named_t = _client_timeouts.get(name)
                    if old_named_t is not None:
                        retired_timeouts.append(float(old_named_t))
                clients[name] = _make_client(target.normalized_url, desired_timeout)
                _client_timeouts[name] = desired_timeout
        for stale_name in [k for k in list(clients.keys()) if k != "default" and k not in cfg.backends]:
            invalidated_backends.add(stale_name)
            retired.append(clients.pop(stale_name))
            old_t = _client_timeouts.pop(stale_name, None)
            if old_t is not None:
                retired_timeouts.append(float(old_t))
        if invalidated_backends:
            for cache in (no_thinking_models, prompt_tools_models):
                for ck in [k for k in list(cache.keys()) if k.split(":", 1)[0] in invalidated_backends]:
                    cache.pop(ck, None)
        if retired:
            override_timeouts = [
                float(ov.timeout)
                for ov in cfg.model_overrides
                if ov.timeout is not None
            ]
            max_timeout = max(
                [float(cfg.timeout)]
                + [float(t) for t in _client_timeouts.values()]
                + retired_timeouts
                + override_timeouts
            )
            _schedule_close_clients(retired, grace_seconds=max(60.0, max_timeout + 5.0))

    def _maybe_hot_reload(app: FastAPI) -> bool:
        nonlocal response_store
        if not cfg.config_path:
            return False
        sig = _file_sig(cfg.config_path)
        if sig is None:
            return False
        if reload_state["sig"] is not None and sig == reload_state["sig"]:
            return False
        try:
            updated = load_config_from_toml(cfg.config_path)
            cfg.apply_hot_reload(updated)
            stats.set_cloud_pricing(cfg.cloud_cost_input_per_1m, cfg.cloud_cost_output_per_1m)
            # Security: keep startup ResponseStore path immutable across hot-reloads
            _sync_clients(app)
            reload_state["sig"] = sig
            logger.info("Hot-reloaded config from %s", cfg.config_path)
            return True
        except Exception as exc:
            logger.warning("Skipping hot-reload of %s due to parse error: %s", cfg.config_path, exc)
            return False

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        _install_quiet_access_filter()
        clients: dict[str, httpx.AsyncClient] = {
            "default": _make_client(cfg.normalized_upstream, cfg.timeout),
        }
        _client_timeouts["default"] = cfg.timeout
        for name, target in cfg.backends.items():
            b_timeout = target.timeout if target.timeout is not None else cfg.timeout
            clients[name] = _make_client(target.normalized_url, b_timeout)
            _client_timeouts[name] = b_timeout
        app.state.clients = clients
        app.state.http = clients["default"]
        app.state.config = cfg
        app.state.stats = stats
        app.state.traces = traces
        try:
            yield
        finally:
            for task in list(_bg_close_tasks):
                task.cancel()
            if _bg_close_tasks:
                await asyncio.gather(*_bg_close_tasks, return_exceptions=True)
            for rcli in list(_retired_clients):
                try:
                    await rcli.aclose()
                except Exception:
                    pass
                _retired_clients.discard(rcli)
            for cli in clients.values():
                try:
                    await cli.aclose()
                except Exception:
                    pass
            response_store.close()

    app = FastAPI(
        title="CallBrace",
        version=__version__,
        description="Drop-in OpenAI/Anthropic/Responses repair proxy for local LLM tool calling and MCP.",
        lifespan=lifespan,
    )

    _LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "[::1]"})

    def _extract_host_only(raw_host: str) -> str:
        h = (raw_host or "").strip().lower()
        if not h:
            return ""
        if h.startswith("["):
            end = h.find("]")
            return h[: end + 1] if end != -1 else h
        return h.split(":", 1)[0]

    def _extract_host_and_port(raw_host: str, default_scheme: str = "http") -> tuple[str, int | None]:
        raw = (raw_host or "").strip().lower()
        if not raw:
            return "", None
        try:
            parsed = urlparse(f"{default_scheme}://{raw}")
            host_only = _extract_host_only(parsed.netloc)
            port = parsed.port
            return host_only, port
        except ValueError:
            return "", None

    def _is_loopback_bind_host(raw_host: str) -> bool:
        h = _extract_host_only(raw_host).strip("[]")
        if not h:
            return False
        if h == "localhost":
            return True
        try:
            return ipaddress.ip_address(h).is_loopback
        except ValueError:
            return False

    def _allowed_host_set() -> tuple[set[str], bool]:
        allowed = set(_LOOPBACK_HOSTS)
        if transport is not None:
            # In-process ASGI/httpx test transports only (never active in live server)
            allowed.add("testserver")
        norm_bind = _extract_host_only(cfg.host)
        if norm_bind and norm_bind not in ("0.0.0.0", "::", "[::]"):
            allowed.add(norm_bind)
        for ah in cfg.allowed_hosts:
            allowed.add(_extract_host_only(ah))
        enforce_host = _is_loopback_bind_host(cfg.host) or bool(cfg.allowed_hosts)
        return allowed, enforce_host

    def _check_host_header(request: Request) -> JSONResponse | None:
        req_host = _extract_host_only(request.headers.get("host", ""))
        allowed, enforce_host = _allowed_host_set()
        if enforce_host and (not req_host or req_host not in allowed):
            return JSONResponse(
                status_code=403,
                content={"error": {"message": f"Forbidden Host header '{req_host}'", "type": "forbidden"}},
            )
        return None

    def _check_origin_csrf(request: Request, *, strict_same_site: bool = False) -> JSONResponse | None:
        sfs = (request.headers.get("sec-fetch-site") or "").strip().lower()
        if sfs == "cross-site" or (strict_same_site and sfs and sfs not in ("same-origin", "none")):
            return JSONResponse(
                status_code=403,
                content={"error": {"message": "Cross-site request blocked by CSRF policy", "type": "forbidden"}},
            )
        origin = (request.headers.get("origin") or "").strip()
        if origin:
            allowed, enforce_host = _allowed_host_set()
            req_scheme = (request.url.scheme or "http").lower()
            req_host, req_port = _extract_host_and_port(request.headers.get("host", ""), req_scheme)
            if origin.lower() == "null":
                return JSONResponse(
                    status_code=403,
                    content={"error": {"message": "Cross-origin request from 'null' blocked", "type": "forbidden"}},
                )
            parsed_orig = urlparse(origin)
            orig_scheme = (parsed_orig.scheme or "http").lower()
            orig_host, orig_port = _extract_host_and_port(parsed_orig.netloc, orig_scheme)
            if not orig_host:
                return JSONResponse(
                    status_code=403,
                    content={"error": {"message": f"Cross-origin request from '{origin}' blocked", "type": "forbidden"}},
                )
            if enforce_host and orig_host not in allowed:
                return JSONResponse(
                    status_code=403,
                    content={"error": {"message": f"Cross-origin request from '{origin}' blocked", "type": "forbidden"}},
                )
            if not enforce_host and orig_host not in allowed and orig_host != req_host:
                return JSONResponse(
                    status_code=403,
                    content={"error": {"message": f"Cross-origin request from '{origin}' blocked", "type": "forbidden"}},
                )
            # Prevent cross-scheme and cross-port localhost CSRF (e.g., http://127.0.0.1:3000 -> :8787)
            if orig_scheme != req_scheme:
                return JSONResponse(
                    status_code=403,
                    content={"error": {"message": f"Cross-scheme request from '{origin}' blocked by CSRF policy", "type": "forbidden"}},
                )
            eff_req_port = req_port or (443 if req_scheme == "https" else 80)
            eff_orig_port = orig_port or (443 if orig_scheme == "https" else 80)
            if eff_orig_port != eff_req_port:
                return JSONResponse(
                    status_code=403,
                    content={"error": {"message": f"Cross-port request from '{origin}' blocked by CSRF policy", "type": "forbidden"}},
                )
        return None

    def _has_valid_admin_token(request: Request) -> bool:
        if not cfg.control_plane_token:
            return True
        auth_h = request.headers.get("authorization", "")
        tok_h = request.headers.get("x-callbrace-token", "")
        supplied = auth_h[7:].strip() if auth_h.lower().startswith("bearer ") else tok_h.strip()
        return bool(
            supplied
            and secrets.compare_digest(
                supplied.encode("utf-8"), cfg.control_plane_token.encode("utf-8")
            )
        )

    def _check_control_plane_access(
        request: Request,
        *,
        require_csrf: bool = False,
        require_token: bool = True,
    ) -> JSONResponse | None:
        # 1. DNS rebinding protection via Host header validation
        host_err = _check_host_header(request)
        if host_err is not None:
            return host_err

        # 2. CSRF protection for state-mutating control-plane endpoints
        if require_csrf:
            csrf_err = _check_origin_csrf(request, strict_same_site=True)
            if csrf_err is not None:
                return csrf_err

        # 3. Optional admin token auth when control_plane_token / CALLBRACE_ADMIN_TOKEN is configured
        if require_token and cfg.control_plane_token and not _has_valid_admin_token(request):
            return JSONResponse(
                status_code=401,
                content={"error": {"message": "Unauthorized: valid CallBrace control-plane token required", "type": "unauthorized"}},
            )
        return None

    def _check_data_plane_browser_csrf(request: Request) -> JSONResponse | None:
        """Enforce Host allowlist (anti-DNS-rebinding) and block cross-site / cross-port browser
        requests on data-plane endpoints without affecting non-browser CLI/SDK agents."""
        host_err = _check_host_header(request)
        if host_err is not None:
            return host_err
        return _check_origin_csrf(request, strict_same_site=False)

    async def _read_bounded_body(request: Request) -> tuple[bytes | None, JSONResponse | None]:
        max_b = max(65536, int(cfg.max_request_body_bytes))
        cl = request.headers.get("content-length")
        if cl is not None:
            try:
                if int(cl) > max_b:
                    return None, JSONResponse(
                        status_code=413,
                        content={"error": {"message": f"Request body exceeds limit of {max_b} bytes.", "type": "invalid_request_error"}},
                    )
            except ValueError:
                pass
        chunks: list[bytes] = []
        total = 0
        async for chunk in request.stream():
            if not chunk:
                continue
            total += len(chunk)
            if total > max_b:
                return None, JSONResponse(
                    status_code=413,
                    content={"error": {"message": f"Request body exceeds limit of {max_b} bytes.", "type": "invalid_request_error"}},
                )
            chunks.append(chunk)
        return b"".join(chunks), None

    def _extract_error_message(err_resp: Response) -> str:
        raw_err = err_resp.body.decode("utf-8", errors="replace") if getattr(err_resp, "body", None) else "Upstream error"
        try:
            parsed_err = json.loads(raw_err)
            if isinstance(parsed_err, dict):
                inner = parsed_err.get("error")
                if isinstance(inner, dict) and isinstance(inner.get("message"), str):
                    return inner["message"]
                if isinstance(parsed_err.get("message"), str):
                    return parsed_err["message"]
        except (json.JSONDecodeError, ValueError, TypeError, RecursionError):
            pass
        return raw_err

    def _record_trace(**kwargs: Any) -> None:
        nonlocal trace_console
        entry = build_trace_entry(traces, **kwargs)
        traces.add(entry)
        if cfg.trace:
            if trace_console is None:
                trace_console = Console()
            print_rich_trace(entry, trace_console)

    async def _run_chat_pipeline(
        payload: dict[str, Any],
        request: Request,
        *,
        return_json_tuple: bool = False,
        extra_rules: list[str] | None = None,
        client_requested_stream_override: bool | None = None,
    ) -> Response | tuple[dict[str, Any] | None, dict[str, str], Response | None]:
        """Core repair/routing/caching/tracing pipeline shared by /v1/chat/completions, /v1/responses, and /v1/messages."""
        _maybe_hot_reload(request.app)
        t0 = time.perf_counter()

        model = str(payload.get("model", "unknown"))
        route = cfg.resolve_route(model)
        client_wants_stream = (
            bool(payload.get("stream", False))
            if client_requested_stream_override is None
            else client_requested_stream_override
        )
        has_tools = bool(payload.get("tools"))
        has_rf = cfg.repair_structured_outputs and has_json_response_format(payload)
        choice_mode, required_fn = parse_tool_choice(payload.get("tool_choice"))
        applied_rules: list[str] = list(extra_rules or [])

        raw_tools_snapshot = copy.deepcopy(payload.get("tools")) if has_tools else None
        upstream_payload = copy.deepcopy(payload)
        upstream_payload["model"] = route.upstream_model

        # 1. Request-side schema sanitization (tools + response_format.json_schema)
        if cfg.sanitize_schemas and has_tools:
            clean_tools, schema_rules = sanitize_tools(
                upstream_payload.get("tools"),
                strip_strict=(route.strip_strict_schema and route.backend_profile not in ("vllm", "cloud")),
                compact_descriptions=route.compact_tools,
                canonicalize=cfg.canonicalize_tools,
            )
            upstream_payload["tools"] = clean_tools
            applied_rules.extend(schema_rules)

        if cfg.sanitize_schemas and has_rf:
            clean_rf, rf_schema_rules = sanitize_response_format(upstream_payload.get("response_format"))
            upstream_payload["response_format"] = clean_rf
            applied_rules.extend(rf_schema_rules)

        # 1b. Forced tool_choice guard: disable parallel_tool_calls to stop vLLM runaway repeats
        if (
            has_tools
            and choice_mode == "function"
            and upstream_payload.get("parallel_tool_calls") is not False
        ):
            upstream_payload["parallel_tool_calls"] = False
            applied_rules.append("proxy_disable_parallel_for_forced_tool_choice")

        effective_tools = copy.deepcopy(upstream_payload.get("tools")) if has_tools else None
        effective_rf = copy.deepcopy(upstream_payload.get("response_format")) if has_rf else None

        # 2. Request-side conversation history normalization
        if cfg.normalize_requests and "messages" in upstream_payload:
            clean_msgs, req_rules = normalize_messages(upstream_payload.get("messages"))
            upstream_payload["messages"] = clean_msgs
            applied_rules.extend(req_rules)

        # 2b. Re-inject stripped reasoning_content for multi-turn tool calls
        if cfg.reasoning_cache and "messages" in upstream_payload:
            if reasoning_cache.reinject_into_messages(upstream_payload["messages"]):
                applied_rules.append("proxy_reinject_reasoning_content")

        # 2c. KV-safe deterministic tool_result truncation
        if route.max_tool_result_chars > 0 and isinstance(upstream_payload.get("messages"), list):
            trunc_msgs, trunc_rules = truncate_tool_results(
                upstream_payload["messages"], route.max_tool_result_chars
            )
            upstream_payload["messages"] = trunc_msgs
            applied_rules.extend(trunc_rules)

        # 2d. Dynamic BM25 tool pruning for huge MCP suites
        if has_tools and route.max_tools > 0 and isinstance(upstream_payload.get("tools"), list):
            pruned_tools, prune_rules = prune_tools_by_relevance(
                upstream_payload["tools"],
                upstream_payload.get("messages") or [],
                route.max_tools,
                tool_choice=upstream_payload.get("tool_choice"),
            )
            upstream_payload["tools"] = pruned_tools
            effective_tools = copy.deepcopy(pruned_tools)
            applied_rules.extend(prune_rules)

        # 2e. Unified Thinking/Reasoning translator, Ollama field stripping, and Harmony GBNF bypass
        raw_thinking_fields = {
            k: copy.deepcopy(upstream_payload[k])
            for k in ("thinking", "output_config", "reasoning", "reasoning_effort")
            if k in upstream_payload
        }
        thinking_rules, thinking_disabled = translate_thinking_params(
            upstream_payload, route.backend_profile
        )
        applied_rules.extend(thinking_rules)
        applied_rules.extend(strip_beta_compaction_fields(upstream_payload))
        applied_rules.extend(
            strip_ollama_fields_for_non_ollama(upstream_payload, route.backend_profile)
        )
        if cfg.policy.wrap_tool_outputs and isinstance(upstream_payload.get("messages"), list):
            wrapped_msgs, wrap_rules = wrap_untrusted_tool_outputs(upstream_payload["messages"], cfg.policy)
            upstream_payload["messages"] = wrapped_msgs
            applied_rules.extend(wrap_rules)
        applied_rules.extend(
            apply_harmony_gbnf_bypass(upstream_payload, route.upstream_model, route.backend_profile)
        )
        use_ollama_native = should_use_ollama_native_chat(
            upstream_payload,
            profile=route.backend_profile,
            num_ctx=route.num_ctx,
            keep_alive=route.keep_alive,
        )

        est_prompt_tokens = estimate_prompt_tokens(upstream_payload)
        cache_key = f"{route.backend_name}:{route.upstream_model}"
        if cache_key in no_thinking_models:
            no_thinking_models.move_to_end(cache_key)
            upstream_payload = strip_thinking_fields(upstream_payload)
            applied_rules.append("compat_no_thinking_cached")
        kv_status, kv_diff = prefix_tracker.check(cache_key, upstream_payload)

        headers = _build_upstream_headers(request, route, is_fallback=False, forward_client_auth=cfg.forward_client_auth)
        clients: dict[str, httpx.AsyncClient] = request.app.state.clients
        client = clients.get(route.backend_name, clients["default"])
        fallback_recovered = False
        fallback_from_model: str | None = None
        effective_max_retries = 0 if (route.backend_profile == "cloud" and not route.max_retries_explicit) else route.max_retries

        def _err_return(resp: Response) -> Response | tuple[dict[str, Any] | None, dict[str, str], Response | None]:
            if return_json_tuple:
                return None, {}, resp
            return resp

        async def _send_upstream_once(
            active_client: httpx.AsyncClient,
            active_route: ResolvedRoute,
            active_headers: dict[str, str],
            active_payload: dict[str, Any],
        ) -> tuple[httpx.Response, dict[str, Any] | None]:
            if should_use_ollama_native_chat(
                active_payload,
                profile=active_route.backend_profile,
                num_ctx=active_route.num_ctx,
                keep_alive=active_route.keep_alive,
            ):
                native_body = openai_chat_to_ollama_native(
                    active_payload,
                    num_ctx=active_route.num_ctx,
                    keep_alive=active_route.keep_alive,
                )
                r = await active_client.post("/api/chat", json=native_body, headers=active_headers, timeout=active_route.timeout)
                if r.status_code < 400:
                    try:
                        ollama_body = r.json()
                    except (json.JSONDecodeError, ValueError):
                        return r, None
                    if not isinstance(ollama_body, dict):
                        return r, None
                    if ollama_body.get("error"):
                        err_resp = httpx.Response(
                            status_code=502,
                            json={
                                "error": {
                                    "message": str(ollama_body["error"]),
                                    "type": "upstream_error",
                                }
                            },
                            request=r.request,
                        )
                        return err_resp, None
                    applied_rules.append("compat_ollama_native_num_ctx")
                    return r, ollama_native_to_openai_chat(ollama_body, req_model=active_route.upstream_model)
                return r, None
            r = await active_client.post("/v1/chat/completions", json=active_payload, headers=active_headers, timeout=active_route.timeout)
            return r, None

        pre_prompt_tools_payload: dict[str, Any] | None = None
        used_prompt_tools = False

        async def _try_fallback_chain(last_err_desc: str) -> tuple[httpx.Response | None, dict[str, Any] | None]:
            nonlocal route, client, headers, fallback_recovered, fallback_from_model, thinking_disabled, effective_max_retries, effective_tools, upstream_payload, used_prompt_tools
            if not route.fallback:
                return None, None
            if not cfg.fallback_on_tool_turns and has_tools:
                source_payload = pre_prompt_tools_payload if pre_prompt_tools_payload is not None else upstream_payload
                raw_msgs = source_payload.get("messages") or []
                in_tool_chain = any(
                    isinstance(m, dict) and (m.get("role") == "tool" or (m.get("role") == "assistant" and m.get("tool_calls")))
                    for m in raw_msgs
                )
                if in_tool_chain:
                    return None, None
            orig_model_label = re.sub(r"[\x00-\x1f\x7f]+", " ", f"{route.backend_name}/{route.upstream_model}").strip()
            for fb_spec in route.fallback:
                fb_query = f"{fb_spec}/{route.upstream_model}" if fb_spec in cfg.backends else fb_spec
                fb_route = cfg.resolve_route(fb_query)
                if (fb_route.backend_name, fb_route.upstream_model) == (route.backend_name, route.upstream_model):
                    continue
                fb_client = clients.get(fb_route.backend_name, clients["default"])
                fb_headers = _build_upstream_headers(request, fb_route, is_fallback=True, forward_client_auth=cfg.forward_client_auth)
                fb_payload = copy.deepcopy(pre_prompt_tools_payload if pre_prompt_tools_payload is not None else upstream_payload)
                fb_payload["model"] = fb_route.upstream_model
                fb_payload["stream"] = False
                if has_tools and raw_tools_snapshot is not None:
                    if cfg.sanitize_schemas:
                        fb_clean_tools, _ = sanitize_tools(
                            copy.deepcopy(raw_tools_snapshot),
                            strip_strict=(fb_route.strip_strict_schema and fb_route.backend_profile not in ("vllm", "cloud")),
                            compact_descriptions=fb_route.compact_tools,
                            canonicalize=cfg.canonicalize_tools,
                        )
                        fb_payload["tools"] = fb_clean_tools
                    else:
                        fb_payload["tools"] = copy.deepcopy(raw_tools_snapshot)
                if has_tools and fb_route.max_tools > 0 and isinstance(fb_payload.get("tools"), list):
                    fb_pruned_tools, _ = prune_tools_by_relevance(
                        fb_payload["tools"],
                        fb_payload.get("messages") or [],
                        fb_route.max_tools,
                        tool_choice=fb_payload.get("tool_choice"),
                    )
                    fb_payload["tools"] = fb_pruned_tools
                for tk in ("chat_template_kwargs", "think", "reasoning_effort", "thinking", "output_config", "reasoning"):
                    fb_payload.pop(tk, None)
                for tk, tv in raw_thinking_fields.items():
                    fb_payload[tk] = copy.deepcopy(tv)
                fb_thinking_rules, fb_thinking_disabled = translate_thinking_params(
                    fb_payload, fb_route.backend_profile
                )
                strip_ollama_fields_for_non_ollama(fb_payload, fb_route.backend_profile)
                apply_harmony_gbnf_bypass(fb_payload, fb_route.upstream_model, fb_route.backend_profile)
                fb_cache_key = f"{fb_route.backend_name}:{fb_route.upstream_model}"
                if fb_cache_key in no_thinking_models:
                    fb_payload = strip_thinking_fields(fb_payload)
                try:
                    fb_resp, fb_json = await _send_upstream_once(fb_client, fb_route, fb_headers, fb_payload)
                    if fb_resp.status_code < 400:
                        if fb_json is None:
                            try:
                                fb_json = fb_resp.json()
                            except Exception as json_exc:
                                logger.debug("Fallback '%s' returned non-JSON body: %s", fb_spec, json_exc)
                                continue
                        if not isinstance(fb_json, dict):
                            continue
                        route = fb_route
                        client = fb_client
                        headers = fb_headers
                        upstream_payload = fb_payload
                        used_prompt_tools = False
                        thinking_disabled = fb_thinking_disabled
                        effective_max_retries = (
                            0
                            if (fb_route.backend_profile == "cloud" and not fb_route.max_retries_explicit)
                            else fb_route.max_retries
                        )
                        if has_tools and isinstance(fb_payload.get("tools"), list):
                            effective_tools = copy.deepcopy(fb_payload["tools"])
                        fallback_recovered = True
                        fallback_from_model = orig_model_label
                        applied_rules.extend(fb_thinking_rules)
                        applied_rules.append("route_fallback_recovered")
                        return fb_resp, fb_json
                except httpx.HTTPError as fb_exc:
                    logger.debug("Fallback '%s' failed after '%s': %s", fb_spec, last_err_desc, fb_exc)
            return None, None

        def _stream_fallback_recovery(fb_json: dict[str, Any]) -> StreamingResponse:
            applied_rules.extend(
                normalize_reasoning_response(fb_json, thinking_disabled=thinking_disabled)
            )
            fb_val_errs: list[str] = []
            if cfg.repair_responses and has_tools and isinstance(fb_json, dict):
                fb_json, fb_rep_rules, fb_val_errs = repair_chat_response(
                    fb_json,
                    effective_tools,
                    extract_inline=(cfg.extract_inline_calls and choice_mode != "none"),
                    extract_bare_json=cfg.extract_bare_json,
                    coerce_types=cfg.coerce_types,
                    fuzzy_tool_names=cfg.fuzzy_tool_names,
                )
                applied_rules.extend(fb_rep_rules)
                fb_val_errs.extend(_check_tool_choice_errors(fb_json, choice_mode, required_fn))
            if choice_mode == "none" and isinstance(fb_json, dict):
                fb_choices = fb_json.get("choices")
                if isinstance(fb_choices, list) and fb_choices and isinstance(fb_choices[0], dict):
                    fb_msg = fb_choices[0].get("message")
                    if isinstance(fb_msg, dict) and fb_msg.get("tool_calls"):
                        fb_msg.pop("tool_calls", None)
                        if fb_choices[0].get("finish_reason") == "tool_calls":
                            fb_choices[0]["finish_reason"] = "stop"
                        applied_rules.append("resp_enforce_tool_choice_none")
            fb_loop_warn: str | None = None
            if has_tools and route.loop_guard_max > 0 and isinstance(fb_json, dict):
                fb_loop_warn = _check_and_break_loop(
                    upstream_payload.get("messages"), fb_json, route.loop_guard_max
                )
                if fb_loop_warn:
                    applied_rules.append("proxy_loop_circuit_breaker")
            if cfg.reasoning_cache and isinstance(fb_json, dict):
                reasoning_cache.remember_from_response(fb_json, upstream_payload.get("messages"))
            fb_policy_blocked: list[str] = []
            if isinstance(fb_json, dict) and cfg.policy.is_active:
                fb_json, fb_policy_blocked, fb_pol_rules = evaluate_tool_calls(fb_json, cfg.policy)
                if fb_pol_rules:
                    applied_rules.extend(fb_pol_rules)
            if isinstance(fb_json, dict) and route.upstream_model != model:
                fb_json["model"] = model
            fb_prompt_toks, fb_comp_toks, fb_toks_est = _extract_usage_tokens(fb_json, est_prompt_tokens)
            fb_latency_ms = (time.perf_counter() - t0) * 1000.0
            fb_ctx_lim, fb_ctx_warn = detect_context_warning(
                fb_prompt_toks, route.upstream_url, cfg.context_warn_threshold
            )
            fb_unique = list(dict.fromkeys(applied_rules))
            stats.record(
                model=model,
                has_tools=has_tools,
                rules=fb_unique,
                fallback_recovered=True,
                prompt_tokens=fb_prompt_toks,
                completion_tokens=fb_comp_toks,
                latency_seconds=fb_latency_ms / 1000.0,
                is_cloud=(route.backend_profile == "cloud"),
            )
            _record_trace(
                model=model,
                upstream_model=route.upstream_model,
                backend=route.backend_name,
                status_code=200,
                latency_ms=fb_latency_ms,
                has_tools=has_tools,
                stream=True,
                rules=fb_unique,
                repaired_preview=summarize_message_preview(fb_json),
                prompt_tokens=fb_prompt_toks,
                completion_tokens=fb_comp_toks,
                prompt_tokens_estimated=fb_toks_est,
                context_limit=fb_ctx_lim,
                context_warning=fb_ctx_warn,
                loop_warning=fb_loop_warn,
                validation_errors=fb_val_errs,
                prefix_cache_status=kv_status,
                prefix_cache_diff=kv_diff,
            )
            fb_resp_headers = {
                "X-CallBrace-Repaired": "true" if fb_unique else "false",
                "X-CallBrace-Rules": ",".join(fb_unique),
                "X-CallBrace-Backend": route.backend_name,
                "X-CallBrace-Prefix-Cache": kv_status,
            }
            if fallback_from_model:
                fb_resp_headers["X-CallBrace-Fallback-From"] = re.sub(r"[\x00-\x1f\x7f]+", " ", fallback_from_model).strip()
            if fb_loop_warn:
                fb_resp_headers["X-CallBrace-Loop-Detected"] = "true"
            if fb_ctx_warn:
                fb_resp_headers["X-CallBrace-Context-Warning"] = "true"
            if fb_val_errs:
                fb_resp_headers["X-CallBrace-Validation-Errors"] = str(len(fb_val_errs))
            if fb_policy_blocked:
                fb_resp_headers["X-CallBrace-Policy-Blocked"] = re.sub(
                    r"[\x00-\x1f\x7f]+", " ", "; ".join(fb_policy_blocked[:5])
                ).strip()[:512]
            return StreamingResponse(
                completion_to_sse_chunks(fb_json),
                status_code=200,
                media_type="text/event-stream",
                headers=fb_resp_headers,
            )

        # Fast streaming pass-through when there are no tools, no JSON response_format, and no Ollama native bridge
        if (
            not return_json_tuple
            and client_wants_stream
            and not has_rf
            and not use_ollama_native
            and (not has_tools or (not route.unstream_tools and not cfg.policy.is_active))
        ):
            upstream_req = client.build_request(
                "POST", "/v1/chat/completions", json=upstream_payload, headers=headers, timeout=route.timeout
            )
            try:
                upstream_resp = await client.send(upstream_req, stream=True)
            except httpx.HTTPError as exc:
                fb_resp, fb_json = await _try_fallback_chain(str(exc))
                if fb_resp is not None and fb_json is not None:
                    return _stream_fallback_recovery(fb_json)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                ctx_lim, ctx_warn = detect_context_warning(
                    est_prompt_tokens, route.upstream_url, cfg.context_warn_threshold
                )
                stats.record(
                    model=model,
                    has_tools=has_tools,
                    rules=applied_rules,
                    upstream_error=True,
                    is_cloud=(route.backend_profile == "cloud"),
                )
                _record_trace(
                    model=model,
                    upstream_model=route.upstream_model,
                    backend=route.backend_name,
                    status_code=502,
                    latency_ms=latency_ms,
                    has_tools=has_tools,
                    stream=True,
                    rules=applied_rules,
                    raw_preview=str(exc),
                    prompt_tokens=est_prompt_tokens,
                    prompt_tokens_estimated=True,
                    context_limit=ctx_lim,
                    context_warning=ctx_warn,
                    prefix_cache_status=kv_status,
                    prefix_cache_diff=kv_diff,
                )
                return JSONResponse(
                    status_code=502,
                    content={"error": {"message": f"Upstream connection error: {redact_secrets(str(exc))}", "type": "upstream_error"}},
                )

            if upstream_resp.status_code >= 400:
                try:
                    body_bytes = await upstream_resp.aread()
                finally:
                    await upstream_resp.aclose()
                if upstream_resp.status_code >= 500 and route.fallback:
                    fb_resp, fb_json = await _try_fallback_chain(f"HTTP {upstream_resp.status_code}")
                    if fb_resp is not None and fb_json is not None:
                        return _stream_fallback_recovery(fb_json)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                ctx_lim, ctx_warn = detect_context_warning(
                    est_prompt_tokens, route.upstream_url, cfg.context_warn_threshold
                )
                stats.record(
                    model=model,
                    has_tools=has_tools,
                    rules=applied_rules,
                    upstream_error=True,
                    is_cloud=(route.backend_profile == "cloud"),
                )
                _record_trace(
                    model=model,
                    upstream_model=route.upstream_model,
                    backend=route.backend_name,
                    status_code=upstream_resp.status_code,
                    latency_ms=latency_ms,
                    has_tools=has_tools,
                    stream=True,
                    rules=applied_rules,
                    raw_preview=body_bytes.decode("utf-8", errors="replace")[:800],
                    prompt_tokens=est_prompt_tokens,
                    prompt_tokens_estimated=True,
                    context_limit=ctx_lim,
                    context_warning=ctx_warn,
                    prefix_cache_status=kv_status,
                    prefix_cache_diff=kv_diff,
                )
                return Response(
                    content=body_bytes,
                    status_code=upstream_resp.status_code,
                    media_type=upstream_resp.headers.get("content-type", "application/json"),
                )

            latency_ms = (time.perf_counter() - t0) * 1000.0
            ctx_lim, ctx_warn = detect_context_warning(
                est_prompt_tokens, route.upstream_url, cfg.context_warn_threshold
            )
            stats.record(
                model=model,
                has_tools=has_tools,
                rules=applied_rules,
                prompt_tokens=est_prompt_tokens,
                latency_seconds=latency_ms / 1000.0,
                is_cloud=(route.backend_profile == "cloud"),
            )
            _record_trace(
                model=model,
                upstream_model=route.upstream_model,
                backend=route.backend_name,
                status_code=upstream_resp.status_code,
                latency_ms=latency_ms,
                has_tools=has_tools,
                stream=True,
                rules=applied_rules,
                repaired_preview="(streaming passthrough)",
                prompt_tokens=est_prompt_tokens,
                prompt_tokens_estimated=True,
                context_limit=ctx_lim,
                context_warning=ctx_warn,
                prefix_cache_status=kv_status,
                prefix_cache_diff=kv_diff,
            )

            async def _stream_passthrough():
                try:
                    async for chunk in guard_sse_line_stream(
                        upstream_resp.aiter_lines(),
                        fallback_model=model,
                        thinking_disabled=thinking_disabled,
                    ):
                        yield chunk
                except httpx.HTTPError as stream_exc:
                    logger.warning("Upstream mid-stream error (%s): %s", model, stream_exc)
                    err_frame = {"error": {"message": f"Upstream stream interrupted: {redact_secrets(str(stream_exc))}", "type": "upstream_error"}}
                    yield f"data: {json.dumps(err_frame, ensure_ascii=False)}\n\n".encode("utf-8", errors="replace")
                    yield b"data: [DONE]\n\n"
                finally:
                    try:
                        await asyncio.shield(upstream_resp.aclose())
                    except BaseException:
                        pass

            return StreamingResponse(
                _stream_passthrough(),
                status_code=upstream_resp.status_code,
                media_type="text/event-stream",
                headers={
                    "X-CallBrace-Repaired": "true" if applied_rules else "false",
                    "X-CallBrace-Rules": ",".join(applied_rules),
                    "X-CallBrace-Backend": route.backend_name,
                    "X-CallBrace-Prefix-Cache": kv_status,
                },
                background=BackgroundTask(upstream_resp.aclose),
            )

        # Route forced, cached HTTP-400, or known silent-drop models to prompt-tools
        if cache_key in prompt_tools_models:
            prompt_tools_models.move_to_end(cache_key)
        auto_prompt_tools = (
            route.prompt_tools_override is True
            or (
                route.prompt_tools_override is None
                and (cache_key in prompt_tools_models or (cfg.auto_prompt_tools_by_name and should_default_prompt_tools(route.upstream_model)))
            )
        )
        if has_tools and auto_prompt_tools:
            pre_prompt_tools_payload = copy.deepcopy(upstream_payload)
            upstream_payload = convert_payload_to_prompt_tools(upstream_payload)
            applied_rules.append("proxy_prompt_tools_fallback")
            used_prompt_tools = True

        # Smart Stream Buffering: stream plain-text answers live while still buffering & repairing tool calls
        resp_json: dict[str, Any] | None = None
        upstream_resp: httpx.Response | None = None
        retried = False
        retry_succeeded = False
        raw_preview_before_repair = ""

        can_smart_stream = (
            not cfg.policy.is_active
            and not return_json_tuple
            and client_wants_stream
            and not use_ollama_native
            and has_tools
            and route.unstream_tools
            and route.smart_stream
            and not has_rf
            and choice_mode not in ("required", "function")
        )

        if can_smart_stream:
            upstream_payload["stream"] = True
            stream_req = client.build_request(
                "POST", "/v1/chat/completions", json=upstream_payload, headers=headers, timeout=route.timeout
            )
            stream_resp = None
            try:
                stream_resp = await client.send(stream_req, stream=True)
            except httpx.HTTPError as exc:
                fb_resp, fb_json = await _try_fallback_chain(str(exc))
                if fb_resp is not None and fb_json is not None:
                    upstream_resp = fb_resp
                    resp_json = fb_json
                else:
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    stats.record(
                        model=model,
                        has_tools=has_tools,
                        rules=applied_rules,
                        upstream_error=True,
                        is_cloud=(route.backend_profile == "cloud"),
                    )
                    _record_trace(
                        model=model,
                        upstream_model=route.upstream_model,
                        backend=route.backend_name,
                        status_code=502,
                        latency_ms=latency_ms,
                        has_tools=has_tools,
                        stream=True,
                        rules=applied_rules,
                        raw_preview=str(exc),
                        prompt_tokens=est_prompt_tokens,
                        prompt_tokens_estimated=True,
                        prefix_cache_status=kv_status,
                        prefix_cache_diff=kv_diff,
                    )
                    return JSONResponse(
                        status_code=502,
                        content={"error": {"message": f"Upstream connection error: {redact_secrets(str(exc))}", "type": "upstream_error"}},
                    )

            if stream_resp is not None:
                ctype = stream_resp.headers.get("content-type", "").lower()
            else:
                ctype = ""
            if stream_resp is None:
                pass
            elif stream_resp.status_code >= 400 or "text/event-stream" not in ctype:
                try:
                    await stream_resp.aread()
                finally:
                    await stream_resp.aclose()
                upstream_resp = stream_resp
            else:
                buffered_lines: list[str] = []
                buffered_bytes = 0
                total_bytes_read = 0
                total_lines_read = 0
                buffer_overflowed = False
                max_smart_buffer_bytes = 2 * 1024 * 1024
                max_smart_events = 4096
                max_smart_acc_chars = 65536
                max_consecutive_ws = 128
                parsed_events: list[dict[str, Any]] = []
                parsed_events_bytes = 0
                smart_cap_exceeded = False
                acc_text = ""
                saw_tool_delta = False
                ws_aborted = False
                ws_content_run = 0
                ws_reasoning_run = 0
                ws_args_by_idx: dict[int, int] = {}
                smart_reindexer = StreamToolCallReindexer()
                live_passthrough = False
                line_iter = stream_resp.aiter_lines()
                try:

                    async for line in line_iter:
                        raw_line = (line + "\n").encode("utf-8", errors="replace")
                        total_bytes_read += len(raw_line)
                        total_lines_read += 1
                        if (
                            total_bytes_read > max_smart_buffer_bytes * 2
                            or total_lines_read > max_smart_events * 4
                        ):
                            smart_cap_exceeded = True
                            break
                        if not buffer_overflowed and buffered_bytes + len(raw_line) <= max_smart_buffer_bytes:
                            buffered_lines.append(line)
                            buffered_bytes += len(raw_line)
                        else:
                            buffer_overflowed = True
                        stripped = line.strip()
                        if not stripped.startswith("data:"):
                            continue
                        data_str = stripped[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            ev = json.loads(data_str)
                        except (json.JSONDecodeError, RecursionError):
                            continue
                        if isinstance(ev, dict):
                            if (
                                len(parsed_events) >= max_smart_events
                                or parsed_events_bytes + len(raw_line) > max_smart_buffer_bytes
                            ):
                                smart_cap_exceeded = True
                                break
                            ev = smart_reindexer.rewrite_event(ev)
                            raw_choices = ev.get("choices")
                            choices = raw_choices if isinstance(raw_choices, list) else []
                            if choices and isinstance(choices[0], dict):
                                delta = choices[0].get("delta") or {}
                                if isinstance(delta, dict):
                                    tcs = delta.get("tool_calls")
                                    if tcs:
                                        saw_tool_delta = True
                                        if isinstance(tcs, list):
                                            for tc_pos, tc_item in enumerate(tcs):
                                                if isinstance(tc_item, dict):
                                                    tc_idx = tc_item.get("index")
                                                    tc_key = tc_idx if (isinstance(tc_idx, int) and not isinstance(tc_idx, bool)) else tc_pos
                                                    fn_item = tc_item.get("function")
                                                    if isinstance(fn_item, dict) and isinstance(fn_item.get("arguments"), str):
                                                        if tc_key not in ws_args_by_idx and len(ws_args_by_idx) >= 64:
                                                            ws_args_by_idx.pop(next(iter(ws_args_by_idx)))
                                                        ws_args_by_idx[tc_key] = _update_ws_count(
                                                            ws_args_by_idx.get(tc_key, 0),
                                                            fn_item["arguments"],
                                                        )
                                    r_piece = delta.get("reasoning_content") or delta.get("reasoning")
                                    if isinstance(r_piece, str) and r_piece:
                                        ws_reasoning_run = _update_ws_count(ws_reasoning_run, r_piece)
                                    content_piece = delta.get("content")
                                    if isinstance(content_piece, str):
                                        ws_content_run = _update_ws_count(ws_content_run, content_piece)
                                        if len(acc_text) < max_smart_acc_chars:
                                            acc_text += content_piece[: max_smart_acc_chars - len(acc_text)]

                            max_ws_args = max(ws_args_by_idx.values(), default=0)
                            if max(ws_content_run, max_ws_args, ws_reasoning_run) >= max_consecutive_ws:
                                ws_aborted = True
                                applied_rules.append("sse_whitespace_loop_guard")
                                break

                            parsed_events.append(ev)
                            parsed_events_bytes += len(raw_line)
                            if len(parsed_events) % 256 == 0 or len(raw_line) >= 65536:
                                await asyncio.sleep(0)

                        # Once enough clean prose has arrived with no tool markers (and nothing dropped), flush & stream live!
                        if (
                            not buffer_overflowed
                            and not saw_tool_delta
                            and len(acc_text.strip()) >= 48
                            and not _looks_like_tool_prefix(acc_text)
                        ):
                            live_passthrough = True
                            break

                except BaseException:
                    await stream_resp.aclose()
                    raise

                if live_passthrough:
                    applied_rules.append("proxy_smart_stream_passthrough")
                    unique_rules = list(dict.fromkeys(applied_rules))
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    ctx_lim, ctx_warn = detect_context_warning(
                        est_prompt_tokens, route.upstream_url, cfg.context_warn_threshold
                    )
                    stats.record(
                        model=model,
                        has_tools=has_tools,
                        rules=[r for r in unique_rules if r != "proxy_smart_stream_passthrough"],
                        prompt_tokens=est_prompt_tokens,
                        latency_seconds=latency_ms / 1000.0,
                        is_cloud=(route.backend_profile == "cloud"),
                    )
                    _record_trace(
                        model=model,
                        upstream_model=route.upstream_model,
                        backend=route.backend_name,
                        status_code=200,
                        latency_ms=latency_ms,
                        has_tools=has_tools,
                        stream=True,
                        rules=unique_rules,
                        repaired_preview=f"(smart-stream live prose: {acc_text[:120]}...)",
                        prompt_tokens=est_prompt_tokens,
                        prompt_tokens_estimated=True,
                        context_limit=ctx_lim,
                        context_warning=ctx_warn,
                        prefix_cache_status=kv_status,
                        prefix_cache_diff=kv_diff,
                    )

                    async def _chained_lines():
                        for bl in buffered_lines:
                            yield bl
                        async for nxt_line in line_iter:
                            yield nxt_line

                    async def _flush_and_stream():
                        try:
                            async for chunk in guard_sse_line_stream(
                                _chained_lines(),
                                fallback_model=model,
                                thinking_disabled=thinking_disabled,
                            ):
                                yield chunk
                        except httpx.HTTPError as stream_exc:
                            logger.warning("Smart-stream upstream error (%s): %s", model, stream_exc)
                            err_frame = {"error": {"message": f"Upstream stream interrupted: {redact_secrets(str(stream_exc))}", "type": "upstream_error"}}
                            yield f"data: {json.dumps(err_frame, ensure_ascii=False)}\n\n".encode("utf-8", errors="replace")
                            yield b"data: [DONE]\n\n"
                        finally:
                            try:
                                await asyncio.shield(stream_resp.aclose())
                            except BaseException:
                                pass

                    has_real_repairs = any(r != "proxy_smart_stream_passthrough" for r in unique_rules)
                    return StreamingResponse(
                        _flush_and_stream(),
                        status_code=200,
                        media_type="text/event-stream",
                        headers={
                            "X-CallBrace-Repaired": "true" if has_real_repairs else "false",
                            "X-CallBrace-Rules": ",".join(unique_rules),
                            "X-CallBrace-Backend": route.backend_name,
                            "X-CallBrace-Prefix-Cache": kv_status,
                        },
                        background=BackgroundTask(stream_resp.aclose),
                    )
                else:
                    await stream_resp.aclose()
                    if smart_cap_exceeded:
                        # Cap exceeded before completion: fall back cleanly to non-streaming upstream call
                        applied_rules.append("proxy_smart_stream_cap_fallback")
                        upstream_payload["stream"] = False
                        resp_json = None
                        upstream_resp = None
                    else:
                        applied_rules.append("proxy_smart_stream_buffered")
                        resp_json = _assemble_sse_events(parsed_events, route.upstream_model)
                        if ws_aborted and isinstance(resp_json, dict):
                            s_choices = resp_json.get("choices")
                            if isinstance(s_choices, list) and s_choices and isinstance(s_choices[0], dict):
                                s_choices[0]["finish_reason"] = "length" 

        # Standard non-streaming upstream call (including unstreamed tool/structured bridge & Ollama native /api/chat)
        if resp_json is None and upstream_resp is None:
            if return_json_tuple:
                upstream_payload["stream"] = False
            elif client_wants_stream and has_tools and route.unstream_tools:
                upstream_payload["stream"] = False
                applied_rules.append("proxy_unstream_tool_bridge")
            elif client_wants_stream and has_rf:
                upstream_payload["stream"] = False
                applied_rules.append("proxy_unstream_structured_bridge")
            elif client_wants_stream and use_ollama_native:
                upstream_payload["stream"] = False

            try:
                upstream_resp, resp_json = await _send_upstream_once(
                    client, route, headers, upstream_payload
                )
            except httpx.HTTPError as exc:
                fb_resp, fb_json = await _try_fallback_chain(str(exc))
                if fb_resp is not None:
                    upstream_resp = fb_resp
                    resp_json = fb_json
                else:
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    ctx_lim, ctx_warn = detect_context_warning(
                        est_prompt_tokens, route.upstream_url, cfg.context_warn_threshold
                    )
                    stats.record(
                        model=model,
                        has_tools=has_tools,
                        rules=applied_rules,
                        upstream_error=True,
                        is_cloud=(route.backend_profile == "cloud"),
                    )
                    _record_trace(
                        model=model,
                        upstream_model=route.upstream_model,
                        backend=route.backend_name,
                        status_code=502,
                        latency_ms=latency_ms,
                        has_tools=has_tools,
                        stream=client_wants_stream,
                        rules=applied_rules,
                        raw_preview=str(exc),
                        prompt_tokens=est_prompt_tokens,
                        prompt_tokens_estimated=True,
                        context_limit=ctx_lim,
                        context_warning=ctx_warn,
                        prefix_cache_status=kv_status,
                        prefix_cache_diff=kv_diff,
                    )
                    return _err_return(
                        JSONResponse(
                            status_code=502,
                            content={"error": {"message": f"Upstream connection error: {redact_secrets(str(exc))}", "type": "upstream_error"}},
                        )
                    )

        if resp_json is None and upstream_resp is not None:
            # 2.0 Automatic no-thinking fallback if upstream returns HTTP 400 "does not support thinking"
            if is_no_thinking_400(upstream_resp.status_code, upstream_resp.text):
                raw_preview_before_repair = f"HTTP {upstream_resp.status_code}: {upstream_resp.text[:500]}"
                _cache_model_flag(no_thinking_models, cache_key)
                upstream_payload = strip_thinking_fields(upstream_payload)
                upstream_payload["stream"] = False
                applied_rules.append("compat_no_thinking_fallback")
                try:
                    upstream_resp, resp_json = await _send_upstream_once(
                        client, route, headers, upstream_payload
                    )
                except httpx.HTTPError as exc:
                    fb_resp, fb_json = await _try_fallback_chain(str(exc))
                    if fb_resp is not None:
                        upstream_resp = fb_resp
                        resp_json = fb_json
                    else:
                        latency_ms = (time.perf_counter() - t0) * 1000.0
                        stats.record(
                            model=model,
                            has_tools=has_tools,
                            rules=applied_rules,
                            upstream_error=True,
                            is_cloud=(route.backend_profile == "cloud"),
                        )
                        _record_trace(
                            model=model,
                            upstream_model=route.upstream_model,
                            backend=route.backend_name,
                            status_code=502,
                            latency_ms=latency_ms,
                            has_tools=has_tools,
                            stream=client_wants_stream,
                            rules=applied_rules,
                            raw_preview=str(exc),
                            prompt_tokens=est_prompt_tokens,
                            prompt_tokens_estimated=True,
                            prefix_cache_status=kv_status,
                            prefix_cache_diff=kv_diff,
                        )
                        return _err_return(
                            JSONResponse(
                                status_code=502,
                                content={"error": {"message": f"Upstream connection error: {redact_secrets(str(exc))}", "type": "upstream_error"}},
                            )
                        )

            # 2a. Automatic prompt-tools fallback if upstream returns HTTP 400 "does not support tools"
            if (
                resp_json is None
                and upstream_resp is not None
                and has_tools
                and not used_prompt_tools
                and is_no_tools_400(upstream_resp.status_code, upstream_resp.text)
            ):
                raw_preview_before_repair = f"HTTP {upstream_resp.status_code}: {upstream_resp.text[:500]}"
                _cache_model_flag(prompt_tools_models, cache_key)
                pre_prompt_tools_payload = copy.deepcopy(upstream_payload)
                upstream_payload["stream"] = False
                upstream_payload = convert_payload_to_prompt_tools(upstream_payload)
                applied_rules.append("proxy_prompt_tools_fallback")
                used_prompt_tools = True
                try:
                    upstream_resp, resp_json = await _send_upstream_once(
                        client, route, headers, upstream_payload
                    )
                except httpx.HTTPError as exc:
                    fb_resp, fb_json = await _try_fallback_chain(str(exc))
                    if fb_resp is not None:
                        upstream_resp = fb_resp
                        resp_json = fb_json
                    else:
                        latency_ms = (time.perf_counter() - t0) * 1000.0
                        stats.record(
                            model=model,
                            has_tools=has_tools,
                            rules=applied_rules,
                            upstream_error=True,
                            is_cloud=(route.backend_profile == "cloud"),
                        )
                        _record_trace(
                            model=model,
                            upstream_model=route.upstream_model,
                            backend=route.backend_name,
                            status_code=502,
                            latency_ms=latency_ms,
                            has_tools=has_tools,
                            stream=client_wants_stream,
                            rules=applied_rules,
                            raw_preview=str(exc),
                            prompt_tokens=est_prompt_tokens,
                            prompt_tokens_estimated=True,
                            prefix_cache_status=kv_status,
                            prefix_cache_diff=kv_diff,
                        )
                        return _err_return(
                            JSONResponse(
                                status_code=502,
                                content={"error": {"message": f"Upstream connection error: {redact_secrets(str(exc))}", "type": "upstream_error"}},
                            )
                        )

            # 2b. Recover from upstream HTTP 500 caused by backend native tool-call JSON parser crash
            if (
                has_tools
                and not used_prompt_tools
                and effective_max_retries > 0
                and _is_retryable_tool_parse_500(upstream_resp.status_code, upstream_resp.text)
            ):
                raw_preview_before_repair = f"HTTP {upstream_resp.status_code}: {upstream_resp.text[:500]}"
                retried = True
                retry_payload = _build_upstream_500_prompt_fallback_payload(
                    upstream_payload, upstream_resp.text
                )
                try:
                    retry_resp, retry_json = await _send_upstream_once(
                        client, route, headers, retry_payload
                    )
                    if retry_resp.status_code < 400:
                        upstream_resp = retry_resp
                        resp_json = retry_json
                        used_prompt_tools = True
                        applied_rules.append("proxy_upstream_500_prompt_fallback")
                        retry_succeeded = True
                except httpx.HTTPError as exc:
                    logger.debug("Upstream 500 prompt-fallback retry failed: %s", exc)

            if upstream_resp.status_code >= 500 and route.fallback and not fallback_recovered:
                fb_resp, fb_json = await _try_fallback_chain(f"HTTP {upstream_resp.status_code}")
                if fb_resp is not None:
                    upstream_resp = fb_resp
                    resp_json = fb_json

            if resp_json is None and upstream_resp.status_code >= 400:
                latency_ms = (time.perf_counter() - t0) * 1000.0
                ctx_lim, ctx_warn = detect_context_warning(
                    est_prompt_tokens, route.upstream_url, cfg.context_warn_threshold
                )
                stats.record(
                    model=model,
                    has_tools=has_tools,
                    rules=applied_rules,
                    retried=retried,
                    upstream_error=True,
                    is_cloud=(route.backend_profile == "cloud"),
                )
                _record_trace(
                    model=model,
                    upstream_model=route.upstream_model,
                    backend=route.backend_name,
                    status_code=upstream_resp.status_code,
                    latency_ms=latency_ms,
                    has_tools=has_tools,
                    stream=client_wants_stream,
                    rules=applied_rules,
                    retried=retried,
                    raw_preview=upstream_resp.text[:800],
                    prompt_tokens=est_prompt_tokens,
                    prompt_tokens_estimated=True,
                    context_limit=ctx_lim,
                    context_warning=ctx_warn,
                    prefix_cache_status=kv_status,
                    prefix_cache_diff=kv_diff,
                )
                return _err_return(
                    Response(
                        content=upstream_resp.content,
                        status_code=upstream_resp.status_code,
                        media_type=upstream_resp.headers.get("content-type", "application/json"),
                    )
                )

            if resp_json is None:
                try:
                    parsed_resp = upstream_resp.json()
                    if not isinstance(parsed_resp, dict):
                        raise ValueError("Upstream JSON response is not a JSON object")
                    resp_json = parsed_resp
                except Exception:
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    stats.record(
                        model=model,
                        has_tools=has_tools,
                        rules=applied_rules,
                        upstream_error=True,
                        is_cloud=(route.backend_profile == "cloud"),
                    )
                    _record_trace(
                        model=model,
                        upstream_model=route.upstream_model,
                        backend=route.backend_name,
                        status_code=upstream_resp.status_code,
                        latency_ms=latency_ms,
                        has_tools=has_tools,
                        stream=client_wants_stream,
                        rules=applied_rules,
                        raw_preview=upstream_resp.text[:800],
                        prompt_tokens=est_prompt_tokens,
                        prompt_tokens_estimated=True,
                        prefix_cache_status=kv_status,
                        prefix_cache_diff=kv_diff,
                    )
                    if return_json_tuple and upstream_resp.status_code < 400:
                        return _err_return(
                            JSONResponse(
                                status_code=502,
                                content={
                                    "error": {
                                        "message": f"Upstream returned non-JSON HTTP {upstream_resp.status_code} response",
                                        "type": "upstream_error",
                                    }
                                },
                            )
                        )
                    return _err_return(
                        Response(
                            content=upstream_resp.content,
                            status_code=upstream_resp.status_code,
                            media_type=upstream_resp.headers.get("content-type", "application/json"),
                        )
                    )

        if not raw_preview_before_repair:
            raw_preview_before_repair = summarize_message_preview(resp_json)

        # 3. Response-side repair + validation (tools + tool_choice + Structured Outputs)
        validation_errors: list[str] = []
        if resp_json is not None:
            applied_rules.extend(
                normalize_reasoning_response(resp_json, thinking_disabled=thinking_disabled)
            )

        if cfg.repair_responses and has_tools and resp_json is not None:
            allow_extract = cfg.extract_inline_calls and (choice_mode != "none")
            resp_json, resp_rules, validation_errors = repair_chat_response(
                resp_json,
                effective_tools,
                extract_inline=allow_extract,
                extract_bare_json=cfg.extract_bare_json,
                coerce_types=cfg.coerce_types,
                fuzzy_tool_names=cfg.fuzzy_tool_names,
            )
            applied_rules.extend(resp_rules)
            if choice_mode == "none" and isinstance(resp_json, dict):
                ch_list = resp_json.get("choices") or []
                if ch_list and isinstance(ch_list[0], dict):
                    m0 = ch_list[0].get("message")
                    if isinstance(m0, dict) and m0.get("tool_calls"):
                        m0.pop("tool_calls", None)
                        if ch_list[0].get("finish_reason") == "tool_calls":
                            ch_list[0]["finish_reason"] = "stop"
                        applied_rules.append("resp_strip_tool_calls_choice_none")
            validation_errors.extend(_check_tool_choice_errors(resp_json, choice_mode, required_fn))

            # 3b. Recover from empty response (e.g. reasoning model exhausted max_tokens in <think>)
            if _is_empty_response(resp_json) and effective_max_retries > 0 and not retried:
                retried = True
                empty_retry_payload = _build_empty_response_retry_payload(
                    upstream_payload, used_prompt_tools=used_prompt_tools
                )
                try:
                    retry_resp, retry_json = await _send_upstream_once(
                        client, route, headers, empty_retry_payload
                    )
                    if retry_resp.status_code < 400:
                        if retry_json is None:
                            retry_json = retry_resp.json()
                        if not isinstance(retry_json, dict):
                            raise ValueError("Retry upstream JSON is not an object")
                        repaired_retry, retry_rules, retry_errors = repair_chat_response(
                            retry_json,
                            effective_tools,
                            extract_inline=allow_extract,
                            extract_bare_json=cfg.extract_bare_json,
                            coerce_types=cfg.coerce_types,
                            fuzzy_tool_names=cfg.fuzzy_tool_names,
                        )
                        retry_errors.extend(
                            _check_tool_choice_errors(repaired_retry, choice_mode, required_fn)
                        )
                        if not _is_empty_response(repaired_retry):
                            resp_json = repaired_retry
                            validation_errors = retry_errors
                            applied_rules.extend(retry_rules)
                            applied_rules.append("proxy_empty_response_recovered")
                            retry_succeeded = len(retry_errors) == 0
                except Exception as exc:
                    logger.debug("Empty response retry failed: %s", exc)

            # 4. Optional 1-shot self-healing retry if schema or tool_choice validation fails
            if validation_errors and effective_max_retries > 0 and not retried:
                retried = True
                retry_payload = _build_retry_payload(
                    upstream_payload,
                    resp_json,
                    validation_errors,
                    used_prompt_tools=used_prompt_tools,
                )
                try:
                    retry_resp, retry_json = await _send_upstream_once(
                        client, route, headers, retry_payload
                    )
                    if retry_resp.status_code < 400:
                        if retry_json is None:
                            retry_json = retry_resp.json()
                        if not isinstance(retry_json, dict):
                            raise ValueError("Retry upstream JSON is not an object")
                        repaired_retry, retry_rules, retry_errors = repair_chat_response(
                            retry_json,
                            effective_tools,
                            extract_inline=allow_extract,
                            extract_bare_json=cfg.extract_bare_json,
                            coerce_types=cfg.coerce_types,
                            fuzzy_tool_names=cfg.fuzzy_tool_names,
                        )
                        retry_errors.extend(
                            _check_tool_choice_errors(repaired_retry, choice_mode, required_fn)
                        )
                        retry_has_calls = bool(
                            ((repaired_retry.get("choices") or [{}])[0].get("message") or {}).get("tool_calls")
                        )
                        if retry_has_calls and len(retry_errors) < len(validation_errors):
                            resp_json = repaired_retry
                            validation_errors = retry_errors
                            applied_rules.extend(retry_rules)
                            applied_rules.append("proxy_retry_recovered")
                            retry_succeeded = len(retry_errors) == 0
                except Exception as exc:
                    logger.debug("Retry call failed: %s", exc)

        # 3c. Structured Outputs repair + optional 1-shot retry
        if has_rf and resp_json is not None:
            resp_json, rf_rules, rf_errors = repair_structured_response(resp_json, effective_rf)
            applied_rules.extend(rf_rules)
            if rf_errors and effective_max_retries > 0 and not retried:
                retried = True
                rf_retry_payload = _build_structured_retry_payload(
                    upstream_payload, resp_json, rf_errors
                )
                try:
                    retry_resp, retry_json = await _send_upstream_once(
                        client, route, headers, rf_retry_payload
                    )
                    if retry_resp.status_code < 400:
                        if retry_json is None:
                            retry_json = retry_resp.json()
                        if not isinstance(retry_json, dict):
                            raise ValueError("Structured retry upstream JSON is not an object")
                        repaired_rf, retry_rf_rules, retry_rf_errors = repair_structured_response(
                            retry_json, effective_rf
                        )
                        if len(retry_rf_errors) < len(rf_errors):
                            resp_json = repaired_rf
                            rf_errors = retry_rf_errors
                            applied_rules.extend(retry_rf_rules)
                            applied_rules.append("proxy_structured_retry_recovered")
                            retry_succeeded = len(retry_rf_errors) == 0
                except Exception as exc:
                    logger.debug("Structured Outputs retry failed: %s", exc)
            validation_errors.extend(rf_errors)

        # 4b. Loop Circuit Breaker (stop N identical consecutive tool calls)
        loop_warning: str | None = None
        if has_tools and route.loop_guard_max > 0 and resp_json is not None:
            loop_warning = _check_and_break_loop(
                upstream_payload.get("messages"), resp_json, route.loop_guard_max
            )
            if loop_warning:
                applied_rules.append("proxy_loop_circuit_breaker")

        # 4c. Remember reasoning_content for Turn 2+ re-injection
        if cfg.reasoning_cache and resp_json is not None:
            reasoning_cache.remember_from_response(resp_json, upstream_payload.get("messages"))

        # Preserve requested model ID (including "<backend>/" prefix if client used one)
        if isinstance(resp_json, dict) and route.upstream_model != model:
            resp_json["model"] = model

        prompt_toks, completion_toks, toks_estimated = _extract_usage_tokens(
            resp_json, est_prompt_tokens
        )
        ctx_lim, ctx_warn = detect_context_warning(
            prompt_toks, route.upstream_url, cfg.context_warn_threshold
        )

        policy_blocked_reasons: list[str] = []
        if resp_json is not None and cfg.policy.is_active:
            resp_json, policy_blocked_reasons, policy_rules = evaluate_tool_calls(resp_json, cfg.policy)
            if policy_rules:
                applied_rules.extend(policy_rules)

        unique_rules = list(dict.fromkeys(applied_rules))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        stats.record(
            model=model,
            has_tools=has_tools,
            rules=unique_rules,
            retried=retried,
            retry_succeeded=retry_succeeded,
            fallback_recovered=fallback_recovered,
            prompt_tokens=prompt_toks,
            completion_tokens=completion_toks,
            latency_seconds=latency_ms / 1000.0,
            is_cloud=(route.backend_profile == "cloud"),
        )
        _record_trace(
            model=model,
            upstream_model=route.upstream_model,
            backend=route.backend_name,
            status_code=200,
            latency_ms=latency_ms,
            has_tools=has_tools,
            stream=client_wants_stream,
            rules=unique_rules,
            retried=retried,
            retry_succeeded=retry_succeeded,
            validation_errors=validation_errors,
            raw_preview=raw_preview_before_repair,
            repaired_preview=summarize_message_preview(resp_json),
            prompt_tokens=prompt_toks,
            completion_tokens=completion_toks,
            prompt_tokens_estimated=toks_estimated,
            context_limit=ctx_lim,
            context_warning=ctx_warn,
            prefix_cache_status=kv_status,
            prefix_cache_diff=kv_diff,
            loop_warning=loop_warning,
        )

        if cfg.log_repairs and unique_rules and not cfg.trace:
            logger.info("Repaired [%s -> %s]: %s", model, route.backend_name, ", ".join(unique_rules))

        resp_headers = {
            "X-CallBrace-Repaired": "true" if unique_rules else "false",
            "X-CallBrace-Rules": ",".join(unique_rules),
            "X-CallBrace-Validation-Errors": str(len(validation_errors)),
            "X-CallBrace-Backend": route.backend_name,
            "X-CallBrace-Prefix-Cache": kv_status,
        }
        if fallback_from_model:
            resp_headers["X-CallBrace-Fallback-From"] = re.sub(r"[\x00-\x1f\x7f]+", " ", fallback_from_model).strip()
        if ctx_warn:
            resp_headers["X-CallBrace-Context-Warning"] = "true"
        if loop_warning:
            resp_headers["X-CallBrace-Loop-Detected"] = "true"
        if policy_blocked_reasons:
            safe_blocked = re.sub(r"[\x00-\x1f\x7f]+", " ", "; ".join(policy_blocked_reasons)).strip()
            resp_headers["X-CallBrace-Policy-Blocked"] = safe_blocked[:300]

        if return_json_tuple:
            return resp_json, resp_headers, None

        if client_wants_stream and resp_json is not None:
            return StreamingResponse(
                completion_to_sse_chunks(resp_json),
                status_code=200,
                media_type="text/event-stream",
                headers=resp_headers,
            )

        return JSONResponse(content=resp_json, status_code=200, headers=resp_headers)

    @app.get("/_callbrace/health")
    async def health(request: Request) -> Response:
        blocked = _check_control_plane_access(request, require_token=False)
        if blocked is not None:
            return blocked
        _maybe_hot_reload(request.app)
        if cfg.control_plane_token and not _has_valid_admin_token(request):
            return JSONResponse(content={"status": "ok"})
        return JSONResponse(
            content={
                "status": "ok",
                "version": __version__,
                "upstream": cfg.normalized_upstream,
                "backends": {k: v.normalized_url for k, v in cfg.backends.items()},
                "policy_active": cfg.policy.is_active,
            }
        )

    @app.get("/_callbrace/stats")
    async def get_stats(request: Request) -> Response:
        blocked = _check_control_plane_access(request)
        if blocked is not None:
            return blocked
        return JSONResponse(content=stats.snapshot())

    @app.get("/_callbrace/policy")
    async def get_policy(request: Request) -> Response:
        blocked = _check_control_plane_access(request)
        if blocked is not None:
            return blocked
        _maybe_hot_reload(request.app)
        return JSONResponse(content=cfg.policy.to_summary_dict())

    @app.get("/_callbrace/vram")
    async def get_vram(
        request: Request,
        backend: str | None = Query(default=None),
        force: bool = Query(default=False),
    ) -> Response:
        blocked = _check_control_plane_access(request)
        if blocked is not None:
            return blocked
        _maybe_hot_reload(request.app)
        clients: dict[str, httpx.AsyncClient] = request.app.state.clients
        target_key = "default"
        if backend and backend in clients:
            target_key = backend
        elif "ollama" in clients:
            target_key = "ollama"
        else:
            for bname, btarget in cfg.backends.items():
                if bname in clients and (btarget.profile == "ollama" or ":11434" in btarget.normalized_url):
                    target_key = bname
                    break
        data = await vram_monitor.poll(clients[target_key], target_key, force=force)
        return JSONResponse(content=data, status_code=200)

    @app.get("/_callbrace/routes")
    async def get_routes(request: Request) -> Response:
        blocked = _check_control_plane_access(request)
        if blocked is not None:
            return blocked
        _maybe_hot_reload(request.app)
        return JSONResponse(
            content={
                "default_upstream": cfg.normalized_upstream,
                "hot_reload_enabled": bool(cfg.config_path),
                "policy": cfg.policy.to_summary_dict(),
                "backends": {
                    name: {
                        "url": target.normalized_url,
                        "profile": target.profile,
                        "strip_prefix": target.strip_prefix,
                        "has_api_key": bool(target.api_key),
                    }
                    for name, target in cfg.backends.items()
                },
                "model_overrides": [
                    {
                        "pattern": ov.pattern,
                        "backend": ov.backend,
                        "target_model": ov.target_model,
                        "prompt_tools": ov.prompt_tools,
                        "max_retries": ov.max_retries,
                        "timeout": ov.timeout,
                        "unstream_tools": ov.unstream_tools,
                        "smart_stream": ov.smart_stream,
                        "compact_tools": ov.compact_tools,
                        "strip_strict_schema": ov.strip_strict_schema,
                        "loop_guard_max": ov.loop_guard_max,
                        "num_ctx": ov.num_ctx,
                        "keep_alive": ov.keep_alive,
                        "max_tool_result_chars": ov.max_tool_result_chars,
                        "max_tools": ov.max_tools,
                        "fallback": list(ov.fallback) if ov.fallback is not None else [],
                    }
                    for ov in cfg.model_overrides
                ],
            }
        )

    @app.get("/_callbrace/traces")
    async def get_traces(
        request: Request,
        limit: int = Query(default=50, ge=1, le=500),
        model: str | None = Query(default=None),
        repaired_only: bool = Query(default=False),
    ) -> Response:
        blocked = _check_control_plane_access(request)
        if blocked is not None:
            return blocked
        return JSONResponse(
            content={
                "traces": traces.list_recent(limit=limit, model=model, repaired_only=repaired_only)
            }
        )

    @app.get("/_callbrace/traces/{trace_id}/export")
    async def export_trace(trace_id: str, request: Request) -> Response:
        blocked = _check_control_plane_access(request)
        if blocked is not None:
            return blocked
        entry = traces.get(trace_id)
        if entry is None:
            return JSONResponse(
                status_code=404,
                content={"error": {"message": f"Trace '{trace_id}' not found", "type": "not_found_error"}},
            )
        return JSONResponse(content=entry.to_sanitized_export(), status_code=200)

    @app.delete("/_callbrace/traces")
    async def clear_traces(request: Request) -> Response:
        blocked = _check_control_plane_access(request, require_csrf=True)
        if blocked is not None:
            return blocked
        traces.clear()
        return JSONResponse(content={"status": "cleared"})

    @app.get("/_callbrace/ui", response_class=HTMLResponse)
    async def inspector_ui(request: Request) -> Response:
        blocked = _check_control_plane_access(request, require_token=False)
        if blocked is not None:
            return blocked
        nonce = secrets.token_urlsafe(16)
        return HTMLResponse(
            content=render_inspector_html(nonce=nonce),
            status_code=200,
            headers={
                "Content-Security-Policy": (
                    f"default-src 'self'; script-src 'nonce-{nonce}'; "
                    f"style-src 'nonce-{nonce}'; img-src 'self' data:; "
                    "connect-src 'self'; frame-ancestors 'none'"
                ),
                "X-Frame-Options": "DENY",
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
            },
        )

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        return Response(status_code=204)

    @app.get("/v1/models")
    async def list_models(request: Request) -> Response:
        _maybe_hot_reload(request.app)
        csrf_err = _check_data_plane_browser_csrf(request)
        if csrf_err is not None:
            return csrf_err
        clients: dict[str, httpx.AsyncClient] = request.app.state.clients
        if not cfg.backends:
            headers = {}
            if "authorization" in request.headers:
                headers["authorization"] = request.headers["authorization"]
            elif cfg.api_key:
                headers["authorization"] = f"Bearer {cfg.api_key}"
            try:
                resp = await clients["default"].get("/v1/models", headers=headers)
                return Response(
                    content=resp.content,
                    status_code=resp.status_code,
                    media_type=resp.headers.get("content-type", "application/json"),
                )
            except httpx.HTTPError as exc:
                return JSONResponse(
                    status_code=502,
                    content={"error": {"message": f"Upstream error: {redact_secrets(str(exc))}", "type": "upstream_error"}},
                )

        async def _probe_backend_models(name: str, target: Any) -> list[dict[str, Any]]:
            cli = clients.get(name)
            if cli is None:
                return []
            headers = {"authorization": f"Bearer {target.api_key}"} if target.api_key else {}
            found: list[dict[str, Any]] = []
            try:
                resp = await cli.get("/v1/models", headers=headers, timeout=5.0)
                if resp.status_code == 200:
                    data = resp.json()
                    for item in data.get("data", []):
                        if isinstance(item, dict) and item.get("id"):
                            entry = copy.deepcopy(item)
                            entry["id"] = f"{name}/{item['id']}" if target.strip_prefix else str(item["id"])
                            entry["owned_by"] = entry.get("owned_by") or name
                            found.append(entry)
            except (httpx.HTTPError, ValueError, TypeError, OSError) as exc:
                logger.debug("Skipping unreachable backend '%s' during /v1/models: %s", name, exc)
            return found

        probe_results = await asyncio.gather(
            *(_probe_backend_models(name, target) for name, target in cfg.backends.items())
        )
        aggregated: list[dict[str, Any]] = [entry for group in probe_results for entry in group]

        return JSONResponse(content={"object": "list", "data": aggregated}, status_code=200)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        _maybe_hot_reload(request.app)
        csrf_err = _check_data_plane_browser_csrf(request)
        if csrf_err is not None:
            return csrf_err
        raw_body, size_err = await _read_bounded_body(request)
        if size_err is not None:
            return size_err
        try:
            payload = json.loads(raw_body or b"")
        except Exception as exc:
            return JSONResponse(
                status_code=400,
                content={"error": {"message": f"Invalid JSON body: {exc}", "type": "invalid_request_error"}},
            )
        if not isinstance(payload, dict):
            return JSONResponse(
                status_code=400,
                content={"error": {"message": "Request body must be a JSON object.", "type": "invalid_request_error"}},
            )
        result = await _run_chat_pipeline(payload, request, return_json_tuple=False)
        assert isinstance(result, Response)
        return result

    @app.get("/v1/responses/{response_id}")
    async def get_openai_response(response_id: str, request: Request) -> Response:
        blocked = _check_control_plane_access(request)
        if blocked is not None:
            return blocked
        rec = response_store.get(response_id)
        if rec is None:
            return JSONResponse(
                status_code=404,
                content={"error": {"message": f"Response '{response_id}' not found.", "type": "invalid_request_error", "code": "not_found", "param": "response_id"}},
            )
        return JSONResponse(content=rec["response"], status_code=200)

    @app.delete("/v1/responses/{response_id}")
    async def delete_openai_response(response_id: str, request: Request) -> Response:
        blocked = _check_control_plane_access(request, require_csrf=True)
        if blocked is not None:
            return blocked
        removed = response_store.delete(response_id)
        if not removed:
            return JSONResponse(
                status_code=404,
                content={"error": {"message": f"Response '{response_id}' not found.", "type": "invalid_request_error", "code": "not_found", "param": "response_id"}},
            )
        return JSONResponse(content={"id": response_id, "object": "response.deleted", "deleted": True}, status_code=200)

    def _wrap_responses_error(err_resp: Response) -> JSONResponse:
        msg = _extract_error_message(err_resp)
        code = "payload_too_large" if err_resp.status_code == 413 else ("forbidden" if err_resp.status_code == 403 else f"error_{err_resp.status_code}")
        err_type = "invalid_request_error" if 400 <= err_resp.status_code < 500 else "server_error"
        return JSONResponse(
            status_code=err_resp.status_code,
            content={"error": {"message": msg, "type": err_type, "code": code, "param": None}},
        )

    def _anthropic_error_type(status_code: int) -> str:
        if status_code == 401:
            return "authentication_error"
        if status_code == 403:
            return "permission_error"
        if status_code == 404:
            return "not_found_error"
        if status_code == 413:
            return "request_too_large"
        if status_code == 429:
            return "rate_limit_error"
        if status_code == 529:
            return "overloaded_error"
        if 400 <= status_code < 500:
            return "invalid_request_error"
        return "api_error"

    def _wrap_anthropic_error(err_resp: Response, req_id: str) -> JSONResponse:
        return JSONResponse(
            status_code=err_resp.status_code,
            headers={"request-id": req_id},
            content={
                "type": "error",
                "error": {
                    "type": _anthropic_error_type(err_resp.status_code),
                    "message": _extract_error_message(err_resp),
                },
            },
        )

    @app.post("/v1/responses")
    async def openai_responses(request: Request) -> Response:
        _maybe_hot_reload(request.app)
        csrf_err = _check_data_plane_browser_csrf(request)
        if csrf_err is not None:
            return _wrap_responses_error(csrf_err)
        raw_body, size_err = await _read_bounded_body(request)
        if size_err is not None:
            return _wrap_responses_error(size_err)
        try:
            body = json.loads(raw_body or b"")
        except Exception as exc:
            return JSONResponse(
                status_code=400,
                content={"error": {"message": f"Invalid JSON body: {exc}", "type": "invalid_request_error", "code": "invalid_json", "param": None}},
            )
        if not isinstance(body, dict):
            return JSONResponse(
                status_code=400,
                content={"error": {"message": "Request body must be a JSON object.", "type": "invalid_request_error", "code": "invalid_body", "param": None}},
            )
        prev_id_raw = body.get("previous_response_id")
        prev_id = prev_id_raw.strip() if isinstance(prev_id_raw, str) and prev_id_raw.strip() else None
        prior_messages: list[dict[str, Any]] | None = None
        prior_custom_tools: set[str] = set()
        prior_instructions: str | None = None
        if prev_id:
            prior_rec = response_store.get(prev_id)
            if prior_rec is None:
                return JSONResponse(
                    status_code=400,
                    content={
                        "error": {
                            "message": f"Previous response '{prev_id}' not found in CallBrace response store.",
                            "type": "invalid_request_error",
                            "code": "previous_response_not_found",
                            "param": "previous_response_id",
                        }
                    },
                )
            prior_messages = list(prior_rec.get("messages") or []) + responses_output_to_chat_messages(
                (prior_rec.get("response") or {}).get("output") or []
            )
            prior_custom_tools = set(prior_rec.get("custom_tool_names") or [])
            pi = prior_rec.get("instructions")
            prior_instructions = pi if isinstance(pi, str) else None

        wants_stream = bool(body.get("stream", False))
        req_model = str(body.get("model", "unknown"))
        parallel_tc = bool(body.get("parallel_tool_calls", True))
        should_store = body.get("store", True) is not False
        try:
            chat_payload, adapter_rules = responses_request_to_chat(
                body, prior_messages=prior_messages, prior_instructions=prior_instructions
            )
        except (ValueError, TypeError, KeyError) as exc:
            return JSONResponse(
                status_code=400,
                content={"error": {"message": f"Invalid /v1/responses payload: {exc}", "type": "invalid_request_error", "code": "invalid_body", "param": None}},
            )
        except Exception:
            logger.exception("Unexpected error translating /v1/responses payload")
            return JSONResponse(
                status_code=500,
                content={"error": {"message": "Internal adapter error", "type": "server_error", "code": "internal_error", "param": None}},
            )
        custom_tool_names = extract_custom_tool_names(body)
        all_custom_tools = custom_tool_names | prior_custom_tools
        resp_json, resp_headers, err_resp = await _run_chat_pipeline(
            chat_payload,
            request,
            return_json_tuple=True,
            extra_rules=adapter_rules,
            client_requested_stream_override=wants_stream,
        )
        if err_resp is not None:
            err_msg = _extract_error_message(err_resp)
            err_type = "invalid_request_error" if 400 <= err_resp.status_code < 500 else "server_error"
            return JSONResponse(
                status_code=err_resp.status_code,
                content={"error": {"message": err_msg, "type": err_type, "code": f"upstream_{err_resp.status_code}", "param": None}},
            )
        assert resp_json is not None
        out_obj = chat_response_to_responses(
            resp_json,
            req_model=req_model,
            parallel_tool_calls=parallel_tc,
            previous_response_id=prev_id,
            store=should_store,
            custom_tool_names=all_custom_tools,
        )
        if should_store:
            cur_instr = body.get("instructions")
            response_store.save(
                out_obj["id"],
                messages=chat_payload["messages"],
                response_obj=out_obj,
                custom_tool_names=all_custom_tools,
                instructions=cur_instr if isinstance(cur_instr, str) and cur_instr.strip() else prior_instructions,
            )
        if wants_stream:
            return StreamingResponse(
                responses_to_sse_chunks(out_obj),
                status_code=200,
                media_type="text/event-stream",
                headers=resp_headers,
            )
        return JSONResponse(content=out_obj, status_code=200, headers=resp_headers)

    @app.post("/v1/messages/count_tokens")
    async def anthropic_count_tokens(request: Request) -> Response:
        _maybe_hot_reload(request.app)
        req_id = f"req_{uuid.uuid4().hex[:16]}"
        csrf_err = _check_data_plane_browser_csrf(request)
        if csrf_err is not None:
            return _wrap_anthropic_error(csrf_err, req_id)
        raw_body, size_err = await _read_bounded_body(request)
        if size_err is not None:
            return _wrap_anthropic_error(size_err, req_id)
        try:
            body = json.loads(raw_body or b"")
        except Exception as exc:
            return JSONResponse(
                status_code=400,
                headers={"request-id": req_id},
                content={"type": "error", "error": {"type": "invalid_request_error", "message": f"Invalid JSON body: {exc}"}},
            )
        if not isinstance(body, dict):
            return JSONResponse(
                status_code=400,
                headers={"request-id": req_id},
                content={"type": "error", "error": {"type": "invalid_request_error", "message": "Request body must be a JSON object."}},
            )
        try:
            chat_payload, _ = anthropic_request_to_chat(body)
        except (ValueError, TypeError, KeyError) as exc:
            return JSONResponse(
                status_code=400,
                headers={"request-id": req_id},
                content={"type": "error", "error": {"type": "invalid_request_error", "message": f"Invalid /v1/messages payload: {exc}"}},
            )
        except Exception:
            logger.exception("Unexpected error translating /v1/messages/count_tokens payload")
            return JSONResponse(
                status_code=500,
                headers={"request-id": req_id},
                content={"type": "error", "error": {"type": "api_error", "message": "Internal adapter error"}},
            )
        est = estimate_prompt_tokens(chat_payload)
        return JSONResponse(
            status_code=200,
            headers={"request-id": req_id},
            content={"input_tokens": est},
        )

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request) -> Response:
        _maybe_hot_reload(request.app)
        req_id = f"req_{uuid.uuid4().hex[:16]}"
        csrf_err = _check_data_plane_browser_csrf(request)
        if csrf_err is not None:
            return _wrap_anthropic_error(csrf_err, req_id)
        raw_body, size_err = await _read_bounded_body(request)
        if size_err is not None:
            return _wrap_anthropic_error(size_err, req_id)
        try:
            body = json.loads(raw_body or b"")
        except Exception as exc:
            return JSONResponse(
                status_code=400,
                headers={"request-id": req_id},
                content={"type": "error", "error": {"type": "invalid_request_error", "message": f"Invalid JSON body: {exc}"}},
            )
        if not isinstance(body, dict):
            return JSONResponse(
                status_code=400,
                headers={"request-id": req_id},
                content={"type": "error", "error": {"type": "invalid_request_error", "message": "Request body must be a JSON object."}},
            )
        wants_stream = bool(body.get("stream", False))
        req_model = str(body.get("model", "unknown"))
        try:
            chat_payload, adapter_rules = anthropic_request_to_chat(body)
        except (ValueError, TypeError, KeyError) as exc:
            return JSONResponse(
                status_code=400,
                headers={"request-id": req_id},
                content={"type": "error", "error": {"type": "invalid_request_error", "message": f"Invalid /v1/messages payload: {exc}"}},
            )
        except Exception:
            logger.exception("Unexpected error translating /v1/messages payload")
            return JSONResponse(
                status_code=500,
                headers={"request-id": req_id},
                content={"type": "error", "error": {"type": "api_error", "message": "Internal adapter error"}},
            )
        resp_json, resp_headers, err_resp = await _run_chat_pipeline(
            chat_payload,
            request,
            return_json_tuple=True,
            extra_rules=adapter_rules,
            client_requested_stream_override=wants_stream,
        )
        if err_resp is not None:
            return _wrap_anthropic_error(err_resp, req_id)
        assert resp_json is not None
        out_headers = dict(resp_headers or {})
        out_headers["request-id"] = req_id
        out_obj = chat_response_to_anthropic(resp_json, req_model=req_model)
        if wants_stream:
            return StreamingResponse(
                anthropic_to_sse_chunks(out_obj),
                status_code=200,
                media_type="text/event-stream",
                headers=out_headers,
            )
        return JSONResponse(content=out_obj, status_code=200, headers=out_headers)

    _PROTECTED_V1_PATHS = frozenset({
        "/v1/chat/completions",
        "/v1/responses",
        "/v1/messages",
        "/v1/messages/count_tokens",
    })

    @app.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "DELETE"])
    async def passthrough(path: str, request: Request) -> Response:
        _maybe_hot_reload(request.app)
        csrf_err = _check_data_plane_browser_csrf(request)
        if csrf_err is not None:
            return csrf_err
        raw_scope_path = (request.scope.get("raw_path") or b"").decode("latin-1", errors="ignore").split("?", 1)[0].lower()
        raw_param = path or ""
        _bad_encoded = ("%2f", "%5c", "%25", "%00", "%3b", ";", "%23", "#", "%3f", "?")
        raw_param_low = raw_param.lower()
        if any(tok in raw_scope_path or tok in raw_param_low for tok in _bad_encoded):
            return JSONResponse(
                status_code=400,
                content={"error": {"message": "Invalid encoded upstream path", "type": "invalid_request_error"}},
            )
        raw_path = unquote(raw_param)
        if (
            "\\" in raw_path
            or ";" in raw_path
            or "#" in raw_path
            or "?" in raw_path
            or any(ord(c) < 0x20 or ord(c) >= 0x7F for c in raw_path)
            or unicodedata.normalize("NFKC", raw_path) != raw_path
            or ".." in raw_path.split("/")
        ):
            return JSONResponse(
                status_code=400,
                content={"error": {"message": "Invalid upstream path", "type": "invalid_request_error"}},
            )
        norm_target = posixpath.normpath(f"/v1/{raw_path.lstrip('/')}")
        if norm_target != "/v1" and not norm_target.startswith("/v1/"):
            return JSONResponse(
                status_code=400,
                content={"error": {"message": "Invalid upstream path", "type": "invalid_request_error"}},
            )
        norm_check = norm_target.split("?", 1)[0].split("#", 1)[0].rstrip().lower()
        if norm_check in _PROTECTED_V1_PATHS or (cfg.policy.is_active and norm_check == "/v1/completions"):
            return JSONResponse(
                status_code=403,
                content={"error": {"message": f"Direct passthrough to protected endpoint '{norm_check}' is blocked", "type": "forbidden"}},
            )
        client: httpx.AsyncClient = request.app.state.http
        headers = {}
        if cfg.api_key:
            headers["authorization"] = f"Bearer {cfg.api_key}"
        elif cfg.forward_client_auth or not cfg.backends:
            if "authorization" in request.headers:
                headers["authorization"] = request.headers["authorization"]
            elif "x-api-key" in request.headers:
                headers["authorization"] = f"Bearer {request.headers['x-api-key']}"
        if "content-type" in request.headers:
            headers["content-type"] = request.headers["content-type"]
        body, size_err = await _read_bounded_body(request)
        if size_err is not None:
            return size_err
        try:
            resp = await client.request(
                request.method,
                norm_target,
                params=list(request.query_params.multi_items()),
                content=body if body else None,
                headers=headers,
            )
            if resp.status_code in (204, 304):
                return Response(status_code=resp.status_code)
            resp_ct = resp.headers.get("content-type")
            return Response(
                content=resp.content,
                status_code=resp.status_code,
                media_type=resp_ct if resp_ct else None,
            )
        except httpx.HTTPError as exc:
            return JSONResponse(
                status_code=502,
                content={"error": {"message": f"Upstream error: {redact_secrets(str(exc))}", "type": "upstream_error"}},
            )

    return app
