"""FastAPI OpenAI/Anthropic/Responses repair proxy for local LLM tool calling, MCP, and Structured Outputs."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import os
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Query, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from rich.console import Console

from . import __version__
from .anthropic_adapter import (
    anthropic_request_to_chat,
    anthropic_to_sse_chunks,
    chat_response_to_anthropic,
)
from .config import ProxyConfig, ResolvedRoute, load_config_from_toml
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
    strip_ollama_fields_for_non_ollama,
    translate_thinking_params,
)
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
from .sse import StreamToolCallReindexer, completion_to_sse_chunks, guard_sse_line_stream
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
        for m in messages:
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            if role == "system":
                anchor.append(("system", m.get("content", "")))
            elif role == "user":
                anchor.append(("user", m.get("content", "")))
                break
        raw = json.dumps(anchor, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def remember_from_response(
        self,
        resp_json: dict[str, Any] | None,
        messages: Any = None,
    ) -> None:
        if not isinstance(resp_json, dict):
            return
        choices = resp_json.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            return
        msg = choices[0].get("message")
        if not isinstance(msg, dict):
            return
        reasoning = msg.get("reasoning_content") or msg.get("reasoning")
        if not isinstance(reasoning, str) or not reasoning.strip():
            return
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

    def __init__(self, max_slots: int = 4) -> None:
        self._lock = threading.Lock()
        self._max_slots = max(1, max_slots)
        self._recent: dict[str, OrderedDict[tuple[str, str], None]] = {}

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
                return "cold", None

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

    streak = 0
    for hist in reversed(messages):
        if not isinstance(hist, dict):
            continue
        role = hist.get("role")
        if role == "tool":
            continue
        if role == "assistant" and hist.get("tool_calls"):
            hist_sig = _canonical_call_signature(hist.get("tool_calls"))
            if hist_sig == current_sig:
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
    has_content = bool((msg.get("content") or "").strip())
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
        if isinstance(pt, int) and pt > 0:
            return pt, ct if isinstance(ct, int) else None, False
    if est_prompt_tokens > 0:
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


def _build_upstream_headers(request: Request, route: ResolvedRoute) -> dict[str, str]:
    headers: dict[str, str] = {"content-type": "application/json"}
    if route.api_key:
        headers["authorization"] = f"Bearer {route.api_key}"
    else:
        auth = request.headers.get("authorization")
        if auth:
            headers["authorization"] = auth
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
        parts.append(str(failed_msg["content"])[:400])
    for tc in failed_msg.get("tool_calls") or []:
        if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
            fn = tc["function"]
            name = fn.get("name", "unknown")
            args = fn.get("arguments", "{}")
            if used_prompt_tools:
                parts.append(f'<tool_call>{{"name": "{name}", "arguments": {args}}}</tool_call>')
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
            if isinstance(curr_max, int) and curr_max > 0:
                retry_payload["max_tokens"] = min(max(curr_max * 2, 2048), 4096)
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
    if isinstance(curr_max, int) and curr_max > 0:
        retry_payload["max_tokens"] = min(max(curr_max * 2, 2048), 4096)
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
        choices = ev.get("choices") or []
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
    prompt_tools_models: set[str] = set()
    no_thinking_models: set[str] = set()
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
        }
        if transport is not None:
            client_kwargs["transport"] = transport
        return httpx.AsyncClient(**client_kwargs)

    def _schedule_close_clients(retired: list[httpx.AsyncClient]) -> None:
        for old_cli in retired:
            try:
                asyncio.get_running_loop().create_task(old_cli.aclose())
            except RuntimeError:
                pass

    def _sync_clients(app: FastAPI) -> None:
        clients: dict[str, httpx.AsyncClient] = getattr(app.state, "clients", {})
        if not clients:
            return
        retired: list[httpx.AsyncClient] = []
        # Ensure default client points to current upstream
        if str(clients["default"].base_url).rstrip("/") != cfg.normalized_upstream:
            retired.append(clients["default"])
            clients["default"] = _make_client(cfg.normalized_upstream, cfg.timeout)
            app.state.http = clients["default"]
        for name, target in cfg.backends.items():
            existing = clients.get(name)
            if existing is None or str(existing.base_url).rstrip("/") != target.normalized_url:
                if existing is not None:
                    retired.append(existing)
                clients[name] = _make_client(
                    target.normalized_url,
                    target.timeout if target.timeout is not None else cfg.timeout,
                )
        for stale_name in [k for k in list(clients.keys()) if k != "default" and k not in cfg.backends]:
            retired.append(clients.pop(stale_name))
        if retired:
            _schedule_close_clients(retired)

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
            reload_state["sig"] = sig
            stats.cloud_cost_input_per_1m = max(0.0, float(cfg.cloud_cost_input_per_1m))
            stats.cloud_cost_output_per_1m = max(0.0, float(cfg.cloud_cost_output_per_1m))
            if cfg.responses_db_path != response_store._db_path:
                response_store = ResponseStore(max_entries=500, db_path=cfg.responses_db_path)
            _sync_clients(app)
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
        for name, target in cfg.backends.items():
            clients[name] = _make_client(
                target.normalized_url,
                target.timeout if target.timeout is not None else cfg.timeout,
            )
        app.state.clients = clients
        app.state.http = clients["default"]
        app.state.config = cfg
        app.state.stats = stats
        app.state.traces = traces
        try:
            yield
        finally:
            for cli in clients.values():
                await cli.aclose()

    app = FastAPI(
        title="CallBrace",
        version=__version__,
        description="Drop-in OpenAI/Anthropic/Responses repair proxy for local LLM tool calling and MCP.",
        lifespan=lifespan,
    )

    def _record_trace(**kwargs: Any) -> None:
        entry = build_trace_entry(traces, **kwargs)
        traces.add(entry)
        if cfg.trace and trace_console is not None:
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

        upstream_payload = copy.deepcopy(payload)
        upstream_payload["model"] = route.upstream_model

        # 1. Request-side schema sanitization (tools + response_format.json_schema)
        if cfg.sanitize_schemas and has_tools:
            clean_tools, schema_rules = sanitize_tools(
                upstream_payload.get("tools"),
                strip_strict=(route.strip_strict_schema and route.backend_profile != "vllm"),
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
        applied_rules.extend(
            strip_ollama_fields_for_non_ollama(upstream_payload, route.backend_profile)
        )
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
            upstream_payload = strip_thinking_fields(upstream_payload)
            applied_rules.append("compat_no_thinking_cached")
        kv_status, kv_diff = prefix_tracker.check(cache_key, upstream_payload)

        headers = _build_upstream_headers(request, route)
        clients: dict[str, httpx.AsyncClient] = request.app.state.clients
        client = clients.get(route.backend_name, clients["default"])
        fallback_recovered = False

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
                r = await active_client.post("/api/chat", json=native_body, headers=active_headers)
                if r.status_code < 400:
                    try:
                        ollama_body = r.json()
                    except Exception:
                        return r, None
                    if not isinstance(ollama_body, dict):
                        return r, None
                    applied_rules.append("compat_ollama_native_num_ctx")
                    return r, ollama_native_to_openai_chat(ollama_body, req_model=active_route.upstream_model)
                return r, None
            r = await active_client.post("/v1/chat/completions", json=active_payload, headers=active_headers)
            return r, None

        async def _try_fallback_chain(last_err_desc: str) -> tuple[httpx.Response | None, dict[str, Any] | None]:
            nonlocal route, client, headers, fallback_recovered, thinking_disabled
            if not route.fallback:
                return None, None
            for fb_spec in route.fallback:
                fb_query = f"{fb_spec}/{route.upstream_model}" if fb_spec in cfg.backends else fb_spec
                fb_route = cfg.resolve_route(fb_query)
                fb_client = clients.get(fb_route.backend_name, clients["default"])
                fb_headers = _build_upstream_headers(request, fb_route)
                fb_payload = copy.deepcopy(upstream_payload)
                fb_payload["model"] = fb_route.upstream_model
                fb_payload["stream"] = False
                for tk in ("chat_template_kwargs", "think", "reasoning_effort", "thinking", "output_config", "reasoning"):
                    fb_payload.pop(tk, None)
                for tk, tv in raw_thinking_fields.items():
                    fb_payload[tk] = copy.deepcopy(tv)
                fb_thinking_rules, fb_thinking_disabled = translate_thinking_params(
                    fb_payload, fb_route.backend_profile
                )
                strip_ollama_fields_for_non_ollama(fb_payload, fb_route.backend_profile)
                try:
                    fb_resp, fb_json = await _send_upstream_once(fb_client, fb_route, fb_headers, fb_payload)
                    if fb_resp.status_code < 400:
                        if fb_json is None:
                            try:
                                fb_json = fb_resp.json()
                            except Exception:
                                continue
                        route = fb_route
                        client = fb_client
                        headers = fb_headers
                        thinking_disabled = fb_thinking_disabled
                        fallback_recovered = True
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
                prefix_cache_status=kv_status,
                prefix_cache_diff=kv_diff,
            )
            return StreamingResponse(
                completion_to_sse_chunks(fb_json),
                status_code=200,
                media_type="text/event-stream",
                headers={
                    "X-CallBrace-Repaired": "true" if fb_unique else "false",
                    "X-CallBrace-Rules": ",".join(fb_unique),
                    "X-CallBrace-Backend": route.backend_name,
                    "X-CallBrace-Prefix-Cache": kv_status,
                },
            )

        # Fast streaming pass-through when there are no tools, no JSON response_format, and no Ollama native bridge
        if (
            not return_json_tuple
            and client_wants_stream
            and not has_rf
            and not use_ollama_native
            and (not has_tools or not route.unstream_tools)
        ):
            upstream_req = client.build_request(
                "POST", "/v1/chat/completions", json=upstream_payload, headers=headers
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
                    content={"error": {"message": f"Upstream connection error: {exc}", "type": "upstream_error"}},
                )

            if upstream_resp.status_code >= 400:
                body_bytes = await upstream_resp.aread()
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
                finally:
                    await upstream_resp.aclose()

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
            )

        # Route forced, cached HTTP-400, or known silent-drop models to prompt-tools
        used_prompt_tools = False
        auto_prompt_tools = (
            route.prompt_tools_override is True
            or (
                route.prompt_tools_override is None
                and (cache_key in prompt_tools_models or should_default_prompt_tools(route.upstream_model))
            )
        )
        if has_tools and auto_prompt_tools:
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
            not return_json_tuple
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
                "POST", "/v1/chat/completions", json=upstream_payload, headers=headers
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
                        content={"error": {"message": f"Upstream connection error: {exc}", "type": "upstream_error"}},
                    )

            if stream_resp is not None:
                ctype = stream_resp.headers.get("content-type", "").lower()
            else:
                ctype = ""
            if stream_resp is None:
                pass
            elif stream_resp.status_code >= 400 or "text/event-stream" not in ctype:
                await stream_resp.aread()
                await stream_resp.aclose()
                upstream_resp = stream_resp
            else:
                buffered_raw: list[bytes] = []
                parsed_events: list[dict[str, Any]] = []
                acc_text = ""
                saw_tool_delta = False
                live_passthrough = False
                line_iter = stream_resp.aiter_lines()
                try:

                    async for line in line_iter:
                        raw_line = (line + "\n").encode("utf-8")
                        buffered_raw.append(raw_line)
                        stripped = line.strip()
                        if not stripped.startswith("data:"):
                            continue
                        data_str = stripped[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            ev = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(ev, dict):
                            parsed_events.append(ev)
                            choices = ev.get("choices") or []
                            if choices and isinstance(choices[0], dict):
                                delta = choices[0].get("delta") or {}
                                if isinstance(delta, dict):
                                    if delta.get("tool_calls"):
                                        saw_tool_delta = True
                                    if isinstance(delta.get("content"), str):
                                        acc_text += delta["content"]

                        # Once enough clean prose has arrived with no tool markers, flush & stream live!
                        if (
                            not saw_tool_delta
                            and len(acc_text.lstrip()) >= 48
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
                        rules=unique_rules,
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

                    async def _flush_and_stream():
                        try:
                            for b in buffered_raw:
                                yield b
                            async for chunk in guard_sse_line_stream(
                                line_iter,
                                fallback_model=model,
                                thinking_disabled=thinking_disabled,
                            ):
                                yield chunk
                        finally:
                            await stream_resp.aclose()

                    return StreamingResponse(
                        _flush_and_stream(),
                        status_code=200,
                        media_type="text/event-stream",
                        headers={
                            "X-CallBrace-Repaired": "false",
                            "X-CallBrace-Rules": ",".join(unique_rules),
                            "X-CallBrace-Backend": route.backend_name,
                            "X-CallBrace-Prefix-Cache": kv_status,
                        },
                    )
                else:
                    # Drain any remaining lines & assemble full completion for repair
                    async for line in line_iter:
                        stripped = line.strip()
                        if not stripped.startswith("data:"):
                            continue
                        data_str = stripped[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            ev = json.loads(data_str)
                            if isinstance(ev, dict):
                                parsed_events.append(ev)
                        except json.JSONDecodeError:
                            continue
                    await stream_resp.aclose()
                    applied_rules.append("proxy_smart_stream_buffered")
                    resp_json = _assemble_sse_events(parsed_events, route.upstream_model)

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
                    stats.record(model=model, has_tools=has_tools, rules=applied_rules, upstream_error=True)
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
                            content={"error": {"message": f"Upstream connection error: {exc}", "type": "upstream_error"}},
                        )
                    )

        if resp_json is None and upstream_resp is not None:
            # 2.0 Automatic no-thinking fallback if upstream returns HTTP 400 "does not support thinking"
            if is_no_thinking_400(upstream_resp.status_code, upstream_resp.text):
                raw_preview_before_repair = f"HTTP {upstream_resp.status_code}: {upstream_resp.text[:500]}"
                no_thinking_models.add(cache_key)
                upstream_payload = strip_thinking_fields(upstream_payload)
                applied_rules.append("compat_no_thinking_fallback")
                try:
                    upstream_resp, resp_json = await _send_upstream_once(
                        client, route, headers, upstream_payload
                    )
                except httpx.HTTPError as exc:
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    stats.record(model=model, has_tools=has_tools, rules=applied_rules, upstream_error=True)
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
                            content={"error": {"message": f"Upstream connection error: {exc}", "type": "upstream_error"}},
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
                prompt_tools_models.add(cache_key)
                upstream_payload["stream"] = False
                upstream_payload = convert_payload_to_prompt_tools(upstream_payload)
                applied_rules.append("proxy_prompt_tools_fallback")
                used_prompt_tools = True
                try:
                    upstream_resp, resp_json = await _send_upstream_once(
                        client, route, headers, upstream_payload
                    )
                except httpx.HTTPError as exc:
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    stats.record(model=model, has_tools=has_tools, rules=applied_rules, upstream_error=True)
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
                            content={"error": {"message": f"Upstream connection error: {exc}", "type": "upstream_error"}},
                        )
                    )

            # 2b. Recover from upstream HTTP 500 caused by backend native tool-call JSON parser crash
            if (
                has_tools
                and route.max_retries > 0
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
                    resp_json = upstream_resp.json()
                except Exception:
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    stats.record(model=model, has_tools=has_tools, rules=applied_rules, upstream_error=True)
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
                coerce_types=cfg.coerce_types,
                fuzzy_tool_names=cfg.fuzzy_tool_names,
            )
            applied_rules.extend(resp_rules)
            validation_errors.extend(_check_tool_choice_errors(resp_json, choice_mode, required_fn))

            # 3b. Recover from empty response (e.g. reasoning model exhausted max_tokens in <think>)
            if _is_empty_response(resp_json) and route.max_retries > 0 and not retried:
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
                        repaired_retry, retry_rules, retry_errors = repair_chat_response(
                            retry_json,
                            effective_tools,
                            extract_inline=allow_extract,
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
            if validation_errors and route.max_retries > 0 and not retried:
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
                        repaired_retry, retry_rules, retry_errors = repair_chat_response(
                            retry_json,
                            effective_tools,
                            extract_inline=allow_extract,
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
            if rf_errors and route.max_retries > 0 and not retried:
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
        if ctx_warn:
            resp_headers["X-CallBrace-Context-Warning"] = "true"
        if loop_warning:
            resp_headers["X-CallBrace-Loop-Detected"] = "true"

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
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "upstream": cfg.normalized_upstream,
            "backends": {k: v.normalized_url for k, v in cfg.backends.items()},
        }

    @app.get("/_callbrace/stats")
    async def get_stats() -> dict[str, Any]:
        return stats.snapshot()

    @app.get("/_callbrace/routes")
    async def get_routes(request: Request) -> dict[str, Any]:
        _maybe_hot_reload(request.app)
        return {
            "default_upstream": cfg.normalized_upstream,
            "hot_reload_path": cfg.config_path,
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
                    "unstream_tools": ov.unstream_tools,
                    "smart_stream": ov.smart_stream,
                    "compact_tools": ov.compact_tools,
                    "strip_strict_schema": ov.strip_strict_schema,
                    "loop_guard_max": ov.loop_guard_max,
                    "num_ctx": ov.num_ctx,
                    "keep_alive": ov.keep_alive,
                    "max_tool_result_chars": ov.max_tool_result_chars,
                    "max_tools": ov.max_tools,
                    "fallback": list(ov.fallback),
                }
                for ov in cfg.model_overrides
            ],
        }

    @app.get("/_callbrace/traces")
    async def get_traces(
        limit: int = Query(default=50, ge=1, le=500),
        model: str | None = Query(default=None),
        repaired_only: bool = Query(default=False),
    ) -> dict[str, Any]:
        return {
            "traces": traces.list_recent(limit=limit, model=model, repaired_only=repaired_only)
        }

    @app.get("/_callbrace/traces/{trace_id}/export")
    async def export_trace(trace_id: str) -> Response:
        entry = traces.get(trace_id)
        if entry is None:
            return JSONResponse(
                status_code=404,
                content={"error": {"message": f"Trace '{trace_id}' not found"}},
            )
        return JSONResponse(content=entry.to_sanitized_export(), status_code=200)

    @app.delete("/_callbrace/traces")
    async def clear_traces() -> dict[str, str]:
        traces.clear()
        return {"status": "cleared"}

    @app.get("/_callbrace/ui", response_class=HTMLResponse)
    async def inspector_ui() -> HTMLResponse:
        return HTMLResponse(content=render_inspector_html(), status_code=200)

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        return Response(status_code=204)

    @app.get("/v1/models")
    async def list_models(request: Request) -> Response:
        _maybe_hot_reload(request.app)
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
                    content={"error": {"message": f"Upstream error: {exc}", "type": "upstream_error"}},
                )

        aggregated: list[dict[str, Any]] = []
        for name, target in cfg.backends.items():
            cli = clients.get(name)
            if cli is None:
                continue
            headers = {"authorization": f"Bearer {target.api_key}"} if target.api_key else {}
            try:
                resp = await cli.get("/v1/models", headers=headers, timeout=5.0)
                if resp.status_code == 200:
                    data = resp.json()
                    for item in data.get("data", []):
                        if isinstance(item, dict) and item.get("id"):
                            entry = copy.deepcopy(item)
                            entry["id"] = f"{name}/{item['id']}" if target.strip_prefix else str(item["id"])
                            entry["owned_by"] = entry.get("owned_by") or name
                            aggregated.append(entry)
            except Exception as exc:
                logger.debug("Skipping unreachable backend '%s' during /v1/models: %s", name, exc)

        return JSONResponse(content={"object": "list", "data": aggregated}, status_code=200)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        try:
            payload = await request.json()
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
    async def get_openai_response(response_id: str) -> Response:
        rec = response_store.get(response_id)
        if rec is None:
            return JSONResponse(
                status_code=404,
                content={"error": {"message": f"Response '{response_id}' not found.", "type": "invalid_request_error", "code": "not_found", "param": "response_id"}},
            )
        return JSONResponse(content=rec["response"], status_code=200)

    @app.delete("/v1/responses/{response_id}")
    async def delete_openai_response(response_id: str) -> Response:
        removed = response_store.delete(response_id)
        if not removed:
            return JSONResponse(
                status_code=404,
                content={"error": {"message": f"Response '{response_id}' not found.", "type": "invalid_request_error", "code": "not_found", "param": "response_id"}},
            )
        return JSONResponse(content={"id": response_id, "object": "response.deleted", "deleted": True}, status_code=200)

    @app.post("/v1/responses")
    async def openai_responses(request: Request) -> Response:
        try:
            body = await request.json()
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

        wants_stream = bool(body.get("stream", False))
        req_model = str(body.get("model", "unknown"))
        parallel_tc = bool(body.get("parallel_tool_calls", True))
        should_store = body.get("store", True) is not False
        chat_payload, adapter_rules = responses_request_to_chat(
            body, prior_messages=prior_messages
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
            raw_err = err_resp.body.decode("utf-8", errors="replace") if getattr(err_resp, "body", None) else "Upstream error"
            return JSONResponse(
                status_code=err_resp.status_code,
                content={"error": {"message": raw_err, "type": "server_error", "code": f"upstream_{err_resp.status_code}", "param": None}},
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
            response_store.save(
                out_obj["id"],
                messages=chat_payload["messages"],
                response_obj=out_obj,
                custom_tool_names=all_custom_tools,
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
        req_id = f"req_{uuid.uuid4().hex[:16]}"
        try:
            body = await request.json()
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
        chat_payload, _ = anthropic_request_to_chat(body)
        est = estimate_prompt_tokens(chat_payload)
        return JSONResponse(
            status_code=200,
            headers={"request-id": req_id},
            content={"input_tokens": est},
        )

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request) -> Response:
        req_id = f"req_{uuid.uuid4().hex[:16]}"
        try:
            body = await request.json()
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
        chat_payload, adapter_rules = anthropic_request_to_chat(body)
        resp_json, resp_headers, err_resp = await _run_chat_pipeline(
            chat_payload,
            request,
            return_json_tuple=True,
            extra_rules=adapter_rules,
            client_requested_stream_override=wants_stream,
        )
        if err_resp is not None:
            raw_err = err_resp.body.decode("utf-8", errors="replace") if getattr(err_resp, "body", None) else "Upstream error"
            err_type = "invalid_request_error" if 400 <= err_resp.status_code < 500 else "api_error"
            return JSONResponse(
                status_code=err_resp.status_code,
                headers={"request-id": req_id},
                content={"type": "error", "error": {"type": err_type, "message": raw_err}},
            )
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

    @app.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "DELETE"])
    async def passthrough(path: str, request: Request) -> Response:
        client: httpx.AsyncClient = request.app.state.http
        headers = {}
        if "authorization" in request.headers:
            headers["authorization"] = request.headers["authorization"]
        elif "x-api-key" in request.headers:
            headers["authorization"] = f"Bearer {request.headers['x-api-key']}"
        elif cfg.api_key:
            headers["authorization"] = f"Bearer {cfg.api_key}"
        if "content-type" in request.headers:
            headers["content-type"] = request.headers["content-type"]
        body = await request.body()
        try:
            resp = await client.request(
                request.method,
                f"/v1/{path}",
                params=request.query_params,
                content=body if body else None,
                headers=headers,
            )
            return Response(
                content=resp.content,
                status_code=resp.status_code,
                media_type=resp.headers.get("content-type", "application/json"),
            )
        except httpx.HTTPError as exc:
            return JSONResponse(
                status_code=502,
                content={"error": {"message": f"Upstream error: {exc}", "type": "upstream_error"}},
            )

    return app
