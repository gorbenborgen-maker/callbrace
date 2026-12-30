"""FastAPI OpenAI-compatible repair proxy for local LLM tool calling and MCP."""

from __future__ import annotations

import copy
import json
import logging
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from . import __version__
from .config import ProxyConfig
from .prompt_tools import (
    convert_payload_to_prompt_tools,
    is_no_tools_400,
    should_default_prompt_tools,
)
from .request_normalizer import normalize_messages
from .response_repair import repair_chat_response
from .schema_sanitizer import sanitize_tools
from .sse import completion_to_sse_chunks
from .stats import RepairStats

logger = logging.getLogger("callbrace")

_UPSTREAM_TOOL_PARSE_MARKERS = (
    "invalid arguments in call to tool",
    "invalid character",
    "looking for beginning of",
    "failed to parse tool",
    "error parsing tool",
    "unmarshal",
    "unexpected end of json",
)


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


def _build_upstream_headers(request: Request, config: ProxyConfig) -> dict[str, str]:
    headers: dict[str, str] = {"content-type": "application/json"}
    auth = request.headers.get("authorization")
    if auth:
        headers["authorization"] = auth
    elif config.api_key:
        headers["authorization"] = f"Bearer {config.api_key}"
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
    if choices and isinstance(choices[0], dict) and isinstance(choices[0].get("message"), dict):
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
            "Your previous tool call failed strict schema validation:\n"
            f"{err_lines}\n"
            "Emit a corrected <tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call> "
            "block now with concrete values matching the schema."
        )
    else:
        instruction = (
            "Your previous tool call failed strict schema validation:\n"
            f"{err_lines}\n"
            "Call the tool again now with concrete JSON argument values matching the exact schema."
        )
    messages.append({"role": "user", "content": instruction})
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


def create_app(
    config: ProxyConfig | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """Create and configure the CallBrace FastAPI application."""
    cfg = config or ProxyConfig()
    stats = RepairStats()
    prompt_tools_models: set[str] = set()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        client_kwargs: dict[str, Any] = {
            "base_url": cfg.normalized_upstream,
            "timeout": httpx.Timeout(cfg.timeout),
        }
        if transport is not None:
            client_kwargs["transport"] = transport
        app.state.http = httpx.AsyncClient(**client_kwargs)
        app.state.config = cfg
        app.state.stats = stats
        try:
            yield
        finally:
            await app.state.http.aclose()

    app = FastAPI(
        title="CallBrace",
        version=__version__,
        description="Drop-in OpenAI-compatible repair proxy for local LLM tool calling and MCP.",
        lifespan=lifespan,
    )

    @app.get("/_callbrace/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "upstream": cfg.normalized_upstream,
        }

    @app.get("/_callbrace/stats")
    async def get_stats() -> dict[str, Any]:
        return stats.snapshot()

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

        model = str(payload.get("model", "unknown"))
        client_wants_stream = bool(payload.get("stream", False))
        has_tools = bool(payload.get("tools"))
        applied_rules: list[str] = []

        upstream_payload = copy.deepcopy(payload)

        # 1. Request-side schema sanitization
        if cfg.sanitize_schemas and has_tools:
            clean_tools, schema_rules = sanitize_tools(upstream_payload.get("tools"))
            upstream_payload["tools"] = clean_tools
            applied_rules.extend(schema_rules)

        # Keep sanitized tools reference for response repair even if prompt-tools fallback strips them
        effective_tools = copy.deepcopy(upstream_payload.get("tools")) if has_tools else None

        # 2. Request-side conversation history normalization
        if cfg.normalize_requests and "messages" in upstream_payload:
            clean_msgs, req_rules = normalize_messages(upstream_payload.get("messages"))
            upstream_payload["messages"] = clean_msgs
            applied_rules.extend(req_rules)

        headers = _build_upstream_headers(request, cfg)
        client: httpx.AsyncClient = request.app.state.http

        # Fast streaming pass-through when there are no tools (or unstream_tools is disabled)
        if client_wants_stream and (not has_tools or not cfg.unstream_tools):
            upstream_req = client.build_request(
                "POST", "/v1/chat/completions", json=upstream_payload, headers=headers
            )
            upstream_resp = await client.send(upstream_req, stream=True)
            if upstream_resp.status_code >= 400:
                body_bytes = await upstream_resp.aread()
                await upstream_resp.aclose()
                stats.record(model=model, has_tools=has_tools, rules=applied_rules, upstream_error=True)
                return Response(
                    content=body_bytes,
                    status_code=upstream_resp.status_code,
                    media_type=upstream_resp.headers.get("content-type", "application/json"),
                )

            stats.record(model=model, has_tools=has_tools, rules=applied_rules)

            async def _stream_passthrough():
                try:
                    async for chunk in upstream_resp.aiter_bytes():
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
                },
            )

        # Non-streaming upstream call (including unstreamed tool-call bridge)
        if client_wants_stream and has_tools and cfg.unstream_tools:
            upstream_payload["stream"] = False
            applied_rules.append("proxy_unstream_tool_bridge")

        # Route known silent-drop models (e.g. deepseek-r1) or cached HTTP-400 models to prompt-tools
        used_prompt_tools = False
        if has_tools and (model in prompt_tools_models or should_default_prompt_tools(model)):
            upstream_payload = convert_payload_to_prompt_tools(upstream_payload)
            applied_rules.append("proxy_prompt_tools_fallback")
            used_prompt_tools = True

        try:
            upstream_resp = await client.post(
                "/v1/chat/completions", json=upstream_payload, headers=headers
            )
        except httpx.HTTPError as exc:
            stats.record(model=model, has_tools=has_tools, rules=applied_rules, upstream_error=True)
            return JSONResponse(
                status_code=502,
                content={"error": {"message": f"Upstream connection error: {exc}", "type": "upstream_error"}},
            )

        retried = False
        retry_succeeded = False

        # 2a. Automatic prompt-tools fallback if upstream returns HTTP 400 "does not support tools"
        if (
            has_tools
            and not used_prompt_tools
            and is_no_tools_400(upstream_resp.status_code, upstream_resp.text)
        ):
            prompt_tools_models.add(model)
            upstream_payload = convert_payload_to_prompt_tools(upstream_payload)
            applied_rules.append("proxy_prompt_tools_fallback")
            used_prompt_tools = True
            try:
                upstream_resp = await client.post(
                    "/v1/chat/completions", json=upstream_payload, headers=headers
                )
            except httpx.HTTPError as exc:
                stats.record(model=model, has_tools=has_tools, rules=applied_rules, upstream_error=True)
                return JSONResponse(
                    status_code=502,
                    content={"error": {"message": f"Upstream connection error: {exc}", "type": "upstream_error"}},
                )

        # 2b. Recover from upstream HTTP 500 caused by backend native tool-call JSON parser crash
        # by bypassing the native parser via prompt-tools fallback for this request.
        if (
            has_tools
            and cfg.max_retries > 0
            and _is_retryable_tool_parse_500(upstream_resp.status_code, upstream_resp.text)
        ):
            retried = True
            retry_payload = _build_upstream_500_prompt_fallback_payload(
                upstream_payload, upstream_resp.text
            )
            try:
                retry_resp = await client.post(
                    "/v1/chat/completions", json=retry_payload, headers=headers
                )
                if retry_resp.status_code < 400:
                    upstream_resp = retry_resp
                    used_prompt_tools = True
                    applied_rules.append("proxy_upstream_500_prompt_fallback")
                    retry_succeeded = True
            except httpx.HTTPError as exc:
                logger.debug("Upstream 500 prompt-fallback retry failed: %s", exc)

        if upstream_resp.status_code >= 400:
            stats.record(
                model=model,
                has_tools=has_tools,
                rules=applied_rules,
                retried=retried,
                upstream_error=True,
            )
            return Response(
                content=upstream_resp.content,
                status_code=upstream_resp.status_code,
                media_type=upstream_resp.headers.get("content-type", "application/json"),
            )

        try:
            resp_json = upstream_resp.json()
        except Exception:
            stats.record(model=model, has_tools=has_tools, rules=applied_rules, upstream_error=True)
            return Response(
                content=upstream_resp.content,
                status_code=upstream_resp.status_code,
                media_type=upstream_resp.headers.get("content-type", "application/json"),
            )

        # 3. Response-side repair + validation
        validation_errors: list[str] = []

        if cfg.repair_responses and has_tools:
            resp_json, resp_rules, validation_errors = repair_chat_response(
                resp_json,
                effective_tools,
                extract_inline=cfg.extract_inline_calls,
                coerce_types=cfg.coerce_types,
                fuzzy_tool_names=cfg.fuzzy_tool_names,
            )
            applied_rules.extend(resp_rules)

            # 3b. Recover from empty response (e.g. reasoning model exhausted max_tokens in <think>)
            if _is_empty_response(resp_json) and cfg.max_retries > 0 and not retried:
                retried = True
                empty_retry_payload = _build_empty_response_retry_payload(
                    upstream_payload, used_prompt_tools=used_prompt_tools
                )
                try:
                    retry_resp = await client.post(
                        "/v1/chat/completions", json=empty_retry_payload, headers=headers
                    )
                    if retry_resp.status_code < 400:
                        retry_json = retry_resp.json()
                        repaired_retry, retry_rules, retry_errors = repair_chat_response(
                            retry_json,
                            effective_tools,
                            extract_inline=cfg.extract_inline_calls,
                            coerce_types=cfg.coerce_types,
                            fuzzy_tool_names=cfg.fuzzy_tool_names,
                        )
                        if not _is_empty_response(repaired_retry):
                            resp_json = repaired_retry
                            validation_errors = retry_errors
                            applied_rules.extend(retry_rules)
                            applied_rules.append("proxy_empty_response_recovered")
                            retry_succeeded = len(retry_errors) == 0
                except Exception as exc:
                    logger.debug("Empty response retry failed: %s", exc)

            # 4. Optional 1-shot self-healing retry if schema validation still fails
            if validation_errors and cfg.max_retries > 0 and not retried:
                retried = True
                retry_payload = _build_retry_payload(
                    upstream_payload,
                    resp_json,
                    validation_errors,
                    used_prompt_tools=used_prompt_tools,
                )
                try:
                    retry_resp = await client.post(
                        "/v1/chat/completions", json=retry_payload, headers=headers
                    )
                    if retry_resp.status_code < 400:
                        retry_json = retry_resp.json()
                        repaired_retry, retry_rules, retry_errors = repair_chat_response(
                            retry_json,
                            effective_tools,
                            extract_inline=cfg.extract_inline_calls,
                            coerce_types=cfg.coerce_types,
                            fuzzy_tool_names=cfg.fuzzy_tool_names,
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

        unique_rules = list(dict.fromkeys(applied_rules))
        stats.record(
            model=model,
            has_tools=has_tools,
            rules=unique_rules,
            retried=retried,
            retry_succeeded=retry_succeeded,
        )

        if cfg.log_repairs and unique_rules:
            logger.info("Repaired [%s]: %s", model, ", ".join(unique_rules))

        resp_headers = {
            "X-CallBrace-Repaired": "true" if unique_rules else "false",
            "X-CallBrace-Rules": ",".join(unique_rules),
            "X-CallBrace-Validation-Errors": str(len(validation_errors)),
        }

        if client_wants_stream:
            return StreamingResponse(
                completion_to_sse_chunks(resp_json),
                status_code=200,
                media_type="text/event-stream",
                headers=resp_headers,
            )

        return JSONResponse(content=resp_json, status_code=200, headers=resp_headers)

    @app.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "DELETE"])
    async def passthrough(path: str, request: Request) -> Response:
        client: httpx.AsyncClient = request.app.state.http
        headers = {}
        if "authorization" in request.headers:
            headers["authorization"] = request.headers["authorization"]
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
