"""OpenAI-compatible SSE chunk emitter for repaired ChatCompletion responses."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Iterator


def completion_to_sse_chunks(completion: dict[str, Any]) -> Iterator[bytes]:
    """Convert a full (repaired) ChatCompletion dict into spec-compliant OpenAI SSE events."""
    comp_id = completion.get("id") or f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = completion.get("created") or int(time.time())
    model = completion.get("model") or "local-model"
    choices = completion.get("choices") or []

    def _emit(delta: dict[str, Any], finish_reason: str | None = None) -> bytes:
        payload = {
            "id": comp_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": finish_reason,
                }
            ],
        }
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")

    if not choices:
        yield _emit({}, finish_reason="stop")
        yield b"data: [DONE]\n\n"
        return

    choice = choices[0]
    message = choice.get("message") or {}
    finish_reason = choice.get("finish_reason") or "stop"

    # 1. Role announcement chunk
    yield _emit({"role": message.get("role", "assistant"), "content": ""})

    # 2. Optional reasoning_content chunk
    reasoning = message.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning:
        yield _emit({"reasoning_content": reasoning})

    # 3. Optional text content chunk
    content = message.get("content")
    if isinstance(content, str) and content:
        yield _emit({"content": content})

    # 4. Repaired tool_calls chunks
    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list):
        for idx, tc in enumerate(tool_calls):
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            yield _emit(
                {
                    "tool_calls": [
                        {
                            "index": idx,
                            "id": tc.get("id", f"call_{idx}"),
                            "type": "function",
                            "function": {
                                "name": fn.get("name", ""),
                                "arguments": fn.get("arguments", "{}"),
                            },
                        }
                    ]
                }
            )

    # 5. Terminal chunk + optional usage
    terminal: dict[str, Any] = {
        "id": comp_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
    }
    if "usage" in completion:
        terminal["usage"] = completion["usage"]
    yield f"data: {json.dumps(terminal, ensure_ascii=False)}\n\n".encode("utf-8")
    yield b"data: [DONE]\n\n"
