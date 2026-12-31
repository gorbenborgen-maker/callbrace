"""OpenAI-compatible SSE chunk emitter, tool-call index re-indexer, and stream abort guard."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, AsyncIterator, Iterator


class StreamToolCallReindexer:
    """Re-indexes streaming `delta.tool_calls[].index` sequentially (0, 1, 2...).

    Fixes Ollama's parallel streaming bug (ollama/ollama#15457, #16212) where multiple
    concurrent tool calls are all emitted with `index: 0`, causing OpenCode / Cline /
    Vercel AI SDK to overwrite earlier tool calls.
    """

    def __init__(self) -> None:
        self._id_to_index: dict[str, int] = {}
        self._next_index: int = 0
        self._last_index: int = 0
        self._slot_has_name: dict[int, bool] = {}
        self.reindexed: bool = False

    def assign_index(self, tc: dict[str, Any]) -> int:
        raw_idx = tc.get("index")
        tc_id = tc.get("id")
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        fn_name = fn.get("name")

        if isinstance(tc_id, str) and tc_id.strip():
            key = tc_id.strip()
            if key in self._id_to_index:
                assigned = self._id_to_index[key]
            else:
                assigned = self._next_index
                self._id_to_index[key] = assigned
                self._next_index += 1
            self._last_index = assigned
            if fn_name:
                self._slot_has_name[assigned] = True
            if raw_idx is not None and raw_idx != assigned:
                self.reindexed = True
            return assigned

        # No `id` on this delta chunk: if a brand new `function.name` arrives on an index
        # that already has a name, treat it as a new parallel tool call slot.
        if fn_name and isinstance(raw_idx, int) and self._slot_has_name.get(raw_idx):
            assigned = self._next_index
            self._next_index += 1
            self._last_index = assigned
            self._slot_has_name[assigned] = True
            if raw_idx != assigned:
                self.reindexed = True
            return assigned

        if self._next_index == 0:
            assigned = int(raw_idx) if isinstance(raw_idx, int) else 0
            self._next_index = max(self._next_index, assigned + 1)
            self._last_index = assigned
            if fn_name:
                self._slot_has_name[assigned] = True
            return assigned

        # Continuation arguments chunk without `id`
        if isinstance(raw_idx, int) and raw_idx == 0 and self._last_index > 0:
            self.reindexed = True
            return self._last_index

        assigned = int(raw_idx) if isinstance(raw_idx, int) else self._last_index
        self._last_index = assigned
        if fn_name:
            self._slot_has_name[assigned] = True
        return assigned

    def rewrite_event(self, ev: dict[str, Any]) -> dict[str, Any]:
        choices = ev.get("choices")
        if not isinstance(choices, list) or not choices:
            return ev
        ch = choices[0]
        if not isinstance(ch, dict):
            return ev
        delta = ch.get("delta")
        if not isinstance(delta, dict):
            return ev
        tcs = delta.get("tool_calls")
        if not isinstance(tcs, list) or not tcs:
            return ev

        for tc in tcs:
            if isinstance(tc, dict):
                tc["index"] = self.assign_index(tc)
        return ev


async def guard_sse_line_stream(
    lines: AsyncIterator[str],
    *,
    fallback_model: str = "local-model",
) -> AsyncIterator[bytes]:
    """Wrap a raw upstream SSE line stream with:
    1. Sequential `delta.tool_calls[].index` re-indexing.
    2. Stream Abort Guard: synthesizes a clean terminal chunk + `data: [DONE]` if upstream
       closes without emitting `[DONE]`.
    """
    reindexer = StreamToolCallReindexer()
    saw_done = False
    saw_finish_reason = False
    last_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    last_model = fallback_model
    last_created = int(time.time())

    async for line in lines:
        stripped = line.strip()
        if not stripped:
            yield b"\n"
            continue
        if stripped.startswith("data:"):
            data_str = stripped[5:].strip()
            if data_str == "[DONE]":
                saw_done = True
                yield b"data: [DONE]\n\n"
                continue
            try:
                ev = json.loads(data_str)
            except json.JSONDecodeError:
                yield (line + "\n").encode("utf-8")
                continue

            if isinstance(ev, dict):
                if ev.get("id"):
                    last_id = str(ev["id"])
                if ev.get("model"):
                    last_model = str(ev["model"])
                if isinstance(ev.get("created"), int):
                    last_created = ev["created"]
                choices = ev.get("choices") or []
                if choices and isinstance(choices[0], dict) and choices[0].get("finish_reason"):
                    saw_finish_reason = True
                ev = reindexer.rewrite_event(ev)
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n".encode("utf-8")
                continue

        yield (line + "\n").encode("utf-8")

    # Stream Abort Guard: cleanly terminate if upstream closed prematurely
    if not saw_done:
        if not saw_finish_reason:
            terminal = {
                "id": last_id,
                "object": "chat.completion.chunk",
                "created": last_created,
                "model": last_model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(terminal, ensure_ascii=False)}\n\n".encode("utf-8")
        yield b"data: [DONE]\n\n"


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
