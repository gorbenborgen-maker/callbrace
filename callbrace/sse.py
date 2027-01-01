"""OpenAI-compatible SSE chunk emitter, tool-call index re-indexer, XGrammar whitespace loop guard,
and stream abort guard."""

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


def _update_ws_count(current: int, chunk: str) -> int:
    if not chunk:
        return current
    stripped = chunk.rstrip()
    if not stripped:
        return current + len(chunk)
    return len(chunk) - len(stripped)


async def guard_sse_line_stream(
    lines: AsyncIterator[str],
    *,
    fallback_model: str = "local-model",
    max_consecutive_whitespace: int = 128,
    thinking_disabled: bool = False,
) -> AsyncIterator[bytes]:
    """Wrap a raw upstream SSE line stream with:
    1. Sequential `delta.tool_calls[].index` re-indexing.
    2. Bidirectional `delta.reasoning` <-> `delta.reasoning_content` aliasing & empty-content salvage
       (vllm#37558, #40816, lmstudio#1773).
    3. XGrammar infinite whitespace loop guard (vllm#38696, #48765, #54497).
    4. Stream Abort Guard: synthesizes a clean terminal chunk + `data: [DONE]` if upstream
       closes without emitting `[DONE]`.
    """
    reindexer = StreamToolCallReindexer()
    saw_done = False
    saw_finish_reason = False
    saw_nonempty_content = False
    saw_tool_calls = False
    buffered_reasoning: list[str] = []
    consecutive_ws = 0
    aborted_ws_loop = False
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
                if not saw_nonempty_content and not saw_tool_calls and buffered_reasoning and thinking_disabled:
                    salvage = {
                        "id": last_id,
                        "object": "chat.completion.chunk",
                        "created": last_created,
                        "model": last_model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": "".join(buffered_reasoning).strip()},
                                "finish_reason": None,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(salvage, ensure_ascii=False)}\n\n".encode("utf-8")
                    saw_nonempty_content = True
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
                if choices and isinstance(choices[0], dict):
                    ch0 = choices[0]
                    delta = ch0.get("delta") if isinstance(ch0.get("delta"), dict) else {}

                    # Bidirectional reasoning <-> reasoning_content alias
                    r_alias = delta.get("reasoning")
                    r_content = delta.get("reasoning_content")
                    if isinstance(r_alias, str) and r_alias and not r_content:
                        delta["reasoning_content"] = r_alias
                        r_content = r_alias
                    elif isinstance(r_content, str) and r_content and not r_alias:
                        delta["reasoning"] = r_content
                    if isinstance(r_content, str) and r_content:
                        buffered_reasoning.append(r_content)

                    c_chunk = delta.get("content")
                    if isinstance(c_chunk, str) and c_chunk:
                        if c_chunk.strip():
                            saw_nonempty_content = True
                        consecutive_ws = _update_ws_count(consecutive_ws, c_chunk)
                    if isinstance(delta.get("tool_calls"), list) and delta["tool_calls"]:
                        saw_tool_calls = True
                        for tc in delta["tool_calls"]:
                            if isinstance(tc, dict):
                                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                                a_chunk = fn.get("arguments")
                                if isinstance(a_chunk, str) and a_chunk:
                                    consecutive_ws = _update_ws_count(consecutive_ws, a_chunk)

                    if max_consecutive_whitespace > 0 and consecutive_ws >= max_consecutive_whitespace:
                        aborted_ws_loop = True
                        break

                    if ch0.get("finish_reason"):
                        if not saw_nonempty_content and not saw_tool_calls and buffered_reasoning and thinking_disabled:
                            delta["content"] = "".join(buffered_reasoning).strip()
                            saw_nonempty_content = True
                        saw_finish_reason = True

                ev = reindexer.rewrite_event(ev)
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n".encode("utf-8")
                continue

        yield (line + "\n").encode("utf-8")

    # Salvage reasoning -> content if stream ended without content or tool_calls
    if not saw_nonempty_content and not saw_tool_calls and buffered_reasoning and not saw_done and thinking_disabled:
        salvage = {
            "id": last_id,
            "object": "chat.completion.chunk",
            "created": last_created,
            "model": last_model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "".join(buffered_reasoning).strip()},
                    "finish_reason": None,
                }
            ],
        }
        yield f"data: {json.dumps(salvage, ensure_ascii=False)}\n\n".encode("utf-8")

    if not saw_done or aborted_ws_loop:
        if not saw_finish_reason or aborted_ws_loop:
            terminal = {
                "id": last_id,
                "object": "chat.completion.chunk",
                "created": last_created,
                "model": last_model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "length" if aborted_ws_loop else "stop"}],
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

    yield _emit({"role": message.get("role", "assistant"), "content": ""})

    reasoning = message.get("reasoning_content") or message.get("reasoning")
    if isinstance(reasoning, str) and reasoning:
        yield _emit({"reasoning_content": reasoning, "reasoning": reasoning})

    content = message.get("content")
    if isinstance(content, str) and content:
        yield _emit({"content": content})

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
