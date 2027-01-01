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

    _MAX_TRACKED = 256

    def __init__(self) -> None:
        self._id_to_index: dict[str, int] = {}
        self._next_index: int = 0
        self._last_index: int = 0
        self._slot_has_name: dict[int, bool] = {}
        self._slot_has_id: dict[int, bool] = {}
        self._saw_duplicate_zero: bool = False
        self.reindexed: bool = False

    def _cap_dict(self, d: dict[Any, Any]) -> None:
        while len(d) >= self._MAX_TRACKED:
            d.pop(next(iter(d)))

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
                self._cap_dict(self._id_to_index)
                self._id_to_index[key] = assigned
                self._next_index += 1
            self._last_index = assigned
            if assigned not in self._slot_has_id:
                self._cap_dict(self._slot_has_id)
            self._slot_has_id[assigned] = True
            if fn_name:
                if assigned not in self._slot_has_name:
                    self._cap_dict(self._slot_has_name)
                self._slot_has_name[assigned] = True
            if raw_idx is not None and (isinstance(raw_idx, bool) or raw_idx != assigned):
                self.reindexed = True
                if not isinstance(raw_idx, bool) and raw_idx == 0 and assigned > 0:
                    self._saw_duplicate_zero = True
            return assigned

        is_valid_int = isinstance(raw_idx, int) and not isinstance(raw_idx, bool) and raw_idx >= 0
        if fn_name and is_valid_int and (self._slot_has_name.get(raw_idx) or self._slot_has_id.get(raw_idx)):
            assigned = self._next_index
            self._next_index += 1
            self._last_index = assigned
            if assigned not in self._slot_has_name:
                self._cap_dict(self._slot_has_name)
            self._slot_has_name[assigned] = True
            if raw_idx != assigned:
                self.reindexed = True
                if raw_idx == 0 and assigned > 0:
                    self._saw_duplicate_zero = True
            return assigned

        if self._next_index == 0:
            assigned = int(raw_idx) if (is_valid_int and raw_idx <= 64) else 0
            if raw_idx is not None and (isinstance(raw_idx, bool) or raw_idx != assigned):
                self.reindexed = True
            self._next_index = max(self._next_index, assigned + 1)
            self._last_index = assigned
            if fn_name:
                if assigned not in self._slot_has_name:
                    self._cap_dict(self._slot_has_name)
                self._slot_has_name[assigned] = True
            return assigned

        if is_valid_int and raw_idx == 0 and self._last_index > 0 and self._saw_duplicate_zero:
            self.reindexed = True
            return self._last_index

        if is_valid_int and raw_idx <= self._next_index + 8:
            assigned = int(raw_idx)
        elif is_valid_int and raw_idx > self._next_index + 8:
            assigned = self._next_index
        else:
            assigned = self._last_index
        if raw_idx is not None and (isinstance(raw_idx, bool) or raw_idx != assigned):
            self.reindexed = True
        self._next_index = max(self._next_index, assigned + 1)
        self._last_index = assigned
        if fn_name:
            if assigned not in self._slot_has_name:
                self._cap_dict(self._slot_has_name)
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
    buffered_reasoning_chars = 0
    max_buffered_reasoning_chars = 65536
    content_ws = 0
    reasoning_ws = 0
    args_ws_by_idx: dict[int, int] = {}
    aborted_ws_loop = False
    last_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    last_model = fallback_model
    last_created = int(time.time())

    just_emitted_data_frame = False
    async for line in lines:
        stripped = line.strip()
        if not stripped:
            if just_emitted_data_frame:
                just_emitted_data_frame = False
                continue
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
                    yield f"data: {json.dumps(salvage, ensure_ascii=False)}\n\n".encode("utf-8", errors="replace")
                    saw_nonempty_content = True
                if not saw_finish_reason:
                    terminal = {
                        "id": last_id,
                        "object": "chat.completion.chunk",
                        "created": last_created,
                        "model": last_model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {},
                                "finish_reason": "tool_calls" if saw_tool_calls else "stop",
                            }
                        ],
                    }
                    yield f"data: {json.dumps(terminal, ensure_ascii=False)}\n\n".encode("utf-8", errors="replace")
                    saw_finish_reason = True
                saw_done = True
                just_emitted_data_frame = True
                yield b"data: [DONE]\n\n"
                break
            try:
                ev = json.loads(data_str)
            except (json.JSONDecodeError, RecursionError):
                yield (line + "\n\n").encode("utf-8", errors="replace")
                just_emitted_data_frame = True
                continue

            if isinstance(ev, dict):
                if ev.get("id"):
                    last_id = str(ev["id"])
                if ev.get("model"):
                    last_model = str(ev["model"])
                if isinstance(ev.get("created"), int):
                    last_created = ev["created"]
                raw_choices = ev.get("choices")
                choices = raw_choices if isinstance(raw_choices, list) else []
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
                        reasoning_ws = _update_ws_count(reasoning_ws, r_content)
                        if buffered_reasoning_chars < max_buffered_reasoning_chars:
                            rem = max_buffered_reasoning_chars - buffered_reasoning_chars
                            chunk_r = r_content[:rem]
                            buffered_reasoning.append(chunk_r)
                            buffered_reasoning_chars += len(chunk_r)

                    # Reindex tool calls BEFORE per-index whitespace tracking so Ollama's `index: 0` bug
                    # does not cause distinct parallel calls to collide in `args_ws_by_idx`.
                    ev = reindexer.rewrite_event(ev)

                    c_chunk = delta.get("content")
                    if isinstance(c_chunk, str) and c_chunk:
                        if c_chunk.strip():
                            saw_nonempty_content = True
                        content_ws = _update_ws_count(content_ws, c_chunk)
                    if isinstance(delta.get("tool_calls"), list) and delta["tool_calls"]:
                        saw_tool_calls = True
                        for tc_pos, tc in enumerate(delta["tool_calls"]):
                            if isinstance(tc, dict):
                                raw_tc_idx = tc.get("index")
                                tc_key = raw_tc_idx if (isinstance(raw_tc_idx, int) and not isinstance(raw_tc_idx, bool)) else tc_pos
                                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                                a_chunk = fn.get("arguments")
                                if isinstance(a_chunk, str) and a_chunk:
                                    if tc_key not in args_ws_by_idx and len(args_ws_by_idx) >= 64:
                                        args_ws_by_idx.pop(next(iter(args_ws_by_idx)))
                                    args_ws_by_idx[tc_key] = _update_ws_count(args_ws_by_idx.get(tc_key, 0), a_chunk)

                    max_args_ws = max(args_ws_by_idx.values(), default=0)
                    if max_consecutive_whitespace > 0 and max(content_ws, max_args_ws, reasoning_ws) >= max_consecutive_whitespace:
                        aborted_ws_loop = True
                        break

                    if ch0.get("finish_reason"):
                        if not saw_nonempty_content and not saw_tool_calls and buffered_reasoning and thinking_disabled:
                            if not isinstance(ch0.get("delta"), dict):
                                ch0["delta"] = delta
                            delta["content"] = "".join(buffered_reasoning).strip()
                            saw_nonempty_content = True
                        saw_finish_reason = True
                else:
                    ev = reindexer.rewrite_event(ev)

                just_emitted_data_frame = True
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8", errors="replace")
                continue

        just_emitted_data_frame = False
        # Preserve SSE event:/id:/retry:/comment lines with single newline so they stay attached to data:
        yield (line + "\n").encode("utf-8", errors="replace")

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
        yield f"data: {json.dumps(salvage, ensure_ascii=False)}\n\n".encode("utf-8", errors="replace")

    if not saw_done or aborted_ws_loop:
        if not saw_finish_reason or aborted_ws_loop:
            final_reason = "length" if aborted_ws_loop else ("tool_calls" if saw_tool_calls else "stop")
            terminal = {
                "id": last_id,
                "object": "chat.completion.chunk",
                "created": last_created,
                "model": last_model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": final_reason}],
            }
            yield f"data: {json.dumps(terminal, ensure_ascii=False)}\n\n".encode("utf-8", errors="replace")
        yield b"data: [DONE]\n\n"


def completion_to_sse_chunks(completion: dict[str, Any]) -> Iterator[bytes]:
    """Convert a full (repaired) ChatCompletion dict into spec-compliant OpenAI SSE events."""
    comp_id = completion.get("id") or f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = completion.get("created") or int(time.time())
    model = completion.get("model") or "local-model"
    raw_choices = completion.get("choices")
    choices = raw_choices if isinstance(raw_choices, list) else []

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
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8", errors="replace")

    if not choices:
        yield _emit({}, finish_reason="stop")
        yield b"data: [DONE]\n\n"
        return

    choice = choices[0] if isinstance(choices[0], dict) else {}
    message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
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
        out_idx = 0
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function")
            if not isinstance(fn, dict):
                fn = {}
            raw_id = tc.get("id")
            tc_id = raw_id if isinstance(raw_id, str) and raw_id else f"call_{out_idx}"
            raw_args = fn.get("arguments")
            if isinstance(raw_args, str):
                args_str = raw_args
            elif raw_args is None:
                args_str = "{}"
            else:
                try:
                    args_str = json.dumps(raw_args, ensure_ascii=False)
                except (TypeError, ValueError):
                    args_str = "{}"
            yield _emit(
                {
                    "tool_calls": [
                        {
                            "index": out_idx,
                            "id": tc_id,
                            "type": "function",
                            "function": {
                                "name": fn.get("name") or "",
                                "arguments": args_str,
                            },
                        }
                    ]
                }
            )
            out_idx += 1

    terminal: dict[str, Any] = {
        "id": comp_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
    }
    if completion.get("usage") is not None:
        terminal["usage"] = completion["usage"]
    yield f"data: {json.dumps(terminal, ensure_ascii=False)}\n\n".encode("utf-8", errors="replace")
    yield b"data: [DONE]\n\n"
