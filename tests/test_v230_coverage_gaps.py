"""Targeted coverage tests for v2.3.0 gaps:
- responses_adapter: multimodal _convert_content_parts, custom_tool_call + reasoning chaining,
  and full E2E POST /v1/responses (stream=true + previous_response_id + namespace + apply_patch + num_ctx)
- sse: completion_to_sse_chunks and StreamToolCallReindexer.assign_index edge cases
- proxy: /_callbrace/health, passthrough (/v1/embeddings, /api/tags), and /v1/messages stream + fallback
- anthropic_adapter: _convert_anthropic_tool_choice (auto/any/none/tool/invalid)
- context_guard: _truncate_str_deterministic tight budgets & _extract_query_text list blocks / empty
- cli: _run_check and main() dispatch
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import httpx

from callbrace.anthropic_adapter import (
    _convert_anthropic_tool_choice,
    anthropic_request_to_chat,
)
from callbrace.cli import _run_check, main as cli_main
from callbrace.config import BackendTarget, ModelOverride, ProxyConfig
from callbrace.context_guard import (
    _extract_query_text,
    _truncate_str_deterministic,
    prune_tools_by_relevance,
)
from callbrace.proxy import create_app
from callbrace.responses_adapter import (
    _convert_content_parts,
    responses_output_to_chat_messages,
)
from callbrace.sse import StreamToolCallReindexer, completion_to_sse_chunks


class TestResponsesAdapterCoverage(unittest.TestCase):
    def test_convert_content_parts_multimodal_and_text_variants(self) -> None:
        self.assertEqual(_convert_content_parts("hello"), "hello")
        self.assertEqual(_convert_content_parts(123), "")

        # Text-only list (strings + dicts)
        self.assertEqual(
            _convert_content_parts(["line1", {"type": "input_text", "text": "line2"}]),
            "line1\nline2",
        )

        # Multimodal list with input_image (str and dict), image_url, str, and text dict
        mm = _convert_content_parts(
            [
                "prefix",
                {"type": "input_image", "image_url": "data:image/png;base64,AAA"},
                {"type": "input_image", "image_url": {"url": "https://example.com/a.png", "detail": "high"}},
                {"type": "image_url", "image_url": {"url": "https://example.com/b.png"}},
                {"type": "input_text", "text": "suffix"},
            ]
        )
        self.assertIsInstance(mm, list)
        self.assertEqual(len(mm), 5)
        self.assertEqual(mm[0], {"type": "text", "text": "prefix"})
        self.assertEqual(mm[1], {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}})
        self.assertEqual(mm[2], {"type": "image_url", "image_url": {"url": "https://example.com/a.png", "detail": "high"}})
        self.assertEqual(mm[3], {"type": "image_url", "image_url": {"url": "https://example.com/b.png"}})
        self.assertEqual(mm[4], {"type": "text", "text": "suffix"})

    def test_responses_output_to_chat_messages_custom_tool_and_reasoning(self) -> None:
        output_items = [
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Need to patch file."}]},
            {
                "type": "custom_tool_call",
                "call_id": "call_patch_1",
                "name": "apply_patch",
                "input": "*** Begin Patch\n*** End Patch",
            },
            {
                "type": "function_call",
                "call_id": "call_fn_2",
                "name": "mcp__github__list_issues",
                "arguments": '{"repo":"a/b"}',
            },
        ]
        msgs = responses_output_to_chat_messages(output_items)
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0]["role"], "assistant")
        self.assertEqual(msgs[0].get("reasoning_content"), "Need to patch file.")
        tcs = msgs[0].get("tool_calls") or []
        self.assertEqual(len(tcs), 2)
        self.assertEqual(tcs[0]["id"], "call_patch_1")
        self.assertEqual(tcs[0]["function"]["name"], "apply_patch")
        self.assertIn("Begin Patch", tcs[0]["function"]["arguments"])
        self.assertEqual(tcs[1]["id"], "call_fn_2")


class TestSSECoverage(unittest.TestCase):
    def test_completion_to_sse_chunks_full_and_empty(self) -> None:
        empty_chunks = list(completion_to_sse_chunks({"id": "c1", "model": "m1", "choices": []}))
        self.assertEqual(empty_chunks[-1], b"data: [DONE]\n\n")
        first_ev = json.loads(empty_chunks[0].decode("utf-8").removeprefix("data: ").strip())
        self.assertEqual(first_ev["choices"][0]["finish_reason"], "stop")

        full = {
            "id": "c2",
            "created": 1700000000,
            "model": "qwen3:8b",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "reasoning_content": "thinking step",
                        "content": "Calling tool",
                        "tool_calls": [
                            {
                                "id": "call_abc",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": '{"path":"a.py"}'},
                            }
                        ],
                    },
                }
            ],
        }
        chunks = list(completion_to_sse_chunks(full))
        self.assertEqual(chunks[-1], b"data: [DONE]\n\n")
        parsed = [
            json.loads(c.decode("utf-8").removeprefix("data: ").strip())
            for c in chunks[:-1]
        ]
        deltas = [p["choices"][0]["delta"] for p in parsed]
        self.assertTrue(any(d.get("reasoning_content") == "thinking step" for d in deltas))
        self.assertTrue(any(d.get("content") == "Calling tool" for d in deltas))
        self.assertTrue(
            any(
                isinstance(d.get("tool_calls"), list)
                and d["tool_calls"][0]["function"]["name"] == "read_file"
                for d in deltas
            )
        )
        self.assertEqual(parsed[-1]["choices"][0]["finish_reason"], "tool_calls")

    def test_reindexer_assign_index_edge_cases(self) -> None:
        r = StreamToolCallReindexer()
        # 1. First chunk without id
        self.assertEqual(r.assign_index({"index": 0, "function": {"name": "alpha", "arguments": "{"}}), 0)
        # 2. Second tool call without id colliding on index 0 with a new function name -> advances to 1
        self.assertEqual(r.assign_index({"index": 0, "function": {"name": "beta", "arguments": "{"}}), 1)
        self.assertTrue(r.reindexed)
        # 3. Continuation args chunk with index 0 and no id/name -> stays on last_index (1)
        self.assertEqual(r.assign_index({"index": 0, "function": {"arguments": '"k":1}'}}), 1)
        # 4. New tool call with explicit id arriving with index 0 -> advances to 2
        self.assertEqual(r.assign_index({"index": 0, "id": "call_3", "function": {"name": "gamma"}}), 2)
        # 5. Same id again -> maps back to 2
        self.assertEqual(r.assign_index({"index": 0, "id": "call_3", "function": {"arguments": "{}"}}), 2)


class TestAnthropicAndContextGuardCoverage(unittest.TestCase):
    def test_convert_anthropic_tool_choice_all_variants(self) -> None:
        self.assertEqual(_convert_anthropic_tool_choice({"type": "auto"}), "auto")
        self.assertEqual(_convert_anthropic_tool_choice({"type": "any"}), "required")
        self.assertEqual(_convert_anthropic_tool_choice({"type": "none"}), "none")
        self.assertEqual(
            _convert_anthropic_tool_choice({"type": "tool", "name": "read_file"}),
            {"type": "function", "function": {"name": "read_file"}},
        )
        self.assertIsNone(_convert_anthropic_tool_choice({"type": "unknown"}))
        self.assertIsNone(_convert_anthropic_tool_choice("auto"))

        chat, _ = anthropic_request_to_chat(
            {
                "model": "claude-sonnet-4-6",
                "max_tokens": 128,
                "tool_choice": {"type": "any", "disable_parallel_tool_use": True},
                "tools": [
                    {
                        "name": "ping",
                        "description": "Ping",
                        "input_schema": {"type": "object", "properties": {}},
                    }
                ],
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
        self.assertEqual(chat["tool_choice"], "required")

    def test_context_guard_tight_budgets_and_list_user_query(self) -> None:
        text = "A" * 500
        self.assertEqual(_truncate_str_deterministic("short", 10), "short")
        self.assertEqual(len(_truncate_str_deterministic(text, 10)), 10)
        # Tight budget hitting '...' fallback (13..18 chars)
        tight = _truncate_str_deterministic(text, 16)
        self.assertLessEqual(len(tight), 16)
        self.assertIn("...", tight)
        # Medium budget hitting compact '...[+N]...' marker
        med = _truncate_str_deterministic(text, 30)
        self.assertLessEqual(len(med), 30)
        self.assertIn("...[+", med)

        # List-block user message extraction & empty query fallback
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "search github"},
                    {"type": "text", "text": "issues"},
                ],
            }
        ]
        self.assertEqual(_extract_query_text(msgs), "search github issues")
        self.assertEqual(_extract_query_text([{"role": "assistant", "content": "hi"}]), "")

        tools = [
            {"type": "function", "function": {"name": f"tool_{i}", "description": f"desc {i}", "parameters": {"type": "object", "properties": {}}}}
            for i in range(6)
        ]
        pruned, rules = prune_tools_by_relevance(tools, [{"role": "assistant", "content": "no user"}], max_tools=3)
        self.assertEqual(len(pruned), 3)
        self.assertIn("context_prune_tools", rules)


class TestProxyAndCLICoverage(unittest.IsolatedAsyncioTestCase):
    async def test_health_and_passthrough_routes(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/embeddings":
                return httpx.Response(200, json={"object": "list", "data": [{"embedding": [0.1, 0.2]}]})
            if request.url.path == "/v1/completions":
                return httpx.Response(200, json={"choices": [{"text": "ok"}]})
            return httpx.Response(404, json={"error": "not found"})

        cfg = ProxyConfig(upstream_url="http://127.0.0.1:11434")
        app = create_app(cfg, transport=httpx.MockTransport(handler))
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
        ) as client:
            rh = await client.get("/_callbrace/health")
            self.assertEqual(rh.status_code, 200)
            self.assertEqual(rh.json()["status"], "ok")

            re_emb = await client.post("/v1/embeddings", json={"model": "nomic", "input": "hi"})
            self.assertEqual(re_emb.status_code, 200)
            self.assertEqual(re_emb.json()["data"][0]["embedding"], [0.1, 0.2])

            rt = await client.post("/v1/completions", json={"model": "qwen3:8b", "prompt": "hi"})
            self.assertEqual(rt.status_code, 200)
            self.assertEqual(rt.json()["choices"][0]["text"], "ok")

    async def test_e2e_responses_stream_with_previous_id_custom_apply_patch_and_num_ctx(self) -> None:
        calls: list[tuple[str, dict]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            calls.append((request.url.path, body))
            if len(calls) == 1:
                return httpx.Response(
                    200,
                    json={
                        "model": "qwen3:8b",
                        "message": {
                            "role": "assistant",
                            "thinking": "Applying patch",
                            "content": "",
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "apply_patch",
                                        "arguments": {"input": "*** Begin Patch\n*** End Patch"},
                                    }
                                }
                            ],
                        },
                        "done": True,
                        "done_reason": "stop",
                        "prompt_eval_count": 50,
                        "eval_count": 15,
                    },
                )
            return httpx.Response(
                200,
                json={
                    "model": "qwen3:8b",
                    "message": {"role": "assistant", "content": "Patch verified."},
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 70,
                    "eval_count": 5,
                },
            )

        cfg = ProxyConfig(upstream_url="http://127.0.0.1:11434", num_ctx=32768)
        app = create_app(cfg, transport=httpx.MockTransport(handler))
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
        ) as client:
            r1 = await client.post(
                "/v1/responses",
                json={
                    "model": "qwen3:8b",
                    "input": [{"role": "user", "content": "Patch app.py"}],
                    "tools": [
                        {"type": "custom", "name": "apply_patch", "description": "Patch files"},
                        {
                            "type": "namespace",
                            "name": "git",
                            "tools": [
                                {
                                    "type": "function",
                                    "name": "status",
                                    "parameters": {"type": "object", "properties": {}},
                                }
                            ],
                        },
                    ],
                    "store": True,
                    "stream": False,
                },
            )
            self.assertEqual(r1.status_code, 200)
            b1 = r1.json()
            resp_id = b1["id"]
            self.assertEqual(calls[0][0], "/api/chat")
            self.assertEqual(calls[0][1]["options"]["num_ctx"], 32768)
            custom_calls = [o for o in b1["output"] if o.get("type") == "custom_tool_call"]
            self.assertEqual(len(custom_calls), 1)
            call_id = custom_calls[0]["call_id"]

            r2 = await client.post(
                "/v1/responses",
                json={
                    "model": "qwen3:8b",
                    "previous_response_id": resp_id,
                    "input": [{"type": "custom_tool_call_output", "call_id": call_id, "output": "OK"}],
                    "stream": True,
                },
            )
            self.assertEqual(r2.status_code, 200)
            self.assertIn("event: response.completed", r2.text)
            self.assertIn("Patch verified.", r2.text)

    async def test_e2e_messages_stream_with_thinking_and_fallback_recovery(self) -> None:
        seen_hosts: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen_hosts.append(f"{request.url.host}:{request.url.port}")
            if request.url.port == 11434:
                return httpx.Response(500, json={"error": "OOM on primary GPU"})
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-fb",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": "qwen3:8b",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "Recovered via fallback."},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
                },
            )

        cfg = ProxyConfig(
            upstream_url="http://127.0.0.1:11434",
            backends={
                "ollama": BackendTarget(name="ollama", url="http://127.0.0.1:11434", profile="ollama"),
                "backup": BackendTarget(name="backup", url="http://127.0.0.1:8080", profile="llamacpp"),
            },
            model_overrides=[
                ModelOverride(
                    pattern="claude-sonnet*",
                    backend="ollama",
                    target_model="qwen3:32b",
                    fallback=["backup/qwen3:8b"],
                )
            ],
        )
        app = create_app(cfg, transport=httpx.MockTransport(handler))
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
        ) as client:
            r = await client.post(
                "/v1/messages",
                json={
                    "model": "claude-sonnet-4-6",
                    "max_tokens": 128,
                    "thinking": {"type": "adaptive"},
                    "messages": [{"role": "user", "content": "Hello"}],
                    "stream": True,
                },
            )
            self.assertEqual(r.status_code, 200)
            self.assertIn("event: message_start", r.text)
            self.assertIn("event: message_stop", r.text)
            self.assertIn("Recovered via fallback.", r.text)
            self.assertEqual(seen_hosts, ["127.0.0.1:11434", "127.0.0.1:8080"])

    async def test_cli_init_config_main_and_check_mocked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_file = os.path.join(td, "test_codex.toml")
            with contextlib.redirect_stdout(io.StringIO()):
                cli_main(["init-config", "--preset", "codex", "--out", out_file, "--force"])
            self.assertTrue(os.path.exists(out_file))

        def check_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"data": [{"id": "qwen3:8b"}]})

        orig_async_client = httpx.AsyncClient

        def _fake_client(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(check_handler)
            return orig_async_client(*args, **kwargs)

        with patch("callbrace.cli.httpx.AsyncClient", side_effect=_fake_client):
            with contextlib.redirect_stdout(io.StringIO()):
                rc_check = await _run_check("http://127.0.0.1:11434", api_key=None)
            self.assertEqual(rc_check, 0)
