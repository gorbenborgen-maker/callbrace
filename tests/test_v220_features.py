"""Comprehensive unit and integration tests for CallBrace v2.2.0 features."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from typing import Any

import httpx

from callbrace.anthropic_adapter import (
    anthropic_request_to_chat,
    anthropic_to_sse_chunks,
    chat_response_to_anthropic,
)
from callbrace.cli import _build_serve_config, build_parser
from callbrace.config import ProxyConfig
from callbrace.proxy import _assemble_sse_events, create_app
from callbrace.response_repair import repair_chat_response
from callbrace.responses_adapter import (
    chat_response_to_responses,
    responses_request_to_chat,
    responses_to_sse_chunks,
)
from callbrace.schema_sanitizer import sanitize_tools
from callbrace.sse import StreamToolCallReindexer


class TestV220UnitRepairs(unittest.TestCase):
    def test_think_firewall_blocks_calls_inside_think_and_unclosed_think(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
                },
            }
        ]
        # 1. Call only inside <think>...</think> must NOT be extracted
        resp_inside = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": '<think>Maybe I should call <tool_call>{"name": "read_file", "arguments": {"path": "a.py"}}</tool_call></think>',
                    },
                }
            ]
        }
        repaired, _, _ = repair_chat_response(resp_inside, tools)
        self.assertNotIn("tool_calls", repaired["choices"][0]["message"])

        # 2. Unclosed <think> must NOT be scanned
        resp_unclosed = {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {
                        "role": "assistant",
                        "content": '<think>Thinking about {"name": "read_file", "arguments": {"path": "a.py"}}',
                    },
                }
            ]
        }
        repaired2, _, _ = repair_chat_response(resp_unclosed, tools)
        self.assertNotIn("tool_calls", repaired2["choices"][0]["message"])

        # 3. Call AFTER </think> MUST still be extracted
        resp_after = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": '<think>I should read app.py</think>\n<tool_call>{"name": "read_file", "arguments": {"path": "app.py"}}</tool_call>',
                    },
                }
            ]
        }
        repaired3, rules3, errors3 = repair_chat_response(resp_after, tools)
        self.assertEqual(errors3, [])
        self.assertEqual(repaired3["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "read_file")
        self.assertIn("resp_extract_xml_tool_call_content", rules3)

    def test_duplicate_parameter_close_tags_and_enum_unquoting(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "mode": {"type": "string", "enum": ["edit", "append", "replace"]},
                        },
                        "required": ["path", "mode"],
                    },
                },
            }
        ]
        # Duplicate </parameter></parameter> XML tags + double-quoted enum
        resp = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": '<function=edit_file><parameter=path>main.py</parameter></parameter><parameter=mode>"\'edit\'"</parameter></function>',
                    },
                }
            ]
        }
        repaired, rules, errors = repair_chat_response(resp, tools)
        self.assertEqual(errors, [])
        tc = repaired["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(tc["function"]["name"], "edit_file")
        args = json.loads(tc["function"]["arguments"])
        self.assertEqual(args, {"path": "main.py", "mode": "edit"})
        self.assertIn("resp_unquote_enum", rules)

    def test_truncated_length_guard_and_fail_closed_null_name_and_fuzzy_hint(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "search_docs",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "page_number": {"type": "integer"},
                        },
                        "required": ["query", "page_number"],
                    },
                },
            }
        ]
        # Truncated call with finish_reason == "length" and missing required param
        resp_trunc = {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "search_docs", "arguments": '{"query": "auth", "page_num": 2, "extra": 1}'},
                            }
                        ],
                    },
                }
            ]
        }
        repaired, rules, errors = repair_chat_response(resp_trunc, tools)
        self.assertIn("resp_truncated_tool_call", rules)
        self.assertEqual(repaired["choices"][0]["finish_reason"], "length")
        self.assertTrue(any("did you mean 'page_number'?" in e for e in errors))

        # Fail-closed null tool name dropped
        resp_null = {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "call_bad", "type": "function", "function": {"name": None, "arguments": "{}"}},
                            {"id": "call_ok", "type": "function", "function": {"name": "search_docs", "arguments": '{"query": "x", "page_number": 1}'}},
                        ],
                    },
                }
            ]
        }
        repaired_null, rules_null, errors_null = repair_chat_response(resp_null, tools)
        self.assertIn("resp_drop_null_tool_name", rules_null)
        self.assertEqual(len(repaired_null["choices"][0]["message"]["tool_calls"]), 1)
        self.assertEqual(repaired_null["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "search_docs")
        self.assertTrue(any("null tool name" in e for e in errors_null))

    def test_schema_sanitizer_max_length_strict_canonical_and_compact_diet(self) -> None:
        verbose_desc = (
            "Search the entire repository for matching code snippets across all languages.\n\n"
            "Examples:\n"
            "```json\n"
            '{"query": "def main", "limit": 10}\n'
            "```\n"
            "Notes: Use regex carefully to avoid timeouts on large monorepos with thousands of files."
        )
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "grep",
                    "strict": True,
                    "description": verbose_desc,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "z_pattern": {
                                "type": "string",
                                "maxLength": 100000,
                                "description": "The regular expression pattern to search for in every file.\n\nExamples: foo.*bar, class\\s+\\w+",
                            },
                            "a_short": {
                                "type": "string",
                                "maxLength": 256,
                            },
                        },
                        "required": ["z_pattern"],
                    },
                },
            }
        ]
        raw_len = len(json.dumps(tools))
        cleaned, rules = sanitize_tools(tools, strip_strict=True, compact_descriptions=True, canonicalize=True)
        self.assertIn("schema_strip_strict", rules)
        self.assertIn("schema_strip_large_max_length", rules)
        self.assertIn("schema_compact_descriptions", rules)

        fn = cleaned[0]["function"]
        self.assertNotIn("strict", fn)
        props = fn["parameters"]["properties"]
        self.assertNotIn("maxLength", props["z_pattern"])
        self.assertEqual(props["a_short"]["maxLength"], 256)
        # Canonical deterministic key order
        self.assertEqual(list(props.keys()), ["a_short", "z_pattern"])
        # Significant token/byte reduction
        self.assertLess(len(json.dumps(cleaned)), raw_len * 0.75)

    def test_sse_parallel_tool_call_reindexer_and_abort_guard(self) -> None:
        # Simulate Ollama bug: two parallel tool calls both emitted with index: 0
        events = [
            {
                "id": "chatcmpl-1",
                "model": "qwen3:8b",
                "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_a", "function": {"name": "read_file", "arguments": '{"path": "a.py"}'}}]}}],
            },
            {
                "id": "chatcmpl-1",
                "model": "qwen3:8b",
                "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_b", "function": {"name": "read_file", "arguments": '{"path": "b.py"}'}}]}}],
            },
        ]
        assembled = _assemble_sse_events(events, "qwen3:8b")
        tcs = assembled["choices"][0]["message"]["tool_calls"]
        self.assertEqual(len(tcs), 2)
        self.assertEqual(tcs[0]["id"], "call_a")
        self.assertEqual(tcs[1]["id"], "call_b")
        self.assertEqual(json.loads(tcs[0]["function"]["arguments"])["path"], "a.py")
        self.assertEqual(json.loads(tcs[1]["function"]["arguments"])["path"], "b.py")

        # Direct reindexer test
        rx = StreamToolCallReindexer()
        ev0 = rx.rewrite_event({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "f1"}}]}}]})
        ev1 = rx.rewrite_event({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c2", "function": {"name": "f2"}}]}}]})
        self.assertEqual(ev0["choices"][0]["delta"]["tool_calls"][0]["index"], 0)
        self.assertEqual(ev1["choices"][0]["delta"]["tool_calls"][0]["index"], 1)
        self.assertTrue(rx.reindexed)

    def test_cli_v220_flags(self) -> None:
        parser = build_parser()
        args = parser.parse_args(
            ["serve", "--compact-tools", "--loop-guard", "5", "--no-strip-strict", "--no-reasoning-cache"]
        )
        cfg = _build_serve_config(args)
        self.assertTrue(cfg.compact_tools)
        self.assertEqual(cfg.loop_guard_max, 5)
        self.assertFalse(cfg.strip_strict_schema)
        self.assertFalse(cfg.reasoning_cache)

    def test_readme_uses_absolute_raw_github_urls_for_pypi(self) -> None:
        readme_path = Path(__file__).resolve().parent.parent / "README.md"
        text = readme_path.read_text(encoding="utf-8")
        self.assertNotIn("](docs/", text)
        self.assertIn("https://raw.githubusercontent.com/gorbenborgen-maker/callbrace/main/docs/assets/benchmark_ollama_20.png", text)
        self.assertIn("https://raw.githubusercontent.com/gorbenborgen-maker/callbrace/main/docs/inspector_ui.png", text)


class TestV220ProxyIntegration(unittest.IsolatedAsyncioTestCase):
    async def test_stream_abort_guard_and_reindexer_passthrough(self) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            # Abrupt stream with duplicate index: 0 and NO [DONE]
            sse_body = (
                'data: {"id":"c1","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"t1","function":{"name":"a","arguments":"{}"}}]}}]}\n\n'
                'data: {"id":"c1","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"t2","function":{"name":"b","arguments":"{}"}}]}}]}\n\n'
            )
            return httpx.Response(200, content=sse_body.encode("utf-8"), headers={"content-type": "text/event-stream"})

        cfg = ProxyConfig(upstream_url="http://mock-upstream", unstream_tools=False)
        app = create_app(config=cfg, transport=httpx.MockTransport(handler))
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
                r = await client.post(
                    "/v1/chat/completions",
                    json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
                )
        self.assertEqual(r.status_code, 200)
        body = r.text
        self.assertIn('"index": 1', body)
        self.assertIn("data: [DONE]", body)

    async def test_reasoning_cache_roundtrip_and_forced_tool_choice_parallel_guard(self) -> None:
        seen_payloads: list[dict[str, Any]] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            seen_payloads.append(body)
            if len(seen_payloads) == 1:
                return httpx.Response(
                    200,
                    json={
                        "id": "cmpl-1",
                        "object": "chat.completion",
                        "model": "qwen3:8b",
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "tool_calls",
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "reasoning_content": "Let me inspect app.py carefully.",
                                    "tool_calls": [
                                        {
                                            "id": "call_keep_reason",
                                            "type": "function",
                                            "function": {"name": "read_file", "arguments": '{"path": "app.py"}'},
                                        }
                                    ],
                                },
                            }
                        ],
                    },
                )
            return httpx.Response(
                200,
                json={
                    "id": "cmpl-2",
                    "object": "chat.completion",
                    "model": "qwen3:8b",
                    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Done."}}],
                },
            )

        tools = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
        app = create_app(config=ProxyConfig(upstream_url="http://mock-upstream"), transport=httpx.MockTransport(handler))
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
                # Turn 1 with forced tool_choice -> parallel_tool_calls forced False
                r1 = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "qwen3:8b",
                        "messages": [{"role": "user", "content": "read app.py"}],
                        "tools": tools,
                        "tool_choice": {"type": "function", "function": {"name": "read_file"}},
                    },
                )
                self.assertEqual(r1.status_code, 200)
                self.assertIs(seen_payloads[0].get("parallel_tool_calls"), False)
                self.assertIn("proxy_disable_parallel_for_forced_tool_choice", r1.headers.get("x-callbrace-rules", ""))

                # Turn 2: client strips reasoning_content from assistant history
                r2 = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "qwen3:8b",
                        "messages": [
                            {"role": "user", "content": "read app.py"},
                            {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {"id": "call_keep_reason", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "app.py"}'}}
                                ],
                            },
                            {"role": "tool", "tool_call_id": "call_keep_reason", "content": "print('hi')"},
                        ],
                        "tools": tools,
                    },
                )
                self.assertEqual(r2.status_code, 200)
                self.assertEqual(seen_payloads[1]["messages"][1].get("reasoning_content"), "Let me inspect app.py carefully.")
                self.assertIn("proxy_reinject_reasoning_content", r2.headers.get("x-callbrace-rules", ""))

    async def test_prefix_cache_tracker_and_loop_circuit_breaker(self) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "id": "cmpl-loop",
                    "object": "chat.completion",
                    "model": "qwen3:8b",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {"id": "call_new", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "app.py"}'}}
                                ],
                            },
                        }
                    ],
                },
            )

        tools_v1 = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
        tools_v2 = [{"type": "function", "function": {"name": "read_file", "description": "Changed!", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]

        app = create_app(config=ProxyConfig(upstream_url="http://mock-upstream", loop_guard_max=3), transport=httpx.MockTransport(handler))
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
                # 1st req -> cold
                r1 = await client.post("/v1/chat/completions", json={"model": "qwen3:8b", "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}], "tools": tools_v1})
                self.assertEqual(r1.headers.get("x-callbrace-prefix-cache"), "cold")

                # 2nd req same prefix -> hit
                r2 = await client.post("/v1/chat/completions", json={"model": "qwen3:8b", "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi2"}], "tools": tools_v1})
                self.assertEqual(r2.headers.get("x-callbrace-prefix-cache"), "hit")

                # 3rd req changed tools + 2 prior identical tool calls -> miss + loop circuit breaker!
                loop_msgs = [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "read app.py"},
                    {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "app.py"}'}}]},
                    {"role": "tool", "tool_call_id": "c1", "content": "err"},
                    {"role": "assistant", "content": None, "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "app.py"}'}}]},
                    {"role": "tool", "tool_call_id": "c2", "content": "err"},
                ]
                r3 = await client.post("/v1/chat/completions", json={"model": "qwen3:8b", "messages": loop_msgs, "tools": tools_v2})
                self.assertEqual(r3.headers.get("x-callbrace-prefix-cache"), "miss")
                self.assertEqual(r3.headers.get("x-callbrace-loop-detected"), "true")
                data3 = r3.json()
                self.assertNotIn("tool_calls", data3["choices"][0]["message"])
                self.assertIn("CallBrace Loop Guard", data3["choices"][0]["message"]["content"])
                self.assertEqual(data3["choices"][0]["finish_reason"], "stop")

                traces_r = await client.get("/_callbrace/traces")
                latest = traces_r.json()["traces"][0]
                self.assertEqual(latest["prefix_cache_status"], "miss")
                self.assertIn("Tool schemas changed", latest["prefix_cache_diff"])
                self.assertIn("Loop detected", latest["loop_warning"])

    async def test_openai_responses_api_json_and_sse(self) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "id": "cmpl-resp",
                    "object": "chat.completion",
                    "model": "qwen3:8b",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": '<tool_call>{"name": "get_weather", "arguments": {"city": "Tokyo"}}</tool_call>',
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                },
            )

        app = create_app(config=ProxyConfig(upstream_url="http://mock-upstream"), transport=httpx.MockTransport(handler))
        req_body = {
            "model": "qwen3:8b",
            "instructions": "Be concise.",
            "input": "Weather in Tokyo?",
            "tools": [
                {
                    "type": "function",
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
                }
            ],
        }
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
                r = await client.post("/v1/responses", json=req_body)
                self.assertEqual(r.status_code, 200)
                data = r.json()
                self.assertEqual(data["object"], "response")
                self.assertEqual(data["status"], "completed")
                fc_items = [x for x in data["output"] if x["type"] == "function_call"]
                self.assertEqual(len(fc_items), 1)
                self.assertEqual(fc_items[0]["name"], "get_weather")
                self.assertEqual(json.loads(fc_items[0]["arguments"]), {"city": "Tokyo"})

                # Streaming Responses SSE
                r_sse = await client.post("/v1/responses", json={**req_body, "stream": True})
                self.assertEqual(r_sse.status_code, 200)
                self.assertIn("event: response.created", r_sse.text)
                self.assertIn("event: response.function_call_arguments.delta", r_sse.text)
                self.assertIn("event: response.completed", r_sse.text)

    async def test_anthropic_messages_api_json_sse_and_embedded_system_rerole(self) -> None:
        captured: list[dict[str, Any]] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            captured.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={
                    "id": "cmpl-anth",
                    "object": "chat.completion",
                    "model": "qwen3:8b",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "Checking file now.",
                                "tool_calls": [
                                    {"id": "toolu_123", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "README.md"}'}}
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 15},
                },
            )

        app = create_app(config=ProxyConfig(upstream_url="http://mock-upstream"), transport=httpx.MockTransport(handler))
        req_body = {
            "model": "qwen3:8b",
            "max_tokens": 512,
            "system": "You are a coding assistant.",
            "messages": [
                {"role": "user", "content": "Inspect README.md"},
                {"role": "system", "content": "Reminder: stay concise"},
            ],
            "tools": [
                {
                    "name": "read_file",
                    "description": "Read a file",
                    "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
                }
            ],
        }
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
                r = await client.post("/v1/messages", json=req_body)
                self.assertEqual(r.status_code, 200)
                self.assertIn("anthropic_rerole_embedded_system", r.headers.get("x-callbrace-rules", ""))
                # Verify no embedded system role after index 0
                non_leading_roles = [m["role"] for m in captured[0]["messages"][1:]]
                self.assertNotIn("system", non_leading_roles)

                data = r.json()
                self.assertEqual(data["type"], "message")
                self.assertEqual(data["stop_reason"], "tool_use")
                tool_blocks = [b for b in data["content"] if b["type"] == "tool_use"]
                self.assertEqual(len(tool_blocks), 1)
                self.assertEqual(tool_blocks[0]["name"], "read_file")
                self.assertEqual(tool_blocks[0]["input"], {"path": "README.md"})

                # Streaming Anthropic SSE
                r_sse = await client.post("/v1/messages", json={**req_body, "stream": True})
                self.assertEqual(r_sse.status_code, 200)
                self.assertIn("event: message_start", r_sse.text)
                self.assertIn("event: content_block_start", r_sse.text)
                self.assertIn("event: content_block_delta", r_sse.text)
                self.assertIn("input_json_delta", r_sse.text)
                self.assertIn("event: message_stop", r_sse.text)


if __name__ == "__main__":
    unittest.main()

class TestV220EdgeCaseAudit(unittest.TestCase):
    def test_responses_turn2_skips_echoed_reasoning_and_emits_incomplete_sse(self) -> None:
        from callbrace.responses_adapter import (
            chat_response_to_responses,
            responses_request_to_chat,
            responses_to_sse_chunks,
        )

        chat_req, _ = responses_request_to_chat(
            {
                "model": "qwen3:8b",
                "instructions": "Be concise.",
                "input": [
                    {"role": "user", "content": "Check weather"},
                    {
                        "id": "rs_abc",
                        "type": "reasoning",
                        "summary": [{"type": "summary_text", "text": "Thinking..."}],
                    },
                    {
                        "type": "function_call",
                        "call_id": "call_1",
                        "name": "get_weather",
                        "arguments": '{"city": "Tokyo"}',
                    },
                    {
                        "type": "function_call_output",
                        "call_id": "call_1",
                        "output": '{"temp": 22}',
                    },
                ],
            }
        )
        roles = [m["role"] for m in chat_req["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant", "tool"])

        resp_obj = chat_response_to_responses(
            {
                "model": "qwen3:8b",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "Partial answer"},
                        "finish_reason": "length",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
            req_model="qwen3:8b",
        )
        self.assertEqual(resp_obj["status"], "incomplete")
        sse_text = b"".join(responses_to_sse_chunks(resp_obj)).decode("utf-8")
        self.assertIn("event: response.output_item.added", sse_text)
        self.assertIn('"status": "in_progress"', sse_text)
        self.assertIn("event: response.content_part.added", sse_text)
        self.assertIn("event: response.incomplete", sse_text)
        self.assertNotIn("event: response.completed", sse_text)

    def test_anthropic_turn2_thinking_tool_use_and_list_tool_result(self) -> None:
        from callbrace.anthropic_adapter import anthropic_request_to_chat

        chat_req, _ = anthropic_request_to_chat(
            {
                "model": "qwen3:8b",
                "max_tokens": 256,
                "system": [{"type": "text", "text": "System prompt"}],
                "messages": [
                    {"role": "user", "content": "Read file"},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "thinking": "Need to read README"},
                            {
                                "type": "tool_use",
                                "id": "toolu_1",
                                "name": "read_file",
                                "input": {"path": "README.md"},
                            },
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "toolu_1",
                                "content": [{"type": "text", "text": "# CallBrace"}],
                            }
                        ],
                    },
                ],
            }
        )
        self.assertEqual([m["role"] for m in chat_req["messages"]], ["system", "user", "assistant", "tool"])
        self.assertEqual(chat_req["messages"][2]["reasoning_content"], "Need to read README")
        self.assertEqual(chat_req["messages"][3]["tool_call_id"], "toolu_1")
        self.assertEqual(chat_req["messages"][3]["content"], "# CallBrace")

    def test_loop_guard_respects_disable_and_different_arguments(self) -> None:
        from callbrace.proxy import _check_and_break_loop

        history = [
            {"role": "user", "content": "check cities"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Tokyo"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "22C"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "c2", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Tokyo"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "c2", "content": "22C"},
        ]
        # Different args -> must NOT trigger loop guard
        diff_resp = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "c3", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'}}
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }
        self.assertIsNone(_check_and_break_loop(history, diff_resp, loop_guard_max=3))
        self.assertEqual(len(diff_resp["choices"][0]["message"]["tool_calls"]), 1)

        # Disabled (loop_guard_max=0) -> must NOT trigger even on identical 3rd call
        same_resp = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "c3", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Tokyo"}'}}
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }
        self.assertIsNone(_check_and_break_loop(history, same_resp, loop_guard_max=0))
        self.assertEqual(len(same_resp["choices"][0]["message"]["tool_calls"]), 1)

    def test_think_firewall_multiple_blocks_and_clean_prose_after(self) -> None:
        from callbrace.response_repair import repair_chat_response

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
                },
            }
        ]
        resp = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": (
                            '<think>Maybe call <tool_call>{"name":"get_weather","arguments":{"city":"Fake"}}</tool_call></think>'
                            "<think>Actually no tool needed.</think>"
                            "Here is the direct answer without any tool call."
                        ),
                    },
                    "finish_reason": "stop",
                }
            ]
        }
        repaired, rules, errors = repair_chat_response(resp, tools)
        self.assertEqual(errors, [])
        self.assertFalse(repaired["choices"][0]["message"].get("tool_calls"))
        self.assertIn(
            "Here is the direct answer without any tool call.",
            repaired["choices"][0]["message"]["content"],
        )

class TestV220ChiefAIOfficerAuditFixes(unittest.IsolatedAsyncioTestCase):
    def test_reasoning_cache_isolates_call_0_across_sessions(self) -> None:
        from callbrace.proxy import _ReasoningCache

        cache = _ReasoningCache(maxsize=64)
        msgs_a = [{"role": "user", "content": "Session A secret prompt"}]
        resp_a = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "reasoning_content": "PRIVATE_REASONING_FROM_A",
                        "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "read", "arguments": "{}"}}],
                    }
                }
            ]
        }
        cache.remember_from_response(resp_a, msgs_a)

        turn2_b = [
            {"role": "user", "content": "Session B unrelated prompt"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "read", "arguments": "{}"}}]},
        ]
        self.assertFalse(cache.reinject_into_messages(turn2_b))
        self.assertNotIn("reasoning_content", turn2_b[1])

        turn2_a = [
            {"role": "user", "content": "Session A secret prompt"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "read", "arguments": "{}"}}]},
        ]
        self.assertTrue(cache.reinject_into_messages(turn2_a))
        self.assertEqual(turn2_a[1]["reasoning_content"], "PRIVATE_REASONING_FROM_A")

    def test_prefix_cache_tracker_multi_slot_avoids_concurrent_ping_pong(self) -> None:
        from callbrace.proxy import _PrefixCacheTracker

        tracker = _PrefixCacheTracker(max_slots=4)
        p_a = {"messages": [{"role": "system", "content": "Kilo Code"}], "tools": [{"type": "function", "function": {"name": "glob"}}]}
        p_b = {"messages": [{"role": "system", "content": "Open WebUI"}], "tools": [{"type": "function", "function": {"name": "time"}}]}

        self.assertEqual(tracker.check("ollama:gemma3:12b", p_a)[0], "cold")
        self.assertEqual(tracker.check("ollama:gemma3:12b", p_b)[0], "miss")
        self.assertEqual(tracker.check("ollama:gemma3:12b", p_a)[0], "hit")
        self.assertEqual(tracker.check("ollama:gemma3:12b", p_b)[0], "hit")

    def test_expanded_secret_redaction_and_trace_to_dict(self) -> None:
        from callbrace.traces import TraceEntry, redact_secrets

        sample = (
            "AIzaSyD1234567890abcdefghijklmnopqrstuvw "
            "AKIAIOSFODNN7EXAMPLE "
            "github_pat_11ABCDEF1234567890abcdef "
            "xoxb-1234567890-abcdef1234 "
            "postgres://admin:SuperSecretPass@db.local:5432/prod "
            "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c "
            "-----BEGIN RSA PRIVATE KEY-----\nMIIE...\n-----END RSA PRIVATE KEY-----"
        )
        scrubbed = redact_secrets(sample)
        for leak in ("AIzaSyD", "AKIAIOSFODNN7EXAMPLE", "github_pat_11ABCDEF", "xoxb-123456", "SuperSecretPass", "SflKxwRJSMe", "MIIE"):
            self.assertNotIn(leak, scrubbed)

        entry = TraceEntry(
            id="req-1", timestamp=1.0, time_str="00:00:00", model="m", upstream_model="m",
            backend="default", status_code=200, latency_ms=10.0, has_tools=True, stream=False,
            outcome="clean", raw_preview=sample, repaired_preview=sample,
        )
        d = entry.to_dict()
        self.assertNotIn("SuperSecretPass", d["raw_preview"])
        self.assertNotIn("AKIAIOSFODNN7EXAMPLE", d["repaired_preview"])

    def test_responses_sse_sequence_numbers_and_usage_details(self) -> None:
        from callbrace.responses_adapter import chat_response_to_responses, responses_to_sse_chunks

        resp = chat_response_to_responses(
            {
                "model": "qwen3:8b",
                "choices": [{"message": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 4},
            },
            req_model="qwen3:8b",
        )
        self.assertIsNone(resp["error"])
        self.assertIsNone(resp["incomplete_details"])
        self.assertEqual(resp["usage"]["input_tokens_details"]["cached_tokens"], 0)
        self.assertEqual(resp["usage"]["output_tokens_details"]["reasoning_tokens"], 0)

        seqs = []
        for chunk in responses_to_sse_chunks(resp):
            for line in chunk.decode("utf-8").splitlines():
                if line.startswith("data: "):
                    obj = json.loads(line[6:])
                    seqs.append(obj["sequence_number"])
        self.assertEqual(seqs, list(range(len(seqs))))

    def test_anthropic_is_error_disable_parallel_cache_control_and_signature_delta(self) -> None:
        from callbrace.anthropic_adapter import (
            anthropic_request_to_chat,
            anthropic_to_sse_chunks,
            chat_response_to_anthropic,
        )

        chat_req, _ = anthropic_request_to_chat(
            {
                "model": "qwen3:8b",
                "max_tokens": 256,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "tool_result", "tool_use_id": "t1", "is_error": True, "content": "ENOENT"}
                        ],
                    }
                ],
                "tools": [
                    {
                        "name": "read",
                        "input_schema": {"type": "object", "properties": {}, "cache_control": {"type": "ephemeral"}},
                    }
                ],
                "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
            }
        )
        self.assertFalse(chat_req["parallel_tool_calls"])
        self.assertTrue(chat_req["messages"][0]["content"].startswith("Error: ENOENT"))
        self.assertNotIn("cache_control", chat_req["tools"][0]["function"]["parameters"])

        anth = chat_response_to_anthropic(
            {
                "model": "qwen3:8b",
                "choices": [{"message": {"role": "assistant", "reasoning_content": "hmm", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
            req_model="qwen3:8b",
        )
        self.assertIn("cache_read_input_tokens", anth["usage"])
        sse = b"".join(anthropic_to_sse_chunks(anth)).decode("utf-8")
        self.assertIn('"type": "signature_delta"', sse)

    def test_loop_guard_handles_reordered_parallel_calls(self) -> None:
        from callbrace.proxy import _canonical_call_signature

        batch1 = [
            {"function": {"name": "a", "arguments": '{"x": 1}'}},
            {"function": {"name": "b", "arguments": '{"y": 2}'}},
        ]
        batch2 = [
            {"function": {"name": "b", "arguments": '{"y": 2}'}},
            {"function": {"name": "a", "arguments": '{"x": 1}'}},
        ]
        self.assertEqual(_canonical_call_signature(batch1), _canonical_call_signature(batch2))

    async def test_count_tokens_and_previous_response_id_rejection(self) -> None:
        from callbrace.config import ProxyConfig
        from callbrace.proxy import create_app

        def handler(req: httpx.Request) -> httpx.Response:
            return httpx.Response(500, json={"error": "upstream boom"})

        app = create_app(ProxyConfig(upstream_url="http://mock.local"), transport=httpx.MockTransport(handler))
        async with app.router.lifespan_context(app), httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
            r_ct = await client.post(
                "/v1/messages/count_tokens",
                headers={"Authorization": "Bearer sk-ant-test"},
                json={"model": "qwen3:8b", "messages": [{"role": "user", "content": "Hello world"}]},
            )
            self.assertEqual(r_ct.status_code, 200)
            self.assertGreater(r_ct.json()["input_tokens"], 0)
            self.assertIn("request-id", r_ct.headers)

            r_prev = await client.post(
                "/v1/responses",
                json={"model": "qwen3:8b", "previous_response_id": "resp_123", "input": "next"},
            )
            self.assertEqual(r_prev.status_code, 400)
            self.assertEqual(r_prev.json()["error"]["param"], "previous_response_id")

            r_err = await client.post(
                "/v1/messages",
                json={"model": "qwen3:8b", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(r_err.status_code, 500)
            self.assertEqual(r_err.json()["type"], "error")
            self.assertEqual(r_err.json()["error"]["type"], "api_error")

