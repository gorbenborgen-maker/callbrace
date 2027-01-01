"""Regression tests for CallBrace v2.1.0 features:
- tool_choice enforcement (none, required, specific function)
- Structured Outputs (response_format: json_object & json_schema) repair + retry
- Smart Stream Buffering (live prose passthrough vs buffered tool-call repair)
- init-config --detect & callbrace.toml hot-reload
- prompt_tokens tracking, context truncation warnings & sanitized trace export
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from callbrace.bench.runner import _parse_sse_to_completion
from callbrace.cli import _run_detect_backends
from callbrace.config import ProxyConfig, generate_detected_config_toml, load_config_from_toml
from callbrace.prompt_tools import convert_payload_to_prompt_tools, parse_tool_choice
from callbrace.proxy import create_app
from callbrace.structured_outputs import repair_structured_response, sanitize_response_format
from callbrace.traces import detect_context_warning, redact_secrets


class TestV210UnitFeatures(unittest.TestCase):
    def test_parse_tool_choice_and_prompt_injection(self) -> None:
        self.assertEqual(parse_tool_choice("none"), ("none", None))
        self.assertEqual(parse_tool_choice("required"), ("required", None))
        self.assertEqual(
            parse_tool_choice({"type": "function", "function": {"name": "get_weather"}}),
            ("function", "get_weather"),
        )

        base = {
            "model": "gemma3:12b",
            "messages": [{"role": "user", "content": "Weather in Paris?"}],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
                }
            ],
        }
        p_req = convert_payload_to_prompt_tools({**base, "tool_choice": "required"})
        self.assertIn("tool_choice=required", p_req["messages"][0]["content"])

        p_fn = convert_payload_to_prompt_tools(
            {**base, "tool_choice": {"type": "function", "function": {"name": "get_weather"}}}
        )
        self.assertIn('tool named "get_weather"', p_fn["messages"][0]["content"])

        p_none = convert_payload_to_prompt_tools({**base, "tool_choice": "none"})
        self.assertIn("Tool calling is DISABLED", p_none["messages"][0]["content"])

    def test_structured_outputs_sanitize_and_repair(self) -> None:
        rf = {
            "type": "json_schema",
            "json_schema": {
                "name": "person",
                "schema": {
                    "$defs": {"Role": {"type": "string", "enum": ["dev", "ops"]}},
                    "type": "object",
                    "properties": {
                        "name": {"not": {}},
                        "role": {"$ref": "#/$defs/Role"},
                    },
                    "required": ["name", "role"],
                },
            },
        }
        clean_rf, s_rules = sanitize_response_format(rf)
        self.assertTrue(any("inline_ref" in r for r in s_rules))
        self.assertEqual(clean_rf["json_schema"]["schema"]["properties"]["name"]["type"], "string")
        self.assertNotIn("not", clean_rf["json_schema"]["schema"]["properties"]["name"])

        broken_resp = {
            "id": "c-rf",
            "model": "qwen2.5:7b",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "<think>planning</think>\nHere is your JSON:\n```json\n{'name': 'Alex', 'role': 'dev',}\n```",
                    },
                }
            ],
        }
        repaired, r_rules, errs = repair_structured_response(broken_resp, clean_rf)
        self.assertEqual(errs, [])
        self.assertIn("structured_strip_think", r_rules)
        parsed = json.loads(repaired["choices"][0]["message"]["content"])
        self.assertEqual(parsed, {"name": "Alex", "role": "dev"})

    def test_secret_redaction_and_context_warning(self) -> None:
        raw = 'Authorization: Bearer super_secret_token_12345 and key sk-proj-abcdef1234567890'
        redacted = redact_secrets(raw)
        self.assertNotIn("super_secret_token_12345", redacted)
        self.assertNotIn("sk-proj-abcdef1234567890", redacted)
        self.assertIn("[REDACTED]", redacted)

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OLLAMA_CONTEXT_LENGTH", None)
            lim, warn = detect_context_warning(3600, "http://127.0.0.1:11434")
            self.assertEqual(lim, 4096)
            self.assertIsNotNone(warn)
            self.assertIn("OLLAMA_CONTEXT_LENGTH=32768", warn or "")

            lim2, warn2 = detect_context_warning(1200, "http://127.0.0.1:11434")
            self.assertEqual(lim2, 4096)
            self.assertIsNone(warn2)

    def test_generate_detected_config_toml(self) -> None:
        probes = [
            {"name": "ollama", "url": "http://127.0.0.1:11434", "online": True, "models": ["gemma3:12b"]},
            {"name": "llamacpp", "url": "http://127.0.0.1:8080", "online": False, "models": []},
            {"name": "lmstudio", "url": "http://127.0.0.1:1234", "online": True, "models": ["qwen2.5"]},
        ]
        toml_text = generate_detected_config_toml(probes)
        self.assertIn("[backends.ollama]", toml_text)
        self.assertIn("# [backends.llamacpp]", toml_text)
        self.assertIn("[backends.lmstudio]", toml_text)
        self.assertIn("smart_stream = true", toml_text)


class TestV210ProxyIntegration(unittest.IsolatedAsyncioTestCase):
    async def test_tool_choice_required_triggers_retry(self) -> None:
        calls = {"n": 0}

        async def mock_upstream(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            body = json.loads(request.content.decode("utf-8"))
            if calls["n"] == 1:
                return httpx.Response(
                    200,
                    json={
                        "id": "tc-1",
                        "model": body["model"],
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "stop",
                                "message": {"role": "assistant", "content": "Sure, I can check that."},
                            }
                        ],
                    },
                )
            return httpx.Response(
                200,
                json={
                    "id": "tc-2",
                    "model": body["model"],
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {"name": "get_time", "arguments": "{}"},
                                    }
                                ],
                            },
                        }
                    ],
                },
            )

        app = create_app(
            ProxyConfig(upstream_url="http://mock.local", max_retries=1, log_repairs=False),
            transport=httpx.MockTransport(mock_upstream),
        )
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
            ) as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "qwen3:8b",
                        "messages": [{"role": "user", "content": "What time is it?"}],
                        "tools": [
                            {
                                "type": "function",
                                "function": {"name": "get_time", "parameters": {"type": "object", "properties": {}}},
                            }
                        ],
                        "tool_choice": {"type": "function", "function": {"name": "get_time"}},
                    },
                )
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(calls["n"], 2)
                self.assertIn("proxy_retry_recovered", resp.headers.get("x-callbrace-rules", ""))
                data = resp.json()
                self.assertEqual(data["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "get_time")

    async def test_structured_outputs_proxy_retry(self) -> None:
        calls = {"n": 0}

        async def mock_upstream(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            body = json.loads(request.content.decode("utf-8"))
            if calls["n"] == 1:
                # Missing required `age` field
                content = '{"name": "Ada"}'
            else:
                content = '{"name": "Ada", "age": 36}'
            return httpx.Response(
                200,
                json={
                    "id": f"rf-{calls['n']}",
                    "model": body["model"],
                    "usage": {"prompt_tokens": 3700, "completion_tokens": 20},
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": content},
                        }
                    ],
                },
            )

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OLLAMA_CONTEXT_LENGTH", None)
            app = create_app(
                ProxyConfig(upstream_url="http://127.0.0.1:11434", max_retries=1, log_repairs=False),
                transport=httpx.MockTransport(mock_upstream),
            )
            async with app.router.lifespan_context(app):
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
                ) as client:
                    resp = await client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "qwen2.5:7b",
                            "messages": [{"role": "user", "content": "Return Ada profile"}],
                            "response_format": {
                                "type": "json_schema",
                                "json_schema": {
                                    "name": "profile",
                                    "schema": {
                                        "type": "object",
                                        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                                        "required": ["name", "age"],
                                    },
                                },
                            },
                        },
                    )
                    self.assertEqual(resp.status_code, 200)
                    self.assertEqual(calls["n"], 2)
                    self.assertEqual(resp.headers.get("x-callbrace-context-warning"), "true")
                    self.assertIn("proxy_structured_retry_recovered", resp.headers.get("x-callbrace-rules", ""))
                    self.assertEqual(json.loads(resp.json()["choices"][0]["message"]["content"]), {"name": "Ada", "age": 36})

                    # Verify trace export endpoint & redaction
                    traces = (await client.get("/_callbrace/traces")).json()["traces"]
                    tid = traces[0]["id"]
                    exported = (await client.get(f"/_callbrace/traces/{tid}/export")).json()
                    self.assertEqual(exported["prompt_tokens"], 3700)
                    self.assertIn("Context truncation risk", exported["context_warning"])

    async def test_smart_stream_prose_passthrough_and_tool_repair(self) -> None:
        async def mock_sse_upstream(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            user_text = body["messages"][-1]["content"]
            if "prose" in user_text:
                chunks = [
                    "Hello! Here is a clear and detailed plain-text explanation ",
                    "that does not need any tools at all, streamed live to the user.",
                ]
            else:
                chunks = [
                    '<tool_call>{"name": "list_dir", ',
                    '"arguments": {"path": ".",}}</tool_call>',
                ]
            sse_lines = []
            for idx, part in enumerate(chunks):
                ev = {
                    "id": "chatcmpl-sse",
                    "object": "chat.completion.chunk",
                    "created": 1700000000,
                    "model": body["model"],
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": part}, "finish_reason": None}],
                }
                sse_lines.append(f"data: {json.dumps(ev)}\n\n")
            sse_lines.append("data: [DONE]\n\n")
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content="".join(sse_lines).encode("utf-8"),
            )

        app = create_app(
            ProxyConfig(upstream_url="http://mock.local", smart_stream=True, log_repairs=False),
            transport=httpx.MockTransport(mock_sse_upstream),
        )
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "list_dir",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
                },
            }
        ]
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
            ) as client:
                # 1. Plain prose streams live
                r1 = await client.post(
                    "/v1/chat/completions",
                    json={"model": "qwen3:8b", "stream": True, "messages": [{"role": "user", "content": "prose answer"}], "tools": tools},
                )
                self.assertEqual(r1.status_code, 200)
                self.assertIn("proxy_smart_stream_passthrough", r1.headers.get("x-callbrace-rules", ""))
                self.assertIn("streamed live to the user", r1.text)

                # 2. Tool call gets buffered, repaired, and emitted as valid OpenAI tool_calls SSE
                r2 = await client.post(
                    "/v1/chat/completions",
                    json={"model": "qwen3:8b", "stream": True, "messages": [{"role": "user", "content": "list files"}], "tools": tools},
                )
                self.assertEqual(r2.status_code, 200)
                self.assertIn("proxy_smart_stream_buffered", r2.headers.get("x-callbrace-rules", ""))
                assembled = _parse_sse_to_completion(r2.text)
                tc = assembled["choices"][0]["message"]["tool_calls"][0]
                self.assertEqual(tc["function"]["name"], "list_dir")
                self.assertEqual(json.loads(tc["function"]["arguments"]), {"path": "."})

    async def test_hot_reload_toml_and_inspector_export_buttons(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "callbrace.toml"
            cfg_file.write_text(
                '[server]\nupstream = "http://127.0.0.1:11434"\n[backends.ollama]\nurl = "http://127.0.0.1:11434"\n',
                encoding="utf-8",
            )
            cfg = load_config_from_toml(cfg_file)
            app = create_app(cfg)
            async with app.router.lifespan_context(app):
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
                ) as client:
                    routes1 = (await client.get("/_callbrace/routes")).json()
                    self.assertIn("ollama", routes1["backends"])
                    self.assertNotIn("vllm", routes1["backends"])

                    # Update file with a new backend and newer mtime
                    # os.utime below guarantees strictly newer mtime
                    cfg_file.write_text(
                        '[server]\nupstream = "http://127.0.0.1:11434"\n'
                        '[backends.ollama]\nurl = "http://127.0.0.1:11434"\n'
                        '[backends.vllm]\nurl = "http://127.0.0.1:8000"\n',
                        encoding="utf-8",
                    )
                    os.utime(cfg_file, (time.time() + 2, time.time() + 2))
                    routes2 = (await client.get("/_callbrace/routes")).json()
                    self.assertIn("vllm", routes2["backends"])

                    # Verify broken TOML does not crash hot-reload
                    cfg_file.write_text("[server\nbroken = !!!", encoding="utf-8")
                    os.utime(cfg_file, (time.time() + 4, time.time() + 4))
                    with self.assertLogs("callbrace", level="WARNING"):
                        routes3 = (await client.get("/_callbrace/routes")).json()
                    self.assertIn("vllm", routes3["backends"])

                    # Verify Inspector UI includes Export buttons
                    ui_html = (await client.get("/_callbrace/ui")).text
                    self.assertIn("Copy Sanitized Trace", ui_html)
                    self.assertIn("Download JSON", ui_html)

    async def test_detect_backends_helper(self) -> None:
        async def ok_mock(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"data": [{"id": "gemma3:12b"}]})

        async def fail_mock(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused")

        with contextlib.redirect_stdout(io.StringIO()):
            probes = await _run_detect_backends(
                transports={
                    "ollama": httpx.MockTransport(ok_mock),
                    "llamacpp": httpx.MockTransport(fail_mock),
                    "lmstudio": httpx.MockTransport(fail_mock),
                    "vllm": httpx.MockTransport(fail_mock),
                }
            )
        by_name = {p["name"]: p for p in probes}
        self.assertTrue(by_name["ollama"]["online"])
        self.assertFalse(by_name["llamacpp"]["online"])


if __name__ == "__main__":
    unittest.main()
