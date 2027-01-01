"""Unit tests for CallBrace v0.4.0 protocol repairs."""

from __future__ import annotations

import json
import unittest

import httpx

from callbrace.config import ProxyConfig
from callbrace.json_repair import repair_json_object
from callbrace.prompt_tools import should_default_prompt_tools
from callbrace.proxy import create_app
from callbrace.response_repair import repair_chat_response


class TestV04Repairs(unittest.TestCase):
    def test_escape_unescaped_inner_quotes(self) -> None:
        raw = '{"content": "msg = "hello world"", "overwrite": true, "path": "hello.py"}'
        parsed, rules = repair_json_object(raw)
        self.assertEqual(
            parsed, {"content": 'msg = "hello world"', "overwrite": True, "path": "hello.py"}
        )
        self.assertIn("args_escape_inner_quotes", rules)

    def test_unwrap_nested_parameters_inside_arguments(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "obsidian_get_note",
                    "parameters": {
                        "type": "object",
                        "required": ["title"],
                        "properties": {
                            "title": {"type": "string"},
                            "include_frontmatter": {"type": "boolean"},
                        },
                    },
                },
            }
        ]
        resp = {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "obsidian_get_note",
                                    "arguments": json.dumps(
                                        {
                                            "type": "obsidian_get_note",
                                            "parameters": {
                                                "include_frontmatter": False,
                                                "title": "Roadmap 2027",
                                            },
                                        }
                                    ),
                                },
                            }
                        ],
                    },
                }
            ]
        }
        repaired, rules, errs = repair_chat_response(resp, tools)
        self.assertEqual(errs, [])
        self.assertIn("resp_unwrap_nested_args", rules)
        args = json.loads(
            repaired["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
        )
        self.assertEqual(args, {"include_frontmatter": False, "title": "Roadmap 2027"})

    def test_strip_null_optional_param(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "run_shell",
                    "parameters": {
                        "type": "object",
                        "required": ["command"],
                        "properties": {
                            "command": {"type": "string"},
                            "timeout_sec": {"type": "integer"},
                        },
                    },
                },
            }
        ]
        resp = {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "run_shell",
                                    "arguments": '{"command": "ls", "timeout_sec": null}',
                                },
                            }
                        ],
                    },
                }
            ]
        }
        repaired, rules, errs = repair_chat_response(resp, tools)
        self.assertEqual(errs, [])
        self.assertIn("resp_strip_null_optional", rules)
        args = json.loads(
            repaired["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
        )
        self.assertEqual(args, {"command": "ls"})

    def test_detect_schema_echo_validation_error(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {
                        "type": "object",
                        "required": ["path"],
                        "properties": {"path": {"type": "string"}},
                    },
                },
            }
        ]
        resp = {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": '{"type": "object", "required": ["path"], "properties": {"path": {"type": "string"}}}',
                                },
                            }
                        ],
                    },
                }
            ]
        }
        _, _, errs = repair_chat_response(resp, tools)
        self.assertEqual(len(errs), 1)
        self.assertIn("JSON Schema definition", errs[0])

    def test_phi_token_bare_args_inference(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "parameters": {
                        "type": "object",
                        "required": ["path", "content"],
                        "properties": {
                            "path": {"type": "string"},
                            "content": {"type": "string"},
                            "overwrite": {"type": "boolean"},
                        },
                    },
                },
            }
        ]
        resp = {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": '<|tool_call|>{"status": "success", "path": "settings.json", "content": "{\\"a\\": 1}", "overwrite": true}',
                    },
                }
            ]
        }
        repaired, _, errs = repair_chat_response(resp, tools)
        self.assertEqual(errs, [])
        tc = repaired["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(tc["function"]["name"], "write_file")


    def test_fenced_bare_args_inference_skips_schema_echo(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "whois_ip_lookup",
                    "parameters": {
                        "type": "object",
                        "required": ["ip"],
                        "properties": {"ip": {"type": "string"}},
                    },
                },
            }
        ]
        resp = {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": 'Here is the call:\n```json\n{"ip": "8.8.8.8"}\n```',
                    },
                }
            ]
        }
        repaired, _, errs = repair_chat_response(resp, tools)
        self.assertEqual(errs, [])
        tc = repaired["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(tc["function"]["name"], "whois_ip_lookup")
        self.assertEqual(json.loads(tc["function"]["arguments"]), {"ip": "8.8.8.8"})

    def test_deepseek_r1_defaults_to_prompt_tools(self) -> None:
        self.assertTrue(should_default_prompt_tools("deepseek-r1:8b"))
        self.assertTrue(should_default_prompt_tools("deepseek-r1:14b"))
        self.assertTrue(should_default_prompt_tools("library/deepseek-r1:32b"))
        self.assertFalse(should_default_prompt_tools("qwen3:8b"))


class TestV04ProxyAsync(unittest.IsolatedAsyncioTestCase):
    async def test_proxy_http_500_falls_back_to_prompt_tools(self) -> None:
        seen_payloads: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            seen_payloads.append(body)
            if len(seen_payloads) == 1:
                return httpx.Response(
                    500,
                    json={
                        "error": {
                            "message": "invalid arguments in call to tool: invalid character 'X'"
                        }
                    },
                )
            self.assertNotIn("tools", body)
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": '<tool_call>{"name": "http_request", "arguments": {"method": "POST", "url": "https://api.local/v1/jobs", "headers": {"X-Env": "staging"}}}</tool_call>',
                            },
                        }
                    ],
                },
            )

        app = create_app(
            ProxyConfig(upstream_url="http://mock"), transport=httpx.MockTransport(handler)
        )
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
            ) as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "gemma4:12b",
                        "messages": [{"role": "user", "content": "POST to api"}],
                        "tools": [
                            {
                                "type": "function",
                                "function": {
                                    "name": "http_request",
                                    "parameters": {
                                        "type": "object",
                                        "required": ["method", "url"],
                                        "properties": {
                                            "method": {"type": "string"},
                                            "url": {"type": "string"},
                                            "headers": {"type": "object"},
                                        },
                                    },
                                },
                            }
                        ],
                    },
                )
        self.assertEqual(resp.status_code, 200)
        self.assertIn("proxy_upstream_500_prompt_fallback", resp.headers["x-callbrace-rules"])
        data = resp.json()
        self.assertEqual(
            data["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "http_request"
        )

    async def test_proxy_empty_response_retry_recovers(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            body = json.loads(request.content.decode("utf-8"))
            if calls == 1:
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "length",
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "reasoning": "thinking...",
                                },
                            }
                        ]
                    },
                )
            self.assertGreaterEqual(body["max_tokens"], 2048)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": '<tool_call>{"name": "ping", "arguments": {"host": "1.1.1.1"}}</tool_call>',
                            },
                        }
                    ]
                },
            )

        app = create_app(
            ProxyConfig(upstream_url="http://mock"), transport=httpx.MockTransport(handler)
        )
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
            ) as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "deepseek-r1:8b",
                        "max_tokens": 1024,
                        "messages": [{"role": "user", "content": "ping 1.1.1.1"}],
                        "tools": [
                            {
                                "type": "function",
                                "function": {
                                    "name": "ping",
                                    "parameters": {
                                        "type": "object",
                                        "required": ["host"],
                                        "properties": {"host": {"type": "string"}},
                                    },
                                },
                            }
                        ],
                    },
                )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(calls, 2)
        self.assertIn("proxy_empty_response_recovered", resp.headers["x-callbrace-rules"])
        self.assertEqual(
            resp.json()["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "ping"
        )
