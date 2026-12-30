"""End-to-end ASGI integration tests for CallBrace proxy and benchmark suite."""

from __future__ import annotations

import json
import unittest

import httpx

from callbrace.bench.cases import get_bench_cases
from callbrace.bench.runner import _parse_sse_to_completion, evaluate_response
from callbrace.config import ProxyConfig
from callbrace.proxy import create_app


class TestProxyIntegration(unittest.IsolatedAsyncioTestCase):
    async def test_schema_sanitization_and_streaming_bridge(self) -> None:
        seen_upstream_payloads: list[dict] = []

        async def mock_upstream(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            seen_upstream_payloads.append(body)
            # Simulate a strict llama-server that crashes if `type` is missing or `not: {}` exists
            props = body["tools"][0]["function"]["parameters"]["properties"]
            if "type" not in props["ip"] or "not" in props["ip"]:
                return httpx.Response(500, json={"error": {"message": "Unrecognized schema"}})
            # Simulate a model that leaks <tool_call> in content with trailing comma
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-mock",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": body["model"],
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": '<tool_call>{"name": "whois_ip", "arguments": {"ip": "8.8.8.8",}}</tool_call>',
                            },
                        }
                    ],
                },
            )

        app = create_app(
            ProxyConfig(upstream_url="http://mock.local", log_repairs=False),
            transport=httpx.MockTransport(mock_upstream),
        )

        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test.local"
            ) as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "qwen4-35b",
                        "stream": True,
                        "messages": [{"role": "user", "content": "whois 8.8.8.8"}],
                        "tools": [
                            {
                                "type": "function",
                                "function": {
                                    "name": "whois_ip",
                                    "parameters": {
                                        "type": "object",
                                        "properties": {"ip": {"title": "Ip", "not": {}}},
                                        "required": ["ip"],
                                    },
                                },
                            }
                        ],
                    },
                )
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.headers.get("x-callbrace-repaired"), "true")
                self.assertFalse(seen_upstream_payloads[0]["stream"])

                assembled = _parse_sse_to_completion(resp.text)
                ch = assembled["choices"][0]
                self.assertEqual(ch["finish_reason"], "tool_calls")
                tc = ch["message"]["tool_calls"][0]
                self.assertEqual(tc["function"]["name"], "whois_ip")
                self.assertEqual(json.loads(tc["function"]["arguments"]), {"ip": "8.8.8.8"})

                stats = (await client.get("/_callbrace/stats")).json()
                self.assertEqual(stats["total_requests"], 1)
                self.assertEqual(stats["repaired_requests"], 1)

    async def test_one_shot_self_healing_retry(self) -> None:
        calls = {"count": 0}

        async def mock_upstream(request: httpx.Request) -> httpx.Response:
            calls["count"] += 1
            body = json.loads(request.content.decode("utf-8"))
            if calls["count"] == 1:
                # Missing required `env` argument
                return httpx.Response(
                    200,
                    json={
                        "id": "c1",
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
                                            "id": "call_bad",
                                            "type": "function",
                                            "function": {
                                                "name": "deploy_service",
                                                "arguments": '{"service": "api"}',
                                            },
                                        }
                                    ],
                                },
                            }
                        ],
                    },
                )
            # Second call (retry): model fixes missing `env`
            return httpx.Response(
                200,
                json={
                    "id": "c2",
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
                                        "id": "call_good",
                                        "type": "function",
                                        "function": {
                                            "name": "deploy_service",
                                            "arguments": '{"service": "api", "env": "staging"}',
                                        },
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
                transport=httpx.ASGITransport(app=app), base_url="http://test.local"
            ) as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "mistral-5-nano",
                        "messages": [{"role": "user", "content": "deploy api to staging"}],
                        "tools": [
                            {
                                "type": "function",
                                "function": {
                                    "name": "deploy_service",
                                    "parameters": {
                                        "type": "object",
                                        "properties": {
                                            "service": {"type": "string"},
                                            "env": {"type": "string", "enum": ["dev", "staging", "prod"]},
                                        },
                                        "required": ["service", "env"],
                                    },
                                },
                            }
                        ],
                    },
                )
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(calls["count"], 2)
                self.assertIn("proxy_retry_recovered", resp.headers.get("x-callbrace-rules", ""))
                data = resp.json()
                args = json.loads(data["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
                self.assertEqual(args, {"service": "api", "env": "staging"})

    def test_bench_suite_integrity(self) -> None:
        cases = get_bench_cases()
        self.assertEqual(len(cases), 30)
        ids = [c.case_id for c in cases]
        self.assertEqual(len(ids), len(set(ids)))
        categories = {c.category for c in cases}
        self.assertEqual(
            categories,
            {
                "basic_agent",
                "nested_json",
                "mcp_quirky_schemas",
                "multi_turn_history",
                "multi_tool_select",
                "tricky_strings",
            },
        )
        # Verify negative case evaluation works cleanly
        neg = [c for c in cases if not c.expected_tools][0]
        ok, err = evaluate_response(
            neg,
            200,
            {"choices": [{"message": {"role": "assistant", "content": "400 is client error, 500 is server error."}}]},
        )
        self.assertTrue(ok, err)


    async def test_recovers_from_upstream_500_tool_parse_error(self) -> None:
        calls = {"count": 0}

        async def mock_upstream(request: httpx.Request) -> httpx.Response:
            calls["count"] += 1
            body = json.loads(request.content.decode("utf-8"))
            if calls["count"] == 1:
                # Exact Ollama HTTP 500 observed on gemma4:12b
                return httpx.Response(
                    500,
                    json={
                        "error": {
                            "message": """invalid arguments in call to tool "http_request": invalid character 'X' looking for beginning of object key string"""
                        }
                    },
                )
            return httpx.Response(
                200,
                json={
                    "id": "c-500-ok",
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
                                        "id": "call_http_1",
                                        "type": "function",
                                        "function": {
                                            "name": "http_request",
                                            "arguments": '{"method": "POST", "url": "https://api.local/v1/jobs", "headers": {"X-Env": "staging"}}',
                                        },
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
                transport=httpx.ASGITransport(app=app), base_url="http://test.local"
            ) as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "gemma4:12b",
                        "messages": [{"role": "user", "content": "POST to api.local"}],
                        "tools": [
                            {
                                "type": "function",
                                "function": {
                                    "name": "http_request",
                                    "parameters": {
                                        "type": "object",
                                        "properties": {
                                            "method": {"type": "string"},
                                            "url": {"type": "string"},
                                            "headers": {"type": "object", "properties": {}},
                                        },
                                        "required": ["method", "url"],
                                    },
                                },
                            }
                        ],
                    },
                )
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(calls["count"], 2)
                self.assertIn("proxy_upstream_500_prompt_fallback", resp.headers.get("x-callbrace-rules", ""))

    async def test_prompt_tools_fallback_on_400_does_not_support_tools(self) -> None:
        calls = {"count": 0}

        async def mock_upstream(request: httpx.Request) -> httpx.Response:
            calls["count"] += 1
            body = json.loads(request.content.decode("utf-8"))
            if "tools" in body:
                return httpx.Response(
                    400,
                    json={"error": {"message": "registry.ollama.ai/library/gemma3:12b does not support tools"}},
                )
            return httpx.Response(
                200,
                json={
                    "id": "c-gemma3",
                    "model": body["model"],
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": '<tool_call>{"name": "read_file", "arguments": {"path": "src/app.py"}}</tool_call>',
                            },
                        }
                    ],
                },
            )

        app = create_app(
            ProxyConfig(upstream_url="http://mock.local", log_repairs=False),
            transport=httpx.MockTransport(mock_upstream),
        )

        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test.local"
            ) as client:
                payload = {
                    "model": "custom-no-tools:7b",
                    "messages": [{"role": "user", "content": "Read src/app.py"}],
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "parameters": {
                                    "type": "object",
                                    "properties": {"path": {"type": "string"}},
                                    "required": ["path"],
                                },
                            },
                        }
                    ],
                }
                resp1 = await client.post("/v1/chat/completions", json=payload)
                self.assertEqual(resp1.status_code, 200)
                self.assertEqual(calls["count"], 2)
                self.assertIn("proxy_prompt_tools_fallback", resp1.headers.get("x-callbrace-rules", ""))
                tc = resp1.json()["choices"][0]["message"]["tool_calls"][0]
                self.assertEqual(tc["function"]["name"], "read_file")

                # Second request for same model should hit cache and take only 1 upstream call!
                resp2 = await client.post("/v1/chat/completions", json=payload)
                self.assertEqual(resp2.status_code, 200)
                self.assertEqual(calls["count"], 3)

if __name__ == "__main__":
    unittest.main()
