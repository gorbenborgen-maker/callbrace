"""Test suite for CallBrace v2.4.1 Zero-Surprise Safe Defaults."""

from __future__ import annotations

import asyncio
import json
import unittest

import httpx

from callbrace import __version__
from callbrace.config import BackendTarget, ProxyConfig, generate_preset_config_toml
from callbrace.json_repair import repair_json_object
from callbrace.proxy import _check_and_break_loop, create_app
from callbrace.response_repair import repair_chat_response


def _tool_def(name: str, props: dict | None = None) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"Run {name}",
            "parameters": {
                "type": "object",
                "properties": props or {"x": {"type": "string"}},
            },
        },
    }


class TestV241ZeroRiskDefaults(unittest.TestCase):
    def test_version_and_safe_config_defaults(self):
        self.assertTrue(__version__.startswith("2.4."))
        cfg = ProxyConfig()
        self.assertFalse(cfg.fuzzy_tool_names)
        self.assertFalse(cfg.extract_bare_json)
        self.assertFalse(cfg.fallback_on_tool_turns)
        self.assertFalse(cfg.auto_prompt_tools_by_name)
        self.assertEqual(cfg.loop_guard_max, 5)
        self.assertTrue(cfg.coerce_types)

        # Presets no longer configure active local-to-local single-GPU fallback
        preset = generate_preset_config_toml("claude-code")
        self.assertNotIn('\nfallback = ["ollama/', preset)

    def test_truncated_json_is_never_fabricated(self):
        parsed, rules = repair_json_object('{"file_path": "a.py", "content": "half written')
        self.assertIsNone(parsed)
        self.assertNotIn("args_close_truncated_json", rules)

    def test_coerce_types_preserves_leading_zero_strings(self):
        tools = [
            _tool_def(
                "lookup",
                {
                    "zip_code": {"type": "integer"},
                    "limit": {"type": "integer"},
                    "zero": {"type": "integer"},
                },
            )
        ]
        resp = {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "lookup",
                                    "arguments": '{"zip_code": "01234", "limit": "42", "zero": "0"}',
                                },
                            }
                        ],
                    },
                }
            ]
        }
        out, _, _ = repair_chat_response(resp, tools)
        args = json.loads(out["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
        # Leading-zero string MUST stay untouched ("01234"), while normal ints ("42", "0") still coerce safely
        self.assertEqual(args["zip_code"], "01234")
        self.assertEqual(args["limit"], 42)
        self.assertEqual(args["zero"], 0)

    def test_fuzzy_tool_names_safe_normalization_and_mutating_block(self):
        tools = [_tool_def("read_file"), _tool_def("write_file"), _tool_def("delete_user")]

        # 1. Deterministic normalization works even with default fuzzy_tool_names=False
        resp_norm = {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "functions.ReadFile", "arguments": '{"x": "a"}'},
                            }
                        ],
                    },
                }
            ]
        }
        out_norm, _, _ = repair_chat_response(resp_norm, tools)
        self.assertEqual(out_norm["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "read_file")

        # 2. Even when fuzzy_tool_names=True, non-mutating typo NEVER maps to a mutating tool
        resp_danger = {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "c2",
                                "type": "function",
                                "function": {"name": "delte_user", "arguments": '{"x": "1"}'},
                            }
                        ],
                    },
                }
            ]
        }
        out_danger, _, _ = repair_chat_response(resp_danger, tools, fuzzy_tool_names=True)
        # "delte_user" does not contain a mutating token -> blocked from mapping onto "delete_user"
        self.assertEqual(out_danger["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "delte_user")

    def test_bare_json_in_prose_ignored_by_default_while_tags_extract(self):
        tools = [_tool_def("bash", {"cmd": {"type": "string"}})]
        prose_resp = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": 'Here is an example: {"name": "bash", "arguments": {"cmd": "rm -rf /tmp/x"}}',
                    },
                }
            ]
        }
        out_prose, _, _ = repair_chat_response(prose_resp, tools)
        self.assertNotIn("tool_calls", out_prose["choices"][0]["message"])

        tag_resp = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": '<tool_call>{"name": "bash", "arguments": {"cmd": "ls"}}</tool_call>',
                    },
                }
            ]
        }
        out_tag, _, _ = repair_chat_response(tag_resp, tools)
        self.assertEqual(len(out_tag["choices"][0]["message"]["tool_calls"]), 1)

    def test_loop_guard_allows_polling_with_changing_results_and_blocks_stuck_loops(self):
        tc = [{"id": "c1", "type": "function", "function": {"name": "check_build", "arguments": '{"id": 42}'}}]
        # 1. Polling: tool_result changes on each turn -> NOT a loop
        polling_msgs = [
            {"role": "assistant", "tool_calls": tc},
            {"role": "tool", "tool_call_id": "c1", "content": "status: queued"},
            {"role": "assistant", "tool_calls": tc},
            {"role": "tool", "tool_call_id": "c1", "content": "status: running (50%)"},
            {"role": "assistant", "tool_calls": tc},
            {"role": "tool", "tool_call_id": "c1", "content": "status: running (90%)"},
        ]
        resp = {"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": tc}}]}
        self.assertIsNone(_check_and_break_loop(polling_msgs, resp, loop_guard_max=3))

        # 2. Stuck loop: identical tool_result every time -> halted cleanly
        stuck_msgs = [
            {"role": "assistant", "tool_calls": tc},
            {"role": "tool", "tool_call_id": "c1", "content": "error: same"},
            {"role": "assistant", "tool_calls": tc},
            {"role": "tool", "tool_call_id": "c1", "content": "error: same"},
        ]
        resp2 = {"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": tc}}]}
        warn = _check_and_break_loop(stuck_msgs, resp2, loop_guard_max=3)
        self.assertIsNotNone(warn)
        self.assertEqual(resp2["choices"][0]["finish_reason"], "stop")

    def test_fallback_blocked_mid_tool_chain_and_cloud_preserves_strict_no_hidden_retry(self):
        async def _run():
            seen_requests: list[dict] = []

            def _primary_handler(request: httpx.Request) -> httpx.Response:
                body = json.loads(request.content.decode("utf-8"))
                seen_requests.append(body)
                if body.get("model") == "fail-model":
                    return httpx.Response(503, json={"error": {"message": "OOM"}})
                # Return invalid args on cloud to verify NO hidden paid retry happens
                return httpx.Response(
                    200,
                    json={
                        "id": "cmpl-cloud",
                        "object": "chat.completion",
                        "model": body.get("model"),
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "tool_calls",
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": "c1",
                                            "type": "function",
                                            "function": {"name": "read_file", "arguments": "{}"},
                                        }
                                    ],
                                },
                            }
                        ],
                    },
                )

            def _fallback_handler(request: httpx.Request) -> httpx.Response:
                return httpx.Response(
                    200,
                    json={
                        "id": "cmpl-fb",
                        "object": "chat.completion",
                        "model": "fb-model",
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "stop",
                                "message": {"role": "assistant", "content": "from fallback"},
                            }
                        ],
                    },
                )

            cfg = ProxyConfig(
                upstream_url="http://127.0.0.1:11434",
                fallback=["backup/fb-model"],
                fallback_on_tool_turns=False,
                backends={
                    "backup": BackendTarget(name="backup", url="http://127.0.0.1:11435", profile="ollama"),
                    "openai": BackendTarget(name="openai", url="http://127.0.0.1:11436", profile="cloud"),
                },
            )
            app = create_app(cfg)
            c_def = httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(_primary_handler))
            c_fb = httpx.AsyncClient(base_url="http://127.0.0.1:11435", transport=httpx.MockTransport(_fallback_handler))
            c_cl = httpx.AsyncClient(base_url="http://127.0.0.1:11436", transport=httpx.MockTransport(_primary_handler))
            transport = httpx.ASGITransport(app=app)
            try:
                async with app.router.lifespan_context(app), httpx.AsyncClient(
                    transport=transport, base_url="http://127.0.0.1:8787"
                ) as client:
                    orig = dict(app.state.clients)
                    app.state.clients["default"] = c_def
                    app.state.clients["backup"] = c_fb
                    app.state.clients["openai"] = c_cl
                    try:
                        # 1. Mid-tool-chain 503 MUST NOT silently swap models
                        r_mid = await client.post(
                            "/v1/chat/completions",
                            json={
                                "model": "fail-model",
                                "messages": [
                                    {"role": "user", "content": "edit file"},
                                    {
                                        "role": "assistant",
                                        "tool_calls": [
                                            {"id": "c0", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
                                        ],
                                    },
                                    {"role": "tool", "tool_call_id": "c0", "content": "contents"},
                                ],
                                "tools": [_tool_def("read_file")],
                            },
                        )
                        self.assertEqual(r_mid.status_code, 503)

                        # 2. Turn-1 (no tool history) 503 MAY fallback and MUST emit X-CallBrace-Fallback-From
                        r_t1 = await client.post(
                            "/v1/chat/completions",
                            json={
                                "model": "fail-model",
                                "messages": [{"role": "user", "content": "hello"}],
                                "tools": [_tool_def("read_file")],
                            },
                        )
                        self.assertEqual(r_t1.status_code, 200)
                        self.assertIn("X-CallBrace-Fallback-From", r_t1.headers)

                        # 3. Cloud backend preserves strict: true and makes ZERO hidden retries
                        seen_requests.clear()
                        strict_tool = _tool_def("read_file", {"path": {"type": "string"}})
                        strict_tool["function"]["strict"] = True
                        strict_tool["function"]["parameters"]["required"] = ["path"]
                        r_cloud = await client.post(
                            "/v1/chat/completions",
                            json={
                                "model": "openai/gpt-4o",
                                "messages": [{"role": "user", "content": "read"}],
                                "tools": [strict_tool],
                            },
                        )
                        self.assertEqual(r_cloud.status_code, 200)
                        self.assertEqual(len(seen_requests), 1)
                        self.assertTrue(seen_requests[0]["tools"][0]["function"].get("strict"))
                    finally:
                        app.state.clients.update(orig)
            finally:
                await c_def.aclose()
                await c_fb.aclose()
                await c_cl.aclose()

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
