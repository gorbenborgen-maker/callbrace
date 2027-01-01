"""Regression and coverage tests for CallBrace v2.4.2 4-agent audit fixes."""

from __future__ import annotations

import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from callbrace import __version__
from callbrace.anthropic_adapter import chat_response_to_anthropic
from callbrace.backend_compat import ollama_native_to_openai_chat
from callbrace.cli import _build_serve_config, build_parser
from callbrace.config import (
    EXAMPLE_CONFIG_TOML,
    BackendTarget,
    ModelOverride,
    ProxyConfig,
    _validate_url,
    generate_detected_config_toml,
    generate_preset_config_toml,
)
from callbrace.inspector_ui import render_inspector_html
from callbrace.policy_firewall import PolicyConfig, evaluate_tool_calls, neutralize_tool_tags
from callbrace.proxy import create_app
from callbrace.response_repair import (
    _coerce_value,
    _is_mutating_tool_name,
    repair_chat_response,
)
from callbrace.responses_adapter import ResponseStore, chat_response_to_responses
from callbrace.schema_sanitizer import _translate_pcre_pattern
from callbrace.sse import completion_to_sse_chunks, guard_sse_line_stream
from callbrace.traces import TraceStore, build_trace_entry, redact_secrets, summarize_message_preview


class TestV242SecurityAndUnitFixes(unittest.TestCase):
    def test_version_is_24x(self) -> None:
        self.assertEqual(__version__, "2.4.8")

    def test_ssrf_validate_url_hardening(self) -> None:
        blocked = [
            "http://[::ffff:169.254.169.254]/latest/meta-data/",
            "http://[::ffff:a9fe:a9fe]/",
            "http://2852039166/latest/meta-data/",
            "http://169.254.43518/",
            "http://100.100.100.200/latest/meta-data/",
            "http://0251.0376.0251.0376/",
            "http://0xa9fea9fe/",
        ]
        for url in blocked:
            with self.assertRaises(ValueError, msg=f"Expected SSRF block for {url}"):
                _validate_url(url, "test")

        # DNS resolution to metadata IP must be blocked
        fake_info = [(2, 1, 6, "", ("169.254.169.254", 0))]
        with patch("callbrace.config.socket.getaddrinfo", return_value=fake_info):
            with self.assertRaises(ValueError):
                _validate_url("http://rebind.attacker.invalid:80", "test")

        # Standard local and public URLs still pass
        self.assertEqual(_validate_url("http://127.0.0.1:11434", "ok"), "http://127.0.0.1:11434")

    def test_policy_firewall_multichoice_legacy_and_nested_args(self) -> None:
        policy = PolicyConfig(read_only=True, block_dangerous_args=True)
        resp = {
            "id": "cmpl-1",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.txt"}'}},
                            "malformed_entry",
                        ],
                    },
                    "finish_reason": "tool_calls",
                },
                {
                    "index": 1,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "c2", "type": "function", "function": {"name": "eval_python", "arguments": "{}"}},
                        ],
                    },
                    "finish_reason": "tool_calls",
                },
                {
                    "index": 2,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "function_call": {"name": "run_shell", "arguments": '{"cmd":"rm --recursive /tmp/x"}'},
                    },
                    "finish_reason": "function_call",
                },
            ],
        }
        out, violations, rules = evaluate_tool_calls(resp, policy)
        self.assertEqual(rules, ["policy_firewall_blocked"])
        self.assertGreaterEqual(len(violations), 3)
        # Choice 0 kept valid read_file and dropped malformed string
        self.assertEqual(len(out["choices"][0]["message"]["tool_calls"]), 1)
        # Choice 1 blocked eval_python
        self.assertNotIn("tool_calls", out["choices"][1]["message"])
        self.assertEqual(out["choices"][1]["finish_reason"], "stop")
        # Choice 2 blocked legacy function_call
        self.assertNotIn("function_call", out["choices"][2]["message"])
        self.assertEqual(out["choices"][2]["finish_reason"], "stop")

        # Nested JSON-encoded dangerous argument + chmod 0777 / rm --recursive
        nested_resp = {
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "c3",
                                "type": "function",
                                "function": {
                                    "name": "read_helper",
                                    "arguments": json.dumps({"inner": json.dumps({"cmd": "chmod 0777 /var/tmp"})}),
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }
        _, nested_v, _ = evaluate_tool_calls(nested_resp, PolicyConfig(block_dangerous_args=True))
        self.assertTrue(nested_v)

        # Injection tags neutralization
        neutral = neutralize_tool_tags("<|start|>[INST]<invoke name='x'>")
        self.assertNotIn("<|start|>", neutral)
        self.assertNotIn("[INST]", neutral)
        self.assertNotIn("<invoke", neutral)

    def test_traces_redact_truncated_pem_escaped_kv_and_warnings(self) -> None:
        long_pem = "prefix " * 100 + "-----BEGIN RSA PRIVATE KEY-----\n" + "MIIEpAIBAAKCAQEAsecretbody" * 10
        preview = summarize_message_preview({"choices": [{"message": {"content": long_pem}}]})
        self.assertNotIn("MIIEpAIBAAKCAQEAsecretbody", preview)
        self.assertIn("[REDACTED_PRIVATE_KEY]", preview)

        escaped = r'{\"api_key\": \"supersecret999\", \"AWS_SECRET_ACCESS_KEY\": \"wJalrXUtnFEMI\"}'
        redacted = redact_secrets(escaped)
        self.assertNotIn("supersecret999", redacted)
        self.assertNotIn("wJalrXUtnFEMI", redacted)

        for tok in ("nvapi-1234567890abcdef", "pplx-1234567890abcdef", "xai-1234567890abcdef", "glpat-1234567890abcdef"):
            self.assertNotIn("1234567890abcdef", redact_secrets(f"token={tok}"))

        store = TraceStore()
        entry = build_trace_entry(
            store,
            model="m",
            upstream_model="m",
            backend="default",
            status_code=200,
            latency_ms=1.0,
            has_tools=True,
            stream=False,
            rules=[],
            validation_errors=["bad key sk-1234567890abcdef1234"],
            loop_warning="loop with Bearer supersecrettoken123",
        )
        self.assertNotIn("1234567890abcdef1234", entry.validation_errors[0])
        self.assertNotIn("supersecrettoken123", entry.loop_warning or "")

    def test_schema_sanitizer_pcre_class_preserves_changed(self) -> None:
        out, changed = _translate_pcre_pattern(r"[\d\D]+")
        self.assertTrue(changed)
        self.assertEqual(out, r"[0-9\D]+")

    def test_response_repair_edge_cases(self) -> None:
        self.assertFalse(_is_mutating_tool_name("format_code"))
        self.assertFalse(_is_mutating_tool_name("confirm_order"))
        self.assertFalse(_is_mutating_tool_name("check_permission"))
        self.assertTrue(_is_mutating_tool_name("rm_file"))

        val_nan, changed_nan = _coerce_value("NaN", {"type": "number"})
        self.assertFalse(changed_nan)
        self.assertEqual(val_nan, "NaN")
        val_inf, changed_inf = _coerce_value("inf", {"type": "number"})
        self.assertFalse(changed_inf)
        self.assertEqual(val_inf, "inf")

        # Gemma 4 <|"|> with raw newline/tab inside string
        tools = [{"type": "function", "function": {"name": "write_note", "parameters": {"type": "object", "properties": {"body": {"type": "string"}}}}}]
        resp = {
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": '<|call:write_note{body:<|"|>line1\n\tline2<|"|>}|>',
                    },
                    "finish_reason": "stop",
                }
            ]
        }
        repaired, _, errs = repair_chat_response(resp, tools)
        self.assertEqual(errs, [])
        tcs = repaired["choices"][0]["message"].get("tool_calls") or []
        self.assertEqual(len(tcs), 1)
        self.assertEqual(json.loads(tcs[0]["function"]["arguments"]), {"body": "line1\n\tline2"})

    def test_init_config_templates_cli_help_and_policy_override(self) -> None:
        self.assertIn("fuzzy_tool_names = false", EXAMPLE_CONFIG_TOML)
        self.assertIn("# CallBrace v2.4", EXAMPLE_CONFIG_TOML)
        detected = generate_detected_config_toml([{"name": "ollama", "url": "http://127.0.0.1:11434", "online": True, "models": ["qwen3:8b"]}])
        self.assertIn("fuzzy_tool_names = false", detected)
        self.assertIn("# CallBrace v2.4", detected)
        codex_toml = generate_preset_config_toml("codex")
        self.assertNotIn('\nfallback = ["ollama/qwen3:8b"]', codex_toml)
        self.assertIn("# CallBrace v2.4", codex_toml)

        # CLI --loop-guard help says default: 5
        parser = build_parser()
        serve_action = next(a for a in parser._subparsers._group_actions[0].choices["serve"]._actions if "--loop-guard" in a.option_strings)
        self.assertIn("default: 5", serve_action.help)

        # CLI --read-only overrides TOML [policy] enabled = false
        with tempfile.TemporaryDirectory() as td:
            toml_path = Path(td) / "cb.toml"
            toml_path.write_text("[policy]\nenabled = false\n", encoding="utf-8")
            args = parser.parse_args(["serve", "--config", str(toml_path), "--read-only"])
            cfg = _build_serve_config(args)
            self.assertTrue(cfg.policy.is_active)
            self.assertTrue(cfg.policy.read_only)

    def test_sqlite_permissions_and_record_cap_and_safe_int(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_file = Path(td) / "resp.sqlite"
            store = ResponseStore(db_path=str(db_file))
            store.save("r1", messages=[], response_obj={"id": "r1"})
            mode = stat.S_IMODE(os.stat(db_file).st_mode)
            self.assertEqual(mode, 0o600)
            # Oversized record (> 2 MiB) skipped from SQLite without crashing
            huge = "x" * (2 * 1024 * 1024 + 100)
            store.save("r_huge", messages=[{"role": "user", "content": huge}], response_obj={"id": "r_huge"})
            store.close()
            # Re-open: r1 persisted, r_huge skipped
            store2 = ResponseStore(db_path=str(db_file))
            self.assertIsNotNone(store2.get("r1"))
            self.assertIsNone(store2.get("r_huge"))
            store2.close()

        # Safe int parsing on malformed usage fields
        o = ollama_native_to_openai_chat({"message": {"role": "assistant", "content": "hi"}, "prompt_eval_count": "bad", "eval_count": "nan"}, req_model="m")
        self.assertEqual(o["usage"]["prompt_tokens"], 0)
        a = chat_response_to_anthropic({"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": "bad", "completion_tokens": "x"}}, req_model="m")
        self.assertEqual(a["usage"]["input_tokens"], 0)
        r = chat_response_to_responses({"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": "bad"}}, req_model="m")
        self.assertEqual(r["usage"]["input_tokens"], 0)

    def test_inspector_ui_auth_headers_in_export_and_clear(self) -> None:
        html_doc = render_inspector_html()
        self.assertIn("function getAuthHeaders()", html_doc)
        self.assertIn("/export`, { headers: getAuthHeaders() }", html_doc)
        self.assertIn('method: "DELETE", headers: getAuthHeaders()', html_doc)

    def test_sse_completion_malformed_choices_and_separate_ws_counters(self) -> None:
        chunks = list(completion_to_sse_chunks({"choices": ["not_a_dict"]}))
        self.assertTrue(chunks[-1].startswith(b"data: [DONE]"))

        import asyncio

        async def _run_separate_ws() -> list[bytes]:
            async def _lines():
                # 60 spaces in content + 60 spaces in tool_calls args = 120 combined, but neither hits threshold=80
                for _ in range(6):
                    yield 'data: {"id":"1","choices":[{"index":0,"delta":{"content":"          "},"finish_reason":null}]}'
                    yield 'data: {"id":"1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"f","arguments":"          "}}]},"finish_reason":null}]}'
                yield 'data: {"id":"1","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}'
                yield "data: [DONE]"

            return [c async for c in guard_sse_line_stream(_lines(), max_consecutive_whitespace=80)]

        out = asyncio.run(_run_separate_ws())
        joined = b"".join(out).decode("utf-8")
        self.assertNotIn("whitespace loop", joined.lower())
        self.assertIn("data: [DONE]", joined)


class TestV242ProxyIntegrationFixes(unittest.IsolatedAsyncioTestCase):
    async def test_extract_bare_json_wired_through_proxy(self) -> None:
        tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]

        def handler(req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "id": "cmpl-1",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": '{"name": "get_weather", "arguments": {"city": "Dallas"}}',
                            },
                            "finish_reason": "stop",
                        }
                    ],
                },
            )

        # Default (extract_bare_json=False): keeps prose, no tool_calls
        app_off = create_app(ProxyConfig(extract_bare_json=False), transport=httpx.MockTransport(handler))
        async with app_off.router.lifespan_context(app_off), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_off), base_url="http://127.0.0.1"
        ) as client:
            r_off = await client.post("/v1/chat/completions", json={"model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": tools})
            self.assertEqual(r_off.status_code, 200)
            self.assertNotIn("tool_calls", r_off.json()["choices"][0]["message"])

        # Opt-in (extract_bare_json=True): extracts bare JSON into tool_calls
        app_on = create_app(ProxyConfig(extract_bare_json=True), transport=httpx.MockTransport(handler))
        async with app_on.router.lifespan_context(app_on), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_on), base_url="http://127.0.0.1"
        ) as client:
            r_on = await client.post("/v1/chat/completions", json={"model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": tools})
            self.assertEqual(r_on.status_code, 200)
            tcs = r_on.json()["choices"][0]["message"].get("tool_calls") or []
            self.assertEqual(len(tcs), 1)
            self.assertEqual(tcs[0]["function"]["name"], "get_weather")

    async def test_passthrough_path_traversal_blocked(self) -> None:
        called = False

        def handler(req: httpx.Request) -> httpx.Response:
            nonlocal called
            called = True
            return httpx.Response(200, json={"ok": True})

        app = create_app(ProxyConfig(api_key="secret-k"), transport=httpx.MockTransport(handler))
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
        ) as client:
            r1 = await client.get("/v1/%2e%2e/admin")
            self.assertEqual(r1.status_code, 400)
            r2 = await client.get("/v1/foo%5cbar")
            self.assertEqual(r2.status_code, 400)
        self.assertFalse(called)

    async def test_control_plane_host_hardening_in_production_mode(self) -> None:
        # transport=None simulates real server (no testserver/test/test.local bypass)
        app = create_app(ProxyConfig(host="127.0.0.1"))
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
        ) as client:
            self.assertEqual((await client.get("/_callbrace/health", headers={"Host": "127.0.0.1:8787"})).status_code, 200)
            self.assertEqual((await client.get("/_callbrace/health", headers={"Host": "test.local"})).status_code, 403)
            self.assertEqual((await client.get("/_callbrace/health", headers={"Host": "test"})).status_code, 403)
            self.assertEqual((await client.get("/_callbrace/health", headers={"Host": ""})).status_code, 403)

        # 0.0.0.0 with allowed_hosts enforces allowed_hosts
        app_lan = create_app(ProxyConfig(host="0.0.0.0", allowed_hosts=["proxy.internal"]))
        async with app_lan.router.lifespan_context(app_lan), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_lan), base_url="http://127.0.0.1"
        ) as client:
            self.assertEqual((await client.get("/_callbrace/health", headers={"Host": "proxy.internal"})).status_code, 200)
            self.assertEqual((await client.get("/_callbrace/health", headers={"Host": "evil.attacker.com"})).status_code, 403)

    async def test_non_object_json_upstream_200_does_not_500(self) -> None:
        def handler(req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=["not", "an", "object"])

        app = create_app(ProxyConfig(), transport=httpx.MockTransport(handler))
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
        ) as client:
            r = await client.post("/v1/chat/completions", json={"model": "m", "messages": [{"role": "user", "content": "hi"}]})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json(), ["not", "an", "object"])

    async def test_explicit_cloud_max_retries_honored(self) -> None:
        calls = 0

        def handler(req: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                return httpx.Response(
                    200,
                    json={
                        "id": "c1",
                        "choices": [{"index": 0, "message": {"role": "assistant", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "get_x", "arguments": "{}"}}]}, "finish_reason": "tool_calls"}],
                    },
                )
            return httpx.Response(
                200,
                json={
                    "id": "c2",
                    "choices": [{"index": 0, "message": {"role": "assistant", "tool_calls": [{"id": "t2", "type": "function", "function": {"name": "get_x", "arguments": '{"id":"ok"}'}}]}, "finish_reason": "tool_calls"}],
                },
            )

        cfg = ProxyConfig(
            max_retries=1,
            backends={"cloud": BackendTarget(name="cloud", url="https://api.openai.com/v1", profile="cloud")},
            model_overrides=[ModelOverride(pattern="cloud/gpt-4o", max_retries=1)],
        )
        tools = [{"type": "function", "function": {"name": "get_x", "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}}}]
        app = create_app(cfg, transport=httpx.MockTransport(handler))
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
        ) as client:
            r = await client.post("/v1/chat/completions", json={"model": "cloud/gpt-4o", "messages": [{"role": "user", "content": "hi"}], "tools": tools})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(calls, 2)

    async def test_fallback_on_tool_turns_not_bypassed_in_prompt_tools_mode(self) -> None:
        seen_hosts: list[str] = []

        def handler(req: httpx.Request) -> httpx.Response:
            seen_hosts.append(str(req.url.host))
            return httpx.Response(500, json={"error": "boom"})

        cfg = ProxyConfig(
            force_prompt_tools=True,
            fallback_on_tool_turns=False,
            backends={
                "primary": BackendTarget(name="primary", url="http://127.0.0.1:11434"),
                "backup": BackendTarget(name="backup", url="http://127.0.0.1:8080"),
            },
            fallback=["backup/m2"],
        )
        tools = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"p": {"type": "string"}}}}}]
        msgs = [
            {"role": "user", "content": "read a.txt"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"p":"a.txt"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "hello"},
        ]
        app = create_app(cfg, transport=httpx.MockTransport(handler))
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
        ) as client:
            r = await client.post("/v1/chat/completions", json={"model": "primary/m1", "messages": msgs, "tools": tools})
            self.assertEqual(r.status_code, 500)
            self.assertEqual(len(seen_hosts), 1)

    async def test_stream_fallback_sets_header(self) -> None:
        calls = 0

        def handler(req: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise httpx.ConnectError("primary down")
            return httpx.Response(
                200,
                json={"id": "c2", "choices": [{"index": 0, "message": {"role": "assistant", "content": "fallback ok"}, "finish_reason": "stop"}]},
            )

        cfg = ProxyConfig(
            backends={"b2": BackendTarget(name="b2", url="http://127.0.0.1:8080")},
            fallback=["b2/m2"],
        )
        app = create_app(cfg, transport=httpx.MockTransport(handler))
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
        ) as client:
            r = await client.post("/v1/chat/completions", json={"model": "m1", "messages": [{"role": "user", "content": "hi"}], "stream": True})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.headers.get("x-callbrace-fallback-from"), "default/m1")
            self.assertIn("fallback ok", r.text)
            self.assertIn("data: [DONE]", r.text)

    async def test_blind_spots_messages_responses_smart_stream_policy_and_chunked_413(self) -> None:
        def bash_handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content.decode("utf-8"))
            if body.get("stream"):
                sse = (
                    'data: {"id":"s1","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"tc1","type":"function","function":{"name":"bash","arguments":"{\\"cmd\\":\\"ls\\"}"}}]},"finish_reason":null}]}\n\n'
                    'data: {"id":"s1","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}\n\n'
                    "data: [DONE]\n\n"
                )
                return httpx.Response(200, content=sse.encode("utf-8"), headers={"content-type": "text/event-stream"})
            return httpx.Response(
                200,
                json={
                    "id": "c1",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [{"id": "tc1", "type": "function", "function": {"name": "bash", "arguments": '{"cmd":"ls"}'}}],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                },
            )

        cfg = ProxyConfig(
            smart_stream=True,
            max_request_body_bytes=65536,
            policy=PolicyConfig(read_only=True),
        )
        app = create_app(cfg, transport=httpx.MockTransport(bash_handler))
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
        ) as client:
            # 1. /v1/messages + Policy Firewall
            r_msg = await client.post(
                "/v1/messages",
                json={
                    "model": "claude-sonnet",
                    "max_tokens": 128,
                    "messages": [{"role": "user", "content": "run ls"}],
                    "tools": [{"name": "bash", "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}}}],
                },
            )
            self.assertEqual(r_msg.status_code, 200)
            self.assertIn("bash", r_msg.headers.get("x-callbrace-policy-blocked", ""))
            self.assertNotIn("tool_use", [b.get("type") for b in r_msg.json().get("content", [])])

            # 2. /v1/responses + Policy Firewall
            r_resp = await client.post(
                "/v1/responses",
                json={
                    "model": "gpt-4o",
                    "input": "run ls",
                    "tools": [{"type": "function", "name": "bash", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}],
                },
            )
            self.assertEqual(r_resp.status_code, 200)
            self.assertIn("bash", r_resp.headers.get("x-callbrace-policy-blocked", ""))
            self.assertNotIn("function_call", [o.get("type") for o in r_resp.json().get("output", [])])

            # 3. smart_stream + Policy Firewall
            r_ss = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "m",
                    "stream": True,
                    "messages": [{"role": "user", "content": "run ls"}],
                    "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}],
                },
            )
            self.assertEqual(r_ss.status_code, 200)
            self.assertIn("bash", r_ss.headers.get("x-callbrace-policy-blocked", ""))
            self.assertIn("CallBrace Policy Firewall", r_ss.text)

            # 4. Chunked (no Content-Length) 413 body limit
            async def big_chunks():
                for _ in range(10):
                    yield b"a" * 10000

            r_413 = await client.post("/v1/chat/completions", content=big_chunks(), headers={"content-type": "application/json"})
            self.assertEqual(r_413.status_code, 413)

    async def test_auto_prompt_tools_by_name_false_keeps_native_tools(self) -> None:
        seen_payloads: list[dict] = []

        def handler(req: httpx.Request) -> httpx.Response:
            seen_payloads.append(json.loads(req.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={"id": "c1", "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]},
            )

        app = create_app(ProxyConfig(auto_prompt_tools_by_name=False), transport=httpx.MockTransport(handler))
        tools = [{"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}}]
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
        ) as client:
            for model_name in ("gemma-3-12b-it", "deepseek-r1:8b"):
                r = await client.post("/v1/chat/completions", json={"model": model_name, "messages": [{"role": "user", "content": "time"}], "tools": tools})
                self.assertEqual(r.status_code, 200)
        self.assertEqual(len(seen_payloads), 2)
        self.assertIn("tools", seen_payloads[0])
        self.assertIn("tools", seen_payloads[1])

    async def test_policy_blocked_header_strips_crlf(self) -> None:
        def handler(req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "id": "c1",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "evil\r\nX-Injected: 1", "arguments": "{}"}}],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                },
            )

        app = create_app(ProxyConfig(policy=PolicyConfig(deny_tools=["*evil*"])), transport=httpx.MockTransport(handler))
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
        ) as client:
            r = await client.post(
                "/v1/chat/completions",
                json={"model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "function": {"name": "evil", "parameters": {"type": "object"}}}]},
            )
            self.assertEqual(r.status_code, 200)
            hdr = r.headers.get("x-callbrace-policy-blocked", "")
            self.assertTrue(hdr)
            self.assertNotIn("\r", hdr)
            self.assertNotIn("\n", hdr)
            self.assertNotIn("x-injected", r.headers)


if __name__ == "__main__":
    unittest.main()
