"""Regression tests for CallBrace v2.4.7 6-agent deep audit fixes."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import httpx

from callbrace import __version__
from callbrace.anthropic_adapter import (
    anthropic_request_to_chat,
    chat_response_to_anthropic,
)
from callbrace.backend_compat import detect_backend_profile, openai_chat_to_ollama_native
from callbrace.bench.cases import get_bench_cases
from callbrace.bench.runner import (
    _parse_sse_to_completion,
    _write_checkpoint,
    evaluate_response,
)
from callbrace.cli import _build_serve_config, _ollama_context_hint, build_parser, main
from callbrace.config import BackendTarget, ModelOverride, ProxyConfig
from callbrace.context_guard import prune_tools_by_relevance, truncate_tool_results
from callbrace.json_repair import repair_json_object
from callbrace.policy_firewall import (
    PolicyConfig,
    _check_tool_call,
    neutralize_tool_tags,
)
from callbrace.prompt_tools import convert_payload_to_prompt_tools
from callbrace.proxy import create_app
from callbrace.response_repair import _TOOL_START_MARKERS_RE, repair_chat_response
from callbrace.responses_adapter import ResponseStore, responses_to_sse_chunks
from callbrace.schema_sanitizer import sanitize_tools
from callbrace.sse import guard_sse_line_stream
from callbrace.stats import RepairStats
from callbrace.structured_outputs import _FENCED_JSON_RE, repair_structured_response
from callbrace.traces import estimate_prompt_tokens, redact_secrets
from callbrace.vram_monitor import parse_ollama_ps


class TestV247AuditFixes(unittest.TestCase):
    def test_version_is_247(self) -> None:
        self.assertEqual(__version__, "2.4.8")

    # --- CLI critical fix & validation ---
    def test_cli_bench_imports_and_runs_without_nameerror(self) -> None:
        with mock.patch("callbrace.cli.run_benchmark_sync") as mocked:
            main([
                "bench",
                "--upstream", "http://127.0.0.1:11434",
                "--models", "qwen3:8b",
                "--timeout", "10",
                "--temperature", "0.0",
            ])
            mocked.assert_called_once()

    def test_cli_serve_rejects_negative_flags(self) -> None:
        parser = build_parser()
        for flag in ("--num-ctx", "--loop-guard", "--max-tool-result-chars", "--max-tools"):
            args = parser.parse_args(["serve", flag, "-5"])
            with self.assertRaises(ValueError):
                _build_serve_config(args)

    def test_cli_ollama_context_hint_rejects_nonpositive(self) -> None:
        with mock.patch.dict(os.environ, {"OLLAMA_CONTEXT_LENGTH": "0"}):
            hint = _ollama_context_hint(["http://127.0.0.1:11434"])
            self.assertIsNotNone(hint)
            self.assertIn("invalid", hint.lower())

    # --- ReDoS linear-time bounds ---
    def test_redos_parsers_finish_in_linear_time(self) -> None:
        t0 = time.perf_counter()
        malicious_fence = "```" + " " * 20000 + "\n" + "a" * 5000
        repair_json_object(malicious_fence)
        repair_structured_response(
            {"choices": [{"message": {"role": "assistant", "content": malicious_fence}}]},
            {"type": "json_object"},
        )
        malicious_xml = "<tool_call>" + "a" * 15000
        repair_chat_response(
            {"choices": [{"message": {"role": "assistant", "content": malicious_xml}}]},
            tools=[{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}],
        )
        _TOOL_START_MARKERS_RE.search("```" + " " * 20000 + "x")
        list(_FENCED_JSON_RE.finditer("```" + "a" * 20000))
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.5, f"Parser ReDoS regression: took {elapsed:.3f}s")

    # --- json_repair ---
    def test_json_repair_dict_fast_path_rejects_nonfinite_and_copies(self) -> None:
        src = {"a": 1, "nested": {"x": 2}}
        parsed, _ = repair_json_object(src)
        self.assertIsInstance(parsed, dict)
        assert isinstance(parsed, dict)
        parsed["nested"]["x"] = 99
        self.assertEqual(src["nested"]["x"], 2)

        bad, _ = repair_json_object({"a": float("nan")})
        self.assertIsNone(bad)

        non_str_key, _ = repair_json_object("{1: 'a'}")
        self.assertIsNone(non_str_key)

    # --- response_repair ---
    def test_response_repair_openapi_nullable_and_think_firewall(self) -> None:
        tools = [{
            "type": "function",
            "function": {
                "name": "set_note",
                "parameters": {
                    "type": "object",
                    "properties": {"note": {"type": "string", "nullable": True}},
                    "required": ["note"],
                },
            },
        }]
        resp = {
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "set_note", "arguments": '{"note": null}'},
                    }],
                },
            }]
        }
        repaired_body, _rules, val_errs = repair_chat_response(resp, tools=tools)
        self.assertEqual(val_errs, [])

        prose_resp = {
            "choices": [{
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": "In XML, a <think> tag marks reasoning.",
                },
            }]
        }
        r2_body, _, _ = repair_chat_response(prose_resp, tools=tools)
        self.assertIn("In XML", r2_body["choices"][0]["message"]["content"])

    # --- schema_sanitizer ---
    def test_schema_sanitizer_cycle_bool_enum_external_ref_prefix_items(self) -> None:
        cyclic: dict = {"type": "object", "properties": {}}
        cyclic["properties"]["self"] = cyclic
        tools = [{
            "type": "function",
            "function": {
                "name": "complex_fn",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "flag": {"anyOf": [{"type": "boolean", "enum": [True]}, {"type": "integer", "enum": [1]}]},
                        "tuple_arg": {"type": "array", "prefixItems": [{"type": "string"}, {"type": "integer"}]},
                        "ext": {"$ref": "https://evil.example/schema.json"},
                    },
                    "required": ["flag", 123, None],
                },
            },
        }]
        clean, rules = sanitize_tools(tools, canonicalize=True)
        params = clean[0]["function"]["parameters"]
        self.assertEqual(params["required"], ["flag"])
        self.assertNotIn("$ref", params["properties"]["ext"])
        self.assertIn("prefixItems", params["properties"]["tuple_arg"])
        self.assertNotIn("items", params["properties"]["tuple_arg"])

    # --- structured_outputs ---
    def test_structured_outputs_anyof_and_numeric_equality(self) -> None:
        rf = {
            "type": "json_schema",
            "json_schema": {
                "name": "choice",
                "schema": {
                    "type": "object",
                    "properties": {
                        "v": {"anyOf": [{"type": "integer"}, {"type": "string"}]},
                        "k": {"const": 1.0},
                    },
                    "required": ["v", "k"],
                },
            },
        }
        resp = {"choices": [{"message": {"role": "assistant", "content": '{"v": "ok", "k": 1}'}}]}
        _out_body, _out_rules, out_errs = repair_structured_response(resp, rf)
        self.assertEqual(out_errs, [])

    # --- prompt_tools & context_guard ---
    def test_prompt_tools_developer_role_and_context_guard_float(self) -> None:
        payload = {
            "model": "test",
            "messages": [
                {"role": "developer", "content": "Be strict."},
                {"role": "user", "content": "Hi"},
            ],
            "tools": [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}],
        }
        converted = convert_payload_to_prompt_tools(payload)
        self.assertEqual(converted["messages"][0]["role"], "system")
        self.assertIn("Be strict.", converted["messages"][0]["content"])

        msgs, _ = truncate_tool_results([{"role": "tool", "content": "x" * 200}], 50.5)  # type: ignore[arg-type]
        self.assertIsInstance(msgs, list)
        pruned, _ = prune_tools_by_relevance(payload["tools"], payload["messages"], 1.5)  # type: ignore[arg-type]
        self.assertEqual(len(pruned), 1)

    # --- policy_firewall ---
    def test_policy_firewall_obfuscation_and_fullwidth_tags(self) -> None:
        pol = PolicyConfig(enabled=True, block_dangerous_args=True, deny_tools=["run_shell"])
        # NFKC fullwidth tool name bypass attempt
        reason = _check_tool_call("\uff52un_shell", {"cmd": "echo hi"}, pol)
        self.assertIsNotNone(reason)

        # $IFS obfuscation
        pol_args = PolicyConfig(enabled=True, block_dangerous_args=True)
        reason_ifs = _check_tool_call("exec", {"cmd": "rm$IFS-rf$IFS/"}, pol_args)
        self.assertIsNotNone(reason_ifs)

        reason_chmod = _check_tool_call("exec", {"cmd": "chmod a=rwx /tmp/x"}, pol_args)
        self.assertIsNotNone(reason_chmod)

        reason_find = _check_tool_call("exec", {"cmd": "find /tmp -delete"}, pol_args)
        self.assertIsNotNone(reason_find)

        reason_b64 = _check_tool_call("exec", {"cmd": "echo ZQ== | base64 -d | sh"}, pol_args)
        self.assertIsNotNone(reason_b64)

        # Fullwidth angle brackets & Cf chars in neutralize_tool_tags
        cleaned = neutralize_tool_tags("\uff1ctool\u200b_call\uff1e{}</tool_call><|python_tag|>")
        self.assertNotIn("<tool_call>", cleaned.lower())
        self.assertNotIn("<|python_tag|>", cleaned.lower())

    # --- responses_adapter ---
    def test_response_store_wal_symlink_and_deepcopy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "resp.db"
            wal_target = Path(tmp) / "target.txt"
            wal_target.write_text("x", encoding="utf-8")
            wal_link = Path(str(db_path) + "-wal")
            os.symlink(wal_target, wal_link)
            with self.assertRaises(OSError):
                ResponseStore(db_path=str(db_path))

        store = ResponseStore()
        store.save("r1", messages=[{"role": "user", "content": "hi"}], response_obj={"id": "r1", "output": []})
        got = store.get("r1")
        assert got is not None
        got["response"]["id"] = "mutated"
        self.assertEqual(store.get("r1")["response"]["id"], "r1")  # type: ignore[index]

        # Non-dict item in output shouldn't crash SSE generator
        chunks = list(responses_to_sse_chunks({"id": "r1", "output": ["bad_item"]}))
        self.assertTrue(any(b"response.completed" in (c if isinstance(c, bytes) else c.encode()) for c in chunks))

    # --- anthropic_adapter & backend_compat ---
    def test_anthropic_image_allowlist_and_stop_reason(self) -> None:
        chat, _ = anthropic_request_to_chat({
            "model": "claude-test",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/svg+xml", "data": "PHN2Zz4="}},
                    {"type": "image", "source": {"type": "url", "url": "javascript:alert(1)"}},
                    {"type": "text", "text": "describe"},
                ],
            }],
        })
        # Both disallowed image blocks were rejected, leaving plain text user content
        self.assertEqual(chat["messages"][0]["content"], "describe")

        # Invalid tool_use block filtered -> stop_reason should NOT be "tool_use"
        anth = chat_response_to_anthropic({
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "done",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "", "arguments": "{}"}}],
                },
            }]
        }, req_model="claude-test")
        self.assertNotEqual(anth["stop_reason"], "tool_use")

    def test_backend_compat_hostname_only_and_case_insensitive_data_uri(self) -> None:
        self.assertEqual(
            detect_backend_profile("auto", "http://127.0.0.1:11434/proxy/api.openai.com"),
            "ollama",
        )
        native = openai_chat_to_ollama_native({
            "model": "llava",
            "messages": [{
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": "  DATA:image/png;base64,AAAA  "}}],
            }],
        })
        self.assertEqual(native["messages"][0]["images"], ["AAAA"])

    # --- stats, sse, vram, traces, config ---
    def test_stats_sse_vram_traces_config(self) -> None:
        st = RepairStats()
        st.record(model="m", has_tools=True, rules=[], retried=True, upstream_error=True)
        snap = st.snapshot()
        self.assertEqual(snap["upstream_errors"], 1)
        self.assertEqual(snap["retried_requests"], 1)
        self.assertGreaterEqual(snap["uptime_seconds"], 0.0)

        async def _collect() -> list[str]:
            async def _gen():
                yield "data: {not json"
                yield "data: [DONE]"
            return [c async for c in guard_sse_line_stream(_gen())]

        out_sse = asyncio.run(_collect())
        self.assertTrue(out_sse[0].endswith(b"\n\n"))

        vram = parse_ollama_ps({"models": [{"name": "m", "size": 100, "size_vram": 500}]})
        self.assertEqual(vram["total_vram_bytes"], 100)

        redacted = redact_secrets("Authorization: Token abc1234567890 ?key=secret999999 rk_live_1234567890")
        self.assertNotIn("abc1234567890", redacted)
        self.assertNotIn("secret999999", redacted)
        self.assertNotIn("rk_live_1234567890", redacted)

        est = estimate_prompt_tokens({"instructions": "hello world " * 20, "input": "test"})
        self.assertGreater(est, 10)

        cfg = ProxyConfig(
            api_key="super-secret-key",
            control_plane_token="admin-secret",
            fallback=["backup/m"],
            backends={"b": BackendTarget(name="b", url="http://127.0.0.1:8080", api_key="backend-secret")},
            model_overrides=[ModelOverride(pattern="no-fb", fallback=[])],
        )
        r = repr(cfg)
        self.assertNotIn("super-secret-key", r)
        self.assertNotIn("admin-secret", r)
        self.assertNotIn("backend-secret", r)
        self.assertEqual(cfg.resolve_route("no-fb").fallback, [])

    # --- proxy.py ---
    def test_proxy_ollama_200_error_and_passthrough_and_envelopes(self) -> None:
        captured: dict = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["auth"] = request.headers.get("authorization")
            if request.url.path == "/api/chat":
                return httpx.Response(200, json={"error": "model not found"})
            if request.url.path == "/v1/custom":
                return httpx.Response(204)
            return httpx.Response(429, json={"error": {"message": "rate limited"}})

        cfg = ProxyConfig(
            upstream_url="http://127.0.0.1:11434",
            backend_profile="ollama",
            num_ctx=16384,
            forward_client_auth=True,
        )
        app = create_app(cfg, transport=httpx.MockTransport(handler))

        async def _run() -> None:
            async with app.router.lifespan_context(app):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as cli:
                    r1 = await cli.post("/v1/chat/completions", json={"model": "qwen3", "messages": [{"role": "user", "content": "hi"}]})
                    self.assertEqual(r1.status_code, 502)

                    r2 = await cli.get("/v1/custom?tag=a&tag=b")
                    self.assertEqual(r2.status_code, 204)
                    self.assertIn("tag=a&tag=b", captured["url"])

                    r3 = await cli.get("/_callbrace/traces/does_not_exist/export")
                    self.assertEqual(r3.status_code, 404)
                    self.assertEqual(r3.json()["error"]["type"], "not_found_error")

                    r4 = await cli.post(
                        "/v1/messages",
                        headers={"origin": "https://evil.example"},
                        json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
                    )
                    self.assertEqual(r4.status_code, 403)
                    self.assertEqual(r4.json()["type"], "error")
                    self.assertEqual(r4.json()["error"]["type"], "permission_error")
                    self.assertIn("request-id", r4.headers)

                    r5 = await cli.post(
                        "/v1/responses",
                        headers={"origin": "https://evil.example"},
                        json={"model": "m", "input": "hi"},
                    )
                    self.assertEqual(r5.status_code, 403)
                    self.assertIn("code", r5.json()["error"])
                    self.assertIn("param", r5.json()["error"])

            cfg2 = ProxyConfig(upstream_url="http://127.0.0.1:8080", backend_profile="llamacpp", forward_client_auth=True)
            app2 = create_app(cfg2, transport=httpx.MockTransport(handler))
            async with app2.router.lifespan_context(app2):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app2), base_url="http://testserver") as cli2:
                    r6 = await cli2.post(
                        "/v1/messages",
                        headers={"x-api-key": "sk-ant-test"},
                        json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
                    )
                    self.assertEqual(captured["auth"], "Bearer sk-ant-test")
                    self.assertEqual(r6.status_code, 429)
                    self.assertEqual(r6.json()["error"]["type"], "rate_limit_error")

        asyncio.run(_run())

    # --- bench/runner.py & cases.py ---
    def test_bench_runner_hardening(self) -> None:
        cases = get_bench_cases("core")
        parallel_case = next(c for c in cases if c.case_id == "select_02_parallel_two_reads")
        self.assertEqual(parallel_case.expected_tools, ["read_file", "read_file"])

        # Non-dict body
        ok, err = evaluate_response(parallel_case, 200, ["not", "a", "dict"])  # type: ignore[arg-type]
        self.assertFalse(ok)
        self.assertIn("JSON object", err)

        # Truncated finish_reason="length"
        trunc_body = {
            "choices": [{
                "finish_reason": "length",
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a"}'}},
                        {"id": "2", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "b"}'}},
                    ],
                },
            }]
        }
        ok2, err2 = evaluate_response(parallel_case, 200, trunc_body)
        self.assertFalse(ok2)
        self.assertIn("length", err2)

        # Single read_file fails parallel_two_reads
        single_body = {
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a"}'}},
                    ],
                },
            }]
        }
        ok3, _ = evaluate_response(parallel_case, 200, single_body)
        self.assertFalse(ok3)

        # Bool index in SSE parser treated as 0
        sse_parsed = _parse_sse_to_completion(
            'data: {"choices":[{"delta":{"tool_calls":[{"index":true,"id":"c1","function":{"name":"read_file","arguments":"{}"}}]}}]}\n\n'
            'data: [DONE]\n\n'
        )
        self.assertEqual(len(sse_parsed["choices"][0]["message"]["tool_calls"]), 1)

        # Markdown escaping in _write_checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            _, md_path, fail_path = _write_checkpoint(
                Path(tmp),
                {
                    "models": {
                        "evil|model`name\n": {
                            "direct_pass": 0,
                            "callbrace_pass": 0,
                            "total": 1,
                            "direct_pct": 0.0,
                            "callbrace_pct": 0.0,
                            "delta_pct": 0.0,
                            "callbrace_cases": [{
                                "case_id": "c1",
                                "passed": False,
                                "http_status": 500,
                                "error": "bad `err` | pipe\nline2",
                            }],
                        }
                    }
                },
            )
            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("evil\\|model'name", md_text)
            fail_text = fail_path.read_text(encoding="utf-8")
            self.assertNotIn("`err`", fail_text)


if __name__ == "__main__":
    unittest.main()
