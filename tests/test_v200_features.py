"""Tests for CallBrace v2.0.0: multi-backend router, callbrace.toml, Web Inspector, traces, and mcp-hard suite."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

import httpx
from rich.console import Console

from callbrace.bench.cases import get_bench_cases
from callbrace.bench.runner import evaluate_response
from callbrace.cli import _build_serve_config, build_parser
from callbrace.config import (
    EXAMPLE_CONFIG_TOML,
    BackendTarget,
    ModelOverride,
    ProxyConfig,
    load_config_from_toml,
)
from callbrace.proxy import create_app
from callbrace.traces import TraceStore, build_trace_entry, print_rich_trace


class TestV200ConfigAndRouting(unittest.TestCase):
    def test_load_example_config_toml_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "callbrace.toml"
            cfg_file.write_text(EXAMPLE_CONFIG_TOML, encoding="utf-8")
            cfg = load_config_from_toml(cfg_file)

        self.assertEqual(cfg.port, 8787)
        self.assertIn("ollama", cfg.backends)
        self.assertIn("llamacpp", cfg.backends)
        self.assertIn("lmstudio", cfg.backends)
        self.assertEqual(cfg.backends["lmstudio"].normalized_url, "http://127.0.0.1:1234")

        # Explicit prefix routing strips prefix
        r1 = cfg.resolve_route("lmstudio/qwen2.5-coder-7b-instruct")
        self.assertEqual(r1.backend_name, "lmstudio")
        self.assertEqual(r1.upstream_url, "http://127.0.0.1:1234")
        self.assertEqual(r1.upstream_model, "qwen2.5-coder-7b-instruct")

        # Glob override routes bare gemma-3-12b-it to lmstudio and forces prompt_tools
        r2 = cfg.resolve_route("gemma-3-12b-it")
        self.assertEqual(r2.backend_name, "lmstudio")
        self.assertEqual(r2.prompt_tools_override, True)

        # Unmatched model falls back to default upstream
        r3 = cfg.resolve_route("qwen3:8b")
        self.assertEqual(r3.backend_name, "default")
        self.assertEqual(r3.upstream_url, "http://127.0.0.1:11434")

    def test_cli_init_config_and_serve_flags(self) -> None:
        parser = build_parser()
        args = parser.parse_args(
            ["serve", "--port", "9090", "--trace", "--force-prompt-tools", "--max-retries", "2"]
        )
        cfg = _build_serve_config(args)
        self.assertEqual(cfg.port, 9090)
        self.assertTrue(cfg.trace)
        self.assertTrue(cfg.force_prompt_tools)
        self.assertEqual(cfg.max_retries, 2)

        bench_args = parser.parse_args(["bench", "--models", "gemma3:12b", "--suite", "mcp-hard"])
        self.assertEqual(bench_args.suite, "mcp-hard")

    def test_rich_trace_printer_renders_cleanly(self) -> None:
        store = TraceStore(maxlen=10)
        entry = build_trace_entry(
            store,
            model="gemma3:12b",
            upstream_model="gemma3:12b",
            backend="ollama",
            status_code=200,
            latency_ms=42.5,
            has_tools=True,
            stream=False,
            rules=["proxy_prompt_tools_fallback", "resp_extract_xml_tool_call"],
            raw_preview='<tool_call>{"name":"list_dir","arguments":{"path":"."}}</tool_call>',
            repaired_preview='{"tool_calls":[{"function":{"name":"list_dir"}}]}',
        )
        buf = io.StringIO()
        print_rich_trace(entry, console=Console(file=buf, force_terminal=False, width=100))
        rendered = buf.getvalue()
        self.assertIn("req-00001", rendered)
        self.assertIn("REPAIRED", rendered)
        self.assertIn("gemma3:12b", rendered)


class TestV200ProxyMultiBackendAndInspector(unittest.IsolatedAsyncioTestCase):
    async def test_multi_backend_routing_models_aggregation_and_traces_ui(self) -> None:
        seen_requests: list[tuple[str, str, dict | None]] = []

        def mock_handler(request: httpx.Request) -> httpx.Response:
            host_port = f"{request.url.host}:{request.url.port}"
            if request.url.path == "/v1/models":
                if host_port == "127.0.0.1:11434":
                    return httpx.Response(200, json={"data": [{"id": "gemma3:12b"}]})
                if host_port == "127.0.0.1:1234":
                    return httpx.Response(200, json={"data": [{"id": "qwen2.5-coder-7b-instruct"}]})
                raise httpx.ConnectError("backend offline")

            body = json.loads(request.content.decode("utf-8"))
            seen_requests.append((host_port, request.url.path, body))
            # Return leaked XML tool call to verify repair + trace diff capture
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-v2",
                    "object": "chat.completion",
                    "model": body["model"],
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": '<tool_call>{"name": "list_dir", "arguments": {"path": "src"}}</tool_call>',
                            },
                        }
                    ],
                },
            )

        cfg = ProxyConfig(
            upstream_url="http://127.0.0.1:11434",
            backends={
                "ollama": BackendTarget(name="ollama", url="http://127.0.0.1:11434"),
                "lmstudio": BackendTarget(
                    name="lmstudio", url="http://127.0.0.1:1234", api_key="secret-lm-key"
                ),
                "offline": BackendTarget(name="offline", url="http://127.0.0.1:9999"),
            },
            model_overrides=[
                ModelOverride(pattern="qwen2.5-coder*", prompt_tools=True),
            ],
            log_repairs=False,
        )
        app = create_app(cfg, transport=httpx.MockTransport(mock_handler))

        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
            ) as client:
                # 1. Aggregated /v1/models skips offline backend gracefully
                m_resp = await client.get("/v1/models")
                self.assertEqual(m_resp.status_code, 200)
                model_ids = [m["id"] for m in m_resp.json()["data"]]
                self.assertIn("ollama/gemma3:12b", model_ids)
                self.assertIn("lmstudio/qwen2.5-coder-7b-instruct", model_ids)

                # 2. Routed chat completion to lmstudio with prefix stripping + restoration
                chat_resp = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "lmstudio/qwen2.5-coder-7b-instruct",
                        "messages": [{"role": "user", "content": "List src"}],
                        "tools": [
                            {
                                "type": "function",
                                "function": {
                                    "name": "list_dir",
                                    "parameters": {
                                        "type": "object",
                                        "properties": {"path": {"type": "string"}},
                                        "required": ["path"],
                                    },
                                },
                            }
                        ],
                    },
                )
                self.assertEqual(chat_resp.status_code, 200)
                self.assertEqual(chat_resp.headers.get("x-callbrace-backend"), "lmstudio")
                self.assertEqual(chat_resp.headers.get("x-callbrace-repaired"), "true")
                data = chat_resp.json()
                self.assertEqual(data["model"], "lmstudio/qwen2.5-coder-7b-instruct")
                self.assertEqual(data["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "list_dir")

                # Verify upstream actually received stripped model ID on port 1234
                self.assertEqual(seen_requests[0][0], "127.0.0.1:1234")
                self.assertEqual(seen_requests[0][2]["model"], "qwen2.5-coder-7b-instruct")

                # 3. /_callbrace/routes masks API keys
                routes_resp = await client.get("/_callbrace/routes")
                self.assertEqual(routes_resp.status_code, 200)
                routes_json = routes_resp.json()
                self.assertNotIn("secret-lm-key", json.dumps(routes_json))
                self.assertTrue(routes_json["backends"]["lmstudio"]["has_api_key"])

                # 4. /_callbrace/traces captured raw vs repaired preview
                tr_resp = await client.get("/_callbrace/traces?repaired_only=true")
                self.assertEqual(tr_resp.status_code, 200)
                traces = tr_resp.json()["traces"]
                self.assertEqual(len(traces), 1)
                self.assertEqual(traces[0]["backend"], "lmstudio")
                self.assertIn("<tool_call>", traces[0]["raw_preview"])
                self.assertIn("tool_calls", traces[0]["repaired_preview"])

                # 5. /_callbrace/ui serves standalone HTML inspector
                ui_resp = await client.get("/_callbrace/ui")
                self.assertEqual(ui_resp.status_code, 200)
                self.assertIn("text/html", ui_resp.headers["content-type"])
                self.assertIn("CallBrace", ui_resp.text)
                self.assertIn("/_callbrace/traces", ui_resp.text)

                # 6. DELETE /_callbrace/traces clears buffer
                del_resp = await client.delete("/_callbrace/traces")
                self.assertEqual(del_resp.status_code, 200)
                tr_after = await client.get("/_callbrace/traces")
                self.assertEqual(tr_after.json()["traces"], [])


class TestV200McpHardSuite(unittest.TestCase):
    def test_suite_counts_and_uniqueness(self) -> None:
        core = get_bench_cases("core")
        hard = get_bench_cases("mcp-hard")
        both = get_bench_cases("all")

        self.assertEqual(len(core), 30)
        self.assertEqual(len(hard), 12)
        self.assertEqual(len(both), 42)
        self.assertEqual(len({c.case_id for c in both}), 42)

        with self.assertRaises(ValueError):
            get_bench_cases("nonexistent")

    def test_evaluate_parallel_and_negative_hard_cases(self) -> None:
        hard = {c.case_id: c for c in get_bench_cases("mcp-hard")}

        # Parallel case passes only when both tools are called
        par_case = hard["hard_07_parallel_list_and_grep"]
        ok, err = evaluate_response(
            par_case,
            200,
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {"id": "c1", "type": "function", "function": {"name": "list_dir", "arguments": '{"path": "tests"}'}},
                                {"id": "c2", "type": "function", "function": {"name": "grep_search", "arguments": '{"pattern": "FIXME", "path": "callbrace"}'}},
                            ],
                        }
                    }
                ]
            },
        )
        self.assertTrue(ok, err)

        # Negative Turn-3 case passes on plain text answer
        neg_case = hard["hard_12_turn3_negative_final_answer"]
        ok_neg, err_neg = evaluate_response(
            neg_case,
            200,
            {"choices": [{"message": {"role": "assistant", "content": "The version is 2.0.0."}}]},
        )
        self.assertTrue(ok_neg, err_neg)


if __name__ == "__main__":
    unittest.main()


class TestV200Rc2Regressions(unittest.TestCase):
    def test_parallel_tool_call_fenced_blocks_extracted(self) -> None:
        from callbrace.response_repair import repair_chat_response

        tools = [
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
            },
            {
                "type": "function",
                "function": {
                    "name": "run_command",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {"type": "string"},
                            "timeout_sec": {"type": "integer"},
                        },
                        "required": ["command"],
                    },
                },
            },
        ]
        raw = {
            "id": "chatcmpl-gemma-parallel",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": (
                            "```tool_call\n"
                            "{\"name\": \"read_file\", \"arguments\": {\"path\": \"pyproject.toml\"}}\n"
                            "```\n"
                            "```tool_call\n"
                            "{\"name\": \"run_command\", \"arguments\": {\"command\": \"pytest -q\", \"timeout_sec\": 30}}\n"
                            "```"
                        ),
                    },
                    "finish_reason": "stop",
                }
            ],
        }
        repaired, rules, errors = repair_chat_response(raw, tools)
        msg = repaired["choices"][0]["message"]
        names = [tc["function"]["name"] for tc in msg.get("tool_calls", [])]
        self.assertEqual(names, ["read_file", "run_command"])
        self.assertEqual(msg.get("content") or "", "")
        self.assertEqual(repaired["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(errors, [])
        self.assertIn("resp_extract_fenced_tool_call_content", rules)

    def test_quiet_access_filter_and_favicon_204(self) -> None:
        import logging
        import asyncio
        import httpx
        from callbrace.config import ProxyConfig
        from callbrace.proxy import _QuietInternalAccessFilter, create_app

        flt = _QuietInternalAccessFilter()
        rec_stats = logging.LogRecord("uvicorn.access", logging.INFO, "", 0, '127.0.0.1 - "GET /_callbrace/stats HTTP/1.1" 200', (), None)
        rec_fav = logging.LogRecord("uvicorn.access", logging.INFO, "", 0, '127.0.0.1 - "GET /favicon.ico HTTP/1.1" 204', (), None)
        rec_chat = logging.LogRecord("uvicorn.access", logging.INFO, "", 0, '127.0.0.1 - "POST /v1/chat/completions HTTP/1.1" 200', (), None)
        self.assertFalse(flt.filter(rec_stats))
        self.assertFalse(flt.filter(rec_fav))
        self.assertTrue(flt.filter(rec_chat))

        async def _check_favicon() -> int:
            app = create_app(ProxyConfig())
            async with app.router.lifespan_context(app):
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
                    resp = await client.get("/favicon.ico")
                    return resp.status_code

        self.assertEqual(asyncio.run(_check_favicon()), 204)


class TestV200CheckConfig(unittest.TestCase):
    def test_cli_check_accepts_config_flag(self) -> None:
        from callbrace.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(["check", "--config", str(Path(__file__).resolve().parent.parent / "callbrace.example.toml")])
        self.assertEqual(args.command, "check")
        self.assertEqual(args.config, str(Path(__file__).resolve().parent.parent / "callbrace.example.toml"))

    def test_run_check_config_probes_online_and_offline_backends(self) -> None:
        import asyncio
        import io
        import httpx
        from rich.console import Console
        from callbrace.cli import _run_check_config

        def _ok_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"data": [{"id": "gemma3:12b"}]})

        def _fail_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused")

        buf = io.StringIO()
        console = Console(file=buf, force_terminal=False, width=120)
        transports = {
            "ollama": httpx.MockTransport(_ok_handler),
            "llamacpp": httpx.MockTransport(_fail_handler),
            "lmstudio": httpx.MockTransport(_fail_handler),
        }
        code = asyncio.run(_run_check_config(str(Path(__file__).resolve().parent.parent / "callbrace.example.toml"), console=console, transports=transports))
        out = buf.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("ONLINE", out)
        self.assertIn("OFFLINE", out)
        self.assertIn("gemma3:12b", out)


class TestV200PromptToolsAntiLoop(unittest.TestCase):
    def test_prompt_tools_includes_anti_loop_guidance_after_tool_result(self) -> None:
        from callbrace.prompt_tools import convert_payload_to_prompt_tools

        payload = {
            "model": "gemma3:12b",
            "messages": [
                {"role": "user", "content": "What time is it?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_current_time", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "name": "get_current_time", "content": "14:22:00"},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_current_time",
                        "description": "Return current time",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
        }
        out = convert_payload_to_prompt_tools(payload)
        sys_text = out["messages"][0]["content"]
        last_user = out["messages"][-1]["content"]
        self.assertIn("DO NOT call the same tool again", sys_text)
        self.assertIn("<tool_result name=\"get_current_time\">", last_user)
        self.assertIn("14:22:00", last_user)
