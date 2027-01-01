"""Regression and integration tests for CallBrace v2.3.0 features (P0/P1/P2)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import httpx

from callbrace.anthropic_adapter import anthropic_request_to_chat, chat_response_to_anthropic
from callbrace.backend_compat import (
    apply_harmony_gbnf_bypass,
    detect_backend_profile,
    normalize_reasoning_response,
    ollama_native_to_openai_chat,
    openai_chat_to_ollama_native,
    should_use_ollama_native_chat,
    strip_ollama_fields_for_non_ollama,
    translate_thinking_params,
)
from callbrace.cli import build_parser, generate_preset_config_toml
from callbrace.config import BackendTarget, ProxyConfig, ModelOverride, load_config_from_toml
from callbrace.context_guard import prune_tools_by_relevance, truncate_tool_results
from callbrace.proxy import create_app
from callbrace.request_normalizer import normalize_messages
from callbrace.response_repair import repair_chat_response
from callbrace.responses_adapter import (
    ResponseStore,
    chat_response_to_responses,
    extract_custom_tool_names,
    responses_request_to_chat,
)
from callbrace.schema_sanitizer import sanitize_tools
from callbrace.sse import guard_sse_line_stream


def _make_tool(name: str, desc: str = "desc", props: dict[str, Any] | None = None, req: list[str] | None = None) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": props or {"query": {"type": "string"}},
                "required": req if req is not None else ["query"],
            },
        },
    }


class TestV230P0BackendCompat(unittest.TestCase):
    def test_profile_detection_and_ollama_field_strip(self) -> None:
        self.assertEqual(detect_backend_profile("ollama", "http://127.0.0.1:11434"), "ollama")
        self.assertEqual(detect_backend_profile("llamacpp", "http://127.0.0.1:8080"), "llamacpp")
        self.assertEqual(detect_backend_profile("lmstudio", "http://127.0.0.1:1234"), "lmstudio")
        self.assertEqual(detect_backend_profile("vllm", "http://127.0.0.1:8000"), "vllm")
        self.assertEqual(detect_backend_profile("openai", "https://api.openai.com"), "cloud")
        self.assertEqual(detect_backend_profile("custom", "http://127.0.0.1:9999", "ollama"), "ollama")

        payload = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "num_ctx": 32768,
            "keep_alive": "15m",
            "options": {"num_ctx": 32768},
        }
        rules = strip_ollama_fields_for_non_ollama(payload, "cloud")
        self.assertIn("compat_strip_ollama_fields", rules)
        self.assertNotIn("num_ctx", payload)
        self.assertNotIn("keep_alive", payload)
        self.assertNotIn("options", payload)

    def test_ollama_native_chat_bridge_roundtrip(self) -> None:
        payload = {
            "model": "qwen3:8b",
            "messages": [
                {"role": "system", "content": "be helpful"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Look at this"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                    ],
                },
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city":"Austin"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": '{"temp":72}'},
            ],
            "tools": [_make_tool("get_weather")],
            "temperature": 0.2,
            "max_tokens": 512,
        }
        self.assertTrue(should_use_ollama_native_chat(payload, profile="ollama", num_ctx=32768))
        self.assertFalse(should_use_ollama_native_chat(payload, profile="cloud", num_ctx=32768))

        native = openai_chat_to_ollama_native(payload, num_ctx=32768, keep_alive="10m")
        self.assertEqual(native["options"]["num_ctx"], 32768)
        self.assertEqual(native["options"]["temperature"], 0.2)
        self.assertEqual(native["options"]["num_predict"], 512)
        self.assertEqual(native["keep_alive"], "10m")
        self.assertEqual(native["stream"], False)
        self.assertEqual(native["messages"][1]["images"], ["AAAA"])
        self.assertIsInstance(native["messages"][2]["tool_calls"][0]["function"]["arguments"], dict)

        ollama_resp = {
            "model": "qwen3:8b",
            "message": {
                "role": "assistant",
                "content": "",
                "thinking": "Let me call get_weather.",
                "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Austin"}}}],
            },
            "prompt_eval_count": 120,
            "eval_count": 30,
            "done_reason": "stop",
        }
        oai = ollama_native_to_openai_chat(ollama_resp, req_model="qwen3:8b")
        msg = oai["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], "Let me call get_weather.")
        self.assertEqual(msg["tool_calls"][0]["function"]["name"], "get_weather")
        self.assertEqual(json.loads(msg["tool_calls"][0]["function"]["arguments"]), {"city": "Austin"})
        self.assertEqual(oai["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(oai["usage"]["prompt_tokens"], 120)
        self.assertEqual(oai["usage"]["completion_tokens"], 30)

    def test_unified_thinking_translator_all_backends(self) -> None:
        # Ollama: adaptive/enabled -> think=True; disabled -> think=False
        p_ol = {"model": "qwen3:8b", "thinking": {"type": "disabled"}, "messages": []}
        rules, disabled = translate_thinking_params(p_ol, "ollama")
        self.assertTrue(disabled)
        self.assertIs(p_ol["think"], False)
        self.assertNotIn("thinking", p_ol)
        self.assertIn("compat_translate_thinking_ollama", rules)

        p_ol_high = {"model": "qwen3:8b", "output_config": {"effort": "high"}, "messages": []}
        rules, disabled = translate_thinking_params(p_ol_high, "ollama")
        self.assertFalse(disabled)
        self.assertIs(p_ol_high["think"], True)
        self.assertEqual(p_ol_high["reasoning_effort"], "high")

        # llama.cpp / vLLM: chat_template_kwargs.enable_thinking
        p_lc = {"model": "qwen3", "thinking": {"type": "disabled"}, "messages": []}
        rules, disabled = translate_thinking_params(p_lc, "llamacpp")
        self.assertTrue(disabled)
        self.assertIs(p_lc["chat_template_kwargs"]["enable_thinking"], False)
        self.assertIn("compat_translate_thinking_llamacpp", rules)

        p_vllm = {"model": "qwen3", "reasoning_effort": "low", "messages": []}
        rules, disabled = translate_thinking_params(p_vllm, "vllm")
        self.assertFalse(disabled)
        self.assertIs(p_vllm["chat_template_kwargs"]["enable_thinking"], True)

        # LM Studio: reasoning_effort
        p_lms = {"model": "qwen3", "thinking": {"type": "enabled", "budget_tokens": 8192}, "messages": []}
        rules, disabled = translate_thinking_params(p_lms, "lmstudio")
        self.assertFalse(disabled)
        self.assertEqual(p_lms["reasoning_effort"], "high")

    def test_reasoning_alias_and_empty_content_salvage(self) -> None:
        resp = {
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "reasoning": "The answer is 42.",
                    },
                    "finish_reason": "stop",
                }
            ]
        }
        rules = normalize_reasoning_response(resp, thinking_disabled=False)
        msg = resp["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], "The answer is 42.")
        self.assertEqual(msg["content"], "The answer is 42.")
        self.assertIn("compat_alias_reasoning_to_content", rules)
        self.assertIn("compat_salvage_reasoning_to_content", rules)

    def test_harmony_gbnf_bypass(self) -> None:
        payload = {
            "model": "gpt-oss-20b",
            "response_format": {"type": "json_schema", "json_schema": {"name": "out", "schema": {"type": "object"}}},
            "messages": [{"role": "user", "content": "hi"}],
        }
        rules = apply_harmony_gbnf_bypass(payload, "gpt-oss-20b", "llamacpp")
        self.assertIn("compat_harmony_gbnf_bypass", rules)
        self.assertNotIn("response_format", payload)


class TestV230P0AnthropicAndResponses(unittest.TestCase):
    def test_anthropic_server_tools_filter_billing_strip_and_cache_read_norm(self) -> None:
        body = {
            "model": "claude-sonnet-4-20250514",
            "max_tokens": 1024,
            "system": [
                {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.0; cc_entrypoint=cli"},
                {"type": "text", "text": "You are a helpful coding assistant."},
            ],
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "medium"},
            "tools": [
                {"type": "web_search_20250305", "name": "web_search"},
                {"type": "computer_20250124", "name": "computer"},
                {
                    "name": "read_file",
                    "description": "Read a file",
                    "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
                },
            ],
            "messages": [{"role": "user", "content": "Read main.py"}],
        }
        chat, rules = anthropic_request_to_chat(body)
        self.assertIn("anthropic_strip_server_tools", rules)
        self.assertIn("anthropic_strip_billing_header", rules)
        self.assertEqual(len(chat["tools"]), 1)
        self.assertEqual(chat["tools"][0]["function"]["name"], "read_file")
        self.assertNotIn("x-anthropic-billing-header", chat["messages"][0]["content"])
        self.assertIn("helpful coding assistant", chat["messages"][0]["content"])
        self.assertEqual(chat["thinking"], {"type": "adaptive"})
        self.assertEqual(chat["output_config"], {"effort": "medium"})

        # Double-counted cache_read_input_tokens normalization + non-empty thinking signature
        chat_resp = {
            "id": "chatcmpl-1",
            "model": "qwen3:32b",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Done.",
                        "reasoning_content": "Checked file.",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 50,
                "prompt_tokens_details": {"cached_tokens": 800},
            },
        }
        anth = chat_response_to_anthropic(chat_resp, req_model="claude-sonnet-4-20250514")
        self.assertEqual(anth["usage"]["cache_read_input_tokens"], 800)
        self.assertEqual(anth["usage"]["input_tokens"], 200)  # 1000 - 800, no double count!
        thinking_block = next(b for b in anth["content"] if b["type"] == "thinking")
        self.assertTrue(len(thinking_block["signature"]) > 0)

    def test_codex_namespace_and_custom_apply_patch_roundtrip(self) -> None:
        body = {
            "model": "qwen3-coder",
            "input": "Fix bug in app.py",
            "tools": [
                {
                    "type": "namespace",
                    "name": "github",
                    "tools": [
                        {
                            "type": "function",
                            "name": "create_issue",
                            "description": "Create issue",
                            "parameters": {"type": "object", "properties": {"title": {"type": "string"}}},
                        }
                    ],
                },
                {
                    "type": "custom",
                    "name": "apply_patch",
                    "description": "Apply unified diff patch",
                    "format": {"type": "grammar", "definition": "start: ..."},
                },
            ],
        }
        custom_names = extract_custom_tool_names(body)
        self.assertEqual(custom_names, {"apply_patch"})
        chat, rules = responses_request_to_chat(body)
        self.assertIn("responses_flatten_namespace_tools", rules)
        self.assertIn("responses_convert_custom_tools", rules)
        names = [t["function"]["name"] for t in chat["tools"]]
        self.assertEqual(names, ["mcp__github__create_issue", "apply_patch"])

        chat_resp = {
            "id": "chatcmpl-2",
            "model": "qwen3-coder",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_patch_1",
                                "type": "function",
                                "function": {
                                    "name": "apply_patch",
                                    "arguments": json.dumps({"input": "*** Begin Patch\n*** End Patch"}),
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
        }
        resp_obj = chat_response_to_responses(
            chat_resp,
            req_model="qwen3-coder",
            custom_tool_names=custom_names,
        )
        out_item = resp_obj["output"][0]
        self.assertEqual(out_item["type"], "custom_tool_call")
        self.assertEqual(out_item["name"], "apply_patch")
        self.assertIn("*** Begin Patch", out_item["input"])

    def test_response_store_sqlite_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "responses.db")
            store1 = ResponseStore(max_entries=10, db_path=db_path)
            store1.save(
                "resp_abc",
                messages=[{"role": "user", "content": "hello"}],
                response_obj={"id": "resp_abc", "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "world"}]}]},
                custom_tool_names={"apply_patch"},
            )
            store2 = ResponseStore(max_entries=10, db_path=db_path)
            rec = store2.get("resp_abc")
            self.assertIsNotNone(rec)
            assert rec is not None
            self.assertEqual(rec["custom_tool_names"], ["apply_patch"])
            self.assertTrue(store2.delete("resp_abc"))
            self.assertIsNone(store2.get("resp_abc"))


class TestV230P1SchemaSanitizerAndContextGuard(unittest.TestCase):
    def test_schema_sanitizer_v2_allof_oneof_const_pattern_and_recursive_ref(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "complex_mcp",
                    "description": "Complex MCP schema",
                    "parameters": {
                        "type": "object",
                        "$defs": {
                            "Node": {
                                "type": "object",
                                "properties": {
                                    "name": {"type": "string"},
                                    "child": {"$ref": "#/$defs/Node"},
                                },
                            }
                        },
                        "allOf": [
                            {"properties": {"a": {"type": "string"}}, "required": ["a"]},
                            {"properties": {"b": {"const": "fixed_val"}}},
                        ],
                        "oneOf": [
                            {"type": "object", "properties": {"x": {"type": "integer"}}},
                            {"type": "object", "properties": {"y": {"type": "string"}}},
                        ],
                        "properties": {
                            "tree": {"$ref": "#/$defs/Node"},
                            "meta": {"type": "object", "patternProperties": {"^x-": {"type": "string"}}},
                            "code": {"type": "string", "pattern": "^(?=foo)[a-z]+$"},
                        },
                    },
                },
            }
        ]
        sanitized, rules = sanitize_tools(tools)
        params = sanitized[0]["function"]["parameters"]
        self.assertIn("schema_flatten_allof", rules)
        self.assertIn("schema_const_to_enum", rules)
        self.assertIn("schema_merge_oneof_with_properties", rules)
        self.assertIn("schema_strip_pattern_properties", rules)
        self.assertIn("schema_strip_unsafe_pattern", rules)
        self.assertIn("schema_break_recursive_ref", rules)
        self.assertNotIn("allOf", params)
        self.assertNotIn("oneOf", params)
        self.assertIn("a", params["properties"])
        self.assertEqual(params["properties"]["b"]["enum"], ["fixed_val"])
        self.assertIn("x", params["properties"])
        self.assertIn("y", params["properties"])
        self.assertNotIn("patternProperties", params["properties"]["meta"])
        self.assertNotIn("pattern", params["properties"]["code"])

    def test_kv_safe_tool_result_truncation_is_deterministic(self) -> None:
        huge = "HEAD_" + ("A" * 10000) + "_TAIL"
        msgs = [{"role": "tool", "tool_call_id": "c1", "content": huge}]
        out1, rules1 = truncate_tool_results(msgs, max_chars=500)
        out2, rules2 = truncate_tool_results(msgs, max_chars=500)
        self.assertEqual(out1[0]["content"], out2[0]["content"])
        self.assertIn("context_truncate_tool_result", rules1)
        self.assertLessEqual(len(out1[0]["content"]), 520)
        self.assertTrue(out1[0]["content"].startswith("HEAD_"))
        self.assertTrue(out1[0]["content"].endswith("_TAIL"))

    def test_bm25_dynamic_tool_pruning_preserves_order_and_pins(self) -> None:
        tools = [_make_tool(f"misc_tool_{i}", f"unrelated utility number {i}") for i in range(25)]
        tools[3] = _make_tool("git_commit", "Commit staged changes to git repository")
        tools[19] = _make_tool("docker_build", "Build docker container image from Dockerfile")
        messages = [{"role": "user", "content": "Please commit my staged changes to git and build the docker image"}]
        pruned, rules = prune_tools_by_relevance(tools, messages, max_tools=5)
        self.assertIn("context_prune_tools", rules)
        self.assertEqual(len(pruned), 5)
        names = [t["function"]["name"] for t in pruned]
        self.assertIn("git_commit", names)
        self.assertIn("docker_build", names)
        # Original relative order preserved (index 3 before index 19)
        self.assertLess(names.index("git_commit"), names.index("docker_build"))


class TestV230P2RepairsAndPresets(unittest.TestCase):
    def test_gemma4_call_extractor(self) -> None:
        tools = [_make_tool("get_weather", props={"city": {"type": "string"}, "units": {"type": "string"}}, req=["city"])]
        resp = {
            "id": "chatcmpl-g4",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": '<|call:get_weather{city:<|"|>Austin<|"|>,units:<|"|>metric<|"|>}|>',
                    },
                    "finish_reason": "stop",
                }
            ],
        }
        repaired, rules, errs = repair_chat_response(resp, tools)
        self.assertEqual(errs, [])
        self.assertIn("resp_extract_gemma4_call_content", rules)
        tc = repaired["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(tc["function"]["name"], "get_weather")
        self.assertEqual(json.loads(tc["function"]["arguments"]), {"city": "Austin", "units": "metric"})

    def test_turn2_xml_arguments_repair(self) -> None:
        msgs = [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_xml",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": "<parameter=path>src/main.py</parameter><parameter=limit>50</parameter>",
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_xml", "content": "ok"},
        ]
        out, rules = normalize_messages(msgs)
        self.assertIn("req_repair_history_tool_arguments", rules)
        parsed = json.loads(out[0]["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(parsed["path"], "src/main.py")
        self.assertEqual(parsed["limit"], 50)

    def test_sse_whitespace_loop_abort_and_reasoning_salvage(self) -> None:
        async def _fake_lines():
            yield 'data: {"id":"1","choices":[{"index":0,"delta":{"reasoning":"Final thoughts"}}]}'
            yield 'data: {"id":"1","choices":[{"index":0,"delta":{"content":"' + (" " * 140) + '"}}]}'
            yield "data: [DONE]"

        import asyncio

        async def _collect():
            chunks = []
            async for c in guard_sse_line_stream(_fake_lines()):
                chunks.append(c.decode("utf-8"))
            return "".join(chunks)

        joined = asyncio.run(_collect())
        self.assertIn("reasoning_content", joined)
        self.assertNotIn(" " * 80, joined)
        self.assertIn("Final thoughts", joined)
        self.assertIn("[DONE]", joined)

    def test_cli_presets_and_v230_flags(self) -> None:
        parser = build_parser()
        args = parser.parse_args(
            ["serve", "--num-ctx", "32768", "--keep-alive", "15m", "--max-tool-result-chars", "8000", "--max-tools", "25"]
        )
        self.assertEqual(args.num_ctx, 32768)
        self.assertEqual(args.keep_alive, "15m")
        self.assertEqual(args.max_tool_result_chars, 8000)
        self.assertEqual(args.max_tools, 25)

        for preset in ("claude-code", "codex"):
            toml_text = generate_preset_config_toml(preset)
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / f"{preset}.toml"
                p.write_text(toml_text, encoding="utf-8")
                cfg = load_config_from_toml(p)
                self.assertTrue(len(cfg.backends) >= 1)
                self.assertTrue(len(cfg.model_overrides) >= 1)


class TestV230ProxyEndToEnd(unittest.IsolatedAsyncioTestCase):
    async def test_ollama_native_bridge_and_fallback_chain_and_stats(self) -> None:
        seen_paths: list[str] = []
        seen_models: list[str] = []

        def primary_handler(request: httpx.Request) -> httpx.Response:
            seen_paths.append(request.url.path)
            if request.url.path == "/api/chat":
                body = json.loads(request.content)
                seen_models.append(body.get("model", ""))
                if body.get("model") == "trigger-oom":
                    return httpx.Response(500, json={"error": "CUDA out of memory"})
                assert body["options"]["num_ctx"] == 32768
                return httpx.Response(
                    200,
                    json={
                        "model": body["model"],
                        "message": {"role": "assistant", "content": "Native Ollama OK"},
                        "prompt_eval_count": 500,
                        "eval_count": 100,
                        "done_reason": "stop",
                    },
                )
            return httpx.Response(404)

        def backup_handler(request: httpx.Request) -> httpx.Response:
            seen_paths.append("backup:" + request.url.path)
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-backup",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": "backup-model",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Recovered via fallback"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 40, "total_tokens": 240},
                },
            )

        cfg = ProxyConfig(
            upstream_url="http://127.0.0.1:11434",
            backends={
                "ollama": BackendTarget(name="ollama", url="http://127.0.0.1:11434", profile="ollama"),
                "backup": BackendTarget(name="backup", url="https://api.example.com", profile="cloud"),
            },
            model_overrides=[
                ModelOverride(pattern="claude-haiku*", backend="ollama", target_model="qwen3:8b", num_ctx=32768, keep_alive="10m", fallback=["backup"]),
                ModelOverride(pattern="trigger-oom", backend="ollama", num_ctx=32768, fallback=["backup"]),
            ],
        )
        app = create_app(cfg)
        app.state.clients = {
            "ollama": httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(primary_handler)),
            "backup": httpx.AsyncClient(base_url="https://api.example.com", transport=httpx.MockTransport(backup_handler)),
        }
        app.state.clients["default"] = app.state.clients["ollama"]
        app.state.http = app.state.clients["ollama"]

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            # 1. Alias claude-haiku* -> qwen3:8b via native Ollama /api/chat with num_ctx=32768
            r1 = await client.post(
                "/v1/chat/completions",
                json={"model": "claude-haiku-3-5", "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(r1.json()["choices"][0]["message"]["content"], "Native Ollama OK")
            self.assertIn("/api/chat", seen_paths)
            self.assertIn("qwen3:8b", seen_models)

            # 2. Fallback chain on upstream 500 OOM
            r2 = await client.post(
                "/v1/chat/completions",
                json={"model": "trigger-oom", "messages": [{"role": "user", "content": "help"}]},
            )
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(r2.json()["choices"][0]["message"]["content"], "Recovered via fallback")
            self.assertIn("backup:/v1/chat/completions", seen_paths)

            # 3. Stats & Inspector UI include fallback_recoveries, avg_tps, estimated_cloud_usd_saved
            st = (await client.get("/_callbrace/stats")).json()
            self.assertEqual(st["fallback_recoveries"], 1)
            self.assertGreater(st["estimated_cloud_usd_saved"], 0)
            ui = (await client.get("/_callbrace/ui")).text
            self.assertIn("Est. Cloud Saved", ui)

        for cli in app.state.clients.values():
            await cli.aclose()

    async def test_stateful_responses_previous_response_id_chaining(self) -> None:
        captured_messages: list[list[dict[str, Any]]] = []

        def mock_upstream(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            captured_messages.append(body["messages"])
            turn = len(captured_messages)
            return httpx.Response(
                200,
                json={
                    "id": f"chatcmpl-{turn}",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": "qwen3-coder",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": f"Reply {turn}"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
                },
            )

        cfg = ProxyConfig(upstream_url="http://127.0.0.1:8080")
        app = create_app(cfg)
        mock_cli = httpx.AsyncClient(base_url="http://127.0.0.1:8080", transport=httpx.MockTransport(mock_upstream))
        app.state.clients = {"default": mock_cli}
        app.state.http = mock_cli

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            r1 = await client.post("/v1/responses", json={"model": "qwen3-coder", "input": "First question"})
            self.assertEqual(r1.status_code, 200)
            resp1_id = r1.json()["id"]

            # GET stored response
            rg = await client.get(f"/v1/responses/{resp1_id}")
            self.assertEqual(rg.status_code, 200)
            self.assertEqual(rg.json()["id"], resp1_id)

            # Turn 2 chains via previous_response_id
            r2 = await client.post(
                "/v1/responses",
                json={"model": "qwen3-coder", "previous_response_id": resp1_id, "input": "Follow-up question"},
            )
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(r2.json()["previous_response_id"], resp1_id)
            self.assertEqual(len(captured_messages[1]), 3)
            self.assertEqual(captured_messages[1][0]["content"], "First question")
            self.assertEqual(captured_messages[1][1]["content"], "Reply 1")
            self.assertEqual(captured_messages[1][2]["content"], "Follow-up question")

            # DELETE stored response
            rd = await client.delete(f"/v1/responses/{resp1_id}")
            self.assertEqual(rd.status_code, 200)
            self.assertTrue(rd.json()["deleted"])

        await mock_cli.aclose()




class TestV230AuditRegressions(unittest.TestCase):
    """Regression suite covering every P0/P1/P2 finding from the v2.3.0 pre-release audit."""

    def test_gemma4_unknown_tool_ignored_and_string_colon_and_pipe_preserved(self) -> None:
        tools = [_make_tool("get_weather", props={"city": {"type": "string"}, "note": {"type": "string"}}, req=["city"])]
        # 1. Unknown tool name in call:foo{...} must NOT be extracted when known_tools is set
        resp_unknown = {
            "id": "chatcmpl-g4-unk",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "In Elixir you can write call:unknown_fn{x:1} |> IO.inspect()",
                    },
                    "finish_reason": "stop",
                }
            ],
        }
        repaired_u, rules_u, _ = repair_chat_response(resp_unknown, tools)
        self.assertIsNone(repaired_u["choices"][0]["message"].get("tool_calls"))
        self.assertIn("|> IO.inspect()", repaired_u["choices"][0]["message"]["content"])

        # 2. Known tool with ",word:" inside quoted string value must NOT corrupt string
        resp_str = {
            "id": "chatcmpl-g4-str",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": '<|call:get_weather{city:<|"|>Austin<|"|>,note:<|"|>see: http://a,key:val<|"|>}|> and x |> y',
                    },
                    "finish_reason": "stop",
                }
            ],
        }
        repaired_s, rules_s, errs_s = repair_chat_response(resp_str, tools)
        self.assertEqual(errs_s, [])
        tc = repaired_s["choices"][0]["message"]["tool_calls"][0]
        args = json.loads(tc["function"]["arguments"])
        self.assertEqual(args["city"], "Austin")
        self.assertEqual(args["note"], "see: http://a,key:val")
        # Pipe operator in surrounding prose must remain intact
        self.assertIn("x |> y", repaired_s["choices"][0]["message"]["content"] or "")

    def test_turn2_malformed_json_with_literal_xml_not_overwritten(self) -> None:
        msgs = [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_j1",
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": '{"path": "doc.xml", "body": "<parameter=x>1</parameter>",}',
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_j1", "content": "ok"},
        ]
        out, _ = normalize_messages(msgs)
        parsed = json.loads(out[0]["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(parsed["path"], "doc.xml")
        self.assertEqual(parsed["body"], "<parameter=x>1</parameter>")

    def test_schema_oneof_discriminated_union_enum_and_const_null_and_apostrophe_pattern(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "union_tool",
                    "description": "Discriminated union",
                    "parameters": {
                        "type": "object",
                        "oneOf": [
                            {"type": "object", "properties": {"kind": {"enum": ["file"]}, "path": {"type": "string"}}},
                            {"type": "object", "properties": {"kind": {"enum": ["url"]}, "href": {"type": "string"}}},
                        ],
                        "properties": {
                            "nullable_const": {"const": None},
                            "person_name": {"type": "string", "pattern": "^[A-Za-z' -]+$"},
                        },
                    },
                },
            }
        ]
        sanitized, _ = sanitize_tools(tools)
        params = sanitized[0]["function"]["parameters"]
        self.assertEqual(params["properties"]["kind"]["enum"], ["file", "url"])
        self.assertEqual(params["properties"]["nullable_const"]["type"], "null")
        self.assertEqual(params["properties"]["person_name"]["pattern"], "^[A-Za-z' -]+$")

    def test_context_guard_non_mutating_small_max_chars_list_blocks_and_unicode_bm25(self) -> None:
        # Non-mutating + max_chars < 64 + list-of-blocks
        orig_msgs = [
            {"role": "tool", "tool_call_id": "c1", "content": "A" * 200},
            {"role": "tool", "tool_call_id": "c2", "content": [{"type": "text", "text": "B" * 200}]},
        ]
        snap = json.dumps(orig_msgs)
        out, rules = truncate_tool_results(orig_msgs, max_chars=40)
        self.assertEqual(json.dumps(orig_msgs), snap)
        self.assertIn("context_truncate_tool_result", rules)
        self.assertLessEqual(len(out[0]["content"]), 40)
        self.assertLessEqual(len(out[1]["content"][0]["text"]), 40)

        # Russian/Cyrillic BM25 + forced tool_choice priority > history > BM25
        tools = [_make_tool(f"misc_{i}", f"прочий инструмент {i}") for i in range(12)]
        tools[2] = _make_tool("weather_ru", "Получить погоду и прогноз для города")
        tools[9] = _make_tool("forced_fn", "Special forced function")
        msgs = [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "misc_5", "arguments": "{}"}}],
            },
            {"role": "user", "content": "Покажи погоду для города Москва"},
        ]
        pruned, _ = prune_tools_by_relevance(
            tools,
            msgs,
            max_tools=3,
            tool_choice={"type": "function", "function": {"name": "forced_fn"}},
        )
        names = [t["function"]["name"] for t in pruned]
        self.assertEqual(len(names), 3)
        self.assertIn("forced_fn", names)
        self.assertIn("misc_5", names)
        self.assertIn("weather_ru", names)

    def test_ollama_turn2_tool_name_invalid_num_ctx_remote_image_and_thinking_disabled(self) -> None:
        # Turn 2 tool_name inferred from tool_call_id + invalid num_ctx string safely ignored
        payload = {
            "model": "qwen3:8b",
            "num_ctx": "not-an-int",
            "messages": [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call_xyz", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
                    ],
                },
                {"role": "tool", "tool_call_id": "call_xyz", "content": "file data"},
            ],
        }
        native = openai_chat_to_ollama_native(payload, num_ctx=16384)
        self.assertEqual(native["messages"][1]["tool_name"], "read_file")
        self.assertEqual(native["options"]["num_ctx"], 16384)

        # Remote http(s) image_url bypasses native bridge so image is not dropped
        remote_img_payload = {
            "model": "gemma3:12b",
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": "https://example.com/pic.png"}}],
                }
            ],
        }
        self.assertFalse(should_use_ollama_native_chat(remote_img_payload, profile="ollama", num_ctx=32768))

        # thinking_disabled clears reasoning_effort across profiles
        p_vllm = {"model": "qwen3", "thinking": {"type": "disabled"}, "reasoning_effort": "high", "messages": []}
        _, disabled = translate_thinking_params(p_vllm, "vllm")
        self.assertTrue(disabled)
        self.assertNotIn("reasoning_effort", p_vllm)
        self.assertIs(p_vllm["chat_template_kwargs"]["enable_thinking"], False)

    def test_response_store_parent_dir_pruning_reasoning_sse_and_ns_tool_choice(self) -> None:
        from callbrace.responses_adapter import responses_to_sse_chunks

        with tempfile.TemporaryDirectory() as tmp:
            nested_db = str(Path(tmp) / "nested" / "dir" / "resp.db")
            store = ResponseStore(max_entries=16, db_path=nested_db)
            for i in range(20):
                store.save(f"resp_{i}", messages=[], response_obj={"id": f"resp_{i}", "output": []})
            import sqlite3
            conn = sqlite3.connect(nested_db)
            try:
                count = conn.execute("SELECT COUNT(*) FROM responses").fetchone()[0]
            finally:
                conn.close()
            self.assertLessEqual(count, 16)

        # Namespace tool_choice resolution
        chat, _ = responses_request_to_chat(
            {
                "model": "qwen3",
                "input": "hi",
                "tools": [
                    {
                        "type": "namespace",
                        "name": "git",
                        "tools": [{"type": "function", "name": "status", "parameters": {"type": "object"}}],
                    }
                ],
                "tool_choice": {"type": "function", "name": "status"},
            }
        )
        self.assertEqual(chat["tool_choice"]["function"]["name"], "mcp__git__status")

        # Reasoning SSE lifecycle events
        resp_obj = {
            "id": "resp_r1",
            "status": "completed",
            "output": [
                {"id": "rs_1", "type": "reasoning", "summary": [{"type": "summary_text", "text": "Step 1"}]}
            ],
        }
        sse_text = b"".join(responses_to_sse_chunks(resp_obj)).decode("utf-8")
        self.assertIn("response.reasoning_summary_part.added", sse_text)
        self.assertIn("response.reasoning_summary_text.delta", sse_text)
        self.assertIn("Step 1", sse_text)
        self.assertIn("response.reasoning_summary_part.done", sse_text)

    def test_anthropic_custom_without_schema_stripped_and_cache_read_not_double_subtracted(self) -> None:
        chat, rules = anthropic_request_to_chat(
            {
                "model": "claude-sonnet-4",
                "max_tokens": 128,
                "tools": [{"type": "custom", "name": "no_schema_tool"}],
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
        self.assertIn("anthropic_strip_server_tools", rules)
        self.assertNotIn("tools", chat)

        # When backend already provides cache_read_input_tokens (not prompt_tokens_details.cached_tokens),
        # do NOT subtract from input_tokens
        anth = chat_response_to_anthropic(
            {
                "id": "c1",
                "model": "claude-sonnet-4",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 200, "completion_tokens": 10, "cache_read_input_tokens": 800},
            },
            req_model="claude-sonnet-4",
        )
        self.assertEqual(anth["usage"]["input_tokens"], 200)
        self.assertEqual(anth["usage"]["cache_read_input_tokens"], 800)

    def test_sse_whitespace_finish_reason_length_and_thinking_disabled_gating(self) -> None:
        import asyncio

        async def _ws_lines():
            yield 'data: {"id":"1","choices":[{"index":0,"delta":{"content":"ok' + (" " * 70) + '"}}]}'
            yield 'data: {"id":"1","choices":[{"index":0,"delta":{"content":"' + (" " * 70) + '"}}]}'
            yield "data: [DONE]"

        async def _trunc_think_lines():
            yield 'data: {"id":"2","choices":[{"index":0,"delta":{"reasoning_content":"secret thinking"}}]}'
            yield "data: [DONE]"

        async def _run(gen, **kw):
            return "".join([c.decode("utf-8") async for c in guard_sse_line_stream(gen, **kw)])

        ws_out = asyncio.run(_run(_ws_lines()))
        self.assertIn('"finish_reason": "length"', ws_out)

        # When thinking_disabled=False, truncated reasoning must NOT be salvaged into content
        enabled_out = asyncio.run(_run(_trunc_think_lines(), thinking_disabled=False))
        self.assertNotIn('"content": "secret thinking"', enabled_out)

        # When thinking_disabled=True, reasoning IS salvaged into content
        disabled_out = asyncio.run(_run(_trunc_think_lines(), thinking_disabled=True))
        self.assertIn('"content": "secret thinking"', disabled_out)

    def test_stats_excludes_cloud_savings_and_tiny_latency_tps_and_ui_has_no_inline_onclick(self) -> None:
        from callbrace.inspector_ui import render_inspector_html
        from callbrace.stats import RepairStats

        st = RepairStats()
        st.record(model="gpt-4o", has_tools=False, rules=[], prompt_tokens=10000, completion_tokens=500, latency_seconds=0.002, is_cloud=True)
        snap = st.snapshot()
        self.assertEqual(snap["estimated_cloud_usd_saved"], 0.0)
        self.assertEqual(snap["last_tps"], 0.0)
        self.assertEqual(snap["avg_tps"], 0.0)

        html = render_inspector_html()
        self.assertNotIn('onclick="toggleCard', html)
        self.assertNotIn('onclick="event.stopPropagation(); exportTrace', html)
        self.assertIn('data-action="toggle"', html)
        self.assertIn('data-action="export"', html)


class TestV230AuditProxyEndToEnd(unittest.IsolatedAsyncioTestCase):
    async def test_retry_preserves_ollama_native_num_ctx_and_cross_profile_fallback_and_stream_fallback(self) -> None:
        seen_ollama_paths: list[str] = []
        seen_cloud_bodies: list[dict[str, Any]] = []
        ollama_calls = 0

        def ollama_handler(request: httpx.Request) -> httpx.Response:
            nonlocal ollama_calls
            seen_ollama_paths.append(request.url.path)
            ollama_calls += 1
            body = json.loads(request.content)
            if request.url.path == "/api/chat":
                # First call returns bad tool args to trigger 1-shot retry; second call succeeds
                if ollama_calls == 1:
                    return httpx.Response(
                        200,
                        json={
                            "model": body["model"],
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [{"function": {"name": "get_weather", "arguments": {}}}],
                            },
                            "done_reason": "stop",
                        },
                    )
                assert body["options"]["num_ctx"] == 32768
                return httpx.Response(
                    200,
                    json={
                        "model": body["model"],
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{"function": {"name": "get_weather", "arguments": {"query": "Austin"}}}],
                        },
                        "done_reason": "stop",
                    },
                )
            return httpx.Response(500, json={"error": "boom"})

        def vllm_down_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, json={"error": "overloaded"})

        def cloud_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            seen_cloud_bodies.append(body)
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-cloud",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": body["model"],
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Cloud OK"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                },
            )

        cfg = ProxyConfig(
            upstream_url="http://127.0.0.1:11434",
            backends={
                "ollama": BackendTarget(name="ollama", url="http://127.0.0.1:11434", profile="ollama"),
                "vllm": BackendTarget(name="vllm", url="http://127.0.0.1:8000", profile="vllm"),
                "cloud": BackendTarget(name="cloud", url="https://api.openai.com", profile="cloud"),
            },
            model_overrides=[
                ModelOverride(pattern="qwen3:8b", backend="ollama", num_ctx=32768, max_retries=1),
                ModelOverride(pattern="vllm/*", backend="vllm", fallback=["cloud/gpt-4o"]),
            ],
        )
        app = create_app(cfg)
        app.state.clients = {
            "ollama": httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(ollama_handler)),
            "vllm": httpx.AsyncClient(base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(vllm_down_handler)),
            "cloud": httpx.AsyncClient(base_url="https://api.openai.com", transport=httpx.MockTransport(cloud_handler)),
        }
        app.state.clients["default"] = app.state.clients["ollama"]
        app.state.http = app.state.clients["ollama"]

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            # 1. Retry on Ollama must stay on /api/chat and preserve num_ctx=32768
            r1 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "qwen3:8b",
                    "messages": [{"role": "user", "content": "weather in Austin"}],
                    "tools": [_make_tool("get_weather")],
                },
            )
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(seen_ollama_paths, ["/api/chat", "/api/chat"])

            # 2. Cross-profile streaming fallback (vllm -> cloud) strips chat_template_kwargs and streams SSE
            r2 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "vllm/qwen3-32b",
                    "stream": True,
                    "thinking": {"type": "enabled", "budget_tokens": 8192},
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            self.assertEqual(r2.status_code, 200)
            self.assertIn("Cloud OK", r2.text)
            self.assertIn("[DONE]", r2.text)
            self.assertEqual(len(seen_cloud_bodies), 1)
            self.assertNotIn("chat_template_kwargs", seen_cloud_bodies[0])
            self.assertEqual(seen_cloud_bodies[0].get("reasoning_effort"), "high")

            # 3. /_callbrace/routes exposes v2.3.0 fields
            routes_json = (await client.get("/_callbrace/routes")).json()
            self.assertEqual(routes_json["backends"]["vllm"]["profile"], "vllm")
            self.assertEqual(routes_json["model_overrides"][0]["num_ctx"], 32768)

        for cli in app.state.clients.values():
            await cli.aclose()

    async def test_ollama_native_malformed_json_200_does_not_crash(self) -> None:
        def broken_ollama(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text="<html>bad gateway</html>", headers={"content-type": "text/html"})

        cfg = ProxyConfig(
            upstream_url="http://127.0.0.1:11434",
            num_ctx=32768,
        )
        app = create_app(cfg)
        cli = httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(broken_ollama))
        app.state.clients = {"default": cli}
        app.state.http = cli

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            r = await client.post(
                "/v1/chat/completions",
                json={"model": "qwen3:8b", "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(r.status_code, 200)
            self.assertIn("bad gateway", r.text)

        await cli.aclose()


if __name__ == "__main__":
    unittest.main()


class TestV230LiveRegressionFixes(unittest.IsolatedAsyncioTestCase):
    async def test_no_thinking_400_fallback_and_cache_for_non_thinking_ollama_models(self) -> None:
        seen_payloads: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            seen_payloads.append(body)
            if "think" in body or "reasoning_effort" in body:
                return httpx.Response(
                    400,
                    json={"error": '"qwen2.5-coder:14b" does not support thinking'},
                )
            return httpx.Response(
                200,
                json={
                    "model": "qwen2.5-coder:14b",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"function": {"name": "read_file", "arguments": {"path": "app.py"}}}
                        ],
                    },
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 80,
                    "eval_count": 20,
                },
            )

        cfg = ProxyConfig(upstream_url="http://127.0.0.1:11434", num_ctx=32768)
        app = create_app(cfg, transport=httpx.MockTransport(handler))
        async with app.router.lifespan_context(app), httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            payload = {
                "model": "qwen2.5-coder:14b",
                "max_tokens": 256,
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "low"},
                "tools": [
                    {
                        "name": "read_file",
                        "description": "Read file",
                        "input_schema": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["path"],
                        },
                    }
                ],
                "messages": [{"role": "user", "content": "Read app.py"}],
            }
            r1 = await client.post("/v1/messages", json=payload)
            self.assertEqual(r1.status_code, 200)
            self.assertIn("compat_no_thinking_fallback", r1.headers.get("x-callbrace-rules", ""))
            # First call had think, retry stripped it
            self.assertEqual(len(seen_payloads), 2)
            self.assertIn("think", seen_payloads[0])
            self.assertNotIn("think", seen_payloads[1])
            self.assertNotIn("reasoning_effort", seen_payloads[1])

            # Second request should skip think immediately via cache (only 1 upstream call)
            r2 = await client.post("/v1/messages", json=payload)
            self.assertEqual(r2.status_code, 200)
            self.assertIn("compat_no_thinking_cached", r2.headers.get("x-callbrace-rules", ""))
            self.assertEqual(len(seen_payloads), 3)
            self.assertNotIn("think", seen_payloads[2])
