"""Regression tests for CallBrace v0.8.0 llama.cpp Jinja template compatibility."""

from __future__ import annotations

import unittest

from callbrace.prompt_tools import (
    convert_payload_to_prompt_tools,
    is_no_tools_400,
    should_default_prompt_tools,
)


class TestV08LlamaCppPromptTools(unittest.TestCase):
    def test_gemma3_and_hf_gguf_names_route_to_prompt_tools(self) -> None:
        self.assertTrue(should_default_prompt_tools("bartowski/google_gemma-3-12b-it-GGUF:Q4_K_M"))
        self.assertTrue(should_default_prompt_tools("gemma3:12b"))
        self.assertTrue(should_default_prompt_tools("bartowski/microsoft_Phi-4-mini-instruct-GGUF:Q4_K_M"))
        self.assertTrue(should_default_prompt_tools("bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF:Q4_K_M"))
        self.assertFalse(should_default_prompt_tools("gemma4:12b"))
        self.assertFalse(should_default_prompt_tools("bartowski/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M"))

    def test_llama_server_jinja_parser_400_triggers_fallback(self) -> None:
        err = (
            '{"error":{"code":400,"message":"Unable to generate parser for this template. '
            'Automatic parser generation failed: Error: Jinja Exception: '
            'Conversation roles must alternate user/assistant/user/assistant/..."}}'
        )
        self.assertTrue(is_no_tools_400(400, err))
        self.assertFalse(is_no_tools_400(500, err))

    def test_prompt_tools_merges_consecutive_user_roles_for_strict_jinja(self) -> None:
        payload = {
            "model": "bartowski/google_gemma-3-12b-it-GGUF:Q4_K_M",
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "Read a file",
                        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                    },
                }
            ],
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "List files first."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "list_dir", "arguments": '{"path": "."}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": '["README.md"]'},
                {"role": "user", "content": "Now read README.md"},
            ],
        }
        converted = convert_payload_to_prompt_tools(payload)
        roles = [m["role"] for m in converted["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant", "user"])
        self.assertIn("<tool_result>", converted["messages"][-1]["content"])
        self.assertIn("Now read README.md", converted["messages"][-1]["content"])


if __name__ == "__main__":
    unittest.main()
