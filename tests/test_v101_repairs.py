"""Regression tests for CallBrace v1.0.1 OpenAI content-part array flattening."""

from __future__ import annotations

import unittest

from callbrace.prompt_tools import convert_payload_to_prompt_tools
from callbrace.request_normalizer import normalize_messages


class TestV101ContentPartFlattening(unittest.TestCase):
    def test_flattens_text_only_content_parts_in_request_normalizer(self):
        msgs = [
            {"role": "system", "content": [{"type": "text", "text": "You are a coding agent."}]},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "List the files in this folder."},
                    {"type": "text", "text": "Be concise."},
                ],
            },
        ]
        out, rules = normalize_messages(msgs)
        self.assertEqual(out[0]["content"], "You are a coding agent.")
        self.assertEqual(out[1]["content"], "List the files in this folder.\nBe concise.")
        self.assertIn("req_flatten_text_content_parts", rules)

    def test_preserves_multimodal_image_content_parts(self):
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this screenshot?"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
                ],
            }
        ]
        out, rules = normalize_messages(msgs)
        self.assertIsInstance(out[0]["content"], list)
        self.assertEqual(len(out[0]["content"]), 2)
        self.assertNotIn("req_flatten_text_content_parts", rules)

    def test_prompt_tools_extracts_text_from_content_parts_without_python_repr(self):
        payload = {
            "model": "gemma3:12b",
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": "System instructions."}]},
                {"role": "user", "content": [{"type": "text", "text": "Inspect the directory."}]},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "ls",
                        "description": "List directory contents",
                        "parameters": {"type": "object", "properties": {"dir": {"type": "string"}}},
                    },
                }
            ],
        }
        out = convert_payload_to_prompt_tools(payload)
        self.assertIn("System instructions.", out["messages"][0]["content"])
        self.assertNotIn("'type': 'text'", out["messages"][0]["content"])
        self.assertEqual(out["messages"][1]["content"], "Inspect the directory.")


if __name__ == "__main__":
    unittest.main()
