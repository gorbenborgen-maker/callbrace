"""Unit tests for callbrace.request_normalizer."""

from __future__ import annotations

import json
import unittest

from callbrace.request_normalizer import normalize_messages


class TestRequestNormalizer(unittest.TestCase):
    def test_stringifies_turn2_object_arguments(self) -> None:
        messages = [
            {"role": "user", "content": "Read config"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": {"path": "config.toml"},
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": {"ok": True}},
        ]
        norm, rules = normalize_messages(messages)
        args = norm[1]["tool_calls"][0]["function"]["arguments"]
        self.assertIsInstance(args, str)
        self.assertEqual(json.loads(args), {"path": "config.toml"})
        self.assertIsInstance(norm[2]["content"], str)
        self.assertIn("req_stringify_tool_arguments", rules)
        self.assertIn("req_stringify_tool_content", rules)

    def test_synthesizes_and_links_missing_call_ids(self) -> None:
        messages = [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "",
                        "function": {"name": "list_dir", "arguments": '{"path": "."}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "", "content": "a.py"},
        ]
        norm, rules = normalize_messages(messages)
        call_id = norm[0]["tool_calls"][0]["id"]
        self.assertTrue(call_id.startswith("call_"))
        self.assertEqual(norm[0]["tool_calls"][0]["type"], "function")
        self.assertEqual(norm[1]["tool_call_id"], call_id)
        self.assertIn("req_synthesize_history_call_id", rules)
        self.assertIn("req_link_missing_tool_call_id", rules)

    def test_rescues_orphaned_tool_message(self) -> None:
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "tool", "tool_call_id": "", "content": "stale output"},
        ]
        norm, rules = normalize_messages(messages)
        self.assertEqual(norm[1]["role"], "user")
        self.assertIn("stale output", norm[1]["content"])
        self.assertIn("req_rescue_orphaned_tool_message", rules)


if __name__ == "__main__":
    unittest.main()
