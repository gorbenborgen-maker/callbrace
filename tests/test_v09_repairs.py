"""Regression tests for CallBrace v0.9.0 llama.cpp GBNF empty-object properties sanitizer."""

from __future__ import annotations

import unittest

from callbrace.schema_sanitizer import sanitize_tools


class TestV09EmptyObjectProperties(unittest.TestCase):
    def test_nested_empty_object_properties_opened_for_gbnf(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "http_request",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "url": {"type": "string"},
                            "headers": {"type": "object", "properties": {}},
                            "body": {"type": "object", "properties": {}},
                        },
                        "required": ["url"],
                    },
                },
            }
        ]
        sanitized, rules = sanitize_tools(tools)
        self.assertIn("schema_open_empty_object_properties", rules)
        props = sanitized[0]["function"]["parameters"]["properties"]
        self.assertEqual(props["headers"], {"type": "object", "additionalProperties": True})
        self.assertEqual(props["body"], {"type": "object", "additionalProperties": True})

    def test_explicit_closed_object_preserved(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "strict_tool",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "empty_only": {
                                "type": "object",
                                "properties": {},
                                "additionalProperties": False,
                            }
                        },
                    },
                },
            }
        ]
        sanitized, rules = sanitize_tools(tools)
        self.assertNotIn("schema_open_empty_object_properties", rules)
        props = sanitized[0]["function"]["parameters"]["properties"]
        self.assertEqual(
            props["empty_only"],
            {"type": "object", "properties": {}, "additionalProperties": False},
        )

    def test_root_zero_arg_tool_keeps_empty_properties(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_time",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
        sanitized, rules = sanitize_tools(tools)
        self.assertNotIn("schema_open_empty_object_properties", rules)
        self.assertEqual(sanitized[0]["function"]["parameters"], {"type": "object", "properties": {}})


if __name__ == "__main__":
    unittest.main()
