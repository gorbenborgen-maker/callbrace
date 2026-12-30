"""Unit tests for callbrace.schema_sanitizer."""

from __future__ import annotations

import unittest

from callbrace.schema_sanitizer import sanitize_tools


class TestSchemaSanitizer(unittest.TestCase):
    def test_fixes_missing_type_and_empty_not(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "whois_ip",
                    "parameters": {
                        "$schema": "http://json-schema.org/draft-07/schema#",
                        "type": "object",
                        "properties": {
                            "ip": {"title": "Ip", "description": ""},
                            "tag": {"type": "string", "not": {}},
                        },
                        "required": ["ip", "ghost_key"],
                    },
                },
            }
        ]
        sanitized, rules = sanitize_tools(tools)
        params = sanitized[0]["function"]["parameters"]
        self.assertNotIn("$schema", params)
        self.assertEqual(params["properties"]["ip"]["type"], "string")
        self.assertNotIn("not", params["properties"]["tag"])
        self.assertEqual(params["required"], ["ip"])
        self.assertIn("schema_infer_missing_type", rules)
        self.assertIn("schema_strip_empty_not", rules)
        self.assertIn("schema_prune_unknown_required", rules)

    def test_flattens_nullable_anyof_and_type_list(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "assignee": {
                                "anyOf": [{"type": "string"}, {"type": "null"}],
                                "description": "Optional owner",
                            },
                            "format": {"type": ["string", "null"]},
                        },
                    },
                },
            }
        ]
        sanitized, rules = sanitize_tools(tools)
        props = sanitized[0]["function"]["parameters"]["properties"]
        self.assertEqual(props["assignee"]["type"], "string")
        self.assertNotIn("anyOf", props["assignee"])
        self.assertEqual(props["assignee"]["description"], "Optional owner")
        self.assertEqual(props["format"]["type"], "string")
        self.assertIn("schema_flatten_nullable_anyOf", rules)
        self.assertIn("schema_flatten_type_list", rules)

    def test_inlines_local_defs_ref(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "create_reminder",
                    "parameters": {
                        "type": "object",
                        "$defs": {
                            "Meta": {
                                "type": "object",
                                "properties": {"priority": {"type": "integer"}},
                                "required": ["priority"],
                            }
                        },
                        "properties": {
                            "title": {"type": "string"},
                            "meta": {"$ref": "#/$defs/Meta"},
                        },
                        "required": ["title", "meta"],
                    },
                },
            }
        ]
        sanitized, rules = sanitize_tools(tools)
        params = sanitized[0]["function"]["parameters"]
        self.assertNotIn("$defs", params)
        self.assertEqual(params["properties"]["meta"]["type"], "object")
        self.assertEqual(
            params["properties"]["meta"]["properties"]["priority"]["type"], "integer"
        )
        self.assertIn("schema_inline_ref", rules)


if __name__ == "__main__":
    unittest.main()
