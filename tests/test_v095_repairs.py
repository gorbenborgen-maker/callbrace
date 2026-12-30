"""Regression tests for CallBrace v0.9.5 protocol repairs."""

from __future__ import annotations

import json
import unittest

from callbrace.json_repair import repair_json_object
from callbrace.prompt_tools import should_default_prompt_tools
from callbrace.response_repair import repair_chat_response


class TestV095Repairs(unittest.TestCase):
    def test_mistral_7b_instruct_gguf_defaults_to_prompt_tools_but_ollama_mistral_stays_native(self):
        self.assertTrue(
            should_default_prompt_tools("bartowski/Mistral-7B-Instruct-v0.3-GGUF:Q4_K_M")
        )
        self.assertTrue(
            should_default_prompt_tools("Mistral_7B_Instruct_v0.3.gguf")
        )
        # Ollama's native mistral:7b template works directly and must stay native
        self.assertFalse(should_default_prompt_tools("mistral:7b"))
        self.assertFalse(should_default_prompt_tools("mistral-small:24b"))

    def test_nested_xml_tool_call_with_name_and_arguments_tags(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "start_line": {"type": "integer"},
                            "end_line": {"type": "integer"},
                        },
                        "required": ["path"],
                    },
                },
            }
        ]
        resp = {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": (
                            "<tool_call>\n"
                            "  <name>read_file</name>\n"
                            "  <arguments>\n"
                            "    <path>server.py</path>\n"
                            "    <start_line>1</start_line>\n"
                            "    <end_line>25</end_line>\n"
                            "  </arguments>\n"
                            "</tool_call>"
                        ),
                    },
                }
            ]
        }
        repaired, rules, errors = repair_chat_response(resp, tools)
        self.assertEqual(errors, [])
        tcs = repaired["choices"][0]["message"]["tool_calls"]
        self.assertEqual(len(tcs), 1)
        self.assertEqual(tcs[0]["function"]["name"], "read_file")
        args = json.loads(tcs[0]["function"]["arguments"])
        self.assertEqual(args, {"path": "server.py", "start_line": 1, "end_line": 25})
        self.assertIn("resp_extract_xml_tool_call_content", rules)

    def test_nested_xml_tool_call_with_tool_name_and_quoted_regex(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "grep_search",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "pattern": {"type": "string"},
                            "directory": {"type": "string"},
                            "case_sensitive": {"type": "boolean"},
                        },
                        "required": ["pattern"],
                    },
                },
            }
        ]
        resp = {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": (
                            "<tool_call>\n"
                            "  <tool_name>grep_search</tool_name>\n"
                            "  <arguments>\n"
                            '    <pattern>"\\d+\\.\\d+"</pattern>\n'
                            '    <directory>"docs"</directory>\n'
                            "    <case_sensitive>false</case_sensitive>\n"
                            "  </arguments>\n"
                            "</tool_call>"
                        ),
                    },
                }
            ]
        }
        repaired, rules, errors = repair_chat_response(resp, tools)
        self.assertEqual(errors, [])
        tcs = repaired["choices"][0]["message"]["tool_calls"]
        self.assertEqual(len(tcs), 1)
        self.assertEqual(tcs[0]["function"]["name"], "grep_search")
        args = json.loads(tcs[0]["function"]["arguments"])
        self.assertEqual(
            args,
            {"pattern": r"\d+\.\d+", "directory": "docs", "case_sensitive": False},
        )

    def test_mixed_json_literals_and_single_quoted_python_dict(self):
        raw = '{"path": "settings.json", "content": \'{"retries": 1, "strict": true}\', "overwrite": true}'
        parsed, rules = repair_json_object(raw)
        self.assertEqual(
            parsed,
            {
                "path": "settings.json",
                "content": '{"retries": 1, "strict": true}',
                "overwrite": True,
            },
        )
        self.assertIn("args_python_literal_to_json", rules)

    def test_mixed_json_false_null_inside_and_outside_quotes(self):
        raw = "{'flag': false, 'note': 'keep false and null here', 'extra': null}"
        parsed, _ = repair_json_object(raw)
        self.assertEqual(
            parsed,
            {"flag": False, "note": "keep false and null here", "extra": None},
        )


if __name__ == "__main__":
    unittest.main()
