"""Unit tests for callbrace.response_repair."""

from __future__ import annotations

import json
import unittest

from callbrace.response_repair import repair_chat_response


SAMPLE_TOOLS = [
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
    },
    {
        "type": "function",
        "function": {
            "name": "deploy_service",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "env": {"type": "string", "enum": ["dev", "staging", "prod"]},
                    "dry_run": {"type": "boolean"},
                },
                "required": ["service", "env"],
            },
        },
    },
]


class TestResponseRepair(unittest.TestCase):
    def test_extracts_qwen_xml_tool_call_from_content(self) -> None:
        resp = {
            "id": "chatcmpl-1",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": '<tool_call>{"name": "read_file", "arguments": {"path": "app.py", "start_line": "10"}}</tool_call>',
                    },
                }
            ],
        }
        repaired, rules, errs = repair_chat_response(resp, SAMPLE_TOOLS)
        self.assertEqual(errs, [])
        ch = repaired["choices"][0]
        self.assertEqual(ch["finish_reason"], "tool_calls")
        self.assertIsNone(ch["message"]["content"])
        tc = ch["message"]["tool_calls"][0]
        self.assertEqual(tc["function"]["name"], "read_file")
        self.assertEqual(json.loads(tc["function"]["arguments"]), {"path": "app.py", "start_line": 10})
        self.assertIn("resp_extract_xml_tool_call_content", rules)
        self.assertIn("resp_coerce_arg_types", rules)

    def test_extracts_leaked_call_from_reasoning_content(self) -> None:
        resp = {
            "id": "chatcmpl-2",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": 'I should call read_file.\n```json\n{"name": "read_file", "arguments": {"path": "README.md"}}\n```',
                    },
                }
            ],
        }
        repaired, rules, errs = repair_chat_response(resp, SAMPLE_TOOLS)
        self.assertEqual(errs, [])
        tc = repaired["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(tc["function"]["name"], "read_file")
        self.assertEqual(json.loads(tc["function"]["arguments"]), {"path": "README.md"})
        self.assertIn("resp_extract_fenced_tool_call_reasoning", rules)

    def test_fuzzy_tool_name_and_type_coercion(self) -> None:
        resp = {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "",
                                "function": {
                                    "name": "deployService",
                                    "arguments": "{'service': 'api', 'env': 'staging', 'dry_run': 'true',}",
                                },
                            }
                        ],
                    },
                }
            ]
        }
        repaired, rules, errs = repair_chat_response(resp, SAMPLE_TOOLS)
        self.assertEqual(errs, [])
        tc = repaired["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(tc["function"]["name"], "deploy_service")
        self.assertEqual(
            json.loads(tc["function"]["arguments"]),
            {"service": "api", "env": "staging", "dry_run": True},
        )
        self.assertIn("resp_fuzzy_tool_name_case", rules)
        self.assertIn("resp_coerce_arg_types", rules)

    def test_reports_actionable_validation_errors(self) -> None:
        resp = {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_x",
                                "type": "function",
                                "function": {
                                    "name": "deploy_service",
                                    "arguments": '{"service": "api", "env": "production"}',
                                },
                            }
                        ],
                    },
                }
            ]
        }
        _, _, errs = repair_chat_response(resp, SAMPLE_TOOLS)
        self.assertEqual(len(errs), 1)
        self.assertIn("must be one of", errs[0])


    def test_extracts_parallel_bare_json_tool_calls(self) -> None:
        resp = {
            "id": "chatcmpl-par-1",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": (
                            '{"name": "read_file", "arguments": {"path": "pyproject.toml"}}\n'
                            '{"name": "read_file", "arguments": {"path": "LICENSE"}}'
                        ),
                    },
                }
            ],
        }
        repaired, rules, errs = repair_chat_response(resp, SAMPLE_TOOLS, extract_bare_json=True)
        self.assertEqual(errs, [])
        tcs = repaired["choices"][0]["message"]["tool_calls"]
        self.assertEqual(len(tcs), 2)
        self.assertEqual(json.loads(tcs[0]["function"]["arguments"]), {"path": "pyproject.toml"})
        self.assertEqual(json.loads(tcs[1]["function"]["arguments"]), {"path": "LICENSE"})
        self.assertIn("resp_extract_parallel_bare_json_content", rules)

    def test_extracts_json_array_tool_calls(self) -> None:
        resp = {
            "id": "chatcmpl-arr-1",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": (
                            '[{"name": "read_file", "arguments": {"path": "a.py"}}, '
                            '{"name": "read_file", "arguments": {"path": "b.py"}}]'
                        ),
                    },
                }
            ],
        }
        repaired, rules, errs = repair_chat_response(resp, SAMPLE_TOOLS, extract_bare_json=True)
        self.assertEqual(errs, [])
        tcs = repaired["choices"][0]["message"]["tool_calls"]
        self.assertEqual(len(tcs), 2)
        self.assertIn("resp_extract_parallel_bare_json_content", rules)

    def test_strips_think_block_and_extracts_tool_call(self) -> None:
        resp = {
            "id": "chatcmpl-think-1",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": '<think>I should read app.py first.</think>\n{"name": "read_file", "arguments": {"path": "app.py"}}',
                    },
                }
            ],
        }
        repaired, rules, errs = repair_chat_response(resp, SAMPLE_TOOLS, extract_bare_json=True)
        self.assertEqual(errs, [])
        tc = repaired["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(tc["function"]["name"], "read_file")
        self.assertEqual(json.loads(tc["function"]["arguments"]), {"path": "app.py"})

    def test_remaps_single_missing_required_alias_and_coerces_list_to_string(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "content": {"type": "string"},
                        },
                        "required": ["path", "content"],
                    },
                },
            }
        ]
        resp = {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_alias_1",
                                "type": "function",
                                "function": {
                                    "name": "write_file",
                                    "arguments": '{"file": "hello.py", "content": ["a = 1", "print(a)"]}',
                                },
                            }
                        ],
                    },
                }
            ]
        }
        repaired, rules, errs = repair_chat_response(resp, tools)
        self.assertEqual(errs, [])
        args = json.loads(repaired["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(args, {"path": "hello.py", "content": "a = 1\nprint(a)"})
        self.assertIn("resp_remap_arg_alias", rules)
        self.assertIn("resp_coerce_arg_types", rules)

if __name__ == "__main__":
    unittest.main()
