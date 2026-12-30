"""Unit tests for CallBrace v0.6.0 protocol repairs."""

from __future__ import annotations

import json
import unittest

from callbrace.response_repair import repair_chat_response


class TestV06Repairs(unittest.TestCase):
    def test_extracts_ministral_args_call(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "grep_search",
                    "parameters": {
                        "type": "object",
                        "required": ["pattern", "directory"],
                        "properties": {
                            "pattern": {"type": "string"},
                            "directory": {"type": "string"},
                            "case_sensitive": {"type": "boolean"},
                        },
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
                        "content": 'grep_search[ARGS]{"case_sensitive": true, "directory": "src", "pattern": "FIXME"}',
                    },
                }
            ]
        }
        repaired, rules, errs = repair_chat_response(resp, tools)
        self.assertEqual(errs, [])
        self.assertIn("resp_extract_mistral_args_call_content", rules)
        tc = repaired["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(tc["function"]["name"], "grep_search")
        self.assertEqual(
            json.loads(tc["function"]["arguments"]),
            {"case_sensitive": True, "directory": "src", "pattern": "FIXME"},
        )
        self.assertIsNone(repaired["choices"][0]["message"]["content"])

    def test_extracts_parallel_ministral_args_calls(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {
                        "type": "object",
                        "required": ["path"],
                        "properties": {"path": {"type": "string"}},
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
                            'read_file[ARGS]{"path": "a.py"}\n'
                            'read_file[ARGS]{"path": "b.py"}'
                        ),
                    },
                }
            ]
        }
        repaired, rules, errs = repair_chat_response(resp, tools)
        self.assertEqual(errs, [])
        self.assertIn("resp_extract_mistral_args_call_content", rules)
        tcs = repaired["choices"][0]["message"]["tool_calls"]
        self.assertEqual(len(tcs), 2)
        self.assertEqual(json.loads(tcs[0]["function"]["arguments"]), {"path": "a.py"})
        self.assertEqual(json.loads(tcs[1]["function"]["arguments"]), {"path": "b.py"})
