"""Regression tests for CallBrace v0.7.0 XML <function> tool-call extraction (llama.cpp / Qwen / Llama)."""

from __future__ import annotations

import json
import unittest

from callbrace.response_repair import repair_chat_response


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "git_diff",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string"},
                    "staged": {"type": "boolean"},
                },
                "required": ["target"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_patch",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "edits": {"type": "array"},
                },
                "required": ["file_path", "edits"],
            },
        },
    },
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
                "required": ["pattern", "directory"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "cwd": {"type": "string"},
                    "timeout_sec": {"type": "integer"},
                },
                "required": ["command"],
            },
        },
    },
]


def _make_resp(content: str) -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }


class TestV07XmlFunctionExtraction(unittest.TestCase):
    def test_self_closing_xml_function_in_fence(self) -> None:
        raw = '```xml\n<function name="git_diff" arguments=\'{"target": "HEAD", "staged": true}\'/>\n```'
        repaired, rules, errs = repair_chat_response(_make_resp(raw), TOOLS)
        self.assertEqual(errs, [])
        self.assertIn("resp_extract_xml_function_call_content", rules)
        msg = repaired["choices"][0]["message"]
        self.assertIsNone(msg["content"])
        self.assertEqual(len(msg["tool_calls"]), 1)
        self.assertEqual(msg["tool_calls"][0]["function"]["name"], "git_diff")
        self.assertEqual(
            json.loads(msg["tool_calls"][0]["function"]["arguments"]),
            {"target": "HEAD", "staged": True},
        )
        self.assertEqual(repaired["choices"][0]["finish_reason"], "tool_calls")

    def test_unclosed_xml_function_nested_edits(self) -> None:
        raw = (
            '```xml\n<function name="apply_patch" '
            'arguments=\'{"file_path": "main.py", "edits": [{"line": 5, "old_text": "port = 8000", "new_text": "port = 8787"}]}\'>\n```'
        )
        repaired, rules, errs = repair_chat_response(_make_resp(raw), TOOLS)
        self.assertEqual(errs, [])
        self.assertIn("resp_extract_xml_function_call_content", rules)
        tc = repaired["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(tc["function"]["name"], "apply_patch")
        args = json.loads(tc["function"]["arguments"])
        self.assertEqual(args["file_path"], "main.py")
        self.assertEqual(args["edits"][0]["new_text"], "port = 8787")

    def test_xml_function_with_regex_backslashes_and_escaped_quotes(self) -> None:
        raw_regex = '```xml\n<function name="grep_search" arguments=\'{"pattern": "\\\\d+\\\\.\\\\d+", "directory": "docs", "case_sensitive": false}\'/>\n```'
        repaired, _, errs = repair_chat_response(_make_resp(raw_regex), TOOLS)
        self.assertEqual(errs, [])
        args = json.loads(repaired["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(args["pattern"], r"\d+\.\d+")

        raw_shell = '```xml\n<function name="run_shell" arguments=\'{"command": "ps aux | grep \\"python\\" | wc -l", "cwd": "/", "timeout_sec": 30}\'/>\n```'
        repaired2, _, errs2 = repair_chat_response(_make_resp(raw_shell), TOOLS)
        self.assertEqual(errs2, [])
        args2 = json.loads(repaired2["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(args2["command"], 'ps aux | grep "python" | wc -l')

    def test_xml_function_with_apostrophe_inside_single_quoted_attr(self) -> None:
        raw = '<function name="run_shell" arguments=\'{"command": "echo \'hello\'"}\'/>'
        repaired, _, errs = repair_chat_response(_make_resp(raw), TOOLS)
        self.assertEqual(errs, [])
        args = json.loads(repaired["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(args["command"], "echo 'hello'")

    def test_xml_function_with_html_entities_in_double_quoted_attr(self) -> None:
        raw = '<function name="git_diff" arguments="{&quot;target&quot;: &quot;main&quot;, &quot;staged&quot;: false}"/>'
        repaired, _, errs = repair_chat_response(_make_resp(raw), TOOLS)
        self.assertEqual(errs, [])
        args = json.loads(repaired["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(args, {"target": "main", "staged": False})

    def test_llama_style_function_equals_body_and_parallel(self) -> None:
        raw = (
            '<function=git_diff>{"target": "HEAD", "staged": true}</function>\n'
            '<function=run_shell>{"command": "pytest -q"}</function>'
        )
        repaired, rules, errs = repair_chat_response(_make_resp(raw), TOOLS)
        self.assertEqual(errs, [])
        self.assertIn("resp_extract_xml_function_call_content", rules)
        tcs = repaired["choices"][0]["message"]["tool_calls"]
        self.assertEqual(len(tcs), 2)
        self.assertEqual([t["function"]["name"] for t in tcs], ["git_diff", "run_shell"])

    def test_unknown_xml_function_ignored(self) -> None:
        raw = '<function name="not_a_real_tool" arguments=\'{"x": 1}\'/>'
        repaired, rules, errs = repair_chat_response(_make_resp(raw), TOOLS)
        self.assertEqual(errs, [])
        self.assertEqual(rules, [])
        self.assertIsNone(repaired["choices"][0]["message"].get("tool_calls"))


if __name__ == "__main__":
    unittest.main()
