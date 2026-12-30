"""Unit tests for callbrace.json_repair."""

from __future__ import annotations

import unittest

from callbrace.json_repair import repair_json_object


class TestJsonRepair(unittest.TestCase):
    def test_valid_json_fast_path(self) -> None:
        parsed, rules = repair_json_object('{"path": "a.py", "line": 10}')
        self.assertEqual(parsed, {"path": "a.py", "line": 10})
        self.assertEqual(rules, [])

    def test_dict_input_normalized(self) -> None:
        parsed, rules = repair_json_object({"path": "a.py"})
        self.assertEqual(parsed, {"path": "a.py"})
        self.assertIn("args_object_to_string", rules)

    def test_empty_string_to_empty_object(self) -> None:
        parsed, rules = repair_json_object("   ")
        self.assertEqual(parsed, {})
        self.assertIn("args_empty_to_object", rules)

    def test_double_encoded_json(self) -> None:
        parsed, rules = repair_json_object('"{\\"path\\": \\"README.md\\"}"')
        self.assertEqual(parsed, {"path": "README.md"})
        self.assertIn("args_double_encoded_json", rules)

    def test_markdown_fence(self) -> None:
        raw = '```json\n{"command": "pytest -q"}\n```'
        parsed, rules = repair_json_object(raw)
        self.assertEqual(parsed, {"command": "pytest -q"})
        self.assertIn("args_strip_markdown_fence", rules)

    def test_trailing_comma(self) -> None:
        raw = '{"path": "app.py", "tags": ["a", "b",],}'
        parsed, rules = repair_json_object(raw)
        self.assertEqual(parsed, {"path": "app.py", "tags": ["a", "b"]})
        self.assertIn("args_remove_trailing_comma", rules)

    def test_unescaped_newline_inside_string(self) -> None:
        raw = '{"path": "hello.py", "content": "x = 1\nprint(x)"}'
        parsed, rules = repair_json_object(raw)
        self.assertEqual(parsed, {"path": "hello.py", "content": "x = 1\nprint(x)"})
        self.assertIn("args_escape_control_chars", rules)

    def test_truncated_closing_braces(self) -> None:
        raw = '{"file_path": "a.py", "edits": [{"line": 3, "new_text": "ok"'
        parsed, rules = repair_json_object(raw)
        self.assertEqual(
            parsed,
            {"file_path": "a.py", "edits": [{"line": 3, "new_text": "ok"}]},
        )
        self.assertIn("args_close_truncated_json", rules)

    def test_python_single_quotes_and_booleans(self) -> None:
        raw = "{'path': 'main.py', 'overwrite': True}"
        parsed, rules = repair_json_object(raw)
        self.assertEqual(parsed, {"path": "main.py", "overwrite": True})
        self.assertIn("args_python_literal_to_json", rules)

    def test_prose_wrapped_json(self) -> None:
        raw = 'Here are the arguments: {"path": "src/cli.py"} hope that helps!'
        parsed, rules = repair_json_object(raw)
        self.assertEqual(parsed, {"path": "src/cli.py"})
        self.assertIn("args_extract_json_from_prose", rules)

    def test_unrecoverable_garbage_returns_none(self) -> None:
        parsed, rules = repair_json_object("not json at all")
        self.assertIsNone(parsed)
        self.assertEqual(rules, [])


if __name__ == "__main__":
    unittest.main()
