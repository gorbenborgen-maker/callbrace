"""Zero-dependency deterministic JSON repair for malformed local LLM tool arguments."""

from __future__ import annotations

import ast
import json
import re
from typing import Any

_FENCE_RE = re.compile(r"^\s*```(?:json|JSON)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)
_TRAILING_COMMA_RE = re.compile(r",(\s*[}\]])")


def _try_loads(text: str) -> tuple[bool, Any]:
    try:
        return True, json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return False, None


def _escape_newlines_in_strings(text: str) -> str:
    """Escape raw newlines, carriage returns, and tabs inside double-quoted JSON strings."""
    out: list[str] = []
    in_string = False
    escaped = False
    for ch in text:
        if escaped:
            out.append(ch)
            escaped = False
            continue
        if ch == "\\":
            out.append(ch)
            if in_string:
                escaped = True
            continue
        if ch == '"':
            in_string = not in_string
            out.append(ch)
            continue
        if in_string:
            if ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            elif ch == "\t":
                out.append("\\t")
            else:
                out.append(ch)
        else:
            out.append(ch)
    return "".join(out)


def _escape_unescaped_inner_quotes(text: str) -> str:
    """Heuristically escape unescaped `"` inside JSON string values (e.g. `"msg = "hi""`)."""
    out: list[str] = []
    n = len(text)
    in_string = False
    escaped = False
    i = 0

    while i < n:
        ch = text[i]
        if escaped:
            out.append(ch)
            escaped = False
            i += 1
            continue
        if ch == "\\" and in_string:
            out.append(ch)
            escaped = True
            i += 1
            continue
        if ch == '"':
            if not in_string:
                in_string = True
                out.append(ch)
            else:
                # Look ahead past whitespace: a real closing quote in JSON is followed by
                # `,`, `}`, `]`, `:`, or end-of-string. Otherwise it's an unescaped inner quote.
                j = i + 1
                while j < n and text[j] in " \t\r\n":
                    j += 1
                if j >= n or text[j] in ",}]:":
                    in_string = False
                    out.append(ch)
                else:
                    out.append('\\"')
            i += 1
            continue
        out.append(ch)
        i += 1

    return "".join(out)


def _close_truncated_json(text: str) -> str:
    """Close unclosed string quotes and unbalanced `{` / `[` delimiters."""
    in_string = False
    escaped = False
    stack: list[str] = []

    for ch in text:
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            if in_string:
                escaped = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            stack.append("}")
        elif ch == "[":
            stack.append("]")
        elif ch in ("}", "]"):
            if stack and stack[-1] == ch:
                stack.pop()

    repaired = text.rstrip()
    if in_string:
        if repaired.endswith("\\") and not repaired.endswith("\\\\"):
            repaired = repaired[:-1]
        repaired += '"'

    # Remove dangling comma or colon before closing
    repaired = re.sub(r"[,:]\s*$", "", repaired)
    while stack:
        repaired += stack.pop()
    return repaired


def _extract_balanced_object(text: str) -> str | None:
    """Extract the first balanced `{...}` substring if surrounded by prose."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_string:
            escaped = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    # Unclosed object starting at `start`
    return text[start:]


def _json_literals_to_python(text: str) -> str:
    """Replace bare JSON literals (`true`, `false`, `null`) outside single/double-quoted strings
    with Python literals (`True`, `False`, `None`) so mixed JSON/Python dicts parse via `ast.literal_eval`."""
    out: list[str] = []
    n = len(text)
    quote_char: str | None = None
    escaped = False
    i = 0

    while i < n:
        ch = text[i]
        if quote_char is not None:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote_char:
                quote_char = None
            i += 1
            continue

        if ch in ('"', "'"):
            quote_char = ch
            out.append(ch)
            i += 1
            continue

        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            word = text[i:j]
            if word == "true":
                out.append("True")
            elif word == "false":
                out.append("False")
            elif word == "null":
                out.append("None")
            else:
                out.append(word)
            i = j
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def repair_json_object(raw: Any) -> tuple[dict[str, Any] | None, list[str]]:
    """Parse and deterministically repair a JSON object from LLM tool arguments.

    Returns `(parsed_dict, applied_rules)`. If parsing fails completely, returns `(None, [])`.
    """
    rules: list[str] = []

    if isinstance(raw, dict):
        return raw, ["args_object_to_string"]

    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}, ["args_empty_to_object"]

    if not isinstance(raw, str):
        return None, []

    text = raw.strip()

    # 1. Fast path: already valid JSON
    ok, parsed = _try_loads(text)
    if ok:
        if isinstance(parsed, dict):
            return parsed, []
        # Handle double-encoded JSON string: "\"{\\\"a\\\": 1}\""
        if isinstance(parsed, str):
            ok2, inner = _try_loads(parsed.strip())
            if ok2 and isinstance(inner, dict):
                return inner, ["args_double_encoded_json"]
            repaired_inner, inner_rules = repair_json_object(parsed)
            if repaired_inner is not None:
                return repaired_inner, ["args_double_encoded_json", *inner_rules]
        return None, []

    # 2. Strip markdown code fences
    fence_match = _FENCE_RE.match(text)
    if fence_match:
        text = fence_match.group(1).strip()
        rules.append("args_strip_markdown_fence")
        ok, parsed = _try_loads(text)
        if ok and isinstance(parsed, dict):
            return parsed, rules

    # 3. Extract first `{...}` if wrapped in extra prose
    if not text.startswith("{") and "{" in text:
        extracted = _extract_balanced_object(text)
        if extracted:
            text = extracted.strip()
            rules.append("args_extract_json_from_prose")
            ok, parsed = _try_loads(text)
            if ok and isinstance(parsed, dict):
                return parsed, rules

    # 4. Escape raw newlines/tabs inside JSON strings
    escaped_text = _escape_newlines_in_strings(text)
    if escaped_text != text:
        text = escaped_text
        rules.append("args_escape_control_chars")
        ok, parsed = _try_loads(text)
        if ok and isinstance(parsed, dict):
            return parsed, rules

    # 5. Remove trailing commas before `}` or `]`
    no_trailing = _TRAILING_COMMA_RE.sub(r"\1", text)
    if no_trailing != text:
        text = no_trailing
        rules.append("args_remove_trailing_comma")
        ok, parsed = _try_loads(text)
        if ok and isinstance(parsed, dict):
            return parsed, rules

    # 6. Escape unescaped inner double quotes inside JSON string values
    fixed_quotes = _escape_unescaped_inner_quotes(text)
    if fixed_quotes != text:
        ok, parsed = _try_loads(fixed_quotes)
        if ok and isinstance(parsed, dict):
            rules.append("args_escape_inner_quotes")
            return parsed, rules

    # 7. Close truncated strings/brackets/braces
    closed = _close_truncated_json(text)
    if closed != text:
        closed_clean = _TRAILING_COMMA_RE.sub(r"\1", closed)
        ok, parsed = _try_loads(closed_clean)
        if ok and isinstance(parsed, dict):
            rules.append("args_close_truncated_json")
            return parsed, rules

    # 8. Python-literal fallback (single quotes, True/False/None, or mixed JSON literals + single quotes)
    candidates: list[str] = []
    for base in (text, closed):
        if base not in candidates:
            candidates.append(base)
        py_lit = _json_literals_to_python(base)
        if py_lit not in candidates:
            candidates.append(py_lit)

    for candidate in candidates:
        try:
            py_val = ast.literal_eval(candidate)
            if isinstance(py_val, dict):
                # Ensure JSON-serializable
                json.dumps(py_val)
                rules.append("args_python_literal_to_json")
                return py_val, rules
        except (ValueError, SyntaxError, TypeError):
            pass

    return None, []
