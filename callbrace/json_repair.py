"""Zero-dependency deterministic JSON repair for malformed local LLM tool arguments."""

from __future__ import annotations

import ast
import copy
import json
import math
import re
from typing import Any

_FENCE_RE = re.compile(r"^```(?:json|JSON)?[ \t]*\r?\n?(.*?)```$", re.DOTALL)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant: {token}")


def _has_non_finite_float(obj: Any) -> bool:
    stack: list[Any] = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, float):
            if not math.isfinite(cur):
                return True
        elif isinstance(cur, dict):
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)
    return False


def _try_loads(text: str) -> tuple[bool, Any]:
    try:
        val = json.loads(text, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, TypeError, ValueError, RecursionError):
        return False, None
    if _has_non_finite_float(val):
        return False, None
    return True, val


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
            elif ord(ch) < 0x20:
                out.append(f"\\u{ord(ch):04x}")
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


def _remove_trailing_commas(text: str) -> str:
    """Remove trailing commas before `}` or `]` outside double-quoted JSON strings."""
    out: list[str] = []
    in_string = False
    escaped = False
    n = len(text)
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
            in_string = not in_string
            out.append(ch)
            i += 1
            continue
        if not in_string and ch == ",":
            j = i + 1
            while j < n and text[j] in " \t\r\n":
                j += 1
            if j < n and text[j] in "}]":
                i += 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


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


def repair_json_object(raw: Any, _depth: int = 0) -> tuple[dict[str, Any] | None, list[str]]:
    """Parse and deterministically repair a JSON object from LLM tool arguments.

    Returns `(parsed_dict, applied_rules)`. If parsing fails completely, returns `(None, [])`.
    """
    rules: list[str] = []

    if isinstance(raw, dict):
        if _has_non_finite_float(raw):
            return None, []
        try:
            return copy.deepcopy(raw), ["args_object_to_string"]
        except RecursionError:
            return None, []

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
        if isinstance(parsed, str) and _depth < 3:
            inner_text = parsed.strip()
            if not inner_text:
                return None, []
            ok2, inner = _try_loads(inner_text)
            if ok2 and isinstance(inner, dict):
                return inner, ["args_double_encoded_json"]
            repaired_inner, inner_rules = repair_json_object(inner_text, _depth=_depth + 1)
            if repaired_inner is not None:
                return repaired_inner, ["args_double_encoded_json", *inner_rules]
        return None, []

    # 2. Strip markdown code fences (O(n) guard prevents backtracking on unclosed fences)
    if text.startswith("```") and text.endswith("```") and len(text) >= 6:
        inner = text[3:-3]
        if inner[:4].lower() == "json":
            inner = inner[4:]
        inner = inner.lstrip(" \t")
        if inner.startswith("\r\n"):
            inner = inner[2:]
        elif inner.startswith("\n"):
            inner = inner[1:]
        text = inner.strip()
        rules.append("args_strip_markdown_fence")
        ok, parsed = _try_loads(text)
        if ok and isinstance(parsed, dict):
            return parsed, rules

    # 3. Extract first `{...}` if wrapped in extra prose (never coerce a top-level JSON array)
    if not text.startswith("{") and not text.startswith("[") and "{" in text:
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

    # 5. Remove trailing commas before `}` or `]` (string-aware)
    no_trailing = _remove_trailing_commas(text)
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

    # 7. (v2.4.1) Do NOT fabricate closing quotes/braces on truncated JSON — leave truncated args unrepaired.
    # 8. Python-literal fallback (single quotes, True/False/None, or mixed JSON literals + single quotes)
    candidates: list[str] = []
    for base in (text,):
        if base not in candidates:
            candidates.append(base)
        py_lit = _json_literals_to_python(base)
        if py_lit not in candidates:
            candidates.append(py_lit)

    for candidate in candidates:
        try:
            py_val = ast.literal_eval(candidate)
            if isinstance(py_val, dict) and all(isinstance(k, str) for k in py_val.keys()):
                # Ensure JSON-serializable (reject NaN/Infinity)
                json.dumps(py_val, allow_nan=False)
                rules.append("args_python_literal_to_json")
                return py_val, rules
        except (ValueError, SyntaxError, TypeError, RecursionError, MemoryError):
            pass

    return None, []
