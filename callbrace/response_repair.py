"""Response-side tool call extraction, JSON repair, type coercion, key aliasing, and validation."""

from __future__ import annotations

import copy
import difflib
import html
import json
import math
import re
import uuid
from typing import Any

from .json_repair import _has_non_finite_float, _reject_json_constant, repair_json_object

_TOOL_CALL_TAG_RE = re.compile(
    r"<tool_call>((?:(?!</?tool_call>).)*?)</tool_call>", re.DOTALL | re.IGNORECASE
)
_PHI_TOOL_TOKEN_RE = re.compile(r"<\|/?tool_call\|>", re.IGNORECASE)
_MISTRAL_TAG_RE = re.compile(r"\[TOOL_CALLS\]\s*(\[.*\])", re.DOTALL)
_MISTRAL_ARGS_TAG_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_.-]*)\[ARGS\]\s*")
_XML_FUNC_ATTR_RE = re.compile(
    r"""<(?:function|tool_call)\s+name\s*=\s*["']([A-Za-z_][A-Za-z0-9_.-]*)["']\s+"""
    r"""(?:arguments|parameters|args)\s*=\s*(["'])\s*""",
    re.IGNORECASE,
)
_XML_FUNC_BODY_RE = re.compile(
    r"""<function(?:[ \t]*=[ \t]*|[ \t]+name[ \t]*=[ \t]*["'])([A-Za-z_][A-Za-z0-9_.-]*)["']?[ \t]*>((?:(?!<function[\s=]|</function>).)*?)</function>""",
    re.DOTALL | re.IGNORECASE,
)
_XML_PARAM_EQ_RE = re.compile(
    r"""<parameter\s*=\s*["']?([A-Za-z_][A-Za-z0-9_.-]*)["']?\s*>((?:(?!<parameter\s*=|</parameter>).)*?)</parameter>""",
    re.DOTALL | re.IGNORECASE,
)
_XML_DUP_PARAM_CLOSE_RE = re.compile(r"(?:</parameter>\s*){2,}", re.IGNORECASE)
_XML_NESTED_NAME_RE = re.compile(
    r"<(?:name|tool_name|function_name|function)>\s*([^<]+?)\s*</(?:name|tool_name|function_name|function)>",
    re.DOTALL | re.IGNORECASE,
)
_XML_NESTED_ARGS_RE = re.compile(
    r"<(?:arguments|parameters|args)>((?:(?!<(?:arguments|parameters|args)>|</(?:arguments|parameters|args)>).)*?)</(?:arguments|parameters|args)>",
    re.DOTALL | re.IGNORECASE,
)
_XML_CHILD_TAG_RE = re.compile(
    r"<([A-Za-z_][A-Za-z0-9_.-]*)\s*>((?:(?!<\1\s*>|</\1>).)*?)</\1>",
    re.DOTALL,
)
_EMPTY_FENCE_RE = re.compile(r"```[A-Za-z0-9_-]*\s*```", re.DOTALL)
_CODE_BLOCK_RE = re.compile(r"```[a-zA-Z0-9_-]*[ \t]*(?:\r?\n|(?=[{\[]))(.*?)```", re.DOTALL)


def _index_tools(tools: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    if not isinstance(tools, list):
        return index
    for t in tools:
        if isinstance(t, dict) and isinstance(t.get("function"), dict):
            name = t["function"].get("name")
            if isinstance(name, str) and name:
                index[name] = t["function"]
    return index


def _normalize_ident(name: str) -> str:
    """Normalize camelCase, kebab-case, and snake_case to a comparable lowercase form."""
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    s = s.replace("-", "_").replace(".", "_").lower()
    return re.sub(r"_+", "_", s).strip("_")


_MUTATING_TOOL_TOKENS = (
    "delete", "remove", "unlink", "drop", "truncate", "write", "edit", "patch",
    "exec", "bash", "shell", "command", "run", "rm", "kill", "reset", "push",
    "chmod", "chown", "create", "update", "replace", "insert", "apply",
)


def _is_mutating_tool_name(name: str) -> bool:
    low = _normalize_ident(name)
    parts = set(low.split("_"))
    return any(tok in parts for tok in _MUTATING_TOOL_TOKENS)


def _match_tool_name(
    name: str, known_tools: dict[str, dict[str, Any]], allow_fuzzy: bool
) -> tuple[str, str | None]:
    if not known_tools or name in known_tools:
        return name, None

    # Deterministic, lossless normalization always allowed: case, -/_ separators, functions./tools. prefix
    stripped = re.sub(r"^(?:functions\.|tools\.)", "", name.strip())
    if stripped in known_tools:
        return stripped, "resp_fuzzy_tool_name_case"

    norm_target = _normalize_ident(stripped)
    norm_matches = [k for k in known_tools if _normalize_ident(k) == norm_target]
    if len(norm_matches) == 1:
        return norm_matches[0], "resp_fuzzy_tool_name_case"

    # Opt-in difflib typo guessing — never map a non-mutating name onto a mutating tool
    if not allow_fuzzy:
        return name, None

    close = difflib.get_close_matches(stripped, list(known_tools.keys()), n=2, cutoff=0.82)
    if len(close) == 1:
        candidate = close[0]
        if _is_mutating_tool_name(candidate) and not _is_mutating_tool_name(stripped):
            return name, None
        return candidate, "resp_fuzzy_tool_name_typo"
    return name, None


def _unquote_enum_value(val: str, prop_schema: dict[str, Any]) -> tuple[str, bool]:
    """Unquote double-quoted enum/const strings such as '\"edit\"' -> 'edit'."""
    allowed: list[Any] = []
    if isinstance(prop_schema.get("enum"), list):
        allowed.extend(prop_schema["enum"])
    if "const" in prop_schema:
        allowed.append(prop_schema["const"])
    if not allowed or val in allowed:
        return val, False

    candidates: list[str] = []
    s = val.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        candidates.append(s[1:-1])
        try:
            unpacked = json.loads(s)
            if isinstance(unpacked, str):
                candidates.append(unpacked)
        except json.JSONDecodeError:
            pass
    stripped_quotes = s.strip("\"'")
    if stripped_quotes != s:
        candidates.append(stripped_quotes)

    for cand in candidates:
        if cand in allowed:
            return cand, True
    return val, False


def _resolve_allowed_types(prop_schema: dict[str, Any]) -> set[str]:
    """Extract all allowed JSON Schema types from `type` (str/list) and `anyOf`/`oneOf`."""
    allowed: set[str] = set()
    raw_type = prop_schema.get("type")
    if isinstance(raw_type, str):
        allowed.add(raw_type)
    elif isinstance(raw_type, list):
        for t in raw_type:
            if isinstance(t, str):
                allowed.add(t)
    for comb in ("anyOf", "oneOf"):
        subs = prop_schema.get(comb)
        if isinstance(subs, list):
            for sub in subs:
                if isinstance(sub, dict):
                    st = sub.get("type")
                    if isinstance(st, str):
                        allowed.add(st)
                    elif isinstance(st, list):
                        for t in st:
                            if isinstance(t, str):
                                allowed.add(t)
    return allowed


def _matches_json_type(val: Any, expected: str) -> bool:
    if expected == "null":
        return val is None
    if expected == "string":
        return isinstance(val, str)
    if expected == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if expected == "boolean":
        return isinstance(val, bool)
    if expected == "array":
        return isinstance(val, list)
    if expected == "object":
        return isinstance(val, dict)
    return True


def _coerce_value(val: Any, prop_schema: dict[str, Any]) -> tuple[Any, bool]:
    allowed_types = _resolve_allowed_types(prop_schema)
    if val is None and "null" in allowed_types:
        return None, False
    non_null = [t for t in allowed_types if t != "null"]
    if len(non_null) == 1:
        expected: Any = non_null[0]
    else:
        expected = prop_schema.get("type")
    if expected == "integer" and isinstance(val, str):
        s = val.strip()
        # Reject leading-zero strings (e.g. "01234", "-01234") to prevent silent ID/ZIP corruption
        if re.fullmatch(r"-?(?:0|[1-9]\d*)", s):
            return int(s), True
    elif expected == "integer" and isinstance(val, float) and val.is_integer():
        return int(val), True
    elif expected == "number" and isinstance(val, str):
        try:
            num = float(val.strip())
            if math.isfinite(num):
                return num, True
        except ValueError:
            pass
    elif expected == "boolean" and isinstance(val, str):
        low = val.strip().lower()
        if low == "true":
            return True, True
        if low == "false":
            return False, True
    elif expected == "string":
        if isinstance(val, bool):
            return ("true" if val else "false"), True
        if isinstance(val, int) or (isinstance(val, float) and math.isfinite(val)):
            return str(val), True
        if isinstance(val, list) and all(isinstance(x, str) for x in val):
            return "\n".join(val), True
        if isinstance(val, dict):
            return json.dumps(val, ensure_ascii=False), True
    elif expected == "array":
        if isinstance(val, str):
            try:
                parsed = json.loads(val, parse_constant=_reject_json_constant)
                if isinstance(parsed, list) and not _has_non_finite_float(parsed):
                    return parsed, True
            except (json.JSONDecodeError, ValueError, RecursionError):
                pass
        elif isinstance(val, dict):
            # Single edit/item object where schema expects array of objects
            return [val], True
    elif expected == "object" and isinstance(val, str):
        try:
            parsed = json.loads(val, parse_constant=_reject_json_constant)
            if isinstance(parsed, dict) and not _has_non_finite_float(parsed):
                return parsed, True
        except (json.JSONDecodeError, ValueError, RecursionError):
            pass
    return val, False


def _unwrap_nested_args(
    args: dict[str, Any], fn_schema: dict[str, Any]
) -> tuple[dict[str, Any], bool]:
    """Unwrap `{"type": "<tool>", "parameters": {...}}` or `{"arguments": {...}}` inside arguments."""
    params = fn_schema.get("parameters")
    props = params.get("properties") if isinstance(params, dict) else {}
    if not isinstance(props, dict):
        props = {}

    _wrapper_meta_keys = {"type", "name", "function"}
    for wrapper_key in ("parameters", "arguments", "args"):
        inner = args.get(wrapper_key)
        if isinstance(inner, dict) and wrapper_key not in props:
            other_keys = set(args.keys()) - {wrapper_key}
            if other_keys and not other_keys.issubset(_wrapper_meta_keys):
                continue
            # Avoid dropping real schema properties (e.g. `type`/`name`/`function`) declared in the tool schema
            if any(k in props for k in other_keys):
                continue
            # Make sure we're not unwrapping a JSON Schema definition (`{"properties": ..., "type": "object"}`)
            if isinstance(inner.get("properties"), dict) and inner.get("type") == "object":
                continue
            return inner, True

    return args, False


def _is_schema_echo(args: dict[str, Any], fn_schema: dict[str, Any]) -> bool:
    """Detect when a small model echoes the tool's JSON Schema instead of concrete values."""
    params = fn_schema.get("parameters")
    props = params.get("properties") if isinstance(params, dict) else {}
    if not isinstance(props, dict):
        props = {}
    if "properties" in props:
        return False
    return isinstance(args.get("properties"), dict) and (
        args.get("type") == "object" or isinstance(args.get("required"), list)
    )


def _is_prop_nullable(prop_schema: Any) -> bool:
    if not isinstance(prop_schema, dict):
        return False
    if prop_schema.get("nullable") is True:
        return True
    p_type = prop_schema.get("type")
    return (
        p_type == "null"
        or (isinstance(p_type, list) and "null" in p_type)
        or any(
            isinstance(sub, dict) and sub.get("type") == "null"
            for comb in ("anyOf", "oneOf")
            for sub in (prop_schema.get(comb) if isinstance(prop_schema.get(comb), list) else [])
        )
    )


def _remap_arg_aliases(
    args: dict[str, Any], fn_schema: dict[str, Any]
) -> tuple[dict[str, Any], bool]:
    """Deterministically remap obvious key aliases (case/snake/single-missing-required)."""
    params = fn_schema.get("parameters")
    if not isinstance(params, dict):
        return args, False
    props = params.get("properties")
    if not isinstance(props, dict) or not props:
        return args, False

    out = dict(args)
    changed = False

    # 1. Exact normalized identifier match (e.g. filePath -> file_path, startLine -> start_line)
    norm_props = {_normalize_ident(k): k for k in props}
    for k in list(out.keys()):
        if k not in props:
            nk = _normalize_ident(k)
            if nk in norm_props and norm_props[nk] not in out:
                out[norm_props[nk]] = out.pop(k)
                changed = True

    # 2. If there is exactly 1 missing required key and 1 unknown extra key, remap only if names are plausibly related
    required = [r for r in (params.get("required") or []) if r in props]
    missing_req = [
        r for r in required
        if r not in out or (out[r] is None and not _is_prop_nullable(props.get(r)))
    ]
    unknown_keys = [k for k in out if k not in props]
    if len(missing_req) == 1 and len(unknown_keys) == 1:
        nk = _normalize_ident(unknown_keys[0])
        nr = _normalize_ident(missing_req[0])
        sim = difflib.SequenceMatcher(None, nk, nr).ratio()
        _SYNONYM_GROUPS = (
            {"file", "filepath", "filename", "path", "target", "targetpath"},
            {"cmd", "command", "shell", "script"},
            {"query", "q", "search", "pattern", "regex"},
            {"dir", "directory", "folder", "cwd", "workdir"},
            {"content", "text", "body", "data", "code"},
            {"url", "uri", "href", "link", "endpoint"},
        )
        same_group = any(nk in g and nr in g for g in _SYNONYM_GROUPS)
        if sim >= 0.75 or same_group:
            out[missing_req[0]] = out.pop(unknown_keys[0])
            changed = True

    return out, changed


def _coerce_arguments(
    args: dict[str, Any], fn_schema: dict[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    params = fn_schema.get("parameters")
    if not isinstance(params, dict):
        return args, []
    props = params.get("properties")
    if not isinstance(props, dict):
        return args, []
    required = set(params.get("required") or [])

    rules: list[str] = []
    coerced_any = False
    stripped_null = False
    unquoted_enum = False
    out = dict(args)

    for k, v in list(out.items()):
        prop_schema = props.get(k)
        if isinstance(prop_schema, dict):
            # Drop explicit `null` for optional non-nullable parameters
            if v is None and k not in required:
                if not _is_prop_nullable(prop_schema):
                    out.pop(k, None)
                    stripped_null = True
                    continue
            if isinstance(v, str):
                unq, did_unquote = _unquote_enum_value(v, prop_schema)
                if did_unquote:
                    out[k] = unq
                    v = unq
                    unquoted_enum = True
            coerced, did_change = _coerce_value(v, prop_schema)
            if did_change:
                out[k] = coerced
                coerced_any = True

    if stripped_null:
        rules.append("resp_strip_null_optional")
    if unquoted_enum:
        rules.append("resp_unquote_enum")
    if coerced_any:
        rules.append("resp_coerce_arg_types")
    return out, rules


def _validate_arguments(
    tool_name: str, args: dict[str, Any], fn_schema: dict[str, Any]
) -> list[str]:
    errors: list[str] = []
    params = fn_schema.get("parameters")
    if not isinstance(params, dict):
        return errors

    if _is_schema_echo(args, fn_schema):
        errors.append(
            f"Tool '{tool_name}' arguments echoed the JSON Schema definition ('type'/'properties'/'required') "
            "instead of actual parameter values. Pass concrete values directly."
        )
        return errors

    props = params.get("properties")
    unknown_keys = [k for k in args if isinstance(props, dict) and k not in props]

    required = params.get("required")
    if isinstance(required, list):
        for req_key in required:
            prop_schema = props.get(req_key) if isinstance(props, dict) else None
            if req_key not in args or (args[req_key] is None and not _is_prop_nullable(prop_schema)):
                hint = ""
                if unknown_keys:
                    close = difflib.get_close_matches(req_key, unknown_keys, n=1, cutoff=0.55)
                    if close:
                        hint = f" (unknown key '{close[0]}' was passed; did you mean '{req_key}'?)"
                errors.append(
                    f"Tool '{tool_name}' is missing required parameter '{req_key}'{hint}."
                )

    if isinstance(props, dict):
        if params.get("additionalProperties") is False:
            for uk in unknown_keys:
                close = difflib.get_close_matches(uk, list(props.keys()), n=1, cutoff=0.6)
                hint = f"; did you mean '{close[0]}'?" if close else ""
                errors.append(
                    f"Tool '{tool_name}' does not accept unknown parameter '{uk}'{hint}."
                )

        for key, val in args.items():
            if key not in props:
                continue
            prop = props[key]
            if not isinstance(prop, dict):
                continue
            allowed_types = set(_resolve_allowed_types(prop))
            if prop.get("nullable") is True and allowed_types:
                allowed_types.add("null")
            if allowed_types and not any(_matches_json_type(val, t) for t in allowed_types):
                if len(allowed_types) == 1:
                    only_t = next(iter(allowed_types))
                    art = "an" if only_t[0] in "aeiou" else "a"
                    errors.append(
                        f"Tool '{tool_name}' parameter '{key}' must be {art} {only_t}."
                    )
                else:
                    expected_label = " or ".join(sorted(allowed_types))
                    errors.append(
                        f"Tool '{tool_name}' parameter '{key}' must be {expected_label}."
                    )

            is_null_allowed = val is None and _is_prop_nullable(prop)
            if "const" in prop and not is_null_allowed:
                expected_const = prop["const"]
                if not ((isinstance(val, bool) == isinstance(expected_const, bool)) and val == expected_const):
                    errors.append(
                        f"Tool '{tool_name}' parameter '{key}' must equal {expected_const!r}, got {val!r}."
                    )

            if isinstance(val, list):
                min_items = prop.get("minItems")
                if isinstance(min_items, int) and not isinstance(min_items, bool) and len(val) < min_items:
                    errors.append(
                        f"Tool '{tool_name}' parameter '{key}' must have at least {min_items} items, got {len(val)}."
                    )
                max_items = prop.get("maxItems")
                if isinstance(max_items, int) and not isinstance(max_items, bool) and len(val) > max_items:
                    errors.append(
                        f"Tool '{tool_name}' parameter '{key}' must have at most {max_items} items, got {len(val)}."
                    )

            enum_vals = prop.get("enum")
            if isinstance(enum_vals, list) and not is_null_allowed and not any(
                (isinstance(val, bool) == isinstance(ev, bool)) and val == ev
                for ev in enum_vals
            ):
                errors.append(
                    f"Tool '{tool_name}' parameter '{key}' must be one of {enum_vals}, got {val!r}."
                )

    return errors


def _infer_tool_from_bare_args(
    obj: dict[str, Any], known_tools: dict[str, dict[str, Any]]
) -> str | None:
    """If a bare JSON object inside a tool tag or JSON block lacks `name`, infer the tool when uniquely matched."""
    if not known_tools or not obj:
        return None
    if isinstance(obj.get("properties"), dict) and obj.get("type") == "object":
        return None
    matches: list[str] = []
    for tname, fn_schema in known_tools.items():
        params = fn_schema.get("parameters") or {}
        req = params.get("required") or []
        props = params.get("properties") or {}
        if req and all(r in obj and obj[r] is not None for r in req):
            matches.append(tname)
        elif not req and props and any(k in props for k in obj):
            matches.append(tname)
    if len(matches) == 1:
        return matches[0]
    return None


def _extract_candidate_dict_as_calls(
    obj: Any,
    known_tools: dict[str, dict[str, Any]],
    allow_fuzzy: bool,
    *,
    allow_bare_args_infer: bool = False,
) -> list[dict[str, Any]]:
    if not isinstance(obj, dict):
        return []

    # Unwrap {"tool_calls": [...]} wrapper
    if isinstance(obj.get("tool_calls"), list):
        out: list[dict[str, Any]] = []
        for item in obj["tool_calls"]:
            out.extend(
                _extract_candidate_dict_as_calls(
                    item, known_tools, allow_fuzzy, allow_bare_args_infer=allow_bare_args_infer
                )
            )
        return out

    # Unwrap {"function": {...}} or {"function_call": {...}} or {"tool_call": {...}}
    for wrapper_key in ("function", "function_call", "tool_call"):
        if wrapper_key in obj and isinstance(obj[wrapper_key], dict):
            obj = obj[wrapper_key]
            break

    name = obj.get("name") or obj.get("tool") or obj.get("function_name")
    if not isinstance(name, str) or not name.strip():
        if allow_bare_args_infer:
            inferred = _infer_tool_from_bare_args(obj, known_tools)
            if inferred:
                return [
                    {
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {
                            "name": inferred,
                            "arguments": json.dumps(obj, ensure_ascii=False),
                        },
                    }
                ]
        return []

    matched_name, _ = _match_tool_name(name.strip(), known_tools, allow_fuzzy)
    if known_tools and matched_name not in known_tools:
        return []

    args = obj.get("arguments")
    if args is None:
        args = obj.get("parameters")
    if args is None:
        args = obj.get("args", {})
    return [
        {
            "id": f"call_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {
                "name": matched_name,
                "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False),
            },
        }
    ]


_MAX_JSON_SCAN_ATTEMPTS = 256


def _extract_multiple_json_calls_with_spans(
    text: str,
    known_tools: dict[str, dict[str, Any]],
    allow_fuzzy: bool,
    *,
    allow_bare_args_infer: bool = False,
) -> tuple[list[dict[str, Any]], list[tuple[int, int]]]:
    """Extract one or more tool-call objects and their character spans with bounded scan work."""
    decoder = json.JSONDecoder()
    calls: list[dict[str, Any]] = []
    spans: list[tuple[int, int]] = []
    idx = 0
    length = len(text)
    attempts = 0

    while idx < length and attempts < _MAX_JSON_SCAN_ATTEMPTS:
        next_obj = text.find("{", idx)
        next_arr = text.find("[", idx)
        candidates = [p for p in (next_obj, next_arr) if p != -1]
        if not candidates:
            break
        start = min(candidates)
        attempts += 1
        try:
            parsed, end = decoder.raw_decode(text, start)
        except (json.JSONDecodeError, RecursionError):
            idx = start + 1
            continue

        found_here: list[dict[str, Any]] = []
        if isinstance(parsed, list):
            for item in parsed:
                found_here.extend(
                    _extract_candidate_dict_as_calls(
                        item, known_tools, allow_fuzzy, allow_bare_args_infer=allow_bare_args_infer
                    )
                )
        elif isinstance(parsed, dict):
            found_here.extend(
                _extract_candidate_dict_as_calls(
                    parsed, known_tools, allow_fuzzy, allow_bare_args_infer=allow_bare_args_infer
                )
            )
        if found_here:
            calls.extend(found_here)
            spans.append((start, end))
        idx = end

    return calls, spans


def _extract_multiple_json_calls(
    text: str,
    known_tools: dict[str, dict[str, Any]],
    allow_fuzzy: bool,
    *,
    allow_bare_args_infer: bool = False,
) -> list[dict[str, Any]]:
    """Extract one or more tool-call objects from a JSON array or consecutive bare JSON objects."""
    calls, _ = _extract_multiple_json_calls_with_spans(
        text, known_tools, allow_fuzzy, allow_bare_args_infer=allow_bare_args_infer
    )
    return calls


def _extract_mistral_args_calls(
    text: str, known_tools: dict[str, dict[str, Any]], allow_fuzzy: bool
) -> tuple[list[dict[str, Any]], str]:
    """Extract one or more Ministral-3 `tool_name[ARGS]{...}` calls from content."""
    if "[ARGS]" not in text:
        return [], text
    decoder = json.JSONDecoder()
    calls: list[dict[str, Any]] = []
    spans: list[tuple[int, int]] = []
    matches = list(_MISTRAL_ARGS_TAG_RE.finditer(text))
    for i_m, m in enumerate(matches):
        raw_name = m.group(1)
        start = m.end()
        next_start = matches[i_m + 1].start() if i_m + 1 < len(matches) else len(text)
        try:
            parsed, end = decoder.raw_decode(text, start)
        except (json.JSONDecodeError, RecursionError):
            slice_text = text[start:next_start]
            parsed, _ = repair_json_object(slice_text)
            end = next_start
        if not isinstance(parsed, dict):
            continue
        matched_name, _ = _match_tool_name(raw_name, known_tools, allow_fuzzy)
        if known_tools and matched_name not in known_tools:
            continue
        calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {
                    "name": matched_name,
                    "arguments": json.dumps(parsed, ensure_ascii=False),
                },
            }
        )
        spans.append((m.start(), end))
    if not calls:
        return [], text
    # Remove matched spans from end to start
    remaining = text
    for s, e in reversed(spans):
        remaining = remaining[:s] + remaining[e:]
    return calls, remaining.strip()


def _parse_xml_scalar_value(raw_val: str) -> Any:
    """Decode an XML tag value, stripping redundant outer quotes and parsing JSON objects/arrays."""
    val = html.unescape(raw_val.strip())
    if not val:
        return ""
    if val[0] in ("{", "["):
        try:
            return json.loads(val)
        except (json.JSONDecodeError, RecursionError):
            if val[0] == "{":
                repaired, _ = repair_json_object(val)
                if isinstance(repaired, dict):
                    return repaired
    if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
        try:
            parsed = json.loads(val)
            if isinstance(parsed, str):
                return parsed
        except (json.JSONDecodeError, RecursionError):
            # Handle regex/backslash strings like `"\d+\.\d+"` where JSON escape is invalid
            return val[1:-1]
    return val


def _extract_xml_param_eq_body(body: str) -> dict[str, Any]:
    """Parse `<parameter=key>val</parameter>` tags, tolerating duplicate `</parameter>` closers."""
    cleaned = _XML_DUP_PARAM_CLOSE_RE.sub("</parameter>", body)
    args_obj: dict[str, Any] = {}
    for pm in _XML_PARAM_EQ_RE.finditer(cleaned):
        key = pm.group(1).strip()
        args_obj[key] = _parse_xml_scalar_value(pm.group(2))
    return args_obj


def _extract_xml_function_calls(
    text: str, known_tools: dict[str, dict[str, Any]], allow_fuzzy: bool
) -> tuple[list[dict[str, Any]], str]:
    """Extract XML `<function name="..." arguments='...'/>` and `<function=name>{...}</function>` calls."""
    decoder = json.JSONDecoder()
    calls: list[dict[str, Any]] = []
    spans: list[tuple[int, int]] = []

    # Variant A: attribute-style `<function name="tool" arguments='{...}'/>` (self-closing, unclosed, or paired)
    for m in _XML_FUNC_ATTR_RE.finditer(text):
        raw_name = m.group(1)
        quote = m.group(2)
        start = m.end()
        parsed: Any = None
        end_pos = -1

        try:
            obj, json_end = decoder.raw_decode(text, start)
            if isinstance(obj, dict):
                close_m = re.match(
                    rf"\s*{re.escape(quote)}\s*/?\s*>(?:\s*</(?:function|tool_call)>)?",
                    text[json_end:],
                    re.IGNORECASE,
                )
                if close_m:
                    parsed = obj
                    end_pos = json_end + close_m.end()
        except (json.JSONDecodeError, RecursionError):
            pass

        if parsed is None:
            close_m = re.search(
                rf"{re.escape(quote)}\s*/?\s*>(?:\s*</(?:function|tool_call)>)?",
                text[start:],
                re.IGNORECASE,
            )
            if close_m:
                raw_attr = html.unescape(text[start : start + close_m.start()])
                repaired, _ = repair_json_object(raw_attr)
                if isinstance(repaired, dict):
                    parsed = repaired
                    end_pos = start + close_m.end()

        if not isinstance(parsed, dict) or end_pos == -1:
            continue

        matched_name, _ = _match_tool_name(raw_name, known_tools, allow_fuzzy)
        if known_tools and matched_name not in known_tools:
            continue

        calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {
                    "name": matched_name,
                    "arguments": json.dumps(parsed, ensure_ascii=False),
                },
            }
        )
        spans.append((m.start(), end_pos))

    # Variant B: tag-body style `<function=tool>{...}</function>` or `<function=tool><parameter=k>v</parameter></function>`
    if not calls:
        for m in _XML_FUNC_BODY_RE.finditer(text):
            raw_name = m.group(1)
            body = html.unescape(m.group(2).strip())
            parsed_obj: dict[str, Any] | None = None
            if "<parameter" in body.lower():
                param_args = _extract_xml_param_eq_body(body)
                if param_args:
                    parsed_obj = param_args
            if parsed_obj is None:
                repaired, _ = repair_json_object(body)
                if isinstance(repaired, dict):
                    parsed_obj = repaired
            if not isinstance(parsed_obj, dict):
                continue
            matched_name, _ = _match_tool_name(raw_name, known_tools, allow_fuzzy)
            if known_tools and matched_name not in known_tools:
                continue
            calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {
                        "name": matched_name,
                        "arguments": json.dumps(parsed_obj, ensure_ascii=False),
                    },
                }
            )
            spans.append((m.start(), m.end()))

    if not calls:
        return [], text

    remaining = text
    for s, e in reversed(spans):
        remaining = remaining[:s] + remaining[e:]
    remaining = _EMPTY_FENCE_RE.sub("", remaining).strip()
    return calls, remaining


def _extract_xml_nested_tool_call(
    block: str, known_tools: dict[str, dict[str, Any]], allow_fuzzy: bool
) -> list[dict[str, Any]]:
    """Extract nested XML inside `<tool_call>` such as
    `<name>read_file</name><arguments><path>server.py</path></arguments>`
    or `<function=read_file><parameter=path>server.py</parameter></function>`."""
    if "<" not in block:
        return []

    if "<function" in block.lower():
        fn_calls, _ = _extract_xml_function_calls(block, known_tools, allow_fuzzy)
        if fn_calls:
            return fn_calls

    name_m = _XML_NESTED_NAME_RE.search(block)
    if not name_m:
        return []
    raw_name = html.unescape(name_m.group(1)).strip().strip('"\'')
    if not raw_name:
        return []
    matched_name, _ = _match_tool_name(raw_name, known_tools, allow_fuzzy)
    if known_tools and matched_name not in known_tools:
        return []

    args_obj: dict[str, Any] = {}
    args_m = _XML_NESTED_ARGS_RE.search(block)
    if args_m:
        args_body = args_m.group(1).strip()
        if args_body:
            repaired, _ = repair_json_object(args_body)
            if isinstance(repaired, dict) and not args_body.startswith("<"):
                args_obj = repaired
            elif "<parameter" in args_body.lower():
                args_obj = _extract_xml_param_eq_body(args_body)
            else:
                for child_m in (_XML_CHILD_TAG_RE.finditer(args_body) if "</" in args_body else ()):
                    key = child_m.group(1).strip()
                    args_obj[key] = _parse_xml_scalar_value(child_m.group(2))
    else:
        # Fallback: sibling parameter tags directly inside <tool_call> alongside <name>
        remainder = _XML_NESTED_NAME_RE.sub("", block, count=1)
        if "<parameter" in remainder.lower():
            args_obj = _extract_xml_param_eq_body(remainder)
        else:
            for child_m in (_XML_CHILD_TAG_RE.finditer(remainder) if "</" in remainder else ()):
                key = child_m.group(1).strip()
                if key.lower() not in ("name", "tool_name", "function_name", "function"):
                    args_obj[key] = _parse_xml_scalar_value(child_m.group(2))

    return [
        {
            "id": f"call_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {
                "name": matched_name,
                "arguments": json.dumps(args_obj, ensure_ascii=False),
            },
        }
    ]



_GEMMA4_CALL_RE = re.compile(
    r"(?:<\|call(?:\|>|>|:)|(?:^|\n)\s*call:|(?<=[}|>])\s*call:)(?:[a-zA-Z0-9_.-]+:)?([a-zA-Z0-9_.-]+)\s*(\{)",
    re.DOTALL | re.IGNORECASE,
)
_UNQUOTED_KEY_TOKEN_RE = re.compile(
    r'"[^"\\]*(?:\\.[^"\\]*)*"|\'[^\'\\]*(?:\\.[^\'\\]*)*\'|([\{,][ \t\r\n]*)([a-zA-Z_][a-zA-Z0-9_-]*)[ \t\r\n]*:',
)


def _quote_unquoted_json_keys(raw_obj: str) -> str:
    """Quote bare JS/Gemma4 object keys while leaving double-quoted string literals untouched."""
    def _repl(m: re.Match[str]) -> str:
        if m.group(1) is None:
            return m.group(0)
        return f'{m.group(1)}"{m.group(2)}":'
    return _UNQUOTED_KEY_TOKEN_RE.sub(_repl, raw_obj)


def _extract_gemma4_call_syntax(
    text: str,
    known_tools: dict[str, dict[str, Any]],
    allow_fuzzy: bool,
) -> tuple[list[dict[str, Any]], str]:
    """Extract leaked Gemma 4 native `call:func{key:"val"}` or `<|call:func{key:<|"|>val<|"|>}|>`
    tool calls (ollama/ollama#20578) without touching unrelated prose or unknown tool names.
    """
    low_text = text.lower()
    if "call:" not in low_text and "<|call" not in low_text:
        return [], text

    calls: list[dict[str, Any]] = []
    spans: list[tuple[int, int]] = []
    last_span_end = 0

    for m in _GEMMA4_CALL_RE.finditer(text):
        if m.start() < last_span_end:
            continue
        raw_name = m.group(1)
        matched_name, _ = _match_tool_name(raw_name, known_tools, allow_fuzzy)
        if known_tools and matched_name not in known_tools:
            continue

        brace_start = m.start(2)
        depth = 0
        quote_mode: str | None = None
        esc = False
        end_idx = -1
        i = brace_start
        n = len(text)
        raw_chars: list[str] = []
        while i < n:
            if text.startswith('<|"|>', i):
                if quote_mode is None:
                    quote_mode = '<|"|>'
                    raw_chars.append('"')
                elif quote_mode == '<|"|>':
                    quote_mode = None
                    raw_chars.append('"')
                else:
                    raw_chars.append('<|\\"|>')
                i += 5
                continue
            ch = text[i]
            if quote_mode == '<|"|>':
                if ch == '"':
                    raw_chars.append('\\"')
                elif ch == "\\":
                    raw_chars.append("\\\\")
                elif ch == "\n":
                    raw_chars.append("\\n")
                elif ch == "\r":
                    raw_chars.append("\\r")
                elif ch == "\t":
                    raw_chars.append("\\t")
                elif ord(ch) < 0x20:
                    raw_chars.append(f"\\u{ord(ch):04x}")
                else:
                    raw_chars.append(ch)
                i += 1
                continue
            raw_chars.append(ch)
            if esc:
                esc = False
                i += 1
                continue
            if ch == "\\" and quote_mode in ('"', "'"):
                esc = True
                i += 1
                continue
            if ch == '"' and quote_mode in (None, '"'):
                quote_mode = None if quote_mode == '"' else '"'
                i += 1
                continue
            if ch == "'" and quote_mode in (None, "'"):
                quote_mode = None if quote_mode == "'" else "'"
                i += 1
                continue
            if quote_mode is None:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        end_idx = i + 1
                        break
            i += 1
        if end_idx == -1:
            continue

        raw_obj = "".join(raw_chars)
        parsed, _ = repair_json_object(raw_obj)
        if parsed is None:
            quoted_obj = _quote_unquoted_json_keys(raw_obj)
            parsed, _ = repair_json_object(quoted_obj)
        if not isinstance(parsed, dict):
            continue

        span_start = m.start()
        if span_start >= 2 and text[span_start - 2 : span_start] == "<|":
            span_start -= 2
        span_end = end_idx
        if text.startswith("<|call|>", span_end):
            span_end += 8
        elif text.startswith("|>", span_end):
            span_end += 2

        calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {
                    "name": matched_name,
                    "arguments": json.dumps(parsed, ensure_ascii=False),
                },
            }
        )
        spans.append((span_start, span_end))
        last_span_end = span_end

    if not calls:
        return [], text

    parts: list[str] = []
    cursor = 0
    for s, e in spans:
        if s > cursor:
            parts.append(text[cursor:s])
        cursor = max(cursor, e)
    if cursor < len(text):
        parts.append(text[cursor:])
    remaining = "".join(parts).strip()
    return calls, remaining


_TOOL_START_MARKERS_RE = re.compile(
    r'<tool_call\b|<\|tool_call\|>|<function[=\s]|\[TOOL_CALLS\]|\[ARGS\]|```json\b|```(?:tool_call|tool)?[ \t]*(?:\r?\n[ \t]*)?[\{\[]|<\|call(?:[:>]|\|>)|(?<![A-Za-z0-9_])call:[A-Za-z_][A-Za-z0-9_.-]*[ \t]*\{|(?:^|\n|[ \t])\{[ \t\r\n]*"(?:name|tool|function)"[ \t\r\n]*:',
    re.IGNORECASE,
)


_THINK_OPEN_RE = re.compile(r"<think[ \t]*>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think[ \t]*>", re.IGNORECASE)


def _apply_think_firewall(text: str) -> str:
    """Strict `</think>` one-way gate (fixes lmstudio-bug-tracker#1592).

    Iteratively strips `<think>...</think>` blocks, unclosed `<think>`, and orphan leading `</think>`
    ONLY when they appear before the first real tool-call marker outside reasoning, so literal
    `<think>` / `</think>` tags inside tool-call arguments (across all syntaxes) are preserved verbatim.
    """
    cur = text
    for _ in range(256):
        tc_match = _TOOL_START_MARKERS_RE.search(cur)
        first_tc = tc_match.start() if tc_match is not None else -1
        open_m = _THINK_OPEN_RE.search(cur)
        close_m = _THINK_CLOSE_RE.search(cur)
        start_think = open_m.start() if open_m is not None else -1
        end_think = close_m.start() if close_m is not None else -1

        if first_tc != -1 and start_think != -1 and first_tc < start_think:
            if cur[first_tc:first_tc + 3] == "```" and cur[tc_match.end():start_think].strip() == "":
                first_tc = -1

        # 1. Leading <think> before any real tool-call marker (depth-aware for nested <think>)
        if start_think != -1 and open_m is not None and (first_tc == -1 or start_think < first_tc):
            depth = 1
            pos = open_m.end()
            close_end = -1
            while depth > 0:
                nxt_open = _THINK_OPEN_RE.search(cur, pos)
                nxt_close = _THINK_CLOSE_RE.search(cur, pos)
                if nxt_close is None:
                    close_end = -1
                    break
                if nxt_open is not None and nxt_open.start() < nxt_close.start():
                    depth += 1
                    pos = nxt_open.end()
                else:
                    depth -= 1
                    pos = nxt_close.end()
                    if depth == 0:
                        close_end = nxt_close.end()
            if close_end != -1:
                cur = cur[:start_think] + cur[close_end:]
                continue
            # Unclosed <think>: only truncate when at start or when a tool-call marker exists after it
            if start_think == 0 or cur[:start_think].strip() == "" or _TOOL_START_MARKERS_RE.search(cur, open_m.end()) is not None:
                return cur[:start_think].strip()
            break

        # 2. Orphan leading `... </think> <tool_call>...` (model omitted opening <think>)
        if end_think != -1 and (first_tc == -1 or end_think < first_tc):
            search_end = first_tc if first_tc != -1 else len(cur)
            last_close = None
            for m in _THINK_CLOSE_RE.finditer(cur, 0, search_end):
                last_close = m
            if last_close is not None:
                cur = cur[last_close.end():]
                continue

        break

    return cur.strip()


def _extract_inline_tool_calls(
    text: str,
    known_tools: dict[str, dict[str, Any]],
    allow_fuzzy: bool,
    source_tag: str,
    *,
    extract_bare_json: bool = False,
) -> tuple[list[dict[str, Any]], str, list[str]]:
    """Extract leaked tool calls from `content` or `reasoning` / `reasoning_content`."""
    if not isinstance(text, str) or not text.strip():
        return [], text, []

    extracted: list[dict[str, Any]] = []
    rules: list[str] = []
    cleaned = text

    # Strict `</think>` one-way firewall on content AND reasoning fields (including <think > / </think >)
    if _THINK_OPEN_RE.search(cleaned) or _THINK_CLOSE_RE.search(cleaned):
        cleaned = _apply_think_firewall(cleaned)
        if not cleaned:
            return [], text, []

    # Detect and strip Phi-4 `<|tool_call|>` special tokens
    has_phi_token = bool(_PHI_TOOL_TOKEN_RE.search(cleaned))
    if has_phi_token:
        cleaned = _PHI_TOOL_TOKEN_RE.sub("", cleaned).strip()

    # 1. <tool_call>...</tool_call> tags (Qwen / Hermes / prompt-tools fallback)
    tag_matches = list(_TOOL_CALL_TAG_RE.finditer(cleaned)) if "</tool_call>" in cleaned.lower() else []
    if tag_matches:
        matched_spans: list[tuple[int, int]] = []
        for m in tag_matches:
            block = m.group(1)
            before_len = len(extracted)
            multi = _extract_multiple_json_calls(
                block, known_tools, allow_fuzzy, allow_bare_args_infer=True
            )
            if multi:
                extracted.extend(multi)
            else:
                parsed, _ = repair_json_object(block)
                cand = _extract_candidate_dict_as_calls(
                    parsed, known_tools, allow_fuzzy, allow_bare_args_infer=True
                )
                if cand:
                    extracted.extend(cand)
                else:
                    extracted.extend(
                        _extract_xml_nested_tool_call(block, known_tools, allow_fuzzy)
                    )
            if len(extracted) > before_len:
                matched_spans.append(m.span())
        if extracted:
            for start, end in reversed(matched_spans):
                cleaned = cleaned[:start] + cleaned[end:]
            cleaned = cleaned.strip()
            rules.append(f"resp_extract_xml_tool_call_{source_tag}")
            return extracted, cleaned, rules

    # 1b. XML <function name="..." arguments='...'/> or <function=name>{...}</function> (Qwen/Llama/llama.cpp)
    if "<function" in cleaned.lower() or "<tool_call" in cleaned.lower():
        xml_fn_calls, remaining = _extract_xml_function_calls(cleaned, known_tools, allow_fuzzy)
        if xml_fn_calls:
            rules.append(f"resp_extract_xml_function_call_{source_tag}")
            return xml_fn_calls, remaining, rules

    # 2. [TOOL_CALLS][...] (Mistral)
    mistral_match = _MISTRAL_TAG_RE.search(cleaned)
    if mistral_match:
        multi = _extract_multiple_json_calls(mistral_match.group(1), known_tools, allow_fuzzy)
        if multi:
            cleaned = cleaned[: mistral_match.start()].strip()
            rules.append(f"resp_extract_mistral_tool_call_{source_tag}")
            return multi, cleaned, rules

    # 2b. tool_name[ARGS]{...} (Ministral-3)
    if "[ARGS]" in cleaned:
        args_calls, remaining = _extract_mistral_args_calls(cleaned, known_tools, allow_fuzzy)
        if args_calls:
            rules.append(f"resp_extract_mistral_args_call_{source_tag}")
            return args_calls, remaining, rules

    # 2c. Gemma 4 native `call:func{...}` / `<|call|>func{...}` leaks (ollama/ollama#20578)
    low_cleaned = cleaned.lower()
    if "call:" in low_cleaned or "<|call" in low_cleaned:
        g4_calls, remaining = _extract_gemma4_call_syntax(cleaned, known_tools, allow_fuzzy)
        if g4_calls:
            rules.append(f"resp_extract_gemma4_call_{source_tag}")
            return g4_calls, remaining, rules

    # 3. Fenced ```...``` blocks (```json, ```tool_call, ```tool, plain ```) containing tool calls
    matched_spans: list[tuple[int, int]] = []
    allow_fence_infer = (source_tag == "content")
    for m in _CODE_BLOCK_RE.finditer(cleaned):
        block = m.group(1)
        block_calls = _extract_multiple_json_calls(
            block, known_tools, allow_fuzzy, allow_bare_args_infer=allow_fence_infer
        )
        if not block_calls:
            parsed, _ = repair_json_object(block)
            block_calls = _extract_candidate_dict_as_calls(
                parsed, known_tools, allow_fuzzy, allow_bare_args_infer=allow_fence_infer
            )
        if block_calls:
            extracted.extend(block_calls)
            matched_spans.append(m.span())
    if extracted:
        parts: list[str] = []
        last_end = 0
        for start, end in matched_spans:
            parts.append(cleaned[last_end:start])
            last_end = end
        parts.append(cleaned[last_end:])
        cleaned = "".join(parts).strip()
        rules.append(f"resp_extract_fenced_tool_call_{source_tag}")
        return extracted, cleaned, rules

    # 4. One or more bare JSON objects / JSON array in content matching declared tool names (opt-in or Phi token)
    if (extract_bare_json or has_phi_token) and ("{" in cleaned or "[" in cleaned) and known_tools:
        multi, multi_spans = _extract_multiple_json_calls_with_spans(
            cleaned,
            known_tools,
            allow_fuzzy,
            allow_bare_args_infer=(has_phi_token and source_tag == "content"),
        )
        if multi:
            rule_name = (
                f"resp_extract_parallel_bare_json_{source_tag}"
                if len(multi) > 1
                else f"resp_extract_bare_json_tool_call_{source_tag}"
            )
            rules.append(rule_name)
            # Preserve surrounding prose instead of discarding all non-JSON text
            rem_parts: list[str] = []
            cur = 0
            for sp_s, sp_e in multi_spans:
                if sp_s > cur:
                    rem_parts.append(cleaned[cur:sp_s])
                cur = max(cur, sp_e)
            if cur < len(cleaned):
                rem_parts.append(cleaned[cur:])
            remaining_prose = "".join(rem_parts).strip()
            return multi, remaining_prose, rules

        parsed, _ = repair_json_object(cleaned)
        calls = _extract_candidate_dict_as_calls(
            parsed,
            known_tools,
            allow_fuzzy,
            allow_bare_args_infer=(has_phi_token and source_tag == "content"),
        )
        if calls:
            rules.append(f"resp_extract_bare_json_tool_call_{source_tag}")
            return calls, "", rules

    return [], text, []


def repair_chat_response(
    response_body: dict[str, Any],
    tools: list[dict[str, Any]] | None,
    *,
    extract_inline: bool = True,
    extract_bare_json: bool = False,
    coerce_types: bool = True,
    fuzzy_tool_names: bool = False,
) -> tuple[dict[str, Any], list[str], list[str]]:
    """Repair tool calls in an OpenAI ChatCompletion response body.

    Returns `(repaired_body, applied_rules, validation_errors)`.
    """
    body = copy.deepcopy(response_body)
    rules: list[str] = []
    validation_errors: list[str] = []
    known_tools = _index_tools(tools)

    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        return body, rules, validation_errors

    choice = choices[0]
    if not isinstance(choice, dict):
        return body, rules, validation_errors

    message = choice.get("message")
    if not isinstance(message, dict):
        return body, rules, validation_errors

    orig_finish_reason = choice.get("finish_reason")
    tool_calls = message.get("tool_calls")

    # Step 1: If no structured tool_calls, check for leaked calls in content / reasoning / reasoning_content
    if (not tool_calls) and extract_inline and known_tools:
        for field, tag in (
            ("content", "content"),
            ("reasoning_content", "reasoning"),
            ("reasoning", "reasoning"),
        ):
            raw_text = message.get(field)
            if isinstance(raw_text, str) and raw_text.strip():
                found, remaining, extract_rules = _extract_inline_tool_calls(
                    raw_text, known_tools, fuzzy_tool_names, tag, extract_bare_json=extract_bare_json
                )
                if found:
                    tool_calls = found
                    message["tool_calls"] = tool_calls
                    message[field] = remaining if remaining else None
                    rules.extend(extract_rules)
                    break

    if not isinstance(tool_calls, list) or not tool_calls:
        return body, list(dict.fromkeys(rules)), validation_errors

    # Step 2: Repair every tool call in place (fail-closed on null/empty tool names)
    seen_ids: set[str] = set()
    kept_calls: list[dict[str, Any]] = []
    dropped_null_name = False

    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue

        fn = tc.get("function")
        if not isinstance(fn, dict):
            validation_errors.append("Malformed tool call: missing 'function' object.")
            dropped_null_name = True
            continue

        raw_name_val = fn.get("name")
        raw_name = str(raw_name_val).strip() if raw_name_val is not None else ""
        if not raw_name or raw_name.lower() in ("null", "none"):
            validation_errors.append(
                f"Malformed tool call: missing or null tool name ({raw_name_val!r})."
            )
            dropped_null_name = True
            continue

        tc_id = tc.get("id")
        if not isinstance(tc_id, str) or not tc_id.strip() or tc_id in seen_ids:
            tc["id"] = f"call_{uuid.uuid4().hex[:12]}"
            rules.append("resp_synthesize_call_id")
        seen_ids.add(tc["id"])

        if tc.get("type") != "function":
            tc["type"] = "function"
            rules.append("resp_set_function_type")

        matched_name, name_rule = _match_tool_name(raw_name, known_tools, fuzzy_tool_names)
        if name_rule:
            fn["name"] = matched_name
            rules.append(name_rule)

        if known_tools and matched_name not in known_tools:
            validation_errors.append(
                f"Unknown tool '{raw_name}'. Available tools: {sorted(known_tools.keys())}."
            )
            kept_calls.append(tc)
            continue

        raw_args = fn.get("arguments")
        parsed_args, arg_rules = repair_json_object(raw_args)
        rules.extend(arg_rules)

        if parsed_args is None:
            validation_errors.append(
                f"Tool '{matched_name}' arguments could not be parsed as a JSON object: {str(raw_args)[:160]!r}."
            )
            kept_calls.append(tc)
            continue

        fn_schema = known_tools.get(matched_name)
        if fn_schema:
            parsed_args, did_unwrap = _unwrap_nested_args(parsed_args, fn_schema)
            if did_unwrap:
                rules.append("resp_unwrap_nested_args")

            parsed_args, did_remap = _remap_arg_aliases(parsed_args, fn_schema)
            if did_remap:
                rules.append("resp_remap_arg_alias")

        if fn_schema and coerce_types:
            parsed_args, coerce_rules = _coerce_arguments(parsed_args, fn_schema)
            rules.extend(coerce_rules)

        fn["arguments"] = json.dumps(parsed_args, ensure_ascii=False, allow_nan=False)

        if fn_schema:
            validation_errors.extend(
                _validate_arguments(matched_name, parsed_args, fn_schema)
            )

        kept_calls.append(tc)

    if dropped_null_name:
        rules.append("resp_drop_null_tool_name")
        if kept_calls:
            message["tool_calls"] = kept_calls
        else:
            message.pop("tool_calls", None)

    # Guard truncated tool calls when upstream hit max_tokens (finish_reason == "length")
    if orig_finish_reason == "length" and validation_errors:
        rules.append("resp_truncated_tool_call")
        validation_errors.append(
            "Tool call was truncated due to max_tokens (finish_reason='length'); "
            "emit a shorter complete tool call or increase max_tokens."
        )
    elif (
        message.get("tool_calls")
        and orig_finish_reason != "length"
        and choice.get("finish_reason") != "tool_calls"
        and not any("could not be parsed as a JSON object" in e for e in validation_errors)
    ):
        choice["finish_reason"] = "tool_calls"
        rules.append("resp_fix_finish_reason")

    return body, list(dict.fromkeys(rules)), validation_errors
