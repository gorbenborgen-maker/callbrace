"""Structured Outputs (`response_format`: json_object / json_schema) sanitization and repair."""

from __future__ import annotations

import copy
import json
import math
import re
from typing import Any

from .json_repair import _has_non_finite_float, _reject_json_constant as _reject_non_rfc_constant, repair_json_object
from .schema_sanitizer import sanitize_schema


def _is_inside_leading_json(cleaned: str, pos: int) -> bool:
    """Return True only if `pos` lies inside a JSON container that starts before `pos`."""
    dec = json.JSONDecoder(parse_constant=_reject_non_rfc_constant)
    attempts = 0
    for idx, ch in enumerate(cleaned[:pos]):
        if ch in "{[":
            attempts += 1
            if attempts > 32:
                break
            try:
                val, end_idx = dec.raw_decode(cleaned, idx)
                if isinstance(val, (dict, list)) and end_idx > pos:
                    return True
            except (json.JSONDecodeError, ValueError, RecursionError):
                continue
    return False

_EXPLICIT_JSON_FENCE_RE = re.compile(r"```json[ \t]*(?:\r?\n)?([\s\S]*?)```", re.IGNORECASE)
_FENCED_JSON_RE = re.compile(r"```(?:[a-zA-Z0-9_-]{0,32})?[ \t]*(?:\r?\n)?([\s\S]*?)```", re.IGNORECASE)
_MAX_RAW_DECODE_ATTEMPTS = 256


def has_json_response_format(payload: dict[str, Any]) -> bool:
    """Return True if request asks for OpenAI json_object or json_schema structured output."""
    rf = payload.get("response_format")
    if not isinstance(rf, dict):
        return False
    return rf.get("type") in ("json_object", "json_schema")


def sanitize_response_format(
    response_format: Any,
) -> tuple[Any, list[str]]:
    """Sanitize `response_format.json_schema.schema` for local GBNF/grammar backends."""
    if not isinstance(response_format, dict):
        return response_format, []
    if response_format.get("type") != "json_schema":
        return response_format, []
    js = response_format.get("json_schema")
    if not isinstance(js, dict) or not isinstance(js.get("schema"), dict):
        return response_format, []

    out = copy.deepcopy(response_format)
    clean_schema, rules = sanitize_schema(out["json_schema"]["schema"])
    out["json_schema"]["schema"] = clean_schema
    return out, [f"rf_{r}" for r in rules]


def _extract_json_candidate(text: str, *, prefer_object: bool = False) -> tuple[str, list[str]]:
    rules: list[str] = []
    cleaned = text.strip()
    # Strip <think>...</think>, unclosed <think>, or orphan </think> ONLY when outside a JSON payload
    for _ in range(32):
        low = cleaned.lower()
        start_think = low.find("<think>")
        if start_think != -1 and not _is_inside_leading_json(cleaned, start_think):
            depth = 1
            pos = start_think + len("<think>")
            close_idx = -1
            while depth > 0:
                nxt_open = low.find("<think>", pos)
                nxt_close = low.find("</think>", pos)
                if nxt_close == -1:
                    close_idx = -1
                    break
                if nxt_open != -1 and nxt_open < nxt_close:
                    depth += 1
                    pos = nxt_open + len("<think>")
                else:
                    depth -= 1
                    pos = nxt_close + len("</think>")
                    if depth == 0:
                        close_idx = nxt_close
            if close_idx != -1:
                cleaned = (cleaned[:start_think] + cleaned[close_idx + len("</think>") :]).strip()
            else:
                cleaned = cleaned[:start_think].strip()
            if "structured_strip_think" not in rules:
                rules.append("structured_strip_think")
            continue
        close_idx = low.find("</think>")
        if close_idx != -1 and not _is_inside_leading_json(cleaned, close_idx):
            cleaned = cleaned[close_idx + len("</think>") :].strip()
            if "structured_strip_think" not in rules:
                rules.append("structured_strip_think")
            continue
        break

    # Unwrap outer markdown fence cleanly without truncating on inner triple backticks
    if cleaned.startswith("```"):
        first_nl = cleaned.find("\n")
        if first_nl != -1:
            inner = cleaned[first_nl + 1 :]
            if inner.rstrip().endswith("```"):
                inner = inner.rstrip()[:-3]
            cleaned = inner.strip()
            rules.append("structured_unwrap_fence")
    else:
        open_fence = re.search(r"```json\b[^\n]*\n", cleaned, re.IGNORECASE) or re.search(
            r"```(?:[a-zA-Z0-9_-]*)?\s*\n", cleaned, re.IGNORECASE
        )
        if open_fence:
            after = cleaned[open_fence.end() :]
            decoded_from_fence = False
            after_stripped = after.lstrip()
            if after_stripped and after_stripped[0] in "{[":
                try:
                    dec = json.JSONDecoder(parse_constant=_reject_non_rfc_constant)
                    parsed_val, end_idx = dec.raw_decode(after_stripped, 0)
                    if isinstance(parsed_val, (dict, list)):
                        cleaned = after_stripped[:end_idx].strip()
                        rules.append("structured_unwrap_fence")
                        decoded_from_fence = True
                except (json.JSONDecodeError, ValueError, RecursionError):
                    pass
            if not decoded_from_fence:
                last_close = after.rfind("```")
                if last_close != -1:
                    candidate_inner = after[:last_close].strip()
                    try:
                        parsed_inner = json.loads(candidate_inner, parse_constant=_reject_non_rfc_constant)
                        if not _has_non_finite_float(parsed_inner):
                            cleaned = candidate_inner
                            rules.append("structured_unwrap_fence")
                            decoded_from_fence = True
                    except (json.JSONDecodeError, ValueError, RecursionError):
                        pass
                    if not decoded_from_fence:
                        repaired_inner, _ = repair_json_object(candidate_inner)
                        if repaired_inner is not None:
                            cleaned = candidate_inner
                            rules.append("structured_unwrap_fence")
                        else:
                            m = (
                                (_EXPLICIT_JSON_FENCE_RE.search(cleaned) or _FENCED_JSON_RE.search(cleaned))
                                if cleaned.count("```") >= 2
                                else None
                            )
                            if m and m.group(1).strip():
                                cleaned = m.group(1).strip()
                            else:
                                cleaned = candidate_inner
                            rules.append("structured_unwrap_fence")
        else:
            m = (
                (_EXPLICIT_JSON_FENCE_RE.search(cleaned) or _FENCED_JSON_RE.search(cleaned))
                if cleaned.count("```") >= 2
                else None
            )
            if m:
                cleaned = m.group(1).strip()
                rules.append("structured_unwrap_fence")

    # Trim trailing prose when payload starts with JSON (`{"a": 1}\nHope this helps!`)
    starts_with_valid_or_repairable = False
    if cleaned and cleaned[0] in "{[":
        try:
            json.loads(cleaned, parse_constant=_reject_non_rfc_constant)
            starts_with_valid_or_repairable = True
        except (json.JSONDecodeError, ValueError, RecursionError):
            decoder = json.JSONDecoder(parse_constant=_reject_non_rfc_constant)
            try:
                parsed_val, end_idx = decoder.raw_decode(cleaned, 0)
                if isinstance(parsed_val, (dict, list)):
                    starts_with_valid_or_repairable = True
                    if end_idx < len(cleaned):
                        cleaned = cleaned[:end_idx].strip()
                        rules.append("structured_trim_prose")
            except (json.JSONDecodeError, ValueError, RecursionError):
                repaired_leading, _ = repair_json_object(cleaned)
                if repaired_leading is not None:
                    starts_with_valid_or_repairable = True

    # Trim surrounding prose if JSON object/array is embedded in text
    if cleaned and not starts_with_valid_or_repairable:
        decoder = json.JSONDecoder(parse_constant=_reject_non_rfc_constant)
        extracted: str | None = None
        first_any: str | None = None
        attempts = 0
        for idx, ch in enumerate(cleaned):
            if ch in "{[":
                attempts += 1
                if attempts > _MAX_RAW_DECODE_ATTEMPTS:
                    break
                try:
                    parsed_val, end_idx = decoder.raw_decode(cleaned, idx)
                    if isinstance(parsed_val, dict):
                        extracted = cleaned[idx:end_idx]
                        break
                    if isinstance(parsed_val, list):
                        if not prefer_object:
                            extracted = cleaned[idx:end_idx]
                            break
                        if first_any is None:
                            first_any = cleaned[idx:end_idx]
                except (json.JSONDecodeError, ValueError, RecursionError):
                    continue
        if extracted is None and first_any is not None:
            extracted = first_any
        if extracted is not None:
            cleaned = extracted
            rules.append("structured_trim_prose")
        else:
            obj_idx = cleaned.find("{")
            arr_idx = cleaned.find("[")
            starts = [i for i in (obj_idx, arr_idx) if i >= 0]
            if starts:
                start = min(starts)
                end_char = "}" if cleaned[start] == "{" else "]"
                end = cleaned.rfind(end_char)
                if end > start:
                    cleaned = cleaned[start : end + 1]
                    rules.append("structured_trim_prose")
    return cleaned, rules


def _validate_against_schema(
    value: Any,
    schema: dict[str, Any],
    path: str = "$",
    _depth: int = 0,
    _defs: dict[str, Any] | None = None,
) -> list[str]:
    """Lightweight deterministic validator for common JSON Schema object/array/type constraints."""
    errors: list[str] = []
    if not isinstance(schema, dict) or _depth >= 32:
        return errors

    if _defs is None:
        _defs = {}
        for dk in ("$defs", "definitions"):
            if isinstance(schema.get(dk), dict):
                _defs.update(schema[dk])

    ref = schema.get("$ref")
    if isinstance(ref, str) and _defs:
        for prefix in ("#/$defs/", "#/definitions/"):
            if ref.startswith(prefix):
                key = ref[len(prefix) :]
                target = _defs.get(key)
                if isinstance(target, dict):
                    merged = dict(target)
                    for k, v in schema.items():
                        if k != "$ref":
                            merged[k] = v
                    return _validate_against_schema(value, merged, path, _depth + 1, _defs)

    allowed_types: set[str] = set()
    raw_type = schema.get("type")
    if isinstance(raw_type, str):
        allowed_types.add(raw_type)
    elif isinstance(raw_type, list):
        for t in raw_type:
            if isinstance(t, str):
                allowed_types.add(t)
    for comb in ("anyOf", "oneOf"):
        subs = schema.get(comb)
        if isinstance(subs, list) and subs:
            dict_subs = [s for s in subs if isinstance(s, dict)]
            # Only collect allowed_types from union when every branch specifies `type`
            if dict_subs and all("type" in s for s in dict_subs):
                for sub in dict_subs:
                    st = sub.get("type")
                    if isinstance(st, str):
                        allowed_types.add(st)
                    elif isinstance(st, list):
                        for t in st:
                            if isinstance(t, str):
                                allowed_types.add(t)

    def _type_ok(val: Any, t: str) -> bool:
        if t == "null":
            return val is None
        if t == "object":
            return isinstance(val, dict)
        if t == "array":
            return isinstance(val, list)
        if t == "string":
            return isinstance(val, str)
        if t == "integer":
            return isinstance(val, int) and not isinstance(val, bool)
        if t == "number":
            return isinstance(val, (int, float)) and not isinstance(val, bool)
        if t == "boolean":
            return isinstance(val, bool)
        return True

    if schema.get("nullable") is True:
        allowed_types.add("null")

    if allowed_types and not any(_type_ok(value, t) for t in allowed_types):
        label = next(iter(allowed_types)) if len(allowed_types) == 1 else " or ".join(sorted(allowed_types))
        return [f"{path}: expected {label}, got {type(value).__name__}"]

    if "const" in schema:
        expected_const = schema["const"]
        both_num = (
            isinstance(value, (int, float))
            and isinstance(expected_const, (int, float))
            and not isinstance(value, bool)
            and not isinstance(expected_const, bool)
        )
        const_ok = (both_num or type(value) is type(expected_const)) and value == expected_const
        if not const_ok:
            errors.append(f"{path}: expected const {expected_const!r}, got {value!r}")

    for comb in ("anyOf", "oneOf"):
        subs = schema.get(comb)
        if isinstance(subs, list) and subs:
            dict_subs = [s for s in subs if isinstance(s, dict)]
            if dict_subs:
                match_count = sum(
                    1 for s in dict_subs if len(_validate_against_schema(value, s, path, _depth + 1, _defs)) == 0
                )
                if comb == "anyOf" and match_count == 0:
                    errors.append(f"{path}: value does not match any anyOf branch")
                elif comb == "oneOf" and match_count != 1:
                    errors.append(f"{path}: value matched {match_count} oneOf branches (expected exactly 1)")

    all_of = schema.get("allOf")
    if isinstance(all_of, list):
        for sub in all_of:
            if isinstance(sub, dict):
                errors.extend(_validate_against_schema(value, sub, path, _depth + 1, _defs))

    if isinstance(value, dict) and (not allowed_types or "object" in allowed_types):
        required = schema.get("required") or []
        if isinstance(required, list):
            for key in required:
                if key not in value:
                    errors.append(f"{path}: missing required key '{key}'")
        props = schema.get("properties") or {}
        if isinstance(props, dict):
            addl = schema.get("additionalProperties")
            if addl is False:
                for k in value:
                    if k not in props:
                        errors.append(f"{path}: unexpected additional property '{k}'")
            elif isinstance(addl, dict):
                for k, v in value.items():
                    if k not in props:
                        errors.extend(_validate_against_schema(v, addl, f"{path}.{k}", _depth + 1, _defs))
            for k, prop_schema in props.items():
                if k in value and isinstance(prop_schema, dict):
                    errors.extend(_validate_against_schema(value[k], prop_schema, f"{path}.{k}", _depth + 1, _defs))
    elif isinstance(value, list) and (not allowed_types or "array" in allowed_types):
        min_items = schema.get("minItems")
        if isinstance(min_items, int) and not isinstance(min_items, bool) and len(value) < min_items:
            errors.append(f"{path}: expected at least {min_items} items, got {len(value)}")
        max_items = schema.get("maxItems")
        if isinstance(max_items, int) and not isinstance(max_items, bool) and len(value) > max_items:
            errors.append(f"{path}: expected at most {max_items} items, got {len(value)}")
        prefix_items = schema.get("prefixItems")
        prefix_count = 0
        if isinstance(prefix_items, list):
            prefix_count = len(prefix_items)
            for idx, p_schema in enumerate(prefix_items):
                if idx < len(value) and isinstance(p_schema, dict):
                    errors.extend(_validate_against_schema(value[idx], p_schema, f"{path}[{idx}]", _depth + 1, _defs))
        items_schema = schema.get("items")
        if isinstance(items_schema, dict):
            for idx, item in enumerate(value[prefix_count:], start=prefix_count):
                errors.extend(_validate_against_schema(item, items_schema, f"{path}[{idx}]", _depth + 1, _defs))

    enum_vals = schema.get("enum")
    if isinstance(enum_vals, list) and enum_vals:
        if not any((type(value) is type(e) or (isinstance(value, (int, float)) and isinstance(e, (int, float)) and not isinstance(value, bool) and not isinstance(e, bool))) and value == e for e in enum_vals):
            errors.append(f"{path}: value {value!r} not in enum {enum_vals!r}")

    return errors


def repair_structured_response(
    resp_json: dict[str, Any],
    response_format: dict[str, Any] | None,
) -> tuple[dict[str, Any], list[str], list[str]]:
    """Repair malformed JSON in `choices[0].message.content` for Structured Outputs requests."""
    if not isinstance(resp_json, dict) or not isinstance(response_format, dict):
        return resp_json, [], []

    rf_type = response_format.get("type")
    if rf_type not in ("json_object", "json_schema"):
        return resp_json, [], []

    choices = resp_json.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return resp_json, [], []
    msg = choices[0].get("message")
    if not isinstance(msg, dict) or msg.get("tool_calls"):
        return resp_json, [], []

    raw_content = msg.get("content")
    if not isinstance(raw_content, str) or not raw_content.strip():
        return resp_json, [], ["structured_output: empty content for JSON response_format"]

    out = copy.deepcopy(resp_json)
    rules: list[str] = []
    parsed: Any = None
    repaired_needed = False

    # Fast path: already strict JSON
    try:
        parsed = json.loads(raw_content, parse_constant=_reject_non_rfc_constant)
        if _has_non_finite_float(parsed):
            repaired_needed = True
            parsed = None
    except (json.JSONDecodeError, ValueError, RecursionError):
        repaired_needed = True

    if repaired_needed:
        schema_hint = (
            response_format.get("json_schema", {}).get("schema")
            if rf_type == "json_schema" and isinstance(response_format.get("json_schema"), dict)
            else None
        )
        prefer_obj = rf_type == "json_object" or (isinstance(schema_hint, dict) and schema_hint.get("type") == "object")
        candidate, extract_rules = _extract_json_candidate(raw_content, prefer_object=prefer_obj)
        rules.extend(extract_rules)
        try:
            parsed = json.loads(candidate, parse_constant=_reject_non_rfc_constant)
            if _has_non_finite_float(parsed):
                raise ValueError("Non-finite JSON float")
        except (json.JSONDecodeError, ValueError, RecursionError):
            fixed_obj, repair_rules = repair_json_object(candidate)
            if fixed_obj is not None:
                parsed = fixed_obj
                rules.extend(f"structured_{r}" for r in repair_rules)
                if not repair_rules:
                    rules.append("structured_json_repaired")
            else:
                return (
                    out,
                    list(dict.fromkeys(rules)),
                    ["structured_output: response is not valid JSON"],
                )

    if rf_type == "json_object" and not isinstance(parsed, dict):
        return (
            out,
            list(dict.fromkeys(rules)),
            [f"structured_output: expected JSON object, got {type(parsed).__name__}"],
        )

    validation_errors: list[str] = []
    if rf_type == "json_schema":
        js = response_format.get("json_schema")
        if isinstance(js, dict) and isinstance(js.get("schema"), dict):
            validation_errors = _validate_against_schema(parsed, js["schema"])

    if repaired_needed:
        out["choices"][0]["message"]["content"] = json.dumps(parsed, ensure_ascii=False)
        if not rules:
            rules.append("structured_json_repaired")

    return out, list(dict.fromkeys(rules)), validation_errors
