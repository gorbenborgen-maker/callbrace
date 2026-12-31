"""Structured Outputs (`response_format`: json_object / json_schema) sanitization and repair."""

from __future__ import annotations

import copy
import json
import re
from typing import Any

from .json_repair import repair_json_object
from .schema_sanitizer import sanitize_schema

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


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


def _extract_json_candidate(text: str) -> tuple[str, list[str]]:
    rules: list[str] = []
    cleaned = text.strip()
    if _THINK_BLOCK_RE.search(cleaned):
        cleaned = _THINK_BLOCK_RE.sub("", cleaned).strip()
        rules.append("structured_strip_think")

    m = _FENCED_JSON_RE.search(cleaned)
    if m:
        cleaned = m.group(1).strip()
        rules.append("structured_unwrap_fence")

    # Trim surrounding prose if JSON object/array is embedded in text
    if cleaned and cleaned[0] not in "{[":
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


def _validate_against_schema(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Lightweight deterministic validator for common JSON Schema object/array/type constraints."""
    errors: list[str] = []
    if not isinstance(schema, dict):
        return errors

    expected_type = schema.get("type")
    if expected_type == "object":
        if not isinstance(value, dict):
            return [f"{path}: expected object, got {type(value).__name__}"]
        required = schema.get("required") or []
        if isinstance(required, list):
            for key in required:
                if key not in value:
                    errors.append(f"{path}: missing required key '{key}'")
        props = schema.get("properties") or {}
        if isinstance(props, dict):
            for k, prop_schema in props.items():
                if k in value and isinstance(prop_schema, dict):
                    errors.extend(_validate_against_schema(value[k], prop_schema, f"{path}.{k}"))
    elif expected_type == "array":
        if not isinstance(value, list):
            return [f"{path}: expected array, got {type(value).__name__}"]
        items_schema = schema.get("items")
        if isinstance(items_schema, dict):
            for idx, item in enumerate(value):
                errors.extend(_validate_against_schema(item, items_schema, f"{path}[{idx}]"))
    elif expected_type == "string" and not isinstance(value, str):
        errors.append(f"{path}: expected string, got {type(value).__name__}")
    elif expected_type == "integer" and (isinstance(value, bool) or not isinstance(value, int)):
        errors.append(f"{path}: expected integer, got {type(value).__name__}")
    elif expected_type == "number" and (isinstance(value, bool) or not isinstance(value, (int, float))):
        errors.append(f"{path}: expected number, got {type(value).__name__}")
    elif expected_type == "boolean" and not isinstance(value, bool):
        errors.append(f"{path}: expected boolean, got {type(value).__name__}")

    enum_vals = schema.get("enum")
    if isinstance(enum_vals, list) and enum_vals and value not in enum_vals:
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
        parsed = json.loads(raw_content)
    except json.JSONDecodeError:
        repaired_needed = True

    if repaired_needed:
        candidate, extract_rules = _extract_json_candidate(raw_content)
        rules.extend(extract_rules)
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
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
