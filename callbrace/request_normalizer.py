"""Request-side conversation history normalizer for OpenAI-compatible local backends.

Fixes:
- Turn-2 `tool_calls[].function.arguments` sent as JSON object instead of string (Ollama 400)
- Turn-2 malformed or XML-encoded `tool_calls[].function.arguments` (lmstudio#2794)
- Missing or empty `tool_call_id` in assistant `tool_calls` and `role: "tool"` messages
- Missing `type: "function"` on historical `tool_calls`
- Orphaned `role: "tool"` messages with no preceding assistant tool call
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from typing import Any

from .json_repair import repair_json_object
from .policy_firewall import neutralize_tool_tags

_XML_PARAM_OPEN_RE = re.compile(
    r"<(parameter|param|arg)(?:\s+name=[\"']?([^\"'>\s]+)[\"']?|=([^>\s]+))>",
    re.IGNORECASE,
)
_MAX_XML_ARG_SCAN_CHARS = 131072


def _extract_xml_param_tags(text: str) -> list[tuple[str, str]]:
    """Linear-time O(n) XML parameter extractor immune to regex backtracking ReDoS."""
    if not text or len(text) > _MAX_XML_ARG_SCAN_CHARS or not text.startswith("<"):
        return []
    low = text.lower()
    results: list[tuple[str, str]] = []
    pos = 0
    while True:
        m = _XML_PARAM_OPEN_RE.search(text, pos)
        if m is None:
            break
        tag = m.group(1).lower()
        key = (m.group(2) or m.group(3) or "").strip()
        close_tag = f"</{tag}>"
        close_idx = low.find(close_tag, m.end())
        if close_idx == -1:
            pos = m.end()
            continue
        if key:
            results.append((key, text[m.end() : close_idx]))
        pos = close_idx + len(close_tag)
    return results


def _is_multimodal_content(content: Any) -> bool:
    """Return True when content is an OpenAI content-part list containing non-text parts (e.g. image_url)."""
    if not isinstance(content, list):
        return False
    return any(isinstance(part, dict) and part.get("type") not in (None, "text") for part in content)


def _rescue_tool_content_as_user(content: Any) -> Any:
    """Convert orphaned tool content into a user message payload while preserving multimodal image parts."""
    if _is_multimodal_content(content):
        parts: list[dict[str, Any]] = [{"type": "text", "text": "[Tool Result]"}]
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                p = dict(part)
                p["text"] = neutralize_tool_tags(p["text"])
                parts.append(p)
            elif isinstance(part, dict):
                parts.append(copy.deepcopy(part))
            elif isinstance(part, str):
                parts.append({"type": "text", "text": neutralize_tool_tags(part)})
        return parts
    if not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False)
    return f"[Tool Result]\n{neutralize_tool_tags(content)}"


def _make_call_id(seed: str, idx: int) -> str:
    digest = hashlib.sha256(f"{seed}:{idx}".encode("utf-8")).hexdigest()[:12]
    return f"call_{digest}"


def _repair_history_arguments_string(raw: str) -> tuple[str, bool]:
    """Repair malformed JSON or XML-encoded arguments in historical assistant tool_calls."""
    stripped = raw.strip()
    if not stripped:
        return "{}", True
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return raw, False
        return json.dumps({"value": parsed}, ensure_ascii=False), True
    except (json.JSONDecodeError, RecursionError):
        pass

    # Check XML parameter tags only when arguments look like XML (not malformed JSON containing XML strings)
    xml_matches = _extract_xml_param_tags(stripped)
    if xml_matches:
        obj: dict[str, Any] = {}
        for key, val in xml_matches:
            v = val.strip()
            try:
                obj[key] = json.loads(v)
            except (json.JSONDecodeError, RecursionError):
                obj[key] = v
        if obj:
            return json.dumps(obj, ensure_ascii=False), True

    # Fall back to deterministic JSON repair
    repaired_obj, _ = repair_json_object(stripped)
    if isinstance(repaired_obj, dict):
        return json.dumps(repaired_obj, ensure_ascii=False), True
    return "{}", True


def _flatten_text_content_parts(content: Any) -> tuple[Any, bool]:
    """Flatten OpenAI text-only content part arrays (`[{"type": "text", "text": "..."}]`)
    to a plain string so local Jinja templates and prompt-tools never receive raw list reprs.
    Leaves multimodal lists containing non-text parts (e.g. `image_url`) untouched."""
    if not isinstance(content, list) or not content:
        return content, False
    texts: list[str] = []
    for part in content:
        if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
            texts.append(part["text"])
        else:
            return content, False
    return "\n".join(texts), True


def normalize_messages(messages: Any) -> tuple[Any, list[str]]:
    """Normalize chat `messages` history before forwarding upstream."""
    if not isinstance(messages, list):
        return messages, []

    out: list[dict[str, Any]] = []
    rules: list[str] = []
    pending_call_ids: list[str] = []

    for msg_idx, raw_msg in enumerate(messages):
        if not isinstance(raw_msg, dict):
            out.append(raw_msg)
            continue

        msg = copy.deepcopy(raw_msg)
        role = msg.get("role")

        if isinstance(msg.get("content"), list):
            flat_content, did_flatten = _flatten_text_content_parts(msg["content"])
            if did_flatten:
                msg["content"] = flat_content
                rules.append("req_flatten_text_content_parts")

        if role == "assistant" and isinstance(msg.get("tool_calls"), list):
            pending_call_ids = []
            for tc_idx, tc in enumerate(msg["tool_calls"]):
                if not isinstance(tc, dict):
                    continue
                if tc.get("type") != "function":
                    tc["type"] = "function"
                    rules.append("req_add_tool_call_type")

                fn = tc.get("function")
                if isinstance(fn, dict):
                    args = fn.get("arguments")
                    if isinstance(args, dict):
                        fn["arguments"] = json.dumps(args, ensure_ascii=False)
                        rules.append("req_stringify_tool_arguments")
                    elif args is None:
                        fn["arguments"] = "{}"
                        rules.append("req_default_empty_arguments")
                    elif isinstance(args, str):
                        fixed_args, did_fix = _repair_history_arguments_string(args)
                        if did_fix:
                            fn["arguments"] = fixed_args
                            rules.append("req_repair_history_tool_arguments")

                tc_id = tc.get("id")
                if not isinstance(tc_id, str) or not tc_id.strip():
                    fn_name = fn.get("name", "fn") if isinstance(fn, dict) else "fn"
                    tc_id = _make_call_id(f"{msg_idx}:{fn_name}", tc_idx)
                    tc["id"] = tc_id
                    rules.append("req_synthesize_history_call_id")
                else:
                    tc_id = tc_id.strip()
                    tc["id"] = tc_id
                pending_call_ids.append(tc_id)

            out.append(msg)
            continue

        if role == "tool":
            # Look ahead across contiguous role="tool" messages so explicit IDs are reserved before linking missing ones
            explicit_ahead: set[str] = set()
            for look in messages[msg_idx:]:
                if not isinstance(look, dict) or look.get("role") != "tool":
                    break
                lid = look.get("tool_call_id")
                if isinstance(lid, str) and lid.strip():
                    explicit_ahead.add(lid.strip())

            tc_id = msg.get("tool_call_id")
            if not isinstance(tc_id, str) or not tc_id.strip():
                unreserved = [pid for pid in pending_call_ids if pid not in explicit_ahead]
                chosen_id = unreserved[0] if unreserved else None
                if chosen_id is not None:
                    pending_call_ids.remove(chosen_id)
                    msg["tool_call_id"] = chosen_id
                    rules.append("req_link_missing_tool_call_id")
                else:
                    out.append(
                        {
                            "role": "user",
                            "content": _rescue_tool_content_as_user(msg.get("content", "")),
                        }
                    )
                    rules.append("req_rescue_orphaned_tool_message")
                    continue
            else:
                tc_id = tc_id.strip()
                msg["tool_call_id"] = tc_id
                if tc_id in pending_call_ids:
                    pending_call_ids.remove(tc_id)
                else:
                    # Orphaned or unknown tool_call_id not matching any pending assistant tool_call
                    out.append(
                        {
                            "role": "user",
                            "content": _rescue_tool_content_as_user(msg.get("content", "")),
                        }
                    )
                    rules.append("req_rescue_orphaned_tool_message")
                    continue

            if not isinstance(msg.get("content"), str) and not _is_multimodal_content(msg.get("content")):
                msg["content"] = json.dumps(msg.get("content", ""), ensure_ascii=False)
                rules.append("req_stringify_tool_content")

            out.append(msg)
            continue

        pending_call_ids = []
        out.append(msg)

    return out, list(dict.fromkeys(rules))
