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

_XML_PARAM_TAG_RE = re.compile(
    r"<(?:parameter|param|arg)(?:\s+name=[\"']?([^\"'>\s]+)[\"']?|=([^>\s]+))>(.*?)</(?:parameter|param|arg)>",
    re.DOTALL | re.IGNORECASE,
)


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
    except json.JSONDecodeError:
        pass

    # Check XML parameter tags only when arguments look like XML (not malformed JSON containing XML strings)
    xml_matches = _XML_PARAM_TAG_RE.findall(stripped) if stripped.startswith("<") else []
    if xml_matches:
        obj: dict[str, Any] = {}
        for name1, name2, val in xml_matches:
            key = (name1 or name2 or "").strip()
            if not key:
                continue
            v = val.strip()
            try:
                obj[key] = json.loads(v)
            except json.JSONDecodeError:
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
                pending_call_ids.append(tc_id)

            out.append(msg)
            continue

        if role == "tool":
            tc_id = msg.get("tool_call_id")
            if not isinstance(tc_id, str) or not tc_id.strip():
                if pending_call_ids:
                    msg["tool_call_id"] = pending_call_ids.pop(0)
                    rules.append("req_link_missing_tool_call_id")
                else:
                    content = msg.get("content", "")
                    if not isinstance(content, str):
                        content = json.dumps(content, ensure_ascii=False)
                    out.append(
                        {
                            "role": "user",
                            "content": f"[Tool Result]\n{content}",
                        }
                    )
                    rules.append("req_rescue_orphaned_tool_message")
                    continue
            else:
                if tc_id in pending_call_ids:
                    pending_call_ids.remove(tc_id)

            if not isinstance(msg.get("content"), str):
                msg["content"] = json.dumps(msg.get("content", ""), ensure_ascii=False)
                rules.append("req_stringify_tool_content")

            out.append(msg)
            continue

        pending_call_ids = []
        out.append(msg)

    return out, list(dict.fromkeys(rules))
