"""Prompt-based tool-calling fallback for models/backends that reject or ignore native `tools`."""

from __future__ import annotations

import copy
import html
import json
from typing import Any

from .json_repair import repair_json_object
from .json_repair import _reject_json_constant
from .policy_firewall import neutralize_tool_tags

_NO_TOOLS_MARKERS = (
    "does not support tools",
    "tool use is not supported",
    "tools are not supported",
    "function calling is not supported",
    "unable to generate parser for this template",
    "automatic parser generation failed",
)

# Model families whose common local templates (Ollama or llama-server --jinja)
# silently ignore native `tools` or lack a native tool-calling template.
_PROMPT_TOOLS_MODEL_TOKENS = (
    "deepseek-r1",
    "deepseek_r1",
    "phi4-mini",
    "phi4_mini",
    "phi-4-mini",
    "phi_4_mini",
    "gemma3",
    "gemma-3",
    "gemma_3",
    "mistral-7b-instruct",
    "mistral_7b_instruct",
)


def is_no_tools_400(status_code: int, body_text: str) -> bool:
    """Return True if upstream rejected the request because the model/template lacks native tool support."""
    if status_code != 400:
        return False
    low = body_text.lower()
    return any(m in low for m in _NO_TOOLS_MARKERS)


def should_default_prompt_tools(model: str) -> bool:
    """Return True for model families whose local chat templates silently drop native `tools`."""
    low = (model or "").strip().lower()
    # Strip optional registry/org prefix (e.g. "bartowski/google_gemma-3-12b-it-GGUF:Q4_K_M")
    if "/" in low:
        low = low.rsplit("/", 1)[-1]
    return any(token in low for token in _PROMPT_TOOLS_MODEL_TOKENS)


def parse_tool_choice(tool_choice: Any) -> tuple[str, str | None]:
    """Normalize OpenAI `tool_choice` into (mode, required_function_name).

    Returns one of: ("auto", None), ("none", None), ("required", None), ("function", "<name>").
    """
    if tool_choice is None:
        return "auto", None
    if isinstance(tool_choice, str):
        low = tool_choice.strip().lower()
        if low == "none":
            return "none", None
        if low in ("required", "any"):
            return "required", None
        return "auto", None
    if isinstance(tool_choice, dict):
        ctype = str(tool_choice.get("type") or "").strip().lower()
        if ctype == "none":
            return "none", None
        if ctype in ("required", "any"):
            return "required", None
        if ctype == "auto":
            return "auto", None
        fn = tool_choice.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"].strip():
            return "function", fn["name"].strip()
        if isinstance(tool_choice.get("name"), str) and tool_choice["name"].strip():
            return "function", tool_choice["name"].strip()
    return "auto", None


def _format_tool_catalog(tools: list[dict[str, Any]]) -> str:
    compact: list[dict[str, Any]] = []
    for t in tools:
        if isinstance(t, dict) and isinstance(t.get("function"), dict):
            fn = t["function"]
            compact.append(
                {
                    "name": fn.get("name"),
                    "description": fn.get("description", ""),
                    "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
                }
            )
    return neutralize_tool_tags(json.dumps(compact, ensure_ascii=False, separators=(",", ":")))


def _content_to_text(content: Any) -> str:
    """Safely convert string or OpenAI content-part list to plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(content)


def _has_multimodal_parts(content: Any) -> bool:
    return isinstance(content, list) and any(
        isinstance(p, dict) and p.get("type") not in ("text", None) for p in content
    )


def _merge_consecutive_roles(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge consecutive messages sharing the same role so strict Jinja templates
    (e.g. Gemma 3 `Conversation roles must alternate user/assistant/...`) accept them,
    while preserving multimodal `image_url` content arrays."""
    merged: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role")
        raw_content = msg.get("content")
        is_mm = _has_multimodal_parts(raw_content)
        content: Any = raw_content if is_mm else _content_to_text(raw_content)
        if merged and merged[-1].get("role") == role:
            prev = merged[-1].get("content")
            if isinstance(prev, list) or isinstance(content, list):
                prev_parts = list(prev) if isinstance(prev, list) else ([{"type": "text", "text": str(prev)}] if prev else [])
                curr_parts = list(content) if isinstance(content, list) else ([{"type": "text", "text": str(content)}] if content else [])
                merged[-1]["content"] = prev_parts + curr_parts
            else:
                prev_s = str(prev or "")
                merged[-1]["content"] = f"{prev_s}\n\n{content}".strip() if prev_s else content
        else:
            merged.append({"role": role, "content": content})
    return merged


def convert_payload_to_prompt_tools(payload: dict[str, Any]) -> dict[str, Any]:
    """Strip native `tools` and inject compact `<tool_call>` instructions into system messages."""
    out = copy.deepcopy(payload)
    tools = out.pop("tools", None) or []
    raw_tool_choice = out.pop("tool_choice", None)
    out.pop("parallel_tool_calls", None)

    choice_mode, required_fn = parse_tool_choice(raw_tool_choice)
    catalog = _format_tool_catalog(tools)

    choice_directive = ""
    if choice_mode == "none":
        choice_directive = (
            "\n6. IMPORTANT: Tool calling is DISABLED for this turn (tool_choice=none). "
            "Respond ONLY in plain text and DO NOT emit any <tool_call> block."
        )
    elif choice_mode == "required":
        choice_directive = (
            "\n6. MANDATORY (tool_choice=required): You MUST call at least one tool from the list above "
            "in this turn using <tool_call>...</tool_call>. Do NOT answer with plain text alone."
        )
    elif choice_mode == "function" and required_fn:
        fn_json = json.dumps(neutralize_tool_tags(str(required_fn)), ensure_ascii=False)
        choice_directive = (
            f"\n6. MANDATORY (tool_choice={fn_json}): You MUST call the tool named {fn_json} "
            f"in this turn using <tool_call>{{\"name\": {fn_json}, \"arguments\": {{...}}}}</tool_call>. "
            "Do NOT call any other tool and do NOT answer with plain text alone."
        )

    tool_system_prompt = (
        "You have access to the following tools (JSON Schema definitions):\n"
        f"{catalog}\n\n"
        "RULES:\n"
        "1. If the user's request requires calling a tool whose result is NOT yet in the conversation, "
        "respond ONLY with one or more "
        "<tool_call>{\"name\": \"<tool_name>\", \"arguments\": {<valid JSON args>}}</tool_call> "
        "blocks and no surrounding prose.\n"
        "2. All keys and string values inside arguments MUST use strict double-quoted JSON.\n"
        "3. Once a <tool_result> has been provided that answers the user's request, "
        "respond directly to the user in plain text and DO NOT call the same tool again.\n"
        "4. If the user asks a general knowledge question that does NOT require any tool, "
        "answer normally in plain text without emitting <tool_call>.\n"
        "5. Keep any internal reasoning very brief (1-2 sentences)."
        f"{choice_directive}"
    )

    # Flatten any historical tool_calls / role="tool" messages so non-tool templates accept them
    raw_messages = out.get("messages") if isinstance(out.get("messages"), list) else []
    flattened: list[dict[str, Any]] = []
    has_system = False

    for msg in raw_messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role in ("system", "developer"):
            existing = _content_to_text(msg.get("content"))
            if not has_system and not flattened:
                has_system = True
                flattened.append(
                    {
                        "role": "system",
                        "content": f"{existing}\n\n{tool_system_prompt}".strip(),
                    }
                )
            else:
                flattened.append({"role": "system", "content": existing})
        elif role == "assistant" and msg.get("tool_calls"):
            blocks = []
            asst_prose = _content_to_text(msg.get("content")).strip()
            if asst_prose:
                blocks.append(neutralize_tool_tags(asst_prose))
            for tc in msg["tool_calls"]:
                if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
                    fn = tc["function"]
                    args_str = fn.get("arguments", "{}")
                    try:
                        args_obj = json.loads(args_str) if isinstance(args_str, str) else args_str
                    except (json.JSONDecodeError, ValueError, TypeError, RecursionError):
                        repaired, _ = repair_json_object(args_str)
                        args_obj = repaired if repaired is not None else {}
                    safe_call_json = neutralize_tool_tags(
                        json.dumps({"name": fn.get("name"), "arguments": args_obj}, ensure_ascii=False)
                    )
                    blocks.append(f"<tool_call>{safe_call_json}</tool_call>")
            if blocks:
                flattened.append({"role": "assistant", "content": "\n".join(blocks)})
        elif role == "tool":
            content = msg.get("content", "")
            tool_name = msg.get("name")
            if tool_name:
                safe_name = html.escape(str(tool_name), quote=True)
                header = f'<tool_result name="{safe_name}">'
            else:
                header = "<tool_result>"
            footer = (
                "\n</tool_result>\n"
                "If this tool result already answers the user's request, reply in plain text now without calling the same tool again."
            )
            if _has_multimodal_parts(content):
                parts: list[dict[str, Any]] = [{"type": "text", "text": header}]
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                        p = dict(part)
                        p["text"] = neutralize_tool_tags(p["text"])
                        parts.append(p)
                    elif isinstance(part, dict):
                        parts.append(copy.deepcopy(part))
                parts.append({"type": "text", "text": footer})
                flattened.append({"role": "user", "content": parts})
            else:
                if not isinstance(content, str):
                    content = json.dumps(content, ensure_ascii=False)
                safe_content = neutralize_tool_tags(content)
                flattened.append(
                    {
                        "role": "user",
                        "content": f"{header}\n{safe_content}{footer}",
                    }
                )
        else:
            raw_c = msg.get("content")
            if _has_multimodal_parts(raw_c):
                safe_parts: list[Any] = []
                for part in raw_c:
                    if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                        p = dict(part)
                        p["text"] = neutralize_tool_tags(p["text"])
                        safe_parts.append(p)
                    else:
                        safe_parts.append(copy.deepcopy(part))
                cleaned_content: Any = safe_parts
            else:
                cleaned_content = neutralize_tool_tags(_content_to_text(raw_c))
            cleaned_msg = {
                "role": role,
                "content": cleaned_content,
            }
            flattened.append(cleaned_msg)

    if not has_system:
        flattened.insert(0, {"role": "system", "content": tool_system_prompt})

    out["messages"] = _merge_consecutive_roles(flattened)
    return out
