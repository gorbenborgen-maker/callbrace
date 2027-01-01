"""Backend profile detection, Ollama native /api/chat bridge, unified thinking translator,
and engine-specific compatibility helpers (Harmony/gpt-oss, reasoning aliasing).
"""

from __future__ import annotations

import copy
import json
import time
import uuid
from typing import Any
from urllib.parse import urlparse


_CLOUD_HOST_HINTS = (
    "api.openai.com",
    "api.anthropic.com",
    "openrouter.ai",
    "generativelanguage.googleapis.com",
    "api.groq.com",
    "api.together.xyz",
    "api.deepseek.com",
    "api.mistral.ai",
    "api.x.ai",
)

_OLLAMA_ONLY_KEYS = ("options", "num_ctx", "keep_alive", "think")


def detect_backend_profile(
    backend_name: str,
    upstream_url: str,
    explicit_profile: str = "auto",
) -> str:
    """Resolve the effective backend engine profile:
    `ollama`, `llamacpp`, `lmstudio`, `vllm`, `cloud`, or `generic`.
    """
    prof = (explicit_profile or "auto").strip().lower()
    if prof and prof != "auto":
        return prof

    name_l = (backend_name or "").strip().lower()
    url_l = (upstream_url or "").strip().lower()
    port: int | None = None
    if url_l:
        try:
            port = urlparse(url_l).port
        except ValueError:
            port = None

    host_l = (urlparse(url_l).hostname or "").lower() if "://" in url_l else ""
    if host_l and any(host_l == h or host_l.endswith("." + h) for h in _CLOUD_HOST_HINTS):
        return "cloud"
    if "ollama" in name_l or port == 11434:
        return "ollama"
    if "lmstudio" in name_l or "lm-studio" in name_l or port == 1234:
        return "lmstudio"
    if "llamacpp" in name_l or "llama.cpp" in name_l or "llama-server" in name_l or port == 8080:
        return "llamacpp"
    if "vllm" in name_l or "sglang" in name_l or port == 8000:
        return "vllm"
    if any(k in name_l for k in ("openai", "cloud", "openrouter", "anthropic", "groq")):
        return "cloud"
    return "generic"


def is_harmony_model(model: str) -> bool:
    """Detect OpenAI Harmony / gpt-oss models whose control tokens break under strict GBNF."""
    m = (model or "").lower()
    return "gpt-oss" in m or "harmony" in m


def apply_harmony_gbnf_bypass(
    payload: dict[str, Any],
    model: str,
    profile: str,
) -> list[str]:
    """Bypass strict json_schema GBNF grammar on Harmony/gpt-oss models on local backends
    (lmstudio#1105, #1555) while injecting a concise JSON instruction so structured output
    repair can still validate the response cleanly.
    """
    if not is_harmony_model(model) or profile == "cloud":
        return []
    rf = payload.get("response_format")
    if not isinstance(rf, dict) or rf.get("type") != "json_schema":
        return []

    js = rf.get("json_schema") if isinstance(rf.get("json_schema"), dict) else {}
    schema = js.get("schema")
    payload.pop("response_format", None)

    if isinstance(schema, dict):
        hint = (
            "Respond ONLY with a valid JSON object matching this JSON Schema "
            "(no markdown fences or commentary):\n"
            + json.dumps(schema, ensure_ascii=False)
        )
        msgs = payload.get("messages")
        if isinstance(msgs, list):
            if msgs and isinstance(msgs[0], dict) and msgs[0].get("role") == "system" and isinstance(msgs[0].get("content"), str):
                msgs[0] = dict(msgs[0])
                msgs[0]["content"] = (msgs[0]["content"].rstrip() + "\n\n" + hint).strip()
            elif msgs and isinstance(msgs[0], dict) and msgs[0].get("role") == "system" and isinstance(msgs[0].get("content"), list):
                msgs[0] = dict(msgs[0])
                msgs[0]["content"] = list(msgs[0]["content"]) + [{"type": "text", "text": "\n\n" + hint}]
            elif msgs and isinstance(msgs[0], dict) and msgs[0].get("role") == "system" and msgs[0].get("content") is None:
                msgs[0] = dict(msgs[0])
                msgs[0]["content"] = hint
            else:
                msgs.insert(0, {"role": "system", "content": hint})
    return ["compat_harmony_gbnf_bypass"]


def strip_ollama_fields_for_non_ollama(
    payload: dict[str, Any],
    profile: str,
) -> list[str]:
    """Strip Ollama-only fields (`options`, `num_ctx`, `keep_alive`, `think`) before
    forwarding to non-Ollama / cloud endpoints (prevents open-webui#26457 400 errors).
    """
    if profile == "ollama":
        return []
    stripped = False
    for key in _OLLAMA_ONLY_KEYS:
        if key in payload:
            payload.pop(key, None)
            stripped = True
    return ["compat_strip_ollama_fields"] if stripped else []


def translate_thinking_params(
    payload: dict[str, Any],
    profile: str,
) -> tuple[list[str], bool]:
    """Translate Anthropic `thinking` / `output_config.effort` and OpenAI `reasoning_effort`
    into the target backend's native control fields.

    Returns `(rules_applied, thinking_explicitly_disabled)`.
    """
    rules: list[str] = []
    thinking = payload.pop("thinking", None)
    output_config = payload.pop("output_config", None)
    reasoning_obj = payload.pop("reasoning", None)
    effort = payload.get("reasoning_effort")

    # Normalize intent: enable_thinking (True/False/None) + effort_level (str/None)
    enable_thinking: bool | None = None
    effort_level: str | None = str(effort).lower() if isinstance(effort, str) and effort else None

    if isinstance(thinking, dict):
        ttype = str(thinking.get("type") or "").lower()
        if ttype == "disabled":
            enable_thinking = False
        elif ttype in ("enabled", "adaptive"):
            enable_thinking = True
            bt = thinking.get("budget_tokens")
            if effort_level is None and isinstance(bt, int) and not isinstance(bt, bool) and bt > 0:
                if bt >= 8192:
                    effort_level = "high"
                elif bt >= 2048:
                    effort_level = "medium"
                else:
                    effort_level = "low"
    elif isinstance(thinking, bool):
        enable_thinking = thinking

    if isinstance(output_config, dict) and isinstance(output_config.get("effort"), str):
        effort_level = output_config["effort"].lower()
        if effort_level in ("none", "off", "disabled"):
            enable_thinking = False
            effort_level = None
        elif enable_thinking is None:
            enable_thinking = True

    if isinstance(reasoning_obj, dict) and isinstance(reasoning_obj.get("effort"), str):
        effort_level = reasoning_obj["effort"].lower()
        if effort_level in ("none", "off", "disabled"):
            enable_thinking = False
            effort_level = None
        elif enable_thinking is None:
            enable_thinking = True

    if effort_level in ("none", "off", "disabled"):
        enable_thinking = False
        effort_level = None
        payload.pop("reasoning_effort", None)
    elif effort_level is not None and enable_thinking is None:
        enable_thinking = True

    thinking_disabled = enable_thinking is False
    if thinking_disabled:
        effort_level = None
        payload.pop("reasoning_effort", None)

    had_any = (
        thinking is not None
        or output_config is not None
        or reasoning_obj is not None
        or effort is not None
    )
    if not had_any:
        return rules, False

    if profile == "ollama":
        payload.pop("chat_template_kwargs", None)
        if enable_thinking is False:
            payload["think"] = False
            payload.pop("reasoning_effort", None)
            rules.append("compat_translate_thinking_ollama")
        elif enable_thinking is True:
            payload["think"] = True
            if effort_level:
                payload["reasoning_effort"] = effort_level
            rules.append("compat_translate_thinking_ollama")
        elif effort_level:
            payload["reasoning_effort"] = effort_level
            rules.append("compat_translate_thinking_ollama")
    elif profile in ("llamacpp", "vllm"):
        payload.pop("think", None)
        if enable_thinking is not None:
            ctk = payload.get("chat_template_kwargs")
            if not isinstance(ctk, dict):
                ctk = {}
            ctk["enable_thinking"] = bool(enable_thinking)
            payload["chat_template_kwargs"] = ctk
            rules.append(f"compat_translate_thinking_{profile}")
        if effort_level:
            payload["reasoning_effort"] = effort_level
        elif thinking_disabled:
            payload.pop("reasoning_effort", None)
    elif profile == "lmstudio":
        payload.pop("think", None)
        payload.pop("chat_template_kwargs", None)
        if thinking_disabled:
            payload["reasoning_effort"] = "none"
            rules.append("compat_translate_thinking_lmstudio")
        elif effort_level:
            payload["reasoning_effort"] = effort_level
            rules.append("compat_translate_thinking_lmstudio")
    else:
        # cloud / generic OpenAI-compatible
        payload.pop("think", None)
        payload.pop("chat_template_kwargs", None)
        if effort_level:
            payload["reasoning_effort"] = effort_level
            rules.append("compat_translate_thinking_generic")
        elif thinking_disabled:
            payload.pop("reasoning_effort", None)
            rules.append("compat_translate_thinking_generic")

    return list(dict.fromkeys(rules)), thinking_disabled


def normalize_reasoning_response(
    resp_json: dict[str, Any],
    *,
    thinking_disabled: bool = False,
) -> list[str]:
    """Normalize `reasoning` <-> `reasoning_content` aliases (ollama#18534, vllm#37558)
    and salvage final answer text from `reasoning`/`reasoning_content` into `content`
    when `content` is empty and no tool calls were produced (vllm#40816, lmstudio#1773).
    """
    rules: list[str] = []
    choices = resp_json.get("choices")
    if not isinstance(choices, list) or not choices:
        return rules
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        msg = choice.get("message")
        if not isinstance(msg, dict):
            continue

        r_content = msg.get("reasoning_content")
        r_alias = msg.get("reasoning")

        if isinstance(r_alias, str) and r_alias and not (isinstance(r_content, str) and r_content):
            msg["reasoning_content"] = r_alias
            r_content = r_alias
            rules.append("compat_alias_reasoning_to_content")
        elif isinstance(r_content, str) and r_content and not (isinstance(r_alias, str) and r_alias):
            msg["reasoning"] = r_content

        content = msg.get("content")
        tool_calls = msg.get("tool_calls")
        has_content = isinstance(content, str) and bool(content.strip())
        has_tools = isinstance(tool_calls, list) and len(tool_calls) > 0

        if not has_content and not has_tools and isinstance(r_content, str) and r_content.strip():
            if thinking_disabled or choice.get("finish_reason") in ("stop", None):
                msg["content"] = r_content.strip()
                if thinking_disabled:
                    msg.pop("reasoning_content", None)
                    msg.pop("reasoning", None)
                rules.append("compat_salvage_reasoning_to_content")

    return list(dict.fromkeys(rules))


def _safe_int_nonneg(val: Any) -> int:
    if val is None or isinstance(val, bool):
        return 0
    try:
        n = int(val)
        return n if n > 0 else 0
    except (ValueError, TypeError, OverflowError):
        return 0


def _has_non_data_uri_image(payload: dict[str, Any]) -> bool:
    for raw_msg in payload.get("messages") or []:
        if not isinstance(raw_msg, dict):
            continue
        content = raw_msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_url":
                img = part.get("image_url")
                img_url = img.get("url") if isinstance(img, dict) else img
                if isinstance(img_url, str) and img_url.strip() and not img_url.strip().lower().startswith("data:"):
                    return True
    return False


def should_use_ollama_native_chat(
    payload: dict[str, Any],
    *,
    profile: str,
    num_ctx: int = 0,
    keep_alive: str | None = None,
) -> bool:
    """Return True when we should bridge `/v1/chat/completions` to Ollama's native `/api/chat`
    so `num_ctx` and `keep_alive` are actually honored (ollama#5356, #14259, #2963).
    """
    if profile != "ollama":
        return False
    if _has_non_data_uri_image(payload):
        return False
    if num_ctx and num_ctx > 0:
        return True
    if keep_alive is not None and str(keep_alive).strip() != "":
        return True
    p_ka = payload.get("keep_alive")
    if _safe_int_nonneg(payload.get("num_ctx")) > 0 or (p_ka is not None and str(p_ka).strip() != ""):
        return True
    opts = payload.get("options")
    if isinstance(opts, dict) and ("num_ctx" in opts or len(opts) > 0):
        return True
    return False


def _extract_data_uri_base64(url: str) -> str | None:
    if not isinstance(url, str):
        return None
    s = url.strip()
    low = s.lower()
    if low.startswith("data:"):
        idx = low.find(";base64,")
        if idx != -1:
            return s[idx + len(";base64,") :]
    return None


def openai_chat_to_ollama_native(
    payload: dict[str, Any],
    *,
    num_ctx: int = 0,
    keep_alive: str | None = None,
) -> dict[str, Any]:
    """Translate an OpenAI `/v1/chat/completions` payload into Ollama native `/api/chat`."""
    ollama_msgs: list[dict[str, Any]] = []
    call_id_to_name: dict[str, str] = {}
    for raw_msg in payload.get("messages") or []:
        if not isinstance(raw_msg, dict):
            continue
        m: dict[str, Any] = {"role": str(raw_msg.get("role") or "user")}
        content = raw_msg.get("content")
        images: list[str] = []

        if isinstance(content, list):
            text_parts: list[str] = []
            for part in content:
                if isinstance(part, str):
                    text_parts.append(part)
                elif isinstance(part, dict):
                    ptype = part.get("type")
                    if ptype == "text" and isinstance(part.get("text"), str):
                        text_parts.append(part["text"])
                    elif ptype == "image_url":
                        img = part.get("image_url")
                        img_url = img.get("url") if isinstance(img, dict) else img
                        b64 = _extract_data_uri_base64(str(img_url or ""))
                        if b64:
                            images.append(b64)
            m["content"] = "\n".join(text_parts)
        elif isinstance(content, str):
            m["content"] = content
        elif content is None:
            m["content"] = ""
        else:
            try:
                m["content"] = json.dumps(content, ensure_ascii=False)
            except (TypeError, ValueError):
                m["content"] = str(content)

        if images:
            m["images"] = images

        if isinstance(raw_msg.get("reasoning_content"), str) and raw_msg["reasoning_content"]:
            m["thinking"] = raw_msg["reasoning_content"]

        if isinstance(raw_msg.get("tool_calls"), list) and raw_msg["tool_calls"]:
            o_calls: list[dict[str, Any]] = []
            for tc in raw_msg["tool_calls"]:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                raw_args = fn.get("arguments", "{}")
                if isinstance(raw_args, dict):
                    args_obj = raw_args
                else:
                    try:
                        parsed = json.loads(str(raw_args))
                        args_obj = parsed if isinstance(parsed, dict) else {"value": parsed}
                    except json.JSONDecodeError:
                        args_obj = {}
                fn_name = str(fn.get("name") or "")
                tc_id = tc.get("id")
                if tc_id and fn_name:
                    call_id_to_name[str(tc_id)] = fn_name
                o_calls.append(
                    {
                        "function": {
                            "name": fn_name,
                            "arguments": args_obj,
                        }
                    }
                )
            if o_calls:
                m["tool_calls"] = o_calls

        if m["role"] == "tool":
            t_name = raw_msg.get("name")
            if not t_name and raw_msg.get("tool_call_id"):
                t_name = call_id_to_name.get(str(raw_msg["tool_call_id"]))
            if t_name:
                m["tool_name"] = str(t_name)

        ollama_msgs.append(m)

    options: dict[str, Any] = {}
    if isinstance(payload.get("options"), dict):
        options.update(copy.deepcopy(payload["options"]))

    eff_num_ctx = (
        _safe_int_nonneg(payload.get("num_ctx"))
        or _safe_int_nonneg(options.get("num_ctx"))
        or _safe_int_nonneg(num_ctx)
    )
    if eff_num_ctx > 0:
        options["num_ctx"] = eff_num_ctx
    if payload.get("temperature") is not None:
        options.setdefault("temperature", payload["temperature"])
    if payload.get("top_p") is not None:
        options.setdefault("top_p", payload["top_p"])
    if payload.get("max_tokens") is not None:
        options.setdefault("num_predict", payload["max_tokens"])
    elif payload.get("max_completion_tokens") is not None:
        options.setdefault("num_predict", payload["max_completion_tokens"])
    if payload.get("stop") is not None:
        options.setdefault("stop", payload["stop"])
    if payload.get("seed") is not None:
        options.setdefault("seed", payload["seed"])

    native: dict[str, Any] = {
        "model": payload.get("model", "unknown"),
        "messages": ollama_msgs,
        "stream": False,
    }
    if options:
        native["options"] = options

    eff_keep_alive = payload.get("keep_alive") if payload.get("keep_alive") is not None else keep_alive
    if eff_keep_alive is not None and str(eff_keep_alive).strip() != "":
        native["keep_alive"] = eff_keep_alive

    tc_val = payload.get("tool_choice")
    tc_is_none = (
        (isinstance(tc_val, str) and tc_val.strip().lower() == "none")
        or (isinstance(tc_val, dict) and str(tc_val.get("type") or "").strip().lower() == "none")
    )
    if isinstance(payload.get("tools"), list) and payload["tools"] and not tc_is_none:
        native["tools"] = payload["tools"]

    if "think" in payload:
        think_val = payload["think"]
        re_effort = payload.get("reasoning_effort")
        if think_val is True and isinstance(re_effort, str) and re_effort.strip().lower() in ("low", "medium", "high"):
            native["think"] = re_effort.strip().lower()
        else:
            native["think"] = think_val
    elif isinstance(payload.get("reasoning_effort"), str) and payload["reasoning_effort"].strip().lower() in ("low", "medium", "high"):
        native["think"] = payload["reasoning_effort"].strip().lower()

    rf = payload.get("response_format")
    if isinstance(rf, dict):
        rf_type = rf.get("type")
        if rf_type == "json_object":
            native["format"] = "json"
        elif rf_type == "json_schema" and isinstance(rf.get("json_schema"), dict):
            schema = rf["json_schema"].get("schema")
            if isinstance(schema, dict):
                native["format"] = schema

    return native


def ollama_native_to_openai_chat(
    ollama_resp: dict[str, Any],
    *,
    req_model: str,
) -> dict[str, Any]:
    """Translate an Ollama native `/api/chat` JSON response into an OpenAI ChatCompletion dict."""
    raw_msg = ollama_resp.get("message") if isinstance(ollama_resp.get("message"), dict) else {}
    content = raw_msg.get("content")
    thinking = raw_msg.get("thinking")
    raw_tool_calls = raw_msg.get("tool_calls")

    out_msg: dict[str, Any] = {
        "role": str(raw_msg.get("role") or "assistant"),
        "content": content if isinstance(content, str) else "",
    }
    if isinstance(thinking, str) and thinking:
        out_msg["reasoning_content"] = thinking

    tool_calls: list[dict[str, Any]] = []
    if isinstance(raw_tool_calls, list):
        for idx, tc in enumerate(raw_tool_calls):
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            args = fn.get("arguments", {})
            args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
            tool_calls.append(
                {
                    "id": str(tc.get("id") or f"call_{uuid.uuid4().hex[:12]}_{idx}"),
                    "type": "function",
                    "function": {
                        "name": str(fn.get("name") or ""),
                        "arguments": args_str,
                    },
                }
            )
    if tool_calls:
        out_msg["tool_calls"] = tool_calls
        if not out_msg["content"]:
            out_msg["content"] = None

    done_reason = str(ollama_resp.get("done_reason") or "stop")
    if tool_calls:
        finish_reason = "tool_calls"
    elif done_reason == "length":
        finish_reason = "length"
    else:
        finish_reason = "stop"

    prompt_tokens = _safe_int_nonneg(ollama_resp.get("prompt_eval_count"))
    completion_tokens = _safe_int_nonneg(ollama_resp.get("eval_count"))

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": str(ollama_resp.get("model") or req_model),
        "choices": [
            {
                "index": 0,
                "message": out_msg,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


_NO_THINKING_MARKERS = (
    "does not support thinking",
    "doesn't support thinking",
    "thinking is not supported",
    "unsupported parameter: 'think'",
    'unsupported parameter: "think"',
    'unknown field "think"',
    "unknown parameter: 'think'",
    "reasoning_effort is not supported",
)


def is_no_thinking_400(status_code: int, text: str) -> bool:
    """Return True if upstream rejected the request with HTTP 400 because the model does not support thinking."""
    if status_code != 400 or not text:
        return False
    low = text.lower()
    return any(marker in low for marker in _NO_THINKING_MARKERS)


def strip_thinking_fields(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of payload with backend thinking/reasoning control fields removed."""
    cleaned = dict(payload)
    for key in ("think", "reasoning_effort", "thinking", "output_config", "reasoning"):
        cleaned.pop(key, None)
    ctk = cleaned.get("chat_template_kwargs")
    if isinstance(ctk, dict):
        ctk_copy = dict(ctk)
        ctk_copy.pop("enable_thinking", None)
        if ctk_copy:
            cleaned["chat_template_kwargs"] = ctk_copy
        else:
            cleaned.pop("chat_template_kwargs", None)
    return cleaned


_BETA_COMPACTION_KEYS = (
    "context_management",
    "compaction",
    "anthropic_beta",
    "betas",
    "container",
)


def strip_beta_compaction_fields(payload: dict[str, Any]) -> list[str]:
    """Strip unsupported Anthropic/OpenAI beta & compaction keys from chat payloads."""
    stripped: list[str] = []
    for k in _BETA_COMPACTION_KEYS:
        if k in payload:
            payload.pop(k, None)
            stripped.append(k)
    return ["compat_strip_beta_compaction"] if stripped else []
