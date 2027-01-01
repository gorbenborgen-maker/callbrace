"""Tool-Call Policy Firewall and untrusted tool-output framing for CallBrace."""

from __future__ import annotations

import copy
import fnmatch
import functools
import html
import json
import logging
import re
import unicodedata
from collections import deque
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import unquote

logger = logging.getLogger("callbrace.policy_firewall")

# Default mutating / destructive tool name globs blocked in --read-only mode.
READ_ONLY_DENY_PATTERNS: tuple[str, ...] = (
    "*bash*",
    "*shell*",
    "*exec*",
    "*terminal*",
    "*run_command*",
    "*command*",
    "*powershell*",
    "*cmd*",
    "*write*",
    "*edit*",
    "*patch*",
    "*apply_patch*",
    "*create_file*",
    "*delete*",
    "*remove*",
    "*unlink*",
    "*rename*",
    "*move_file*",
    "*mkdir*",
    "*rmdir*",
    "*chmod*",
    "*chown*",
    "*replace_file*",
    "*str_replace*",
    "*git_commit*",
    "*git_push*",
    "*git_reset*",
    "*sql_execute*",
    "*drop_table*",
    "*eval*",
    "*python*",
    "*subprocess*",
)

# High-risk shell / filesystem / SQL argument regexes when `block_dangerous_args` is enabled.
DEFAULT_DANGEROUS_ARG_PATTERNS: tuple[str, ...] = (
    r"\brm\s+(?:-[a-zA-Z0-9_]*[rf][a-zA-Z0-9_]*|--(?:recursive|force))\b",
    r"\brm\s+[^\n;|]*\s+(?:-[a-zA-Z]*[rf][a-zA-Z]*|--(?:recursive|force))\b",
    r"\b(?:curl|wget)\b[^\n]*\|\s*(?:(?:/[^\s|]+/)?env\s+(?:-[A-Za-z]+\s+)*)?(?:(?:/[^\s|]+/)?(?:(?:ba|z|da)?sh|python[23]?|perl|ruby|node)|\$\{?SHELL\}?)(?![A-Za-z0-9_])",
    r"\b(?:(?:ba|z|da)?sh|python[23]?|perl|ruby|node)\s+<\([^\n]*(?:curl|wget)\b",
    r"\bbase64\b[^\n;|]*(?:-d|--decode)\b[^\n]*\|\s*(?:(?:/[^\s|]+/)?env\s+(?:-[A-Za-z]+\s+)*)?(?:(?:/[^\s|]+/)?(?:(?:ba|z|da)?sh|python[23]?|perl|ruby|node)|\$\{?SHELL\}?)(?![A-Za-z0-9_])",
    r"\bfind\b[^\n;|]*\s-delete\b",
    r"\bsudo\s+",
    r"/etc/(?:\./)*(?:p\[?a\]?s\[?s\]?w\[?[d?\*]\]?|passw[d?\*]|shadow|sudoers)(?:\b|$|[\s\"'])",
    r"\bchmod\s+(?:(?:-R|--recursive)\s+)*(?:[0-7]*777|[ugoa]*[+=](?:rwx|s)|[2467][0-7]{3})\b",
    r"\b(?:mkfs\b|dd\s+if\s*=|shutdown\b|reboot\b)",
    r"(?:^|[\s\"'/\\=])\.\.(?:/|\\)",
    r"(?:^|[\s\"'/\\=])\.env(?:\.[A-Za-z0-9_-]+)?(?:\s|\"|'|$)",
    r"\b(?:DROP(?:\s|/\*(?:[^*]|\*(?!/))*\*/|--[^\n]*\n)+(?:TABLE|DATABASE|SCHEMA)|TRUNCATE(?:\s|/\*(?:[^*]|\*(?!/))*\*/|--[^\n]*\n)+TABLE)\b",
)

_SHELL_QUOTE_SPLIT_RE = re.compile(r'""|\'\'')
_SHELL_OBFUSCATION_RE = re.compile(r'"([^"\s]{1,64})"|\'([^\'\s]{1,64})\'|\\(?=[a-zA-Z0-9_./-])')
_SHELL_VAR_SPLIT_RE = re.compile(r"\$\{[^}\s]{0,128}\}|(?<=[A-Za-z])\$[A-Za-z_][A-Za-z0-9_]{0,32}(?=[A-Za-z\"'])")
_SHELL_IFS_RE = re.compile(r"\$\{?IFS\}?")
_OVERLONG_UTF8_SLASH_RE = re.compile(r"%(?:c0%af|e0%80%af|f0%80%80%af)", re.IGNORECASE)
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")

_ALL_INJECTION_TAGS_RE = re.compile(
    r"</?(?:tool_result|tool_response|tool_call|function|parameter|param|arg|think|untrusted_tool_output|invoke|system)\b(?:[^>]{0,256}>)?"
    r"|\[TOOL_CALLS\]|\[ARGS\]|\[/?INST\]|\[/?AVAILABLE_TOOLS\]|\[/?SYSTEM_PROMPT\]"
    r"|<\\?[\|\uff5c](?:tool_call|tool_call_begin|tool_call_end|tool_response|tool\u2581calls?\u2581begin|tool\u2581calls?\u2581end|im_start|im_end|endoftext|start|end|system|user|assistant|eot|eot_id|begin_of_text|start_header_id|end_header_id|python_tag|reserved_special_token_\d+)[\|\uff5c]>"
    r"|<start_of_turn>|<end_of_turn>|</s>"
    r"|<\|call\s*(?:[:>]|\|>)|<\|\"\|>"
    r"|(?<![A-Za-z0-9_])call:[A-Za-z_][A-Za-z0-9_.-]*\s*\{",
    re.IGNORECASE,
)


def _strip_invisible_and_nfkc(s: str) -> str:
    cleaned = _ZERO_WIDTH_RE.sub("", s)
    cleaned = "".join(
        ch for ch in cleaned
        if ch in ("\t", "\n", "\r") or unicodedata.category(ch) not in ("Cf", "Cc")
    )
    return unicodedata.normalize("NFKC", cleaned)


def neutralize_tool_tags(text: str) -> str:
    """Escape XML/bracket/special tool-call, chat-template & think tags so untrusted text cannot spoof calls."""
    if not isinstance(text, str) or not text:
        return text
    cleaned = "".join(ch for ch in text if unicodedata.category(ch) != "Cf").replace("\uff1c", "<").replace("\uff1e", ">")
    return _ALL_INJECTION_TAGS_RE.sub(
        lambda m: html.escape(m.group(0), quote=True).replace("[", "&#91;").replace("]", "&#93;"),
        cleaned,
    )


def _extract_arg_strings_checked(raw_args: Any) -> tuple[list[str], bool]:
    r"""Return (candidate_strings, limit_exceeded) in BFS order so LIFO padding or deep nested JSON cannot bypass regexes."""
    candidates: list[str] = []
    seen_candidates: set[str] = set()

    def _add_shell_normalized(s: str) -> None:
        norm = s
        changed = False
        if "$IFS" in norm or "${IFS}" in norm:
            norm = _SHELL_IFS_RE.sub(" ", norm)
            changed = True
        if '""' in norm or "''" in norm or '"' in norm or "'" in norm or "\\" in norm:
            norm = _SHELL_QUOTE_SPLIT_RE.sub("", norm)
            norm = _SHELL_OBFUSCATION_RE.sub(lambda m: m.group(1) or m.group(2) or "", norm)
            changed = True
        if "${" in norm:
            var_stripped = _SHELL_VAR_SPLIT_RE.sub("", norm)
            if var_stripped != norm:
                norm = var_stripped
                changed = True
        if "//" in norm:
            while "//" in norm:
                norm = norm.replace("//", "/")
            changed = True
        if "/./" in norm:
            while "/./" in norm:
                norm = norm.replace("/./", "/")
            changed = True
        if changed and norm and norm not in seen_candidates:
            seen_candidates.add(norm)
            candidates.append(norm)

    def _add_candidate(s: str) -> None:
        if not s:
            return
        if s not in seen_candidates:
            seen_candidates.add(s)
            candidates.append(s)
        nfkc = _strip_invisible_and_nfkc(s)
        if nfkc and nfkc not in seen_candidates:
            seen_candidates.add(nfkc)
            candidates.append(nfkc)
        base = nfkc or s
        _add_shell_normalized(base)
        # Iteratively URL-decode percent-encoded payloads (up to 6 passes) and decode overlong UTF-8 slashes
        cur_dec = base
        for _ in range(6):
            if "%" not in cur_dec:
                break
            nxt = _OVERLONG_UTF8_SLASH_RE.sub("/", cur_dec)
            nxt = unquote(nxt)
            if not nxt or nxt == cur_dec:
                break
            cur_dec = _strip_invisible_and_nfkc(nxt)
            if cur_dec not in seen_candidates:
                seen_candidates.add(cur_dec)
                candidates.append(cur_dec)
            _add_shell_normalized(cur_dec)

    parsed: Any = None
    if isinstance(raw_args, str):
        _add_candidate(raw_args)
        try:
            parsed = json.loads(raw_args)
        except (TypeError, ValueError, json.JSONDecodeError):
            parsed = None
    else:
        parsed = raw_args
        try:
            _add_candidate(json.dumps(raw_args, ensure_ascii=False))
        except (TypeError, ValueError):
            _add_candidate(str(raw_args))

    limit_exceeded = False
    if parsed is not None:
        try:
            _add_candidate(json.dumps(parsed, ensure_ascii=False))
        except (TypeError, ValueError):
            pass
        queue: deque[tuple[Any, int]] = deque([(parsed, 0)])
        seen_nodes = 0
        while queue:
            if seen_nodes >= 2048:
                limit_exceeded = True
                break
            seen_nodes += 1
            cur, json_depth = queue.popleft()
            if isinstance(cur, str):
                _add_candidate(cur)
                stripped_cur = cur.strip()
                if len(stripped_cur) >= 2 and stripped_cur[0] in ("{", "[", '"'):
                    try:
                        nested = json.loads(stripped_cur)
                    except (TypeError, ValueError, json.JSONDecodeError):
                        nested = None
                    if nested is not None:
                        is_plain_quoted_str = (
                            stripped_cur[0] == '"'
                            and isinstance(nested, str)
                            and nested.strip()[:1] not in ("{", "[", '"')
                        )
                        if is_plain_quoted_str:
                            _add_candidate(nested)
                        elif json_depth >= 2:
                            limit_exceeded = True
                        else:
                            queue.append((nested, json_depth + 1))
            elif isinstance(cur, dict):
                for k, v in cur.items():
                    if isinstance(k, str):
                        _add_candidate(k)
                    queue.append((v, json_depth))
            elif isinstance(cur, list):
                for item in cur:
                    queue.append((item, json_depth))
    return candidates, limit_exceeded


@dataclass
class PolicyConfig:
    """Tool-Call Policy Firewall configuration."""

    enabled: bool | None = None
    read_only: bool = False
    action: str = "block"  # "block" | "audit"
    allow_tools: list[str] = field(default_factory=list)
    deny_tools: list[str] = field(default_factory=list)
    deny_arg_patterns: list[str] = field(default_factory=list)
    block_dangerous_args: bool = False
    wrap_tool_outputs: bool = False

    @property
    def is_active(self) -> bool:
        if self.enabled is False:
            return False
        return bool(
            self.enabled
            or self.read_only
            or self.allow_tools
            or self.deny_tools
            or self.deny_arg_patterns
            or self.block_dangerous_args
            or self.wrap_tool_outputs
        )

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "active": self.is_active,
            "enabled": self.enabled,
            "read_only": self.read_only,
            "action": self.action,
            "allow_tools": list(self.allow_tools),
            "deny_tools": list(self.deny_tools),
            "block_dangerous_args": self.block_dangerous_args,
            "deny_arg_patterns_count": len(self.deny_arg_patterns),
            "wrap_tool_outputs": self.wrap_tool_outputs,
        }


@functools.lru_cache(maxsize=256)
def _compile_policy_regex(pattern: str) -> re.Pattern[str] | None:
    try:
        return re.compile(pattern, re.IGNORECASE)
    except re.error as exc:
        logger.warning("Ignoring invalid policy regex %r: %s", pattern, exc)
        return None


def _matches_tool_pattern(tool_name: str, pattern: str) -> bool:
    pat = (pattern or "").strip()
    if not pat:
        return False
    clean_name = _strip_invisible_and_nfkc(tool_name).strip()
    if pat.startswith("re:"):
        rx = _compile_policy_regex(pat[3:])
        return bool(rx and rx.search(clean_name))
    return fnmatch.fnmatchcase(clean_name.lower(), pat.lower())


def _check_tool_call(tool_name: str, raw_args: Any, policy: PolicyConfig) -> str | None:
    """Return a violation reason string if blocked, else None."""
    clean_name = tool_name.strip()
    # 1. Explicit deny_tools takes precedence
    for pat in policy.deny_tools:
        if _matches_tool_pattern(clean_name, pat):
            return f"tool '{clean_name}' matches deny rule '{pat}'"

    # 2. Read-only mode denies mutating/destructive tools unless explicitly allowlisted
    if policy.read_only:
        explicitly_allowed = any(_matches_tool_pattern(clean_name, pat) for pat in policy.allow_tools)
        if not explicitly_allowed and any(_matches_tool_pattern(clean_name, pat) for pat in READ_ONLY_DENY_PATTERNS):
            return f"tool '{clean_name}' blocked in read-only mode"

    # 3. Allowlist check (if configured)
    if policy.allow_tools:
        if not any(_matches_tool_pattern(clean_name, pat) for pat in policy.allow_tools):
            return f"tool '{clean_name}' is not in policy allow_tools"

    # 4. Dangerous / denied argument regexes checked against raw AND JSON-decoded strings
    arg_patterns: list[str] = []
    if policy.block_dangerous_args:
        arg_patterns.extend(DEFAULT_DANGEROUS_ARG_PATTERNS)
    arg_patterns.extend(policy.deny_arg_patterns)
    if arg_patterns:
        arg_candidates, limit_exceeded = _extract_arg_strings_checked(raw_args)
        for raw_rx in arg_patterns:
            rx = _compile_policy_regex(raw_rx)
            if rx is None:
                continue
            for candidate in arg_candidates:
                if rx.search(candidate):
                    return f"tool '{clean_name}' arguments matched denied pattern '{raw_rx}'"
        if limit_exceeded:
            return f"tool '{clean_name}' arguments exceeded policy inspection depth/node limit"

    return None


def evaluate_tool_calls(
    resp_json: dict[str, Any],
    policy: PolicyConfig,
) -> tuple[dict[str, Any], list[str], list[str]]:
    """Evaluate outgoing assistant tool_calls against PolicyConfig.

    Returns (updated_resp_json, blocked_reasons, repair_rules).
    In `audit` mode, records violations without stripping tool calls.
    In `block` mode, strips violating tool calls and adds a clear policy notice.
    """
    if not policy.is_active:
        return resp_json, [], []

    choices = resp_json.get("choices")
    if not isinstance(choices, list) or not choices:
        return resp_json, [], []

    all_violations: list[str] = []
    per_choice_updates: dict[int, tuple[list[dict[str, Any]] | None, bool, list[str]]] = {}

    for idx, ch in enumerate(choices):
        if not isinstance(ch, dict):
            continue
        msg = ch.get("message")
        if not isinstance(msg, dict):
            continue

        choice_violations: list[str] = []
        kept_tcs: list[dict[str, Any]] | None = None
        tcs = msg.get("tool_calls")
        if isinstance(tcs, list) and tcs:
            kept_tcs = []
            for tc in tcs:
                if not isinstance(tc, dict):
                    choice_violations.append("malformed non-object tool_call entry dropped")
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                t_name = str(fn.get("name") or "")
                t_args = fn.get("arguments", "")
                reason = _check_tool_call(t_name, t_args, policy)
                if reason:
                    choice_violations.append(reason)
                else:
                    kept_tcs.append(tc)

        drop_legacy_fc = False
        legacy_fc = msg.get("function_call")
        if isinstance(legacy_fc, dict) and legacy_fc.get("name"):
            fc_reason = _check_tool_call(
                str(legacy_fc.get("name") or ""),
                legacy_fc.get("arguments", ""),
                policy,
            )
            if fc_reason:
                choice_violations.append(fc_reason)
                drop_legacy_fc = True

        if choice_violations:
            all_violations.extend(choice_violations)
            per_choice_updates[idx] = (kept_tcs, drop_legacy_fc, choice_violations)

    if not all_violations:
        return resp_json, [], []

    if policy.action == "audit":
        return resp_json, all_violations, ["policy_firewall_audit"]

    out = copy.deepcopy(resp_json)
    for idx, (kept_tcs, drop_legacy_fc, choice_violations) in per_choice_updates.items():
        out_choice = out["choices"][idx]
        out_msg = out_choice["message"]
        notice = "[CallBrace Policy Firewall] Blocked tool call(s): " + "; ".join(choice_violations) + "."

        if kept_tcs is not None:
            if kept_tcs:
                out_msg["tool_calls"] = kept_tcs
            else:
                out_msg.pop("tool_calls", None)
        if drop_legacy_fc:
            out_msg.pop("function_call", None)

        has_remaining_calls = bool(out_msg.get("tool_calls")) or bool(out_msg.get("function_call"))
        if not has_remaining_calls:
            out_choice["finish_reason"] = "stop"

        existing_content = out_msg.get("content")
        if isinstance(existing_content, str) and existing_content.strip():
            out_msg["content"] = f"{existing_content}\n\n{notice}"
        else:
            out_msg["content"] = notice

    return out, all_violations, ["policy_firewall_blocked"]


def _wrap_text_safely(text: str) -> tuple[str, bool]:
    """Neutralize injection tags and wrap text in <untrusted_tool_output> safely (immune to prefix spoofing)."""
    prefix = "<untrusted_tool_output>\n"
    suffix = "\n</untrusted_tool_output>"
    if text.startswith(prefix) and text.endswith(suffix):
        inner = text[len(prefix) : -len(suffix)]
        norm_inner = (
            "".join(ch for ch in inner if unicodedata.category(ch) != "Cf")
            .replace("\uff1c", "<")
            .replace("\uff1e", ">")
        )
        if norm_inner == inner and not _ALL_INJECTION_TAGS_RE.search(norm_inner):
            return text, False
    safe = neutralize_tool_tags(text)
    return f"{prefix}{safe}{suffix}", True


def wrap_untrusted_tool_outputs(
    messages: Any,
    policy: PolicyConfig,
) -> tuple[Any, list[str]]:
    """Wrap role='tool' message contents in <untrusted_tool_output> framing to mitigate indirect prompt injection."""
    if not policy.is_active or not policy.wrap_tool_outputs or not isinstance(messages, list):
        return messages, []

    changed = False
    out: list[Any] = []
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "tool":
            out.append(msg)
            continue
        content = msg.get("content")
        if isinstance(content, str):
            wrapped_str, did_change = _wrap_text_safely(content)
            if did_change:
                new_msg = dict(msg)
                new_msg["content"] = wrapped_str
                out.append(new_msg)
                changed = True
            else:
                out.append(msg)
        elif isinstance(content, list):
            # Preserve multimodal blocks (e.g. image_url) while neutralizing & wrapping text blocks in place
            new_blocks: list[Any] = []
            list_changed = False
            for blk in content:
                if isinstance(blk, dict) and blk.get("type") == "text" and isinstance(blk.get("text"), str):
                    wrapped_str, did_change = _wrap_text_safely(blk["text"])
                    if did_change:
                        new_blk = dict(blk)
                        new_blk["text"] = wrapped_str
                        new_blocks.append(new_blk)
                        list_changed = True
                    else:
                        new_blocks.append(blk)
                else:
                    new_blocks.append(blk)
            if list_changed:
                new_msg = dict(msg)
                new_msg["content"] = new_blocks
                out.append(new_msg)
                changed = True
            else:
                out.append(msg)
        else:
            raw_text = "" if content is None else json.dumps(content, ensure_ascii=False)
            wrapped_str, did_change = _wrap_text_safely(raw_text)
            if did_change:
                new_msg = dict(msg)
                new_msg["content"] = wrapped_str
                out.append(new_msg)
                changed = True
            else:
                out.append(msg)

    return out, (["policy_wrap_untrusted_tool_output"] if changed else [])
