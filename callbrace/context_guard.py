"""Context window protection for large MCP setups:
1. KV-safe deterministic head+tail truncation of oversized `tool` results.
2. Lightweight stdlib BM25/keyword dynamic tool pruning (`--max-tools`) that
   preserves original tool ordering and retains forced/history tools.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Any


_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")


def _tokenize(text: str) -> list[str]:
    if not text:
        return []
    spaced = _CAMEL_RE.sub(r"\1 \2", text).replace("_", " ").replace("-", " ")
    return [tok.lower() for tok in _TOKEN_RE.findall(spaced) if len(tok) > 1]


def _truncate_str_deterministic(content: str, max_chars: int) -> str:
    """Deterministically trim a string to `<= max_chars` using a 70% head / 30% tail split.

    When the original content is valid JSON, wraps the preview in a valid JSON envelope
    if it fits within `max_chars` so strict JSON parsers don't choke on broken JSON.
    """
    if max_chars <= 0:
        return ""
    if len(content) <= max_chars:
        return content
    if max_chars <= 12:
        return content[:max_chars]

    stripped = content.lstrip()
    if stripped.startswith(("{", "[")) and max_chars >= 96 and len(content) <= 524288:
        try:
            json.loads(content)
            is_json = True
        except (json.JSONDecodeError, ValueError, TypeError, RecursionError):
            is_json = False
        if is_json:
            shell = json.dumps(
                {"_truncated": True, "original_chars": len(content), "preview": ""},
                ensure_ascii=False,
            )
            avail = max_chars - len(shell)
            if avail >= 24:
                raw_preview = content[: avail // 2] + "..." + content[-(avail // 4) :]
                env = json.dumps(
                    {"_truncated": True, "original_chars": len(content), "preview": raw_preview},
                    ensure_ascii=False,
                )
                while len(env) > max_chars and len(raw_preview) > 8:
                    raw_preview = raw_preview[: max(8, len(raw_preview) - max(8, len(env) - max_chars))]
                    env = json.dumps(
                        {"_truncated": True, "original_chars": len(content), "preview": raw_preview},
                        ensure_ascii=False,
                    )
                if len(env) <= max_chars:
                    return env

    # Try full informative marker first; fall back to compact marker for tight budgets
    for fmt in ("\n... [CallBrace truncated {n} chars] ...\n", "...[+{n}]..."):
        sample_marker = fmt.format(n=len(content))
        if len(sample_marker) + 8 <= max_chars:
            usable = max_chars - len(sample_marker)
            head_len = int(usable * 0.7)
            tail_len = usable - head_len
            omitted = len(content) - (head_len + tail_len)
            marker = fmt.format(n=omitted)
            res = content[:head_len] + marker + (content[-tail_len:] if tail_len > 0 else "")
            if len(res) <= max_chars:
                return res
            # Trim overflow if omitted digits grew (rare)
            excess = len(res) - max_chars
            head_len = max(1, head_len - excess)
            omitted = len(content) - (head_len + tail_len)
            marker = fmt.format(n=omitted)
            return (content[:head_len] + marker + (content[-tail_len:] if tail_len > 0 else ""))[:max_chars]

    # Ultra-tight budget fallback
    ell = "..."
    usable = max_chars - len(ell)
    head_len = int(usable * 0.7)
    tail_len = usable - head_len
    return content[:head_len] + ell + (content[-tail_len:] if tail_len > 0 else "")


def truncate_tool_results(
    messages: list[dict[str, Any]],
    max_chars: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Deterministically truncate oversized `role: "tool"` messages (str or text block lists)
    using a 70% head / 30% tail split without mutating the caller's list or dicts in place.
    """
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars <= 0 or not isinstance(messages, list):
        return messages, []

    rules: list[str] = []
    out_messages: list[dict[str, Any]] = []
    changed_any = False

    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "tool":
            out_messages.append(msg)
            continue
        content = msg.get("content")
        if isinstance(content, str) and len(content) > max_chars:
            new_msg = dict(msg)
            new_msg["content"] = _truncate_str_deterministic(content, max_chars)
            out_messages.append(new_msg)
            rules.append("context_truncate_tool_result")
            changed_any = True
        elif isinstance(content, list):
            new_blocks: list[Any] = []
            block_changed = False
            remaining = max_chars
            dropped_text_blocks = 0
            for part in content:
                if (
                    isinstance(part, dict)
                    and part.get("type") == "text"
                    and isinstance(part.get("text"), str)
                ):
                    txt = part["text"]
                    if remaining <= 0:
                        block_changed = True
                        dropped_text_blocks += 1
                        continue
                    if len(txt) > remaining:
                        new_part = dict(part)
                        new_part["text"] = _truncate_str_deterministic(txt, remaining)
                        new_blocks.append(new_part)
                        remaining = 0
                        block_changed = True
                    else:
                        new_blocks.append(part)
                        remaining -= len(txt)
                else:
                    new_blocks.append(part)
            if dropped_text_blocks > 0 and max_chars >= 64:
                marker = f"[CallBrace truncated {dropped_text_blocks} additional text block(s)]"
                if len(marker) <= remaining:
                    new_blocks.append({"type": "text", "text": marker})
            if block_changed:
                new_msg = dict(msg)
                new_msg["content"] = new_blocks
                out_messages.append(new_msg)
                rules.append("context_truncate_tool_result")
                changed_any = True
            else:
                out_messages.append(msg)
        else:
            out_messages.append(msg)

    return (out_messages if changed_any else messages), list(dict.fromkeys(rules))


def _extract_query_text(messages: list[dict[str, Any]]) -> str:
    """Collect the most recent user message(s) for BM25 tool relevance scoring."""
    user_texts: list[str] = []
    for msg in reversed(messages):
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "user":
            c = msg.get("content")
            if isinstance(c, str) and c.strip():
                user_texts.append(c)
            elif isinstance(c, list):
                parts = [
                    p.get("text", "")
                    for p in c
                    if isinstance(p, dict) and isinstance(p.get("text"), str)
                ]
                if parts:
                    user_texts.append(" ".join(parts))
            if len(user_texts) >= 2:
                break
    return " ".join(reversed(user_texts))


def _extract_tool_doc_tokens(tool: Any) -> list[str]:
    if not isinstance(tool, dict):
        return []
    fn = tool.get("function") if isinstance(tool.get("function"), dict) else {}
    name = str(fn.get("name") or "")
    desc = str(fn.get("description") or "")
    params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
    props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
    prop_names = " ".join(str(k) for k in props.keys())
    return _tokenize(name) * 3 + _tokenize(desc) + _tokenize(prop_names)


def _forced_and_history_tool_names(
    messages: list[dict[str, Any]],
    tool_choice: Any,
) -> tuple[set[str], set[str]]:
    forced: set[str] = set()
    history: set[str] = set()
    if isinstance(tool_choice, dict):
        fn = tool_choice.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            forced.add(fn["name"])
        elif isinstance(tool_choice.get("name"), str):
            forced.add(tool_choice["name"])
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        raw_tcs = msg.get("tool_calls")
        for tc in (raw_tcs if isinstance(raw_tcs, list) else []):
            if isinstance(tc, dict):
                fn = tc.get("function")
                if isinstance(fn, dict) and isinstance(fn.get("name"), str):
                    history.add(fn["name"])
    return forced, history


def prune_tools_by_relevance(
    tools: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    max_tools: int,
    *,
    tool_choice: Any = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Select the top `max_tools` tools using pure-stdlib Unicode-aware BM25 over tool names,
    descriptions, and parameter keys. Priority order:
      0 = explicitly forced via `tool_choice`
      1 = previously called in conversation history
      2 = remaining tools ranked by BM25 score
    Preserves original relative order of selected tools for KV-cache stability.
    """
    if isinstance(max_tools, bool) or not isinstance(max_tools, int) or max_tools <= 0 or not isinstance(tools, list) or len(tools) <= max_tools:
        return tools, []

    query_text = _extract_query_text(messages)[:32768]
    query_tf = Counter(_tokenize(query_text))
    forced, history = _forced_and_history_tool_names(messages, tool_choice)

    docs = [_extract_tool_doc_tokens(t) for t in tools]
    n_docs = len(docs)
    avgdl = sum(len(d) for d in docs) / max(1, n_docs)

    df: Counter[str] = Counter()
    for d in docs:
        for tok in set(d):
            df[tok] += 1

    k1 = 1.5
    b = 0.75
    scored: list[tuple[int, int, float]] = []

    for idx, (tool, d_tokens) in enumerate(zip(tools, docs)):
        fn = tool.get("function") if isinstance(tool, dict) and isinstance(tool.get("function"), dict) else {}
        t_name = str(fn.get("name") or "")
        if t_name in forced:
            tier = 0
        elif t_name in history:
            tier = 1
        else:
            tier = 2
        tf = Counter(d_tokens)
        dl = len(d_tokens)
        score = 0.0
        for q, q_weight in query_tf.items():
            if q not in tf:
                continue
            idf = math.log(1.0 + (n_docs - df[q] + 0.5) / (df[q] + 0.5))
            freq = tf[q]
            denom = freq + k1 * (1.0 - b + b * (dl / max(1.0, avgdl)))
            score += q_weight * idf * (freq * (k1 + 1.0)) / max(1e-9, denom)
        scored.append((idx, tier, score))

    ranked = sorted(scored, key=lambda item: (item[1], -item[2], item[0]))
    selected_indices = sorted(item[0] for item in ranked[:max_tools])
    pruned = [tools[i] for i in selected_indices]
    return pruned, ["context_prune_tools"]
