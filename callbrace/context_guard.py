"""Context window protection for large MCP setups:
1. KV-safe deterministic head+tail truncation of oversized `tool` results.
2. Lightweight stdlib BM25/keyword dynamic tool pruning (`--max-tools`) that
   preserves original tool ordering and retains forced/history tools.
"""

from __future__ import annotations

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
    """Deterministically trim a string to `<= max_chars` using a 70% head / 30% tail split."""
    if len(content) <= max_chars:
        return content
    if max_chars <= 12:
        return content[:max_chars]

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
    if not max_chars or max_chars <= 0 or not isinstance(messages, list):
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
            for part in content:
                if (
                    isinstance(part, dict)
                    and part.get("type") == "text"
                    and isinstance(part.get("text"), str)
                    and len(part["text"]) > max_chars
                ):
                    new_part = dict(part)
                    new_part["text"] = _truncate_str_deterministic(part["text"], max_chars)
                    new_blocks.append(new_part)
                    block_changed = True
                else:
                    new_blocks.append(part)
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


def _extract_tool_doc_tokens(tool: dict[str, Any]) -> list[str]:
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
        for tc in msg.get("tool_calls") or []:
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
    if not max_tools or max_tools <= 0 or not isinstance(tools, list) or len(tools) <= max_tools:
        return tools, []

    query_tokens = _tokenize(_extract_query_text(messages))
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
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else {}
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
        for q in query_tokens:
            if q not in tf:
                continue
            idf = math.log(1.0 + (n_docs - df[q] + 0.5) / (df[q] + 0.5))
            freq = tf[q]
            denom = freq + k1 * (1.0 - b + b * (dl / max(1.0, avgdl)))
            score += idf * (freq * (k1 + 1.0)) / max(1e-9, denom)
        scored.append((idx, tier, score))

    ranked = sorted(scored, key=lambda item: (item[1], -item[2], item[0]))
    selected_indices = sorted(item[0] for item in ranked[:max_tools])
    pruned = [tools[i] for i in selected_indices]
    return pruned, ["context_prune_tools"]
