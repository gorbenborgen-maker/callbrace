"""In-memory ring buffer of recent proxy traces, context-limit diagnostics, sanitized export & Rich renderer."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import urlparse

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from . import __version__

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY(?: BLOCK)?-----(?:(?!-----BEGIN )[\s\S])*?-----END [A-Z ]*PRIVATE KEY(?: BLOCK)?-----"), "[REDACTED_PRIVATE_KEY]"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY(?: BLOCK)?-----[^\"'}\]]*"), "[REDACTED_PRIVATE_KEY]"),
    (re.compile(r"Bearer\s+\S+", re.IGNORECASE), "Bearer [REDACTED]"),
    (re.compile(r"(Authorization\s*:\s*(?:Token|ApiKey|Digest)\s+)\S+", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"Basic\s+[A-Za-z0-9+/_-]{4,}={0,2}", re.IGNORECASE), "Basic [REDACTED]"),
    (re.compile(r"\bwhsec_[A-Za-z0-9]{16,}\b"), "whsec_[REDACTED]"),
    (re.compile(r"\bAC[0-9a-f]{32}\b"), "AC[REDACTED]"),
    (re.compile(r"\b(?:sk|rk_(?:live|test))(?:-|_|%2D)[A-Za-z0-9_\-]{8,}\b", re.IGNORECASE), "sk-[REDACTED]"),
    (re.compile(r"\bSG\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b"), "SG.[REDACTED]"),
    (re.compile(r"\bnvapi-[A-Za-z0-9_\-]{12,}\b"), "nvapi-[REDACTED]"),
    (re.compile(r"\bpplx-[A-Za-z0-9_\-]{12,}\b"), "pplx-[REDACTED]"),
    (re.compile(r"\bxai-[A-Za-z0-9_\-]{12,}\b"), "xai-[REDACTED]"),
    (re.compile(r"\bglpat-[A-Za-z0-9_\-]{12,}\b"), "glpat-[REDACTED]"),
    (re.compile(r"\bpypi-[A-Za-z0-9_\-]{16,}\b"), "pypi-[REDACTED]"),
    (re.compile(r"\bnpm_[A-Za-z0-9]{16,}\b"), "npm_[REDACTED]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"), "github_pat_[REDACTED]"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{16,}\b"), "gh_[REDACTED]"),
    (re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"), "hf_[REDACTED]"),
    (re.compile(r"\bgsk_[A-Za-z0-9]{16,}\b"), "gsk_[REDACTED]"),
    (re.compile(r"\br8_[A-Za-z0-9]{16,}\b"), "r8_[REDACTED]"),
    (re.compile(r"\bAIza[0-9A-Za-z\-_]{30,45}\b"), "AIza[REDACTED]"),
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "AWS_[REDACTED]"),
    (re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b"), "xox-[REDACTED]"),
    (re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b"), "[REDACTED_JWT]"),
    (re.compile(r"((?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|rediss?|amqps?|https?|ftps?|ssh|smtps?|ldaps?)://[^:/\s]*:)[^\s/]+(@[^/@\s]+)", re.IGNORECASE), r"\1[REDACTED]\2"),
    (re.compile(r"((?:set-)?cookie\s*:\s*)[^\r\n\"'\}\]]+", re.IGNORECASE), r"\1[REDACTED]"),
    (
        re.compile(
            r'([?&](?:api[_-]?key|key|token|secret|password)=)[^&\s"\']+',
            re.IGNORECASE,
        ),
        r"\1[REDACTED]",
    ),
    (
        re.compile(
            r'((?:^|[\s"\'{\[,;?&])(?:\\")?["\']?[A-Za-z0-9_.-]{0,48}(?:api[_-]?key|secret[_-]?key|access[_-]?key|private[_-]?key|x-api-key|authorization|token|secret|password)(?:\\")?["\']?\s*[:=]\s*(?:\\")?["\'])[^"\'\\\r\n]{1,8192}',
            re.IGNORECASE,
        ),
        r"\1[REDACTED]",
    ),
    (
        re.compile(
            r'((?:^|[\s"\'{\[,;?&])(?:\\")?["\']?[A-Za-z0-9_.-]{0,48}(?:api[_-]?key|secret[_-]?key|access[_-]?key|private[_-]?key|x-api-key|authorization|token|secret|password)(?:\\")?["\']?\s*[:=]\s*(?:\\")?["\']?)[^"\'\\\s,}&]+',
            re.IGNORECASE,
        ),
        r"\1[REDACTED]",
    ),
)


def redact_secrets(text: str) -> str:
    """Scrub API keys, Bearer tokens, and common secrets before exporting a trace."""
    cleaned = text
    for pattern, repl in _SECRET_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    return cleaned


def estimate_prompt_tokens(payload: dict[str, Any]) -> int:
    """Rough ~4 chars/token estimate for incoming messages + tools when upstream omits `usage`."""
    if not isinstance(payload, dict):
        return 0
    subset = {
        k: payload[k]
        for k in ("messages", "tools", "response_format", "system", "instructions", "input")
        if payload.get(k) is not None
    }
    if not subset:
        return 0
    try:
        raw = json.dumps(subset, ensure_ascii=False)
        return max(1, len(raw) // 4)
    except (TypeError, ValueError):
        return 0


def detect_context_warning(
    prompt_tokens: int | None,
    upstream_url: str,
    configured_limit: int = 0,
) -> tuple[int | None, str | None]:
    """Check whether prompt_tokens approaches the likely local context window limit."""
    if not prompt_tokens or isinstance(prompt_tokens, bool) or prompt_tokens <= 0:
        return None, None

    is_ollama = False
    if upstream_url:
        try:
            is_ollama = urlparse(upstream_url).port == 11434
        except ValueError:
            is_ollama = False
    limit: int | None = configured_limit if (isinstance(configured_limit, int) and not isinstance(configured_limit, bool) and configured_limit > 0) else None

    if limit is None and is_ollama:
        raw_env = os.environ.get("OLLAMA_CONTEXT_LENGTH", "").strip()
        if raw_env:
            try:
                parsed_limit = int(raw_env)
                limit = parsed_limit if parsed_limit > 0 else 4096
            except ValueError:
                limit = 4096
        else:
            limit = 4096

    if limit is None:
        # Generic warning threshold for very large prompts on local models
        if prompt_tokens >= 12000:
            return None, f"Large prompt ({prompt_tokens:,} tokens) — verify your backend context length."
        return None, None

    ratio = prompt_tokens / max(1, limit)
    if ratio >= 0.80:
        pct = int(round(ratio * 100))
        extra = " Set OLLAMA_CONTEXT_LENGTH=32768 to avoid silent tool-schema truncation." if is_ollama and limit < 16384 else ""
        return (
            limit,
            f"Context truncation risk: {prompt_tokens:,} / {limit:,} tokens ({pct}%).{extra}",
        )
    return limit, None


@dataclass
class TraceEntry:
    """Single request/response repair trace stored locally in memory."""

    id: str
    timestamp: float
    time_str: str
    model: str
    upstream_model: str
    backend: str
    status_code: int
    latency_ms: float
    has_tools: bool
    stream: bool
    outcome: str  # "clean", "repaired", "retried", "error"
    rules: list[str] = field(default_factory=list)
    retried: bool = False
    retry_succeeded: bool = False
    validation_errors: list[str] = field(default_factory=list)
    raw_preview: str = ""
    repaired_preview: str = ""
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    prompt_tokens_estimated: bool = False
    context_limit: int | None = None
    context_warning: str | None = None
    prefix_cache_status: str | None = None  # "hit", "miss", "cold"
    prefix_cache_diff: str | None = None
    loop_warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["raw_preview"] = redact_secrets(self.raw_preview)
        d["repaired_preview"] = redact_secrets(self.repaired_preview)
        d["validation_errors"] = [redact_secrets(e) for e in self.validation_errors]
        if self.context_warning:
            d["context_warning"] = redact_secrets(self.context_warning)
        if self.prefix_cache_diff:
            d["prefix_cache_diff"] = redact_secrets(self.prefix_cache_diff)
        if self.loop_warning:
            d["loop_warning"] = redact_secrets(self.loop_warning)
        return d

    def to_sanitized_export(self) -> dict[str, Any]:
        """Return a redacted, GitHub-Issue-ready JSON dict for bug reports."""
        return {
            "callbrace_version": __version__,
            "trace_id": self.id,
            "time": self.time_str,
            "model": self.model,
            "upstream_model": self.upstream_model,
            "backend": self.backend,
            "status_code": self.status_code,
            "latency_ms": self.latency_ms,
            "has_tools": self.has_tools,
            "stream": self.stream,
            "outcome": self.outcome,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "prompt_tokens_estimated": self.prompt_tokens_estimated,
            "context_limit": self.context_limit,
            "context_warning": redact_secrets(self.context_warning) if self.context_warning else None,
            "prefix_cache_status": self.prefix_cache_status,
            "prefix_cache_diff": redact_secrets(self.prefix_cache_diff) if self.prefix_cache_diff else None,
            "loop_warning": redact_secrets(self.loop_warning) if self.loop_warning else None,
            "rules": list(self.rules),
            "retried": self.retried,
            "retry_succeeded": self.retry_succeeded,
            "validation_errors": [redact_secrets(e) for e in self.validation_errors],
            "raw_preview": redact_secrets(self.raw_preview),
            "repaired_preview": redact_secrets(self.repaired_preview),
        }


def summarize_message_preview(resp_json: dict[str, Any] | None, *, max_len: int = 1200) -> str:
    """Extract a concise JSON/text preview of choices[0].message for diffing."""
    if not isinstance(resp_json, dict):
        return ""
    choices = resp_json.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return redact_secrets(json.dumps(resp_json, ensure_ascii=False))[:max_len]
    msg = choices[0].get("message")
    if not isinstance(msg, dict):
        return redact_secrets(json.dumps(choices[0], ensure_ascii=False))[:max_len]

    compact: dict[str, Any] = {}
    if msg.get("content"):
        compact["content"] = redact_secrets(str(msg["content"]))[:800]
    if msg.get("reasoning_content"):
        compact["reasoning_content"] = redact_secrets(str(msg["reasoning_content"]))[:400]
    elif msg.get("reasoning"):
        compact["reasoning"] = redact_secrets(str(msg["reasoning"]))[:400]
    if msg.get("tool_calls"):
        compact["tool_calls"] = msg["tool_calls"]
    if choices[0].get("finish_reason"):
        compact["finish_reason"] = choices[0]["finish_reason"]
    try:
        return redact_secrets(json.dumps(compact, ensure_ascii=False, indent=2))[:max_len]
    except (TypeError, ValueError):
        return redact_secrets(str(compact))[:max_len]


class TraceStore:
    """Thread-safe bounded ring buffer of recent CallBrace repair traces."""

    def __init__(self, maxlen: int = 100) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self._entries: deque[TraceEntry] = deque(maxlen=max(1, maxlen))

    def next_id(self) -> str:
        with self._lock:
            self._seq += 1
            return f"req-{self._seq:05d}"

    def add(self, entry: TraceEntry) -> None:
        with self._lock:
            self._entries.appendleft(entry)

    def get(self, trace_id: str) -> TraceEntry | None:
        with self._lock:
            for e in self._entries:
                if e.id == trace_id:
                    return e
        return None

    def list_recent(
        self,
        *,
        limit: int = 50,
        model: str | None = None,
        repaired_only: bool = False,
    ) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._entries)
        if model:
            needle = model.lower()
            items = [e for e in items if needle in e.model.lower()]
        if repaired_only:
            items = [e for e in items if e.rules or e.outcome in ("repaired", "retried", "error")]
        return [e.to_dict() for e in items[: max(1, limit)]]

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


def build_trace_entry(
    store: TraceStore,
    *,
    model: str,
    upstream_model: str,
    backend: str,
    status_code: int,
    latency_ms: float,
    has_tools: bool,
    stream: bool,
    rules: list[str],
    retried: bool = False,
    retry_succeeded: bool = False,
    validation_errors: list[str] | None = None,
    raw_preview: str = "",
    repaired_preview: str = "",
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    prompt_tokens_estimated: bool = False,
    context_limit: int | None = None,
    context_warning: str | None = None,
    prefix_cache_status: str | None = None,
    prefix_cache_diff: str | None = None,
    loop_warning: str | None = None,
) -> TraceEntry:
    now = time.time()
    if status_code >= 400:
        outcome = "error"
    elif retried:
        outcome = "retried"
    elif rules:
        outcome = "repaired"
    else:
        outcome = "clean"

    return TraceEntry(
        id=store.next_id(),
        timestamp=now,
        time_str=time.strftime("%H:%M:%S", time.localtime(now)),
        model=model,
        upstream_model=upstream_model,
        backend=backend,
        status_code=status_code,
        latency_ms=round(latency_ms, 1),
        has_tools=has_tools,
        stream=stream,
        outcome=outcome,
        rules=list(rules)[:64],
        retried=retried,
        retry_succeeded=retry_succeeded,
        validation_errors=[redact_secrets(str(e))[:500] for e in (validation_errors or [])[:20]],
        raw_preview=redact_secrets(raw_preview)[:1400],
        repaired_preview=redact_secrets(repaired_preview)[:1400],
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        prompt_tokens_estimated=prompt_tokens_estimated,
        context_limit=context_limit,
        context_warning=redact_secrets(context_warning)[:500] if context_warning else None,
        prefix_cache_status=prefix_cache_status,
        prefix_cache_diff=redact_secrets(prefix_cache_diff)[:500] if prefix_cache_diff else None,
        loop_warning=redact_secrets(loop_warning)[:500] if loop_warning else None,
    )


def print_rich_trace(entry: TraceEntry, console: Console | None = None) -> None:
    """Render a compact, readable Rich trace panel in the terminal."""
    out = console or Console()
    color_map = {
        "clean": "green",
        "repaired": "cyan",
        "retried": "yellow",
        "error": "red",
    }
    border = color_map.get(entry.outcome, "white")
    tok_part = ""
    if entry.prompt_tokens is not None:
        prefix = "~" if entry.prompt_tokens_estimated else ""
        tok_part = f" | {prefix}{entry.prompt_tokens} prompt tok"
    kv_part = f" | KV:{entry.prefix_cache_status.upper()}" if entry.prefix_cache_status else ""
    title = (
        f"[bold]{entry.id}[/bold] [{border}]{entry.outcome.upper()}[/{border}] "
        f"{entry.model} -> {entry.backend} | HTTP {entry.status_code} | {entry.latency_ms}ms{tok_part}{kv_part}"
    )

    body = Text()
    if entry.loop_warning:
        body.append("Loop Guard: ", style="bold red")
        body.append(entry.loop_warning + "\n", style="red")
    if entry.prefix_cache_diff:
        body.append("KV Cache Miss: ", style="bold yellow")
        body.append(entry.prefix_cache_diff + "\n", style="yellow")
    if entry.context_warning:
        body.append("Warning: ", style="bold yellow")
        body.append(entry.context_warning + "\n", style="yellow")
    if entry.rules:
        body.append("Rules: ", style="bold")
        body.append(", ".join(entry.rules) + "\n", style="cyan")
    if entry.validation_errors:
        body.append("Validation errors: ", style="bold red")
        body.append("; ".join(entry.validation_errors[:3]) + "\n", style="red")
    if entry.raw_preview and entry.raw_preview != entry.repaired_preview:
        body.append("Raw upstream:\n", style="bold yellow")
        body.append(entry.raw_preview[:400].strip() + "\n", style="dim")
    if entry.repaired_preview:
        body.append("Returned to agent:\n", style="bold green")
        body.append(entry.repaired_preview[:400].strip(), style="white")

    out.print(Panel(body, title=title, border_style=border, expand=False))
