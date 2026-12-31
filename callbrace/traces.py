"""In-memory ring buffer of recent proxy traces + Rich terminal trace renderer."""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.text import Text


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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarize_message_preview(resp_json: dict[str, Any] | None, *, max_len: int = 1200) -> str:
    """Extract a concise JSON/text preview of choices[0].message for diffing."""
    if not isinstance(resp_json, dict):
        return ""
    choices = resp_json.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return json.dumps(resp_json, ensure_ascii=False)[:max_len]
    msg = choices[0].get("message")
    if not isinstance(msg, dict):
        return json.dumps(choices[0], ensure_ascii=False)[:max_len]

    compact: dict[str, Any] = {}
    if msg.get("content"):
        compact["content"] = str(msg["content"])[:800]
    if msg.get("reasoning_content"):
        compact["reasoning_content"] = str(msg["reasoning_content"])[:400]
    elif msg.get("reasoning"):
        compact["reasoning"] = str(msg["reasoning"])[:400]
    if msg.get("tool_calls"):
        compact["tool_calls"] = msg["tool_calls"]
    if choices[0].get("finish_reason"):
        compact["finish_reason"] = choices[0]["finish_reason"]
    try:
        return json.dumps(compact, ensure_ascii=False, indent=2)[:max_len]
    except Exception:
        return str(compact)[:max_len]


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
        rules=list(rules),
        retried=retried,
        retry_succeeded=retry_succeeded,
        validation_errors=list(validation_errors or []),
        raw_preview=raw_preview[:1400],
        repaired_preview=repaired_preview[:1400],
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
    title = (
        f"[bold]{entry.id}[/bold] [{border}]{entry.outcome.upper()}[/{border}] "
        f"{entry.model} -> {entry.backend} | HTTP {entry.status_code} | {entry.latency_ms}ms"
    )

    body = Text()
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
