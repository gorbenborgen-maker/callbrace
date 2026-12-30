"""Thread-safe runtime telemetry counters for CallBrace (strictly local, in-memory)."""

from __future__ import annotations

import threading
import time
from collections import Counter
from typing import Any


class RepairStats:
    """Tracks requests, repairs by rule, retries, and per-model outcomes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.started_at = time.time()
        self.total_requests = 0
        self.tool_requests = 0
        self.clean_passes = 0
        self.repaired_requests = 0
        self.retried_requests = 0
        self.retry_recoveries = 0
        self.upstream_errors = 0
        self.rules_applied: Counter[str] = Counter()
        self.by_model: dict[str, Counter[str]] = {}

    def record(
        self,
        *,
        model: str,
        has_tools: bool,
        rules: list[str],
        retried: bool = False,
        retry_succeeded: bool = False,
        upstream_error: bool = False,
    ) -> None:
        with self._lock:
            self.total_requests += 1
            if has_tools:
                self.tool_requests += 1
            model_bucket = self.by_model.setdefault(model or "unknown", Counter())
            model_bucket["requests"] += 1

            if upstream_error:
                self.upstream_errors += 1
                model_bucket["upstream_errors"] += 1
                return

            if retried:
                self.retried_requests += 1
                model_bucket["retried"] += 1
                if retry_succeeded:
                    self.retry_recoveries += 1
                    model_bucket["retry_recoveries"] += 1

            if rules:
                self.repaired_requests += 1
                model_bucket["repaired"] += 1
                for rule in rules:
                    self.rules_applied[rule] += 1
            else:
                self.clean_passes += 1
                model_bucket["clean"] += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "uptime_seconds": round(time.time() - self.started_at, 1),
                "total_requests": self.total_requests,
                "tool_requests": self.tool_requests,
                "clean_passes": self.clean_passes,
                "repaired_requests": self.repaired_requests,
                "retried_requests": self.retried_requests,
                "retry_recoveries": self.retry_recoveries,
                "upstream_errors": self.upstream_errors,
                "rules_applied": dict(self.rules_applied.most_common()),
                "by_model": {k: dict(v) for k, v in self.by_model.items()},
            }
