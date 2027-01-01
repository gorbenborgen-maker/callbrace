"""Thread-safe runtime telemetry counters for CallBrace (strictly local, in-memory)."""

from __future__ import annotations

import threading
import time
from collections import Counter
from typing import Any


class RepairStats:
    """Tracks requests, repairs by rule, retries, fallbacks, live TPS, and estimated cloud savings."""

    def __init__(
        self,
        *,
        cloud_cost_input_per_1m: float = 3.0,
        cloud_cost_output_per_1m: float = 15.0,
    ) -> None:
        self._lock = threading.Lock()
        self.started_at = time.time()
        self.total_requests = 0
        self.tool_requests = 0
        self.clean_passes = 0
        self.repaired_requests = 0
        self.retried_requests = 0
        self.retry_recoveries = 0
        self.fallback_recoveries = 0
        self.upstream_errors = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.local_prompt_tokens = 0
        self.local_completion_tokens = 0
        self.total_generation_seconds = 0.0
        self.last_tps = 0.0
        self.cloud_cost_input_per_1m = max(0.0, float(cloud_cost_input_per_1m))
        self.cloud_cost_output_per_1m = max(0.0, float(cloud_cost_output_per_1m))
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
        fallback_recovered: bool = False,
        upstream_error: bool = False,
        prompt_tokens: int | None = 0,
        completion_tokens: int | None = 0,
        latency_seconds: float = 0.0,
        is_cloud: bool = False,
    ) -> None:
        with self._lock:
            self.total_requests += 1
            if has_tools:
                self.tool_requests += 1
            model_bucket = self.by_model.setdefault(model or "unknown", Counter())
            model_bucket["requests"] += 1

            if prompt_tokens is not None and prompt_tokens > 0:
                pt = int(prompt_tokens)
                self.total_prompt_tokens += pt
                if not is_cloud:
                    self.local_prompt_tokens += pt
            if completion_tokens is not None and completion_tokens > 0:
                ct = int(completion_tokens)
                self.total_completion_tokens += ct
                if not is_cloud:
                    self.local_completion_tokens += ct
                if latency_seconds and latency_seconds >= 0.05:
                    self.total_generation_seconds += float(latency_seconds)
                    self.last_tps = round(ct / latency_seconds, 1)

            if upstream_error:
                self.upstream_errors += 1
                model_bucket["upstream_errors"] += 1
                return

            if fallback_recovered:
                self.fallback_recoveries += 1
                model_bucket["fallback_recoveries"] += 1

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
            avg_tps = (
                round(self.total_completion_tokens / self.total_generation_seconds, 1)
                if self.total_generation_seconds >= 0.05
                else 0.0
            )
            usd_saved = round(
                (self.local_prompt_tokens / 1_000_000.0) * self.cloud_cost_input_per_1m
                + (self.local_completion_tokens / 1_000_000.0) * self.cloud_cost_output_per_1m,
                4,
            )
            return {
                "uptime_seconds": round(time.time() - self.started_at, 1),
                "total_requests": self.total_requests,
                "tool_requests": self.tool_requests,
                "clean_passes": self.clean_passes,
                "repaired_requests": self.repaired_requests,
                "retried_requests": self.retried_requests,
                "retry_recoveries": self.retry_recoveries,
                "fallback_recoveries": self.fallback_recoveries,
                "upstream_errors": self.upstream_errors,
                "total_prompt_tokens": self.total_prompt_tokens,
                "total_completion_tokens": self.total_completion_tokens,
                "last_tps": self.last_tps,
                "avg_tps": avg_tps,
                "estimated_cloud_usd_saved": usd_saved,
                "rules_applied": dict(self.rules_applied.most_common()),
                "by_model": {k: dict(v) for k, v in self.by_model.items()},
            }
