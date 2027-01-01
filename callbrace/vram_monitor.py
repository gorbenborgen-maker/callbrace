"""Ollama `/api/ps` VRAM, CPU-offload, and low-context-window monitor."""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from typing import Any

import httpx

from .traces import redact_secrets

_BYTES_PER_GB = 1024.0 ** 3


def parse_ollama_ps(
    data: Any,
    *,
    low_context_threshold: int = 4096,
) -> dict[str, Any]:
    """Parse an Ollama `/api/ps` JSON response into VRAM, CPU-offload, and context diagnostics."""
    if not isinstance(data, dict):
        return {
            "available": False,
            "models": [],
            "total_size_bytes": 0,
            "total_vram_bytes": 0,
            "total_cpu_offload_bytes": 0,
            "total_size_gb": 0.0,
            "total_vram_gb": 0.0,
            "total_cpu_offload_gb": 0.0,
            "any_cpu_offload": False,
            "any_low_context": False,
            "warnings": [],
            "error": "Unexpected /api/ps payload format",
        }

    raw_models = data.get("models")
    if not isinstance(raw_models, list):
        raw_models = []

    models_out: list[dict[str, Any]] = []
    warnings: list[str] = []
    total_size = 0
    total_vram = 0
    total_offload = 0
    any_offload = False
    any_low_ctx = False

    for item in raw_models:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or item.get("model") or "unknown")
        raw_size = item.get("size")
        if isinstance(raw_size, bool):
            size_bytes = 0
        else:
            try:
                size_bytes = max(0, int(raw_size or 0))
            except (TypeError, ValueError, OverflowError):
                size_bytes = 0
        raw_vram = item.get("size_vram")
        if isinstance(raw_vram, bool):
            size_vram_bytes = 0
        else:
            try:
                size_vram_bytes = max(0, int(raw_vram or 0))
            except (TypeError, ValueError, OverflowError):
                size_vram_bytes = 0

        offload_bytes = max(0, size_bytes - size_vram_bytes)
        offload_pct = round((offload_bytes / size_bytes) * 100.0, 1) if size_bytes > 0 else 0.0
        vram_pct = round((min(size_vram_bytes, size_bytes) / size_bytes) * 100.0, 1) if size_bytes > 0 else 0.0

        ctx_len: int | None = None
        raw_ctx = item.get("context_length")
        if isinstance(raw_ctx, int) and not isinstance(raw_ctx, bool) and raw_ctx > 0:
            ctx_len = raw_ctx

        details = item.get("details") if isinstance(item.get("details"), dict) else {}
        model_warnings: list[str] = []
        if offload_bytes > 0 and offload_pct >= 1.0:
            any_offload = True
            w = (
                f"{name}: CPU offload detected ({offload_pct:.1f}% / "
                f"{offload_bytes / _BYTES_PER_GB:.2f} GB in system RAM) — inference will be slow."
            )
            model_warnings.append(w)
            warnings.append(w)

        if ctx_len is not None and ctx_len <= low_context_threshold:
            any_low_ctx = True
            w = (
                f"{name}: loaded with {ctx_len} context window (<= {low_context_threshold}) — "
                "risk of silent MCP tool-schema truncation. Set OLLAMA_CONTEXT_LENGTH=32768 or num_ctx."
            )
            model_warnings.append(w)
            warnings.append(w)

        total_size += size_bytes
        clamped_vram = min(size_vram_bytes, size_bytes) if size_bytes > 0 else size_vram_bytes
        total_vram += clamped_vram
        total_offload += offload_bytes

        models_out.append(
            {
                "name": name,
                "size_bytes": size_bytes,
                "size_vram_bytes": clamped_vram,
                "cpu_offload_bytes": offload_bytes,
                "size_gb": round(size_bytes / _BYTES_PER_GB, 2),
                "size_vram_gb": round(clamped_vram / _BYTES_PER_GB, 2),
                "cpu_offload_gb": round(offload_bytes / _BYTES_PER_GB, 2),
                "vram_pct": vram_pct,
                "cpu_offload_pct": offload_pct,
                "context_length": ctx_len,
                "expires_at": item.get("expires_at"),
                "parameter_size": details.get("parameter_size"),
                "quantization_level": details.get("quantization_level"),
                "warnings": model_warnings,
            }
        )

    return {
        "available": True,
        "models": models_out,
        "total_size_bytes": total_size,
        "total_vram_bytes": total_vram,
        "total_cpu_offload_bytes": total_offload,
        "total_size_gb": round(total_size / _BYTES_PER_GB, 2),
        "total_vram_gb": round(total_vram / _BYTES_PER_GB, 2),
        "total_cpu_offload_gb": round(total_offload / _BYTES_PER_GB, 2),
        "any_cpu_offload": any_offload,
        "any_low_context": any_low_ctx,
        "warnings": warnings,
        "error": None,
    }


class OllamaVRAMMonitor:
    """Short-TTL async poller for Ollama `/api/ps` VRAM and context diagnostics."""

    def __init__(self, *, ttl_seconds: float = 5.0, low_context_threshold: int = 4096, max_cache_entries: int = 64) -> None:
        self._ttl_seconds = max(0.5, float(ttl_seconds))
        self._low_context_threshold = max(512, int(low_context_threshold))
        self._max_cache_entries = max(1, int(max_cache_entries))
        self._cache: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()
        self._locks: OrderedDict[str, asyncio.Lock] = OrderedDict()

    def _get_lock(self, backend_key: str) -> asyncio.Lock:
        lock = self._locks.get(backend_key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[backend_key] = lock
            if len(self._locks) > self._max_cache_entries:
                for k, existing in list(self._locks.items()):
                    if len(self._locks) <= self._max_cache_entries:
                        break
                    if k != backend_key and not existing.locked():
                        self._locks.pop(k, None)
        else:
            self._locks.move_to_end(backend_key)
        return lock

    def _entry_ttl(self, cached: dict[str, Any]) -> float:
        if not cached.get("available"):
            return min(1.5, self._ttl_seconds)
        return self._ttl_seconds

    async def poll(
        self,
        client: httpx.AsyncClient,
        backend_key: str,
        *,
        force: bool = False,
    ) -> dict[str, Any]:
        now = time.monotonic()
        if not force and backend_key in self._cache:
            ts, cached = self._cache[backend_key]
            if (now - ts) < self._entry_ttl(cached):
                self._cache.move_to_end(backend_key)
                return cached

        async with self._get_lock(backend_key):
            now = time.monotonic()
            if not force and backend_key in self._cache:
                ts, cached = self._cache[backend_key]
                if (now - ts) < self._entry_ttl(cached):
                    self._cache.move_to_end(backend_key)
                    return cached
            return await self._poll_uncached(client, backend_key)

    async def _poll_uncached(
        self,
        client: httpx.AsyncClient,
        backend_key: str,
    ) -> dict[str, Any]:

        try:
            resp = await client.get("/api/ps", timeout=2.5)
            if resp.status_code != 200:
                result = {
                    "available": False,
                    "backend": backend_key,
                    "models": [],
                    "total_size_bytes": 0,
                    "total_vram_bytes": 0,
                    "total_cpu_offload_bytes": 0,
                    "total_size_gb": 0.0,
                    "total_vram_gb": 0.0,
                    "total_cpu_offload_gb": 0.0,
                    "any_cpu_offload": False,
                    "any_low_context": False,
                    "warnings": [],
                    "error": f"HTTP {resp.status_code}",
                }
            else:
                payload = resp.json()
                result = parse_ollama_ps(
                    payload,
                    low_context_threshold=self._low_context_threshold,
                )
                result["backend"] = backend_key
        except (httpx.HTTPError, ValueError, TypeError, OSError) as exc:
            result = {
                "available": False,
                "backend": backend_key,
                "models": [],
                "total_size_bytes": 0,
                "total_vram_bytes": 0,
                "total_cpu_offload_bytes": 0,
                "total_size_gb": 0.0,
                "total_vram_gb": 0.0,
                "total_cpu_offload_gb": 0.0,
                "any_cpu_offload": False,
                "any_low_context": False,
                "warnings": [],
                "error": redact_secrets(str(exc)),
            }

        self._cache[backend_key] = (time.monotonic(), result)
        self._cache.move_to_end(backend_key)
        while len(self._cache) > self._max_cache_entries:
            self._cache.popitem(last=False)
        return result
