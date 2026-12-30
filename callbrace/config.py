"""Runtime configuration for CallBrace proxy."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ProxyConfig:
    """Configuration for the local OpenAI-compatible repair proxy."""

    upstream_url: str = "http://127.0.0.1:11434"
    host: str = "127.0.0.1"
    port: int = 8787
    timeout: float = 300.0
    max_retries: int = 1
    sanitize_schemas: bool = True
    normalize_requests: bool = True
    repair_responses: bool = True
    extract_inline_calls: bool = True
    coerce_types: bool = True
    fuzzy_tool_names: bool = True
    unstream_tools: bool = True
    api_key: str | None = None
    log_repairs: bool = True

    @property
    def normalized_upstream(self) -> str:
        url = self.upstream_url.rstrip("/")
        if url.endswith("/v1"):
            url = url[:-3]
        return url
