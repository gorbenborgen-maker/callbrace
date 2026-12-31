"""Runtime configuration, callbrace.toml loader, hot-reload, and multi-backend model router."""

from __future__ import annotations

from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]


def normalize_base_url(url: str) -> str:
    cleaned = url.rstrip("/")
    if cleaned.endswith("/v1"):
        cleaned = cleaned[:-3]
    return cleaned


@dataclass
class BackendTarget:
    """A named upstream OpenAI-compatible backend (e.g. ollama, lmstudio, llamacpp)."""

    name: str
    url: str
    api_key: str | None = None
    timeout: float | None = None
    strip_prefix: bool = True

    @property
    def normalized_url(self) -> str:
        return normalize_base_url(self.url)


@dataclass
class ModelOverride:
    """Per-model routing and repair overrides matched by exact name or glob pattern."""

    pattern: str
    backend: str | None = None
    prompt_tools: bool | None = None
    max_retries: int | None = None
    timeout: float | None = None
    unstream_tools: bool | None = None
    smart_stream: bool | None = None
    compact_tools: bool | None = None
    strip_strict_schema: bool | None = None
    loop_guard_max: int | None = None


@dataclass
class ResolvedRoute:
    """Effective routing and repair settings resolved for a single request model."""

    backend_name: str
    upstream_url: str
    upstream_model: str
    api_key: str | None
    timeout: float
    prompt_tools_override: bool | None
    max_retries: int
    unstream_tools: bool
    smart_stream: bool = False
    compact_tools: bool = False
    strip_strict_schema: bool = True
    loop_guard_max: int = 3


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
    repair_structured_outputs: bool = True
    extract_inline_calls: bool = True
    coerce_types: bool = True
    fuzzy_tool_names: bool = True
    unstream_tools: bool = True
    smart_stream: bool = False
    compact_tools: bool = False
    strip_strict_schema: bool = True
    reasoning_cache: bool = True
    loop_guard_max: int = 3
    canonicalize_tools: bool = True
    api_key: str | None = None
    log_repairs: bool = True
    force_prompt_tools: bool = False
    trace: bool = False
    trace_history_size: int = 100
    context_warn_threshold: int = 0
    config_path: str | None = None
    backends: dict[str, BackendTarget] = field(default_factory=dict)
    model_overrides: list[ModelOverride] = field(default_factory=list)

    @property
    def normalized_upstream(self) -> str:
        return normalize_base_url(self.upstream_url)

    def _find_override(self, *candidates: str) -> ModelOverride | None:
        for ov in self.model_overrides:
            pat = ov.pattern.lower()
            for cand in candidates:
                if fnmatchcase(cand.lower(), pat):
                    return ov
        return None

    def resolve_route(self, model: str) -> ResolvedRoute:
        """Resolve which upstream backend, model ID, and per-model overrides apply."""
        raw_model = model or "unknown"
        backend_name = "default"
        upstream_url = self.normalized_upstream
        upstream_model = raw_model
        api_key = self.api_key
        timeout = self.timeout

        # 1. Explicit "<backend>/<model>" prefix match
        if "/" in raw_model and self.backends:
            prefix, rest = raw_model.split("/", 1)
            if prefix in self.backends and rest:
                target = self.backends[prefix]
                backend_name = target.name
                upstream_url = target.normalized_url
                upstream_model = rest if target.strip_prefix else raw_model
                api_key = target.api_key if target.api_key is not None else self.api_key
                timeout = target.timeout if target.timeout is not None else self.timeout

        # 2. Match per-model override rules (checking both full and stripped model names)
        ov = self._find_override(raw_model, upstream_model)
        prompt_tools_override: bool | None = True if self.force_prompt_tools else None
        max_retries = self.max_retries
        unstream_tools = self.unstream_tools
        smart_stream = self.smart_stream
        compact_tools = self.compact_tools
        strip_strict_schema = self.strip_strict_schema
        loop_guard_max = self.loop_guard_max

        if ov is not None:
            if ov.backend and backend_name == "default" and ov.backend in self.backends:
                target = self.backends[ov.backend]
                backend_name = target.name
                upstream_url = target.normalized_url
                api_key = target.api_key if target.api_key is not None else self.api_key
                timeout = target.timeout if target.timeout is not None else self.timeout
            if ov.prompt_tools is not None:
                prompt_tools_override = ov.prompt_tools
            if ov.max_retries is not None:
                max_retries = ov.max_retries
            if ov.timeout is not None:
                timeout = ov.timeout
            if ov.unstream_tools is not None:
                unstream_tools = ov.unstream_tools
            if ov.smart_stream is not None:
                smart_stream = ov.smart_stream
            if ov.compact_tools is not None:
                compact_tools = ov.compact_tools
            if ov.strip_strict_schema is not None:
                strip_strict_schema = ov.strip_strict_schema
            if ov.loop_guard_max is not None:
                loop_guard_max = ov.loop_guard_max

        return ResolvedRoute(
            backend_name=backend_name,
            upstream_url=upstream_url,
            upstream_model=upstream_model,
            api_key=api_key,
            timeout=timeout,
            prompt_tools_override=prompt_tools_override,
            max_retries=max_retries,
            unstream_tools=unstream_tools,
            smart_stream=smart_stream,
            compact_tools=compact_tools,
            strip_strict_schema=strip_strict_schema,
            loop_guard_max=loop_guard_max,
        )

    def apply_hot_reload(self, updated: ProxyConfig) -> None:
        """Apply hot-reloaded fields from a newly parsed TOML config without changing bind host/port."""
        self.upstream_url = updated.upstream_url
        self.timeout = updated.timeout
        self.api_key = updated.api_key
        self.max_retries = updated.max_retries
        self.sanitize_schemas = updated.sanitize_schemas
        self.normalize_requests = updated.normalize_requests
        self.repair_responses = updated.repair_responses
        self.repair_structured_outputs = updated.repair_structured_outputs
        self.extract_inline_calls = updated.extract_inline_calls
        self.coerce_types = updated.coerce_types
        self.fuzzy_tool_names = updated.fuzzy_tool_names
        self.unstream_tools = updated.unstream_tools
        self.smart_stream = updated.smart_stream
        self.compact_tools = updated.compact_tools
        self.strip_strict_schema = updated.strip_strict_schema
        self.reasoning_cache = updated.reasoning_cache
        self.loop_guard_max = updated.loop_guard_max
        self.canonicalize_tools = updated.canonicalize_tools
        self.force_prompt_tools = updated.force_prompt_tools
        self.log_repairs = updated.log_repairs
        self.context_warn_threshold = updated.context_warn_threshold
        self.backends = updated.backends
        self.model_overrides = updated.model_overrides


def load_config_from_toml(path: str | Path) -> ProxyConfig:
    """Load ProxyConfig, multi-backend targets, and model overrides from a TOML file."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    data: dict[str, Any] = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    server = data.get("server") or {}
    repairs = data.get("repairs") or {}

    backends: dict[str, BackendTarget] = {}
    raw_backends = data.get("backends") or {}
    if isinstance(raw_backends, dict):
        for name, entry in raw_backends.items():
            if isinstance(entry, str):
                backends[name] = BackendTarget(name=name, url=entry)
            elif isinstance(entry, dict) and entry.get("url"):
                backends[name] = BackendTarget(
                    name=name,
                    url=str(entry["url"]),
                    api_key=str(entry["api_key"]) if entry.get("api_key") else None,
                    timeout=float(entry["timeout"]) if entry.get("timeout") is not None else None,
                    strip_prefix=bool(entry.get("strip_prefix", True)),
                )

    overrides: list[ModelOverride] = []
    raw_models = data.get("models") or {}
    if isinstance(raw_models, dict):
        for pattern, entry in raw_models.items():
            if not isinstance(entry, dict):
                continue
            overrides.append(
                ModelOverride(
                    pattern=str(pattern),
                    backend=str(entry["backend"]) if entry.get("backend") else None,
                    prompt_tools=bool(entry["prompt_tools"]) if "prompt_tools" in entry else None,
                    max_retries=int(entry["max_retries"]) if "max_retries" in entry else None,
                    timeout=float(entry["timeout"]) if "timeout" in entry else None,
                    unstream_tools=bool(entry["unstream_tools"]) if "unstream_tools" in entry else None,
                    smart_stream=bool(entry["smart_stream"]) if "smart_stream" in entry else None,
                    compact_tools=bool(entry["compact_tools"]) if "compact_tools" in entry else None,
                    strip_strict_schema=bool(entry["strip_strict_schema"]) if "strip_strict_schema" in entry else None,
                    loop_guard_max=int(entry["loop_guard_max"]) if "loop_guard_max" in entry else None,
                )
            )

    default_upstream = str(
        server.get("upstream")
        or data.get("upstream")
        or (next(iter(backends.values())).url if backends else "http://127.0.0.1:11434")
    )

    return ProxyConfig(
        upstream_url=default_upstream,
        host=str(server.get("host", "127.0.0.1")),
        port=int(server.get("port", 8787)),
        timeout=float(server.get("timeout", 300.0)),
        api_key=str(server["api_key"]) if server.get("api_key") else None,
        max_retries=int(repairs.get("max_retries", server.get("max_retries", 1))),
        sanitize_schemas=bool(repairs.get("sanitize_schemas", True)),
        normalize_requests=bool(repairs.get("normalize_requests", True)),
        repair_responses=bool(repairs.get("repair_responses", True)),
        repair_structured_outputs=bool(repairs.get("repair_structured_outputs", True)),
        extract_inline_calls=bool(repairs.get("extract_inline_calls", True)),
        coerce_types=bool(repairs.get("coerce_types", True)),
        fuzzy_tool_names=bool(repairs.get("fuzzy_tool_names", True)),
        unstream_tools=bool(repairs.get("unstream_tools", True)),
        smart_stream=bool(repairs.get("smart_stream", False)),
        compact_tools=bool(repairs.get("compact_tools", False)),
        strip_strict_schema=bool(repairs.get("strip_strict_schema", True)),
        reasoning_cache=bool(repairs.get("reasoning_cache", True)),
        loop_guard_max=int(repairs.get("loop_guard_max", 3)),
        canonicalize_tools=bool(repairs.get("canonicalize_tools", True)),
        force_prompt_tools=bool(repairs.get("force_prompt_tools", False)),
        log_repairs=bool(server.get("log_repairs", True)),
        trace=bool(server.get("trace", False)),
        trace_history_size=int(server.get("trace_history_size", 100)),
        context_warn_threshold=int(server.get("context_warn_threshold", 0)),
        config_path=str(cfg_path.resolve()),
        backends=backends,
        model_overrides=overrides,
    )


def generate_detected_config_toml(probes: list[dict[str, Any]]) -> str:
    """Build a ready-to-use callbrace.toml from live backend probe results."""
    online = [p for p in probes if p.get("online")]
    default_url = str(online[0]["url"]) if online else "http://127.0.0.1:11434"

    lines = [
        "# CallBrace v2.2 configuration (auto-detected via `callbrace init-config --detect`)",
        "# Start with: callbrace serve --config callbrace.toml --trace",
        "# Changes to this file are hot-reloaded automatically while CallBrace is running.",
        "",
        "[server]",
        'host = "127.0.0.1"',
        "port = 8787",
        f'upstream = "{default_url}"',
        "timeout = 300.0",
        "trace = false",
        "trace_history_size = 100",
        "",
        "[repairs]",
        "max_retries = 1",
        "sanitize_schemas = true",
        "normalize_requests = true",
        "repair_responses = true",
        "repair_structured_outputs = true",
        "extract_inline_calls = true",
        "coerce_types = true",
        "fuzzy_tool_names = true",
        "unstream_tools = true",
        "smart_stream = true",
        "compact_tools = false",
        "strip_strict_schema = true",
        "reasoning_cache = true",
        "loop_guard_max = 3",
        "canonicalize_tools = true",
        "force_prompt_tools = false",
        "",
        '# Named backends: call with "<backend>/<model>", e.g. "ollama/gemma3:12b"',
    ]

    for p in probes:
        name = str(p["name"])
        url = str(p["url"])
        if p.get("online"):
            models = p.get("models") or []
            lines.append(f"[backends.{name}]  # ONLINE ({len(models)} model(s))")
            lines.append(f'url = "{url}"')
        else:
            lines.append(f"# [backends.{name}]  # OFFLINE at detection time")
            lines.append(f'# url = "{url}"')
        lines.append("")

    lines.extend(
        [
            "# Optional per-model overrides (glob patterns supported)",
            '[models."deepseek-r1*"]',
            "prompt_tools = true",
            "max_retries = 1",
            "",
        ]
    )
    return "\n".join(lines)


EXAMPLE_CONFIG_TOML = """# CallBrace v2.2 configuration (multi-backend router + per-model overrides)
# Start with: callbrace serve --config callbrace.toml --trace
# Changes to this file are hot-reloaded automatically while CallBrace is running.

[server]
host = "127.0.0.1"
port = 8787
upstream = "http://127.0.0.1:11434"   # default fallback backend (Ollama)
timeout = 300.0
trace = false
trace_history_size = 100

[repairs]
max_retries = 1
sanitize_schemas = true
normalize_requests = true
repair_responses = true
repair_structured_outputs = true
extract_inline_calls = true
coerce_types = true
fuzzy_tool_names = true
unstream_tools = true
smart_stream = true
compact_tools = false                 # set true to compress verbose MCP tool descriptions (-30-60% prompt tokens)
strip_strict_schema = true            # strip `strict: true` for LM Studio / Ollama / Qwen compatibility
reasoning_cache = true                # re-inject stripped reasoning_content across tool-call turns
loop_guard_max = 3                    # stop identical consecutive tool-call loops (0 to disable)
canonicalize_tools = true             # deterministic key sorting for KV prefix-cache stability
force_prompt_tools = false

# Named backends: call with "<backend>/<model>", e.g. "lmstudio/gemma-3-12b-it"
[backends.ollama]
url = "http://127.0.0.1:11434"

[backends.llamacpp]
url = "http://127.0.0.1:8080"

[backends.lmstudio]
url = "http://127.0.0.1:1234"

# Optional per-model overrides (glob patterns supported)
[models."gemma-3-*"]
backend = "lmstudio"
prompt_tools = true

[models."deepseek-r1*"]
prompt_tools = true
max_retries = 1
"""
