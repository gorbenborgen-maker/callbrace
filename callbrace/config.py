"""Runtime configuration, callbrace.toml loader, hot-reload, presets, and multi-backend model router."""

from __future__ import annotations

import copy

from dataclasses import dataclass, field
from fnmatch import fnmatchcase
import ipaddress
import math
import os
from pathlib import Path
import socket
from typing import Any
from urllib.parse import urlparse

from .backend_compat import detect_backend_profile
from .policy_firewall import PolicyConfig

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
    """A named upstream OpenAI-compatible backend (e.g. ollama, lmstudio, llamacpp, vllm, cloud)."""

    name: str
    url: str
    api_key: str | None = field(default=None, repr=False)
    timeout: float | None = None
    strip_prefix: bool = True
    profile: str = "auto"

    @property
    def normalized_url(self) -> str:
        return normalize_base_url(self.url)


@dataclass
class ModelOverride:
    """Per-model routing and repair overrides matched by exact name or glob pattern."""

    pattern: str
    backend: str | None = None
    target_model: str | None = None
    prompt_tools: bool | None = None
    max_retries: int | None = None
    timeout: float | None = None
    unstream_tools: bool | None = None
    smart_stream: bool | None = None
    compact_tools: bool | None = None
    strip_strict_schema: bool | None = None
    loop_guard_max: int | None = None
    num_ctx: int | None = None
    keep_alive: str | None = None
    max_tool_result_chars: int | None = None
    max_tools: int | None = None
    fallback: list[str] | None = None


    def __post_init__(self) -> None:
        if self.timeout is not None and (
            isinstance(self.timeout, bool)
            or not isinstance(self.timeout, (int, float))
            or not math.isfinite(self.timeout)
            or self.timeout <= 0
        ):
            raise ValueError(f'ModelOverride timeout must be finite and > 0, got {self.timeout!r}')
        for _fld_name in ("max_retries", "loop_guard_max", "num_ctx", "max_tool_result_chars", "max_tools"):
            _val = getattr(self, _fld_name)
            if _val is not None and (isinstance(_val, bool) or not isinstance(_val, int) or _val < 0):
                raise ValueError(f"ModelOverride {_fld_name} must be an integer >= 0, got {_val!r}")


@dataclass
class ResolvedRoute:
    """Effective routing and repair settings resolved for a single request model."""

    backend_name: str
    upstream_url: str
    upstream_model: str
    api_key: str | None = field(repr=False)
    timeout: float
    prompt_tools_override: bool | None
    max_retries: int
    unstream_tools: bool
    max_retries_explicit: bool = False
    smart_stream: bool = False
    compact_tools: bool = False
    strip_strict_schema: bool = True
    loop_guard_max: int = 5
    backend_profile: str = "generic"
    num_ctx: int = 0
    keep_alive: str | None = None
    max_tool_result_chars: int = 0
    max_tools: int = 0
    fallback: list[str] = field(default_factory=list)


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
    extract_bare_json: bool = False
    fallback_on_tool_turns: bool = False
    auto_prompt_tools_by_name: bool = False
    coerce_types: bool = True
    fuzzy_tool_names: bool = False
    unstream_tools: bool = True
    smart_stream: bool = False
    compact_tools: bool = False
    strip_strict_schema: bool = True
    reasoning_cache: bool = True
    loop_guard_max: int = 5
    canonicalize_tools: bool = True
    api_key: str | None = field(default=None, repr=False)
    log_repairs: bool = True
    force_prompt_tools: bool = False
    trace: bool = False
    trace_history_size: int = 100
    context_warn_threshold: int = 0
    config_path: str | None = None
    backend_profile: str = "auto"
    num_ctx: int = 0
    keep_alive: str | None = None
    max_tool_result_chars: int = 0
    max_tools: int = 0
    fallback: list[str] = field(default_factory=list)
    responses_db_path: str | None = None
    cloud_cost_input_per_1m: float = 3.0
    cloud_cost_output_per_1m: float = 15.0
    control_plane_token: str | None = field(default=None, repr=False)
    allowed_hosts: list[str] = field(default_factory=list)
    max_request_body_bytes: int = 16 * 1024 * 1024
    forward_client_auth: bool = False
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    _cli_policy_overrides: dict[str, Any] = field(default_factory=dict, repr=False)
    _cli_overrides: dict[str, Any] = field(default_factory=dict, repr=False)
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
        explicit_profile = self.backend_profile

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
                explicit_profile = target.profile

        # 2. Match per-model override rules (checking both full and stripped model names)
        ov = self._find_override(raw_model, upstream_model)
        prompt_tools_override: bool | None = True if self.force_prompt_tools else None
        max_retries = self.max_retries
        max_retries_explicit = False
        unstream_tools = self.unstream_tools
        smart_stream = self.smart_stream
        compact_tools = self.compact_tools
        strip_strict_schema = self.strip_strict_schema
        loop_guard_max = self.loop_guard_max
        num_ctx = self.num_ctx
        keep_alive = self.keep_alive
        max_tool_result_chars = self.max_tool_result_chars
        max_tools = self.max_tools
        fallback = list(self.fallback)

        if ov is not None:
            if ov.backend and backend_name == "default" and ov.backend in self.backends:
                target = self.backends[ov.backend]
                backend_name = target.name
                upstream_url = target.normalized_url
                api_key = target.api_key if target.api_key is not None else self.api_key
                timeout = target.timeout if target.timeout is not None else self.timeout
                explicit_profile = target.profile
            if ov.target_model:
                tm = ov.target_model
                if "/" in tm and self.backends:
                    p, r = tm.split("/", 1)
                    if p in self.backends and r:
                        target = self.backends[p]
                        backend_name = target.name
                        upstream_url = target.normalized_url
                        upstream_model = r if target.strip_prefix else tm
                        api_key = target.api_key if target.api_key is not None else self.api_key
                        timeout = target.timeout if target.timeout is not None else self.timeout
                        explicit_profile = target.profile
                    else:
                        upstream_model = tm
                else:
                    upstream_model = tm
            if ov.prompt_tools is not None:
                prompt_tools_override = ov.prompt_tools
            if ov.max_retries is not None:
                max_retries = ov.max_retries
                max_retries_explicit = True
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
            if ov.num_ctx is not None:
                num_ctx = ov.num_ctx
            if ov.keep_alive is not None:
                keep_alive = ov.keep_alive
            if ov.max_tool_result_chars is not None:
                max_tool_result_chars = ov.max_tool_result_chars
            if ov.max_tools is not None:
                max_tools = ov.max_tools
            if ov.fallback is not None:
                fallback = list(ov.fallback)

        resolved_profile = detect_backend_profile(backend_name, upstream_url, explicit_profile)

        return ResolvedRoute(
            backend_name=backend_name,
            upstream_url=upstream_url,
            upstream_model=upstream_model,
            api_key=api_key,
            timeout=timeout,
            prompt_tools_override=prompt_tools_override,
            max_retries=max_retries,
            max_retries_explicit=max_retries_explicit,
            unstream_tools=unstream_tools,
            smart_stream=smart_stream,
            compact_tools=compact_tools,
            strip_strict_schema=strip_strict_schema,
            loop_guard_max=loop_guard_max,
            backend_profile=resolved_profile,
            num_ctx=num_ctx,
            keep_alive=keep_alive,
            max_tool_result_chars=max_tool_result_chars,
            max_tools=max_tools,
            fallback=fallback,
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
        self.extract_bare_json = updated.extract_bare_json
        self.fallback_on_tool_turns = updated.fallback_on_tool_turns
        self.auto_prompt_tools_by_name = updated.auto_prompt_tools_by_name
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
        self.trace = updated.trace
        self.context_warn_threshold = updated.context_warn_threshold
        self.backend_profile = updated.backend_profile
        self.num_ctx = updated.num_ctx
        self.keep_alive = updated.keep_alive
        self.max_tool_result_chars = updated.max_tool_result_chars
        self.max_tools = updated.max_tools
        self.fallback = list(updated.fallback)
        # Security: do NOT dynamically change responses_db_path on hot-reload
        self.cloud_cost_input_per_1m = updated.cloud_cost_input_per_1m
        self.cloud_cost_output_per_1m = updated.cloud_cost_output_per_1m
        self.allowed_hosts = list(updated.allowed_hosts)
        self.max_request_body_bytes = updated.max_request_body_bytes
        self.forward_client_auth = updated.forward_client_auth
        merged_policy = copy.deepcopy(updated.policy)
        for k, v in self._cli_policy_overrides.items():
            if k in ("deny_tools", "allow_tools"):
                merged_list = list(getattr(merged_policy, k, []))
                for item in v:
                    if item not in merged_list:
                        merged_list.append(item)
                setattr(merged_policy, k, merged_list)
            else:
                setattr(merged_policy, k, v)
        self.policy = merged_policy
        self.backends = updated.backends
        self.model_overrides = updated.model_overrides
        for attr, val in self._cli_overrides.items():
            setattr(self, attr, copy.deepcopy(val))


_BLOCKED_METADATA_HOSTS = frozenset({
    "metadata.google.internal",
    "metadata.goog",
    "169.254.169.254",
    "100.100.100.200",
    "fd00:ec2::254",
})


_NAT64_WELL_KNOWN_NET = ipaddress.IPv6Network("64:ff9b::/96")
_CGNAT_NET = ipaddress.IPv4Network("100.64.0.0/10")


def _is_blocked_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    candidates: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = [ip]
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            candidates.append(ip.ipv4_mapped)
        if ip.sixtofour is not None:
            candidates.append(ip.sixtofour)
        if ip.teredo is not None:
            candidates.extend(ip.teredo)
        if ip in _NAT64_WELL_KNOWN_NET:
            candidates.append(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
    for cand in candidates:
        if (
            str(cand) in _BLOCKED_METADATA_HOSTS
            or (isinstance(cand, ipaddress.IPv4Address) and cand in _CGNAT_NET)
            or cand.is_link_local
            or cand.is_multicast
            or cand.is_unspecified
            or cand.is_reserved
        ):
            return True
    return False


def _validate_url(url: str, label: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc or not parsed.hostname:
        raise ValueError(f"Invalid {label} URL {url!r}: expected http:// or https:// with host")
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid {label} URL {url!r}: invalid port") from exc
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"Invalid {label} URL: embedded credentials (userinfo@host) are not permitted")
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if host in _BLOCKED_METADATA_HOSTS:
        raise ValueError(f"Blocked {label} URL {url!r}: cloud metadata host is not permitted")

    # 1. Check canonical IPv4/IPv6 (including IPv4-mapped IPv6 like ::ffff:169.254.169.254)
    parsed_ip: ipaddress.IPv4Address | ipaddress.IPv6Address | None = None
    try:
        parsed_ip = ipaddress.ip_address(host)
    except ValueError:
        # 2. Catch non-canonical IPv4 forms (decimal, octal, hex, short-form like 169.254.43518)
        try:
            packed = socket.inet_aton(host)
            parsed_ip = ipaddress.IPv4Address(packed)
        except OSError:
            parsed_ip = None

    if parsed_ip is not None:
        if _is_blocked_ip(parsed_ip):
            raise ValueError(f"Blocked {label} URL {url!r}: metadata/link-local/multicast IP is not permitted")
        return url

    # 3. Best-effort DNS resolution check so hostnames resolving to metadata/link-local IPs are blocked
    if host and host != "localhost":
        try:
            infos = socket.getaddrinfo(host, None)
            for info in infos:
                addr = info[4][0].split("%", 1)[0]
                try:
                    resolved_ip = ipaddress.ip_address(addr)
                except ValueError:
                    continue
                if _is_blocked_ip(resolved_ip):
                    raise ValueError(
                        f"Blocked {label} URL {url!r}: hostname resolves to blocked IP {resolved_ip}"
                    )
        except OSError:
            pass
    return url


def _validate_positive_finite(val: float, label: str) -> float:
    if not math.isfinite(val) or val <= 0:
        raise ValueError(f"Invalid {label}={val!r}: must be a finite number > 0")
    return val


def _validate_nonneg_finite(val: float, label: str) -> float:
    if not math.isfinite(val) or val < 0:
        raise ValueError(f"Invalid {label}={val!r}: must be a finite number >= 0")
    return val


def _strict_bool(val: Any, label: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"Invalid {label}={val!r}: expected boolean (true/false)")
    return val


def _strict_int(val: Any, label: str, *, min_value: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Invalid {label}={val!r}: expected integer")
    if min_value is not None and val < min_value:
        raise ValueError(f"Invalid {label}={val!r}: must be >= {min_value}")
    return val


def _strict_float(val: Any, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Invalid {label}={val!r}: expected number")
    return float(val)


def _parse_str_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if isinstance(val, str) and val.strip():
        return [p.strip() for p in val.split(",") if p.strip()]
    return []


def load_config_from_toml(path: str | Path) -> ProxyConfig:
    """Load ProxyConfig, multi-backend targets, and model overrides from a TOML file."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    data: dict[str, Any] = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    _valid_profiles = {"auto", "ollama", "llamacpp", "lmstudio", "vllm", "cloud", "generic"}
    server = data.get("server")
    if server is None:
        server = {}
    elif not isinstance(server, dict):
        raise ValueError(f"Invalid [server] section: expected table, got {type(server).__name__}")
    repairs = data.get("repairs")
    if repairs is None:
        repairs = {}
    elif not isinstance(repairs, dict):
        raise ValueError(f"Invalid [repairs] section: expected table, got {type(repairs).__name__}")

    backends: dict[str, BackendTarget] = {}
    raw_backends = data.get("backends")
    if raw_backends is None:
        raw_backends = {}
    elif not isinstance(raw_backends, dict):
        raise ValueError(f"Invalid [backends] section: expected table, got {type(raw_backends).__name__}")
    for name, entry in raw_backends.items():
        if isinstance(entry, str):
            backends[name] = BackendTarget(name=name, url=_validate_url(entry.strip(), f"backends.{name}"))
        elif isinstance(entry, dict):
            if not isinstance(entry.get("url"), str) or not entry["url"].strip():
                raise ValueError(f"Invalid backends.{name}: missing required non-empty 'url' string")
            b_timeout = (
                _validate_positive_finite(_strict_float(entry["timeout"], f"backends.{name}.timeout"), f"backends.{name}.timeout")
                if entry.get("timeout") is not None
                else None
            )
            b_api_key = entry.get("api_key")
            if b_api_key is not None and not isinstance(b_api_key, str):
                raise ValueError(f"Invalid backends.{name}.api_key: expected string")
            b_profile = str(entry.get("profile", "auto")).strip().lower()
            if b_profile not in _valid_profiles:
                raise ValueError(f"Invalid backends.{name}.profile={b_profile!r}: expected one of {sorted(_valid_profiles)}")
            backends[name] = BackendTarget(
                name=name,
                url=_validate_url(entry["url"].strip(), f"backends.{name}.url"),
                api_key=b_api_key or None,
                timeout=b_timeout,
                strip_prefix=_strict_bool(entry.get("strip_prefix", True), f"backends.{name}.strip_prefix"),
                profile=b_profile,
            )
        else:
            raise ValueError(f"Invalid backends.{name}={entry!r}: expected URL string or table")

    overrides: list[ModelOverride] = []
    raw_models = data.get("models")
    if raw_models is None:
        raw_models = {}
    elif not isinstance(raw_models, dict):
        raise ValueError(f"Invalid [models] section: expected table, got {type(raw_models).__name__}")
    if isinstance(raw_models, dict):
        for pattern, entry in raw_models.items():
            if not isinstance(entry, dict):
                raise ValueError(f"Invalid [models.\"{pattern}\"] section: expected table, got {type(entry).__name__}")
            if "backend" in entry:
                if not isinstance(entry["backend"], str) or not entry["backend"].strip():
                    raise ValueError(f"Invalid models.{pattern}.backend={entry['backend']!r}: expected non-empty string")
                ov_backend_val: str | None = entry["backend"].strip()
            else:
                ov_backend_val = None
            overrides.append(
                ModelOverride(
                    pattern=str(pattern),
                    backend=ov_backend_val,
                    target_model=str(entry["target_model"]) if entry.get("target_model") else None,
                    prompt_tools=_strict_bool(entry["prompt_tools"], f"models.{pattern}.prompt_tools") if "prompt_tools" in entry else None,
                    max_retries=_strict_int(entry["max_retries"], f"models.{pattern}.max_retries", min_value=0) if "max_retries" in entry else None,
                    timeout=_validate_positive_finite(_strict_float(entry["timeout"], f"models.{pattern}.timeout"), f"models.{pattern}.timeout") if "timeout" in entry else None,
                    unstream_tools=_strict_bool(entry["unstream_tools"], f"models.{pattern}.unstream_tools") if "unstream_tools" in entry else None,
                    smart_stream=_strict_bool(entry["smart_stream"], f"models.{pattern}.smart_stream") if "smart_stream" in entry else None,
                    compact_tools=_strict_bool(entry["compact_tools"], f"models.{pattern}.compact_tools") if "compact_tools" in entry else None,
                    strip_strict_schema=_strict_bool(entry["strip_strict_schema"], f"models.{pattern}.strip_strict_schema") if "strip_strict_schema" in entry else None,
                    loop_guard_max=_strict_int(entry["loop_guard_max"], f"models.{pattern}.loop_guard_max", min_value=0) if "loop_guard_max" in entry else None,
                    num_ctx=_strict_int(entry["num_ctx"], f"models.{pattern}.num_ctx", min_value=0) if "num_ctx" in entry else None,
                    keep_alive=str(entry["keep_alive"]) if "keep_alive" in entry else None,
                    max_tool_result_chars=_strict_int(entry["max_tool_result_chars"], f"models.{pattern}.max_tool_result_chars", min_value=0) if "max_tool_result_chars" in entry else None,
                    max_tools=_strict_int(entry["max_tools"], f"models.{pattern}.max_tools", min_value=0) if "max_tools" in entry else None,
                    fallback=_parse_str_list(entry["fallback"]) if "fallback" in entry else None,
                )
            )
            ov_backend = overrides[-1].backend
            if ov_backend and ov_backend not in backends:
                raise ValueError(
                    f"Model override '{pattern}' references unknown backend '{ov_backend}' "
                    f"(defined backends: {sorted(backends.keys())})"
                )

    if "upstream" in server:
        if not isinstance(server["upstream"], str) or not server["upstream"].strip():
            raise ValueError(f"Invalid server.upstream={server['upstream']!r}: expected non-empty URL string")
        default_upstream = server["upstream"].strip()
    elif "upstream" in data:
        if not isinstance(data["upstream"], str) or not data["upstream"].strip():
            raise ValueError(f"Invalid upstream={data['upstream']!r}: expected non-empty URL string")
        default_upstream = data["upstream"].strip()
    else:
        default_upstream = next(iter(backends.values())).url if backends else "http://127.0.0.1:11434"

    port_val = _strict_int(server.get("port", 8787), "server.port", min_value=1)
    if port_val > 65535:
        raise ValueError(f"Invalid server.port={port_val}: must be in 1..65535")
    timeout_val = _validate_positive_finite(_strict_float(server.get("timeout", 300.0), "server.timeout"), "server.timeout")
    _validate_url(default_upstream, "server.upstream")
    cloud_in = _validate_nonneg_finite(
        _strict_float(server.get("cloud_cost_input_per_1m", 3.0), "server.cloud_cost_input_per_1m"),
        "server.cloud_cost_input_per_1m",
    )
    cloud_out = _validate_nonneg_finite(
        _strict_float(server.get("cloud_cost_output_per_1m", 15.0), "server.cloud_cost_output_per_1m"),
        "server.cloud_cost_output_per_1m",
    )

    raw_policy = data.get("policy")
    if raw_policy is None:
        raw_policy = {}
    elif not isinstance(raw_policy, dict):
        raise ValueError(f"Invalid [policy] section: expected table, got {type(raw_policy).__name__}")
    policy_action = str(raw_policy.get("action", "block")).strip().lower()
    if policy_action not in ("block", "audit"):
        raise ValueError(f"Invalid policy.action={policy_action!r}: expected 'block' or 'audit'")
    policy_cfg = PolicyConfig(
        enabled=(_strict_bool(raw_policy["enabled"], "policy.enabled") if "enabled" in raw_policy else None),
        read_only=_strict_bool(raw_policy.get("read_only", False), "policy.read_only"),
        action=policy_action,
        allow_tools=_parse_str_list(raw_policy.get("allow_tools")),
        deny_tools=_parse_str_list(raw_policy.get("deny_tools")),
        deny_arg_patterns=_parse_str_list(raw_policy.get("deny_arg_patterns")),
        block_dangerous_args=_strict_bool(raw_policy.get("block_dangerous_args", False), "policy.block_dangerous_args"),
        wrap_tool_outputs=_strict_bool(raw_policy.get("wrap_tool_outputs", False), "policy.wrap_tool_outputs"),
    )
    raw_tok_entry = server.get("control_plane_token")
    if raw_tok_entry is not None and not isinstance(raw_tok_entry, str):
        raise ValueError(f"Invalid server.control_plane_token={raw_tok_entry!r}: expected string")
    raw_toml_tok = raw_tok_entry.strip() if isinstance(raw_tok_entry, str) else ""
    token_val = (
        raw_toml_tok
        if raw_toml_tok
        else (os.environ.get("CALLBRACE_ADMIN_TOKEN", "").strip() or None)
    )
    max_body = max(
        65536,
        _strict_int(server.get("max_request_body_bytes", 16 * 1024 * 1024), "server.max_request_body_bytes", min_value=1),
    )

    raw_host = server.get("host", "127.0.0.1")
    if not isinstance(raw_host, str) or not raw_host.strip():
        raise ValueError(f"Invalid server.host={raw_host!r}: expected non-empty string")
    raw_server_key = server.get("api_key")
    if raw_server_key is not None and not isinstance(raw_server_key, str):
        raise ValueError(f"Invalid server.api_key: expected string")
    raw_profile = str(server.get("backend_profile", "auto")).strip().lower()
    if raw_profile not in _valid_profiles:
        raise ValueError(f"Invalid server.backend_profile={raw_profile!r}: expected one of {sorted(_valid_profiles)}")

    return ProxyConfig(
        upstream_url=default_upstream,
        host=raw_host.strip(),
        port=port_val,
        timeout=timeout_val,
        api_key=raw_server_key or None,
        max_retries=_strict_int(repairs.get("max_retries", server.get("max_retries", 1)), "repairs.max_retries", min_value=0),
        sanitize_schemas=_strict_bool(repairs.get("sanitize_schemas", True), "repairs.sanitize_schemas"),
        normalize_requests=_strict_bool(repairs.get("normalize_requests", True), "repairs.normalize_requests"),
        repair_responses=_strict_bool(repairs.get("repair_responses", True), "repairs.repair_responses"),
        repair_structured_outputs=_strict_bool(repairs.get("repair_structured_outputs", True), "repairs.repair_structured_outputs"),
        extract_inline_calls=_strict_bool(repairs.get("extract_inline_calls", True), "repairs.extract_inline_calls"),
        extract_bare_json=_strict_bool(repairs.get("extract_bare_json", False), "repairs.extract_bare_json"),
        fallback_on_tool_turns=_strict_bool(server.get("fallback_on_tool_turns", False), "server.fallback_on_tool_turns"),
        auto_prompt_tools_by_name=_strict_bool(repairs.get("auto_prompt_tools_by_name", False), "repairs.auto_prompt_tools_by_name"),
        coerce_types=_strict_bool(repairs.get("coerce_types", True), "repairs.coerce_types"),
        fuzzy_tool_names=_strict_bool(repairs.get("fuzzy_tool_names", False), "repairs.fuzzy_tool_names"),
        unstream_tools=_strict_bool(repairs.get("unstream_tools", True), "repairs.unstream_tools"),
        smart_stream=_strict_bool(repairs.get("smart_stream", False), "repairs.smart_stream"),
        compact_tools=_strict_bool(repairs.get("compact_tools", False), "repairs.compact_tools"),
        strip_strict_schema=_strict_bool(repairs.get("strip_strict_schema", True), "repairs.strip_strict_schema"),
        reasoning_cache=_strict_bool(repairs.get("reasoning_cache", True), "repairs.reasoning_cache"),
        loop_guard_max=_strict_int(repairs.get("loop_guard_max", 5), "repairs.loop_guard_max", min_value=0),
        canonicalize_tools=_strict_bool(repairs.get("canonicalize_tools", True), "repairs.canonicalize_tools"),
        force_prompt_tools=_strict_bool(repairs.get("force_prompt_tools", False), "repairs.force_prompt_tools"),
        log_repairs=_strict_bool(server.get("log_repairs", True), "server.log_repairs"),
        trace=_strict_bool(server.get("trace", False), "server.trace"),
        trace_history_size=_strict_int(server.get("trace_history_size", 100), "server.trace_history_size", min_value=0),
        context_warn_threshold=_strict_int(server.get("context_warn_threshold", 0), "server.context_warn_threshold", min_value=0),
        backend_profile=raw_profile,
        num_ctx=_strict_int(server.get("num_ctx", repairs.get("num_ctx", 0)), "server.num_ctx", min_value=0),
        keep_alive=str(server["keep_alive"]) if server.get("keep_alive") is not None else None,
        max_tool_result_chars=_strict_int(repairs.get("max_tool_result_chars", 0), "repairs.max_tool_result_chars", min_value=0),
        max_tools=_strict_int(repairs.get("max_tools", 0), "repairs.max_tools", min_value=0),
        fallback=_parse_str_list(server.get("fallback") or data.get("fallback")),
        responses_db_path=str(server["responses_db_path"]) if server.get("responses_db_path") else None,
        cloud_cost_input_per_1m=cloud_in,
        cloud_cost_output_per_1m=cloud_out,
        config_path=str(cfg_path.resolve()),
        control_plane_token=token_val,
        allowed_hosts=_parse_str_list(server.get("allowed_hosts")),
        max_request_body_bytes=max_body,
        forward_client_auth=_strict_bool(server.get("forward_client_auth", False), "server.forward_client_auth"),
        policy=policy_cfg,
        backends=backends,
        model_overrides=overrides,
    )


def generate_preset_config_toml(preset: str) -> str:
    """Generate a ready-to-use agent preset config (`claude-code` or `codex`)."""
    p = preset.strip().lower()
    if p == "claude-code":
        return """# CallBrace v2.4 configuration (preset: claude-code)
# Start with: callbrace serve --config callbrace.toml --trace
# Then set:   ANTHROPIC_BASE_URL=http://127.0.0.1:8787  ANTHROPIC_API_KEY=local

[server]
host = "127.0.0.1"
port = 8787
upstream = "http://127.0.0.1:11434"
timeout = 300.0
num_ctx = 32768
keep_alive = "15m"
trace = true

[repairs]
max_retries = 1
sanitize_schemas = true
normalize_requests = true
repair_responses = true
smart_stream = true
compact_tools = true
strip_strict_schema = true
reasoning_cache = true
loop_guard_max = 5
canonicalize_tools = true
max_tool_result_chars = 16000
max_tools = 0

[backends.ollama]
url = "http://127.0.0.1:11434"
profile = "ollama"

# Optional fallback backend (uncomment and set api_key if desired)
# [backends.openrouter]
# url = "https://openrouter.ai/api/v1"
# profile = "cloud"
# api_key = "sk-or-..."

# Map fast Haiku requests to a lightweight local 8B model
[models."claude-haiku*"]
backend = "ollama"
target_model = "qwen3:8b"
num_ctx = 16384

# Map Sonnet / Opus requests to a stronger local coding model with ordered fallback
[models."claude-sonnet*"]
backend = "ollama"
target_model = "qwen3:32b"
num_ctx = 32768
# fallback = ["openrouter/anthropic/claude-sonnet-4"]  # avoid local-to-local swap on a single GPU

[models."claude-opus*"]
backend = "ollama"
target_model = "qwen3:32b"
num_ctx = 32768
# fallback = ["openrouter/anthropic/claude-sonnet-4"]  # avoid local-to-local swap on a single GPU
"""
    if p == "codex":
        return """# CallBrace v2.4 configuration (preset: codex)
# Start with: callbrace serve --config callbrace.toml --trace
# Codex CLI uses stateful /v1/responses with previous_response_id, namespace MCP tools, and apply_patch.

[server]
host = "127.0.0.1"
port = 8787
upstream = "http://127.0.0.1:11434"
timeout = 300.0
num_ctx = 32768
keep_alive = "15m"
trace = true

[repairs]
max_retries = 1
sanitize_schemas = true
normalize_requests = true
repair_responses = true
smart_stream = true
compact_tools = true
strip_strict_schema = true
reasoning_cache = true
loop_guard_max = 5
canonicalize_tools = true
max_tool_result_chars = 16000

[backends.ollama]
url = "http://127.0.0.1:11434"
profile = "ollama"

[backends.llamacpp]
url = "http://127.0.0.1:8080"
profile = "llamacpp"

[models."o4-mini*"]
backend = "ollama"
target_model = "qwen3:14b"
# fallback = ["openrouter/anthropic/claude-sonnet-4"]  # avoid local-to-local swap on a single GPU

[models."gpt-*"]
backend = "ollama"
target_model = "qwen3:32b"
# fallback = ["openrouter/anthropic/claude-sonnet-4"]  # avoid local-to-local swap on a single GPU
"""
    raise ValueError(f"Unknown preset '{preset}'. Supported presets: claude-code, codex")


def generate_detected_config_toml(probes: list[dict[str, Any]]) -> str:
    """Build a ready-to-use callbrace.toml from live backend probe results."""
    online = [p for p in probes if p.get("online")]
    default_url = str(online[0]["url"]) if online else "http://127.0.0.1:11434"

    lines = [
        "# CallBrace v2.4 configuration (auto-detected via `callbrace init-config --detect`)",
        "# Start with: callbrace serve --config callbrace.toml --trace",
        "# Changes to this file are hot-reloaded automatically while CallBrace is running.",
        "",
        "[server]",
        'host = "127.0.0.1"',
        "port = 8787",
        f'upstream = "{default_url}"',
        "timeout = 300.0",
        "num_ctx = 32768",
        'keep_alive = "15m"',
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
        "fuzzy_tool_names = false",
        "unstream_tools = true",
        "smart_stream = true",
        "compact_tools = false",
        "strip_strict_schema = true",
        "reasoning_cache = true",
        "loop_guard_max = 5",
        "canonicalize_tools = true",
        "max_tool_result_chars = 0",
        "max_tools = 0",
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
            lines.append(f'profile = "{name}"')
        else:
            lines.append(f"# [backends.{name}]  # OFFLINE at detection time")
            lines.append(f'# url = "{url}"')
            lines.append(f'# profile = "{name}"')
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


EXAMPLE_CONFIG_TOML = """# CallBrace v2.4 configuration (multi-backend router + per-model overrides + fallback chains)
# Start with: callbrace serve --config callbrace.toml --trace
# Changes to this file are hot-reloaded automatically while CallBrace is running.

[server]
host = "127.0.0.1"
port = 8787
upstream = "http://127.0.0.1:11434"   # default fallback backend (Ollama)
timeout = 300.0
num_ctx = 0                           # set >0 (e.g. 32768) to auto-inject Ollama num_ctx via native /api/chat
# keep_alive = "15m"                  # optional Ollama model keep_alive duration
# fallback = ["llamacpp/qwen3-14b"]   # ordered failover targets on 5xx / timeout / OOM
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
fuzzy_tool_names = false
unstream_tools = true
smart_stream = true
compact_tools = false                 # set true to compress verbose MCP tool descriptions
strip_strict_schema = true            # strip `strict: true` for LM Studio / Ollama / Qwen compatibility
reasoning_cache = true                # re-inject stripped reasoning_content across tool-call turns
loop_guard_max = 5                    # stop identical consecutive tool-call loops (0 to disable)
canonicalize_tools = true             # deterministic key sorting for KV prefix-cache stability
max_tool_result_chars = 0             # set >0 (e.g. 16000) for KV-safe head+tail truncation of huge MCP results
max_tools = 0                         # set >0 (e.g. 25) for BM25 dynamic tool pruning on huge MCP suites
force_prompt_tools = false

# Named backends: call with "<backend>/<model>", e.g. "lmstudio/gemma-3-12b-it"
[backends.ollama]
url = "http://127.0.0.1:11434"
profile = "ollama"

[backends.llamacpp]
url = "http://127.0.0.1:8080"
profile = "llamacpp"

[backends.lmstudio]
url = "http://127.0.0.1:1234"
profile = "lmstudio"

# Optional per-model overrides (glob patterns supported)
[models."gemma-3-*"]
backend = "lmstudio"
prompt_tools = true

[models."deepseek-r1*"]
prompt_tools = true
max_retries = 1
"""
