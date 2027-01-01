"""Command-line interface for CallBrace (`serve`, `bench`, `check`, `init-config`)."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from rich.console import Console
from rich.table import Table

from . import __version__
from .bench.runner import run_benchmark_sync
from .config import (
    EXAMPLE_CONFIG_TOML,
    ProxyConfig,
    _validate_nonneg_finite,
    _validate_positive_finite,
    _validate_url,
    generate_detected_config_toml,
    generate_preset_config_toml,
    load_config_from_toml,
)
from .proxy import create_app, ssrf_connect_guard

_DEFAULT_DETECT_TARGETS: tuple[tuple[str, str], ...] = (
    ("ollama", "http://127.0.0.1:11434"),
    ("llamacpp", "http://127.0.0.1:8080"),
    ("lmstudio", "http://127.0.0.1:1234"),
    ("vllm", "http://127.0.0.1:8000"),
)


async def _run_check(upstream: str, api_key: str | None) -> int:
    console = Console()
    _validate_url(upstream, "CLI --upstream")
    cfg = ProxyConfig(upstream_url=upstream, api_key=api_key)
    headers = {"authorization": f"Bearer {api_key}"} if api_key else {}

    console.print(f"[bold]CallBrace Check v{__version__}[/bold] -> checking [cyan]{cfg.normalized_upstream}[/cyan]")
    try:
        async with httpx.AsyncClient(
            base_url=cfg.normalized_upstream,
            timeout=15.0,
            headers=headers,
            follow_redirects=False,
            event_hooks={"request": [ssrf_connect_guard]},
        ) as client:
            resp = await client.get("/v1/models")
            if resp.status_code != 200:
                console.print(f"[red]Upstream /v1/models returned HTTP {resp.status_code}[/red]")
                return 1
            data = resp.json()
            models = [m.get("id", "?") for m in data.get("data", []) if isinstance(m, dict)]
            console.print(f"[green]OK[/green] Found {len(models)} model(s):")
            for m in models[:15]:
                console.print(f"  - {m}")
            if len(models) > 15:
                console.print(f"  ... and {len(models) - 15} more")
            if models:
                console.print(
                    f"\nNext step: run [bold]callbrace bench --upstream {cfg.normalized_upstream} --models {models[0]}[/bold]"
                )
            return 0
    except Exception as exc:
        console.print(f"[red]Cannot reach upstream:[/red] {exc}")
        return 1


def _ollama_context_hint(urls: list[str]) -> str | None:
    from urllib.parse import urlparse as _urlparse

    def _is_11434(u: str) -> bool:
        try:
            return _urlparse(u).port == 11434
        except ValueError:
            return False

    if not any(_is_11434(u) for u in urls):
        return None
    raw = os.environ.get("OLLAMA_CONTEXT_LENGTH", "").strip()
    if not raw:
        return (
            "Tip: OLLAMA_CONTEXT_LENGTH is not set (Ollama defaults to 4096, which truncates large MCP tool schemas). "
            "Recommended: set OLLAMA_CONTEXT_LENGTH=32768."
        )
    try:
        val = int(raw)
        if val <= 0:
            return (
                f"Tip: OLLAMA_CONTEXT_LENGTH={val} is invalid (Ollama falls back to 4096); "
                "32768 is recommended."
            )
        if val < 16384:
            return f"Tip: OLLAMA_CONTEXT_LENGTH={val} is low for MCP coding agents; 32768 is recommended."
    except ValueError:
        return f"Tip: OLLAMA_CONTEXT_LENGTH={raw!r} is not an integer; 32768 is recommended."
    return None


async def _probe_backend(
    name: str,
    url: str,
    api_key: str | None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, object]:
    headers = {"authorization": f"Bearer {api_key}"} if api_key else {}
    kwargs: dict[str, object] = {
        "base_url": url.rstrip("/"),
        "timeout": 3.0,
        "headers": headers,
    }
    kwargs["follow_redirects"] = False
    if transport is not None:
        kwargs["transport"] = transport
    else:
        kwargs["event_hooks"] = {"request": [ssrf_connect_guard]}
    try:
        async with httpx.AsyncClient(**kwargs) as client:
            resp = await client.get("/v1/models")
            if resp.status_code != 200:
                return {"name": name, "url": url, "online": False, "models": [], "detail": f"HTTP {resp.status_code}"}
            data = resp.json()
            models = [m.get("id", "?") for m in data.get("data", []) if isinstance(m, dict)]
            return {"name": name, "url": url, "online": True, "models": models, "detail": "OK"}
    except Exception as exc:
        return {"name": name, "url": url, "online": False, "models": [], "detail": type(exc).__name__}


async def _run_detect_backends(
    console: Console | None = None,
    transports: dict[str, httpx.AsyncBaseTransport] | None = None,
) -> list[dict[str, object]]:
    console = console or Console()
    results = await asyncio.gather(
        *[
            _probe_backend(name, url, None, transport=(transports or {}).get(name))
            for name, url in _DEFAULT_DETECT_TARGETS
        ]
    )
    table = Table(show_header=True, header_style="bold")
    table.add_column("Backend")
    table.add_column("URL")
    table.add_column("Status")
    table.add_column("Models", justify="right")

    for r in results:
        models = r["models"]
        assert isinstance(models, list)
        status = "[green]ONLINE[/green]" if r["online"] else f"[dim]offline ({r['detail']})[/dim]"
        table.add_row(str(r["name"]), str(r["url"]), status, str(len(models)))

    console.print(table)
    online_urls = [str(r["url"]) for r in results if r["online"]]
    hint = _ollama_context_hint(online_urls)
    if hint:
        console.print(f"[yellow]{hint}[/yellow]")
    return list(results)


async def _run_check_config(
    config_path: str,
    console: Console | None = None,
    transports: dict[str, httpx.AsyncBaseTransport] | None = None,
    api_key_override: str | None = None,
) -> int:
    console = console or Console()
    cfg = load_config_from_toml(config_path)
    targets: list[tuple[str, str, str | None]] = []
    if cfg.backends:
        for name, b in cfg.backends.items():
            targets.append((name, b.normalized_url, api_key_override or b.api_key or cfg.api_key))
    else:
        targets.append(("default", cfg.normalized_upstream, api_key_override or cfg.api_key))

    console.print(f"[bold]CallBrace Check v{__version__}[/bold] -> config [cyan]{config_path}[/cyan]")
    results = await asyncio.gather(
        *[
            _probe_backend(
                name,
                url,
                key,
                transport=(transports or {}).get(name),
            )
            for name, url, key in targets
        ]
    )

    table = Table(show_header=True, header_style="bold")
    table.add_column("Backend")
    table.add_column("URL")
    table.add_column("Status")
    table.add_column("Models", justify="right")
    table.add_column("Sample")

    online_count = 0
    for r in results:
        models = r["models"]
        assert isinstance(models, list)
        if r["online"]:
            online_count += 1
            status = "[green]ONLINE[/green]"
            sample = ", ".join(str(m) for m in models[:2]) if models else "(none)"
        else:
            status = f"[yellow]OFFLINE ({r['detail']})[/yellow]"
            sample = "-"
        table.add_row(str(r["name"]), str(r["url"]), status, str(len(models)), sample)

    console.print(table)
    hint = _ollama_context_hint([url for _, url, _ in targets])
    if hint:
        console.print(f"[yellow]{hint}[/yellow]")
    return 0 if online_count > 0 else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="callbrace",
        description="Drop-in OpenAI/Anthropic/Responses repair proxy for local LLM tool calling and MCP.",
    )
    parser.add_argument("--version", action="version", version=f"callbrace {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # serve
    p_serve = sub.add_parser("serve", help="Start the local CallBrace repair proxy.")
    p_serve.add_argument(
        "--config",
        default=None,
        help="Optional path to callbrace.toml (multi-backend routing + per-model overrides + hot-reload)",
    )
    p_serve.add_argument(
        "--upstream",
        default=None,
        help="Upstream OpenAI-compatible server URL (default: http://127.0.0.1:11434)",
    )
    p_serve.add_argument("--host", default=None, help="Bind host (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=None, help="Bind port (default: 8787)")
    p_serve.add_argument("--timeout", type=float, default=None, help="Upstream timeout in seconds")
    p_serve.add_argument("--max-retries", type=int, default=None, help="Self-healing schema retries (default: 1)")
    p_serve.add_argument("--no-unstream-tools", action="store_true", help="Disable streaming tool-call bridge")
    p_serve.add_argument(
        "--smart-stream",
        action="store_true",
        help="Stream plain-text answers live while still buffering and repairing tool calls",
    )
    p_serve.add_argument(
        "--compact-tools",
        action="store_true",
        help="MCP Schema Diet: compress verbose tool/parameter descriptions to reduce prompt tokens",
    )
    p_serve.add_argument(
        "--num-ctx",
        type=int,
        default=None,
        help="Auto-inject Ollama context window size (num_ctx) via native /api/chat bridge (e.g. 32768)",
    )
    p_serve.add_argument(
        "--keep-alive",
        default=None,
        help="Optional Ollama keep_alive duration (e.g. 15m, 1h, 0) via native /api/chat bridge",
    )
    p_serve.add_argument(
        "--max-tool-result-chars",
        type=int,
        default=None,
        help="KV-safe head+tail truncation limit for oversized MCP tool results (0 to disable)",
    )
    p_serve.add_argument(
        "--max-tools",
        type=int,
        default=None,
        help="Dynamic BM25 top-K tool pruning limit for large MCP suites (0 to disable)",
    )
    p_serve.add_argument(
        "--fallback",
        action="append",
        default=None,
        help="Ordered fallback model(s) on 5xx/timeout/OOM (repeatable or comma-separated, e.g. ollama/qwen3:14b)",
    )
    p_serve.add_argument(
        "--responses-db",
        default=None,
        help="Optional SQLite path for persistent stateful /v1/responses previous_response_id storage",
    )
    p_serve.add_argument(
        "--backend-profile",
        choices=["auto", "ollama", "llamacpp", "lmstudio", "vllm", "cloud", "generic"],
        default=None,
        help="Explicit default backend engine profile (default: auto)",
    )
    p_serve.add_argument(
        "--loop-guard",
        type=int,
        default=None,
        help="Stop identical consecutive tool-call loops after N attempts (default: 5; 0 to disable)",
    )
    p_serve.add_argument(
        "--no-strip-strict",
        action="store_true",
        help="Keep `strict: true` inside tool definitions instead of stripping it for local backends",
    )
    p_serve.add_argument(
        "--no-reasoning-cache",
        action="store_true",
        help="Disable in-memory reasoning_content round-trip re-injection cache",
    )
    p_serve.add_argument("--force-prompt-tools", action="store_true", help="Force compact <tool_call> prompt mode for all models")
    p_serve.add_argument("--trace", action="store_true", help="Print live Rich repair traces in the terminal")
    p_serve.add_argument("--api-key", default=None, help="Optional upstream Bearer API key")
    p_serve.add_argument("--read-only", action="store_true", help="Policy Firewall: block mutating/destructive tool calls (bash, write, delete, etc.)")
    p_serve.add_argument(
        "--deny-tools",
        action="append",
        default=None,
        help="Policy Firewall: glob pattern(s) of tool names to deny (repeatable or comma-separated)",
    )
    p_serve.add_argument(
        "--allow-tools",
        action="append",
        default=None,
        help="Policy Firewall: glob pattern(s) of tool names to allow (repeatable or comma-separated)",
    )
    p_serve.add_argument(
        "--block-dangerous-args",
        action="store_true",
        help="Policy Firewall: block dangerous shell/SQL/path-traversal patterns inside tool arguments",
    )
    p_serve.add_argument(
        "--policy-action",
        choices=["block", "audit"],
        default=None,
        help="Policy Firewall action: block (strip & warn) or audit (log/header only)",
    )
    p_serve.add_argument(
        "--wrap-tool-outputs",
        action="store_true",
        help="Policy Firewall: wrap role=tool outputs in <untrusted_tool_output> prompt-injection framing",
    )
    p_serve.add_argument(
        "--admin-token",
        default=None,
        help="Optional Bearer token protecting /_callbrace/* control-plane endpoints (or CALLBRACE_ADMIN_TOKEN env)",
    )
    p_serve.add_argument("--quiet", action="store_true", help="Suppress per-request repair logs")

    # bench
    p_bench = sub.add_parser("bench", help="Run Direct vs CallBrace benchmark.")
    p_bench.add_argument(
        "--upstream",
        default="http://127.0.0.1:11434",
        help="Upstream OpenAI-compatible server URL (default: http://127.0.0.1:11434)",
    )
    p_bench.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="One or more model IDs to benchmark (e.g. qwen3.5:9b mistral-small:24b)",
    )
    p_bench.add_argument(
        "--suite",
        choices=["core", "mcp-hard", "all"],
        default="core",
        help="Benchmark suite: core (30 cases), mcp-hard (12 hard MCP/client cases), or all (42 cases)",
    )
    p_bench.add_argument(
        "--categories",
        nargs="*",
        default=None,
        help="Optional subset of categories",
    )
    p_bench.add_argument("--limit", type=int, default=None, help="Run only first N cases")
    p_bench.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0)")
    p_bench.add_argument("--max-tokens", type=int, default=1024, help="Max output tokens per call (default: 1024; 0 = unlimited)")
    p_bench.add_argument("--timeout", type=float, default=45.0, help="Per-request timeout in seconds (default: 45)")
    p_bench.add_argument("--out", default="bench_out", help="Output directory for JSON and Markdown table")
    p_bench.add_argument("--resume", action="store_true", help="Resume from existing bench_results.json in --out")
    p_bench.add_argument("--api-key", default=None, help="Optional upstream Bearer API key")

    # check
    p_chk = sub.add_parser("check", help="Check upstream or multi-backend callbrace.toml connectivity.")
    p_chk.add_argument(
        "--config",
        default=None,
        help="Optional path to callbrace.toml to probe all configured backends at once",
    )
    p_chk.add_argument(
        "--upstream",
        default="http://127.0.0.1:11434",
        help="Upstream OpenAI-compatible server URL (default: http://127.0.0.1:11434)",
    )
    p_chk.add_argument("--api-key", default=None, help="Optional upstream Bearer API key")

    # init-config
    p_init = sub.add_parser("init-config", help="Write a starter or auto-detected callbrace.toml config.")
    p_init.add_argument("--out", default="callbrace.toml", help="Output file path (default: callbrace.toml)")
    p_init.add_argument(
        "--detect",
        action="store_true",
        help="Probe local Ollama/llama-server/LM Studio/vLLM ports and enable only running backends",
    )
    p_init.add_argument(
        "--preset",
        choices=["claude-code", "codex"],
        default=None,
        help="Write a tailored agent preset config (claude-code or codex) with model role aliases and fallbacks",
    )
    p_init.add_argument("--force", action="store_true", help="Overwrite existing config file")

    return parser


def _build_serve_config(args: argparse.Namespace) -> ProxyConfig:
    if args.config:
        cfg = load_config_from_toml(args.config)
    else:
        cfg = ProxyConfig()

    cli_overrides: dict[str, Any] = {}
    if args.upstream is not None:
        _validate_url(args.upstream, "CLI --upstream")
        cfg.upstream_url = args.upstream
        cli_overrides["upstream_url"] = args.upstream
    if args.host is not None:
        cfg.host = args.host
    if args.port is not None:
        if not (1 <= args.port <= 65535):
            raise ValueError(f"Invalid --port={args.port}: must be in 1..65535")
        cfg.port = args.port
    if args.timeout is not None:
        import math
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            raise ValueError(f"Invalid --timeout={args.timeout}: must be a finite number > 0")
        cfg.timeout = args.timeout
        cli_overrides["timeout"] = args.timeout
    if args.max_retries is not None:
        if args.max_retries < 0:
            raise ValueError(f"Invalid --max-retries={args.max_retries}: must be >= 0")
        cfg.max_retries = args.max_retries
        cli_overrides["max_retries"] = args.max_retries
    if args.no_unstream_tools:
        cfg.unstream_tools = False
        cli_overrides["unstream_tools"] = False
    if args.smart_stream:
        cfg.smart_stream = True
        cli_overrides["smart_stream"] = True
    if args.compact_tools:
        cfg.compact_tools = True
        cli_overrides["compact_tools"] = True
    if args.loop_guard is not None:
        if args.loop_guard < 0:
            raise ValueError(f"Invalid CLI --loop-guard={args.loop_guard}: must be >= 0")
        cfg.loop_guard_max = args.loop_guard
        cli_overrides["loop_guard_max"] = cfg.loop_guard_max
    if args.no_strip_strict:
        cfg.strip_strict_schema = False
        cli_overrides["strip_strict_schema"] = False
    if args.no_reasoning_cache:
        cfg.reasoning_cache = False
        cli_overrides["reasoning_cache"] = False
    if args.force_prompt_tools:
        cfg.force_prompt_tools = True
        cli_overrides["force_prompt_tools"] = True
    if args.trace:
        cfg.trace = True
        cli_overrides["trace"] = True
    if args.api_key is not None:
        cfg.api_key = args.api_key
        cli_overrides["api_key"] = args.api_key
    if args.num_ctx is not None:
        if args.num_ctx < 0:
            raise ValueError(f"Invalid CLI --num-ctx={args.num_ctx}: must be >= 0")
        cfg.num_ctx = args.num_ctx
        cli_overrides["num_ctx"] = cfg.num_ctx
    if args.keep_alive is not None:
        cfg.keep_alive = args.keep_alive
        cli_overrides["keep_alive"] = args.keep_alive
    if args.max_tool_result_chars is not None:
        if args.max_tool_result_chars < 0:
            raise ValueError(f"Invalid CLI --max-tool-result-chars={args.max_tool_result_chars}: must be >= 0")
        cfg.max_tool_result_chars = args.max_tool_result_chars
        cli_overrides["max_tool_result_chars"] = cfg.max_tool_result_chars
    if args.max_tools is not None:
        if args.max_tools < 0:
            raise ValueError(f"Invalid CLI --max-tools={args.max_tools}: must be >= 0")
        cfg.max_tools = args.max_tools
        cli_overrides["max_tools"] = cfg.max_tools
    if args.fallback:
        fbs: list[str] = []
        for entry in args.fallback:
            for part in str(entry).split(","):
                if part.strip():
                    fbs.append(part.strip())
        if fbs:
            cfg.fallback = fbs
            cli_overrides["fallback"] = list(fbs)
    if args.responses_db is not None:
        cfg.responses_db_path = args.responses_db
    if args.backend_profile is not None:
        cfg.backend_profile = args.backend_profile
        cli_overrides["backend_profile"] = args.backend_profile
    cli_deny_patterns: list[str] = []
    cli_allow_patterns: list[str] = []
    if getattr(args, "read_only", False):
        cfg.policy.read_only = True
    if getattr(args, "deny_tools", None):
        for entry in args.deny_tools:
            for part in str(entry).split(","):
                if part.strip():
                    cli_deny_patterns.append(part.strip())
        if cli_deny_patterns:
            cfg.policy.deny_tools = list(cfg.policy.deny_tools) + cli_deny_patterns
    if getattr(args, "allow_tools", None):
        for entry in args.allow_tools:
            for part in str(entry).split(","):
                if part.strip():
                    cli_allow_patterns.append(part.strip())
        if cli_allow_patterns:
            cfg.policy.allow_tools = list(cfg.policy.allow_tools) + cli_allow_patterns
    if getattr(args, "block_dangerous_args", False):
        cfg.policy.block_dangerous_args = True
    if getattr(args, "policy_action", None) is not None:
        cfg.policy.action = args.policy_action
    if getattr(args, "wrap_tool_outputs", False):
        cfg.policy.wrap_tool_outputs = True
    if getattr(args, "admin_token", None) is not None:
        stripped_tok = str(args.admin_token).strip()
        if not stripped_tok:
            raise ValueError("Invalid --admin-token: token cannot be empty or whitespace")
        cfg.control_plane_token = stripped_tok
    elif not cfg.control_plane_token:
        env_tok = os.environ.get("CALLBRACE_ADMIN_TOKEN", "").strip()
        if env_tok:
            cfg.control_plane_token = env_tok
    cli_policy: dict[str, Any] = {}
    if getattr(args, "read_only", False):
        cli_policy["read_only"] = True
    if cli_deny_patterns:
        cli_policy["deny_tools"] = list(cli_deny_patterns)
    if cli_allow_patterns:
        cli_policy["allow_tools"] = list(cli_allow_patterns)
    if getattr(args, "block_dangerous_args", False):
        cli_policy["block_dangerous_args"] = True
    if getattr(args, "policy_action", None) is not None:
        cli_policy["action"] = args.policy_action
    if getattr(args, "wrap_tool_outputs", False):
        cli_policy["wrap_tool_outputs"] = True
    if any(k in cli_policy for k in ("read_only", "deny_tools", "allow_tools", "block_dangerous_args", "wrap_tool_outputs")):
        cfg.policy.enabled = True
        cli_policy["enabled"] = True
    if cli_policy:
        cfg._cli_policy_overrides = cli_policy
    if args.quiet:
        cfg.log_repairs = False
        cli_overrides["log_repairs"] = False
    if cli_overrides:
        cfg._cli_overrides = cli_overrides
    return cfg


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "serve":
        logging.basicConfig(
            level=logging.WARNING if args.quiet else logging.INFO,
            format="%(asctime)s [%(name)s] %(message)s",
        )
        try:
            cfg = _build_serve_config(args)
        except (ValueError, FileNotFoundError, OSError) as exc:
            Console(stderr=True).print(f"[red]Configuration error:[/red] {exc}")
            sys.exit(2)
        app = create_app(cfg)
        console = Console()
        console.print(
            f"[bold green]CallBrace v{__version__}[/bold green] listening on "
            f"[cyan]http://{cfg.host}:{cfg.port}/v1[/cyan] -> default [cyan]{cfg.normalized_upstream}[/cyan]"
        )
        console.print(
            f"Endpoints:     [dim]/v1/chat/completions  |  /v1/responses  |  /v1/messages[/dim]"
        )
        if cfg.backends:
            routed = ", ".join(f"{k}={v.normalized_url}" for k, v in cfg.backends.items())
            console.print(f"Routed backends: [cyan]{routed}[/cyan]")
        if cfg.config_path:
            console.print(f"Config hot-reload: [dim]watching {cfg.config_path}[/dim]")
        console.print(f"Web Inspector: [cyan]http://{cfg.host}:{cfg.port}/_callbrace/ui[/cyan]")
        if cfg.policy.is_active:
            mode = "READ-ONLY" if cfg.policy.read_only else "CUSTOM"
            console.print(
                f"Policy Guard:  [yellow]{mode}[/yellow] (action={cfg.policy.action}, "
                f"wrap_outputs={cfg.policy.wrap_tool_outputs})"
            )
        if cfg.host.strip("[]") in ("0.0.0.0", "::", "0:0:0:0:0:0:0:0") and not cfg.control_plane_token:
            console.print(
                "[bold yellow]WARNING:[/bold yellow] Binding to all interfaces "
                f"({cfg.host}) without --admin-token / CALLBRACE_ADMIN_TOKEN exposes /_callbrace/* on your network."
            )
        console.print(f"Live stats:    [dim]http://{cfg.host}:{cfg.port}/_callbrace/stats[/dim]")
        uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="warning" if args.quiet else "info")
        return

    if args.command == "bench":
        try:
            _validate_url(args.upstream, "CLI --upstream")
            _validate_positive_finite(float(args.timeout), "CLI --timeout")
            _validate_nonneg_finite(float(args.temperature), "CLI --temperature")
            if args.max_tokens < 0:
                raise ValueError(f"Invalid CLI --max-tokens={args.max_tokens}: must be >= 0")
            if args.limit is not None and args.limit < 1:
                raise ValueError(f"Invalid CLI --limit={args.limit}: must be >= 1")
        except ValueError as exc:
            Console(stderr=True).print(f"[red]Configuration error:[/red] {exc}")
            sys.exit(2)
        run_benchmark_sync(
            upstream_url=args.upstream,
            models=args.models,
            suite=args.suite,
            categories=args.categories,
            limit=args.limit,
            temperature=args.temperature,
            max_tokens=args.max_tokens if args.max_tokens > 0 else None,
            timeout=args.timeout,
            output_dir=Path(args.out),
            resume=args.resume,
            api_key=args.api_key,
        )
        return

    if args.command == "check":
        try:
            if args.config:
                code = asyncio.run(_run_check_config(args.config, api_key_override=args.api_key))
            else:
                code = asyncio.run(_run_check(args.upstream, args.api_key))
        except (ValueError, FileNotFoundError, OSError) as exc:
            Console(stderr=True).print(f"[red]Configuration error:[/red] {exc}")
            sys.exit(2)
        sys.exit(code)

    if args.command == "init-config":
        out_path = Path(args.out)
        console = Console()
        if out_path.exists() and not args.force:
            console.print(f"[red]File already exists:[/red] {out_path} (pass --force to overwrite)")
            sys.exit(1)
        if args.preset:
            content = generate_preset_config_toml(args.preset)
            out_path.write_text(content, encoding="utf-8")
            console.print(f"[green]Wrote '{args.preset}' preset config[/green] -> {out_path}")
        elif args.detect:
            console.print(f"[bold]CallBrace Init v{__version__}[/bold] -> probing local backends...")
            probes = asyncio.run(_run_detect_backends(console))
            content = generate_detected_config_toml(probes)
            out_path.write_text(content, encoding="utf-8")
            online_n = sum(1 for p in probes if p.get("online"))
            console.print(f"[green]Wrote auto-detected config ({online_n} online backend(s))[/green] -> {out_path}")
        else:
            out_path.write_text(EXAMPLE_CONFIG_TOML, encoding="utf-8")
            console.print(f"[green]Wrote starter config[/green] -> {out_path}")
        console.print(f"Run: [bold]callbrace serve --config {out_path} --trace[/bold]")
        return


if __name__ == "__main__":
    main()
