"""Command-line interface for CallBrace (`serve`, `bench`, `check`)."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

import httpx
import uvicorn
from rich.console import Console

from . import __version__
from .bench.runner import run_benchmark_sync
from .config import ProxyConfig
from .proxy import create_app


async def _run_check(upstream: str, api_key: str | None) -> int:
    console = Console()
    cfg = ProxyConfig(upstream_url=upstream, api_key=api_key)
    headers = {"authorization": f"Bearer {api_key}"} if api_key else {}

    console.print(f"[bold]CallBrace Check v{__version__}[/bold] -> checking [cyan]{cfg.normalized_upstream}[/cyan]")
    try:
        async with httpx.AsyncClient(
            base_url=cfg.normalized_upstream, timeout=15.0, headers=headers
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="callbrace",
        description="Drop-in OpenAI-compatible repair proxy for local LLM tool calling and MCP.",
    )
    parser.add_argument("--version", action="version", version=f"callbrace {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # serve
    p_serve = sub.add_parser("serve", help="Start the local CallBrace repair proxy.")
    p_serve.add_argument(
        "--upstream",
        default="http://127.0.0.1:11434",
        help="Upstream OpenAI-compatible server URL (default: http://127.0.0.1:11434)",
    )
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=8787, help="Bind port (default: 8787)")
    p_serve.add_argument("--timeout", type=float, default=300.0, help="Upstream timeout in seconds")
    p_serve.add_argument("--max-retries", type=int, default=1, help="Self-healing schema retries (default: 1)")
    p_serve.add_argument("--no-unstream-tools", action="store_true", help="Disable streaming tool-call bridge")
    p_serve.add_argument("--api-key", default=None, help="Optional upstream Bearer API key")
    p_serve.add_argument("--quiet", action="store_true", help="Suppress per-request repair logs")

    # bench
    p_bench = sub.add_parser("bench", help="Run 30-case Direct vs CallBrace benchmark.")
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
        "--categories",
        nargs="*",
        default=None,
        help="Optional subset of categories (basic_agent, nested_json, mcp_quirky_schemas, multi_turn_history, multi_tool_select, tricky_strings)",
    )
    p_bench.add_argument("--limit", type=int, default=None, help="Run only first N cases")
    p_bench.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0)")
    p_bench.add_argument("--max-tokens", type=int, default=1024, help="Max output tokens per call (default: 1024; 0 = unlimited)")
    p_bench.add_argument("--timeout", type=float, default=45.0, help="Per-request timeout in seconds (default: 45)")
    p_bench.add_argument("--out", default="bench_out", help="Output directory for JSON and Markdown table")
    p_bench.add_argument("--resume", action="store_true", help="Resume from existing bench_results.json in --out")
    p_bench.add_argument("--api-key", default=None, help="Optional upstream Bearer API key")

    # check
    p_chk = sub.add_parser("check", help="Check upstream connectivity and list available models.")
    p_chk.add_argument(
        "--upstream",
        default="http://127.0.0.1:11434",
        help="Upstream OpenAI-compatible server URL (default: http://127.0.0.1:11434)",
    )
    p_chk.add_argument("--api-key", default=None, help="Optional upstream Bearer API key")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "serve":
        logging.basicConfig(
            level=logging.WARNING if args.quiet else logging.INFO,
            format="%(asctime)s [%(name)s] %(message)s",
        )
        cfg = ProxyConfig(
            upstream_url=args.upstream,
            host=args.host,
            port=args.port,
            timeout=args.timeout,
            max_retries=args.max_retries,
            unstream_tools=not args.no_unstream_tools,
            api_key=args.api_key,
            log_repairs=not args.quiet,
        )
        app = create_app(cfg)
        console = Console()
        console.print(
            f"[bold green]CallBrace v{__version__}[/bold green] listening on "
            f"[cyan]http://{cfg.host}:{cfg.port}/v1[/cyan] -> upstream [cyan]{cfg.normalized_upstream}[/cyan]"
        )
        console.print(f"Live stats: [dim]http://{cfg.host}:{cfg.port}/_callbrace/stats[/dim]")
        uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="warning" if args.quiet else "info")
        return

    if args.command == "bench":
        run_benchmark_sync(
            upstream_url=args.upstream,
            models=args.models,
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
        code = asyncio.run(_run_check(args.upstream, args.api_key))
        sys.exit(code)


if __name__ == "__main__":
    main()
