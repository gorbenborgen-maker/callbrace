"""Direct vs CallBrace benchmark runner with Rich output, checkpointing, failure logs, and Markdown/JSON export."""

from __future__ import annotations

import asyncio
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx
from rich.console import Console
from rich.table import Table

from ..config import ProxyConfig
from ..proxy import create_app, ssrf_connect_guard
from ..response_repair import _index_tools, _validate_arguments
from .cases import BenchCase, get_bench_cases


@dataclass
class CaseOutcome:
    case_id: str
    category: str
    mode: str  # "direct" or "callbrace"
    passed: bool
    http_status: int
    latency_ms: float
    error: str = ""
    rules_applied: list[str] | None = None
    finish_reason: str = ""
    completion_tokens: int | None = None
    reasoning_preview: str = ""
    raw_preview: str = ""


def _parse_sse_to_completion(raw_text: str) -> dict[str, Any]:
    """Reassemble OpenAI SSE chunks like a strict coding-agent client would."""
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_by_idx: dict[int, dict[str, Any]] = {}
    id_to_slot: dict[str, int] = {}
    last_implicit_idx = -1
    finish_reason: str | None = None
    last_usage: dict[str, Any] | None = None

    for line in raw_text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if data_str == "[DONE]":
            break
        try:
            chunk = json.loads(data_str)
        except json.JSONDecodeError:
            return {"_sse_parse_error": f"Invalid SSE JSON chunk: {data_str[:100]}"}
        if not isinstance(chunk, dict):
            continue
        if "error" in chunk and chunk["error"]:
            err_val = chunk["error"]
            err_msg = err_val.get("message", str(err_val)) if isinstance(err_val, dict) else str(err_val)
            return {"_sse_parse_error": f"SSE error chunk: {err_msg[:160]}"}
        if isinstance(chunk.get("usage"), dict):
            last_usage = chunk["usage"]

        choices = chunk.get("choices") or []
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            continue
        ch = choices[0]
        if ch.get("finish_reason"):
            finish_reason = ch["finish_reason"]
        delta = ch.get("delta")
        if not isinstance(delta, dict):
            continue
        if isinstance(delta.get("content"), str):
            content_parts.append(delta["content"])
        if isinstance(delta.get("reasoning"), str):
            reasoning_parts.append(delta["reasoning"])
        if isinstance(delta.get("reasoning_content"), str) and delta["reasoning_content"] != delta.get("reasoning"):
            reasoning_parts.append(delta["reasoning_content"])
        if isinstance(delta.get("tool_calls"), list):
            for tc_delta in delta["tool_calls"]:
                if not isinstance(tc_delta, dict):
                    continue
                tc_id = tc_delta.get("id") if isinstance(tc_delta.get("id"), str) and tc_delta.get("id") else ""
                raw_idx = tc_delta.get("index")
                if raw_idx is None:
                    if tc_id and tc_id in id_to_slot:
                        idx = id_to_slot[tc_id]
                    elif tc_id:
                        idx = (max(tool_calls_by_idx) + 1) if tool_calls_by_idx else 0
                        id_to_slot[tc_id] = idx
                        last_implicit_idx = idx
                    else:
                        idx = last_implicit_idx if last_implicit_idx >= 0 else 0
                elif isinstance(raw_idx, bool):
                    idx = 0
                else:
                    try:
                        idx = int(raw_idx)
                    except (TypeError, ValueError):
                        idx = 0
                if tc_id and tc_id not in id_to_slot:
                    id_to_slot[tc_id] = idx
                entry = tool_calls_by_idx.setdefault(
                    idx,
                    {
                        "id": "",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                if isinstance(tc_delta.get("id"), str) and tc_delta["id"]:
                    entry["id"] = tc_delta["id"]
                if isinstance(tc_delta.get("type"), str) and tc_delta["type"]:
                    entry["type"] = tc_delta["type"]
                fn = tc_delta.get("function")
                if isinstance(fn, dict):
                    if isinstance(fn.get("name"), str) and fn["name"]:
                        entry["function"]["name"] += fn["name"]
                    if isinstance(fn.get("arguments"), str) and fn["arguments"]:
                        entry["function"]["arguments"] += fn["arguments"]

    ordered_calls = [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx)]
    msg: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(content_parts) or None,
        "tool_calls": ordered_calls if ordered_calls else None,
    }
    if reasoning_parts:
        msg["reasoning"] = "".join(reasoning_parts)
    result: dict[str, Any] = {
        "choices": [
            {
                "index": 0,
                "finish_reason": finish_reason,
                "message": msg,
            }
        ]
    }
    if last_usage is not None:
        result["usage"] = last_usage
    return result


def evaluate_response(case: BenchCase, http_status: int, body: dict[str, Any]) -> tuple[bool, str]:
    """Strictly evaluate an OpenAI ChatCompletion response like a real agent client."""
    if http_status >= 400:
        err = body.get("error", {}) if isinstance(body, dict) else {}
        msg = err.get("message", str(body)) if isinstance(err, dict) else str(body)
        return False, f"HTTP {http_status}: {str(msg)[:160]}"

    if not isinstance(body, dict):
        return False, f"Expected JSON object body, got {type(body).__name__}"

    if "_sse_parse_error" in body:
        return False, body["_sse_parse_error"]

    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        return False, "Missing choices[]"

    first_choice = choices[0] if isinstance(choices[0], dict) else None
    if first_choice is None:
        return False, "Missing choices[0]"

    if first_choice.get("finish_reason") == "length":
        return False, "Response truncated (finish_reason='length')"
    if first_choice.get("finish_reason") == "content_filter":
        return False, "Response blocked by content filter (finish_reason='content_filter')"

    message = first_choice.get("message")
    if not isinstance(message, dict):
        return False, "Missing choices[0].message"

    tool_calls = message.get("tool_calls") or []

    # Negative case: must NOT call tools
    if not case.expected_tools:
        if tool_calls:
            tc_count = len(tool_calls) if isinstance(tool_calls, list) else 1
            return False, f"Expected no tool calls, got {tc_count}"
        raw_content = message.get("content")
        if isinstance(raw_content, list):
            text_content = " ".join(
                p.get("text", "") for p in raw_content if isinstance(p, dict) and isinstance(p.get("text"), str)
            )
        elif isinstance(raw_content, str):
            text_content = raw_content
        else:
            text_content = ""
        if not text_content.strip():
            return False, "Empty text response on non-tool question"
        return True, ""

    if not isinstance(tool_calls, list) or not tool_calls:
        return False, "No structured tool_calls returned (model leaked text or stopped)"

    known_tools = _index_tools(case.tools)
    called_names: list[str] = []
    parsed_by_name: dict[str, list[dict[str, Any]]] = {}

    for tc in tool_calls:
        if not isinstance(tc, dict):
            return False, "Malformed tool_call entry"
        if not tc.get("id"):
            return False, "Missing tool_call.id"
        fn = tc.get("function")
        if not isinstance(fn, dict):
            return False, "Missing tool_call.function"
        name = fn.get("name", "")
        raw_args = fn.get("arguments")
        if not isinstance(raw_args, str):
            return False, f"tool_call '{name}' arguments must be JSON string, got {type(raw_args).__name__}"
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError as exc:
            return False, f"Invalid JSON arguments for '{name}': {exc.msg}"
        if not isinstance(parsed, dict):
            return False, f"Arguments for '{name}' must decode to JSON object"

        if known_tools and name not in known_tools:
            return False, f"Unknown tool '{name}' not in declared tools {sorted(known_tools)}"
        if name in known_tools:
            val_errs = _validate_arguments(name, parsed, known_tools[name])
            if val_errs:
                return False, val_errs[0]

        called_names.append(name)
        parsed_by_name.setdefault(name, []).append(parsed)

    expected_counts: dict[str, int] = {}
    for exp_tool in case.expected_tools:
        expected_counts[exp_tool] = expected_counts.get(exp_tool, 0) + 1

    for exp_tool, min_count in expected_counts.items():
        actual_calls = parsed_by_name.get(exp_tool, [])
        if len(actual_calls) < min_count:
            if min_count == 1:
                return False, f"Expected tool '{exp_tool}', got {called_names}"
            return False, f"Expected at least {min_count} calls to '{exp_tool}', got {len(actual_calls)}"
        req_args = case.required_args.get(exp_tool, [])
        sub_checks = case.arg_substrings.get(exp_tool, {})
        for args in actual_calls:
            for req_arg in req_args:
                if req_arg not in args or args[req_arg] is None:
                    return False, f"Missing expected arg '{req_arg}' for '{exp_tool}'"
        if sub_checks:
            str_checks = {k: v for k, v in sub_checks.items() if isinstance(v, str)}
            list_checks = {k: v for k, v in sub_checks.items() if isinstance(v, list)}
            if str_checks:
                matched_any = any(
                    all(needle.lower() in str(args.get(arg_key, "")).lower() for arg_key, needle in str_checks.items())
                    for args in actual_calls
                )
                if not matched_any:
                    first_args = actual_calls[0]
                    for arg_key, needle in str_checks.items():
                        actual_val = str(first_args.get(arg_key, ""))
                        if needle.lower() not in actual_val.lower():
                            return False, f"Arg '{arg_key}' expected substring '{needle}', got {actual_val[:60]!r}"
            for arg_key, needles in list_checks.items():
                matched_indices: set[int] = set()
                for needle in needles:
                    hits = [
                        idx for idx, args in enumerate(actual_calls)
                        if needle.lower() in str(args.get(arg_key, "")).lower()
                    ]
                    if not hits:
                        got_vals = [str(args.get(arg_key, ""))[:40] for args in actual_calls]
                        return False, f"Arg '{arg_key}' expected substring '{needle}' across calls, got {got_vals!r}"
                    matched_indices.update(hits)
                if len(matched_indices) < len(needles):
                    got_vals = [str(args.get(arg_key, ""))[:40] for args in actual_calls]
                    return False, f"Arg '{arg_key}' expected distinct calls matching {needles!r}, got {got_vals!r}"

    return True, ""


async def _run_single_case(
    client: httpx.AsyncClient,
    model: str,
    case: BenchCase,
    mode: str,
    temperature: float,
    max_tokens: int | None,
) -> CaseOutcome:
    payload: dict[str, Any] = {
        "model": model,
        "messages": case.messages,
        "tools": case.tools,
        "temperature": temperature,
        "stream": case.stream,
    }
    if max_tokens is not None and max_tokens > 0:
        payload["max_tokens"] = max_tokens

    t0 = time.perf_counter()
    try:
        resp = await client.post("/v1/chat/completions", json=payload)
        latency_ms = (time.perf_counter() - t0) * 1000.0
    except Exception as exc:
        return CaseOutcome(
            case_id=case.case_id,
            category=case.category,
            mode=mode,
            passed=False,
            http_status=0,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            error=f"Connection error: {exc}",
        )

    rules_hdr = resp.headers.get("x-callbrace-rules", "")
    rules = [r for r in rules_hdr.split(",") if r] if rules_hdr else []

    if case.stream and resp.status_code < 400:
        body = _parse_sse_to_completion(resp.text)
    else:
        try:
            body = resp.json()
        except Exception:
            body = {"error": {"message": resp.text[:400]}}

    passed, err = evaluate_response(case, resp.status_code, body)

    finish_reason = ""
    completion_tokens: int | None = None
    reasoning_preview = ""
    preview = ""

    if isinstance(body, dict):
        choices = body.get("choices") or []
        if choices and isinstance(choices[0], dict):
            finish_reason = str(choices[0].get("finish_reason") or "")
            msg = choices[0].get("message") or {}
        else:
            msg = {}
        usage = body.get("usage")
        if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int) and not isinstance(usage.get("completion_tokens"), bool):
            completion_tokens = usage["completion_tokens"]

        if not passed:
            raw_reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
            if isinstance(raw_reasoning, str) and raw_reasoning:
                reasoning_preview = raw_reasoning[:400]
            if resp.status_code >= 400:
                preview = resp.text[:1000]
            else:
                try:
                    preview = json.dumps(
                        {
                            "content": (msg.get("content") or "")[:800],
                            "tool_calls": msg.get("tool_calls"),
                        },
                        ensure_ascii=False,
                    )[:1200]
                except Exception:
                    preview = str(body)[:800]

    return CaseOutcome(
        case_id=case.case_id,
        category=case.category,
        mode=mode,
        passed=passed,
        http_status=resp.status_code,
        latency_ms=round(latency_ms, 1),
        error=err,
        rules_applied=rules,
        finish_reason=finish_reason,
        completion_tokens=completion_tokens,
        reasoning_preview=reasoning_preview,
        raw_preview=preview,
    )


def _md_code_cell(val: Any) -> str:
    s = str(val if val is not None else "").replace("\r", " ").replace("\n", " ").replace("|", "\\|")
    s = s.replace("`", "'")
    return s


def _write_checkpoint(output_dir: Path, all_results: dict[str, Any]) -> tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "bench_results.json"
    md_path = output_dir / "reddit_table.md"
    fail_path = output_dir / "bench_failures.md"

    md_lines = [
        "| Model | Direct Pass Rate | With CallBrace | Delta |",
        "| :--- | :---: | :---: | :---: |",
    ]
    fail_lines = ["# CallBrace Failure Diagnostic Log\n"]

    for model, mdata in all_results["models"].items():
        safe_model = _md_code_cell(model)
        d_str = f"{mdata['direct_pass']}/{mdata['total']} ({mdata['direct_pct']}%)"
        p_str = f"{mdata['callbrace_pass']}/{mdata['total']} ({mdata['callbrace_pct']}%)"
        sign = "+" if mdata["delta_pct"] >= 0 else ""
        delta_str = f"{sign}{mdata['delta_pct']}%"
        md_lines.append(f"| `{safe_model}` | {d_str} | {p_str} | **{delta_str}** |")

        cb_fails = [c for c in mdata.get("callbrace_cases", []) if not c.get("passed")]
        if cb_fails:
            fail_lines.append(f"## `{safe_model}` — {len(cb_fails)} fail(s) ({p_str})\n")
            for c in cb_fails:
                rules_s = _md_code_cell(", ".join(c.get("rules_applied") or []) or "none")
                tok_s = c.get("completion_tokens")
                fail_lines.append(
                    f"- **`{_md_code_cell(c['case_id'])}`** | HTTP `{c.get('http_status')}` | "
                    f"finish=`{_md_code_cell(c.get('finish_reason') or '?')}` | tokens=`{tok_s}` | rules=`{rules_s}`\n"
                    f"  - Error: `{_md_code_cell(c.get('error'))}`"
                )
                if c.get("reasoning_preview"):
                    fail_lines.append(f"  - Reasoning: `{_md_code_cell(c['reasoning_preview'])}`")
                if c.get("raw_preview"):
                    fail_lines.append(f"  - Raw: `{_md_code_cell(c['raw_preview'])}`")
            fail_lines.append("")

    for target_path, content in (
        (json_path, json.dumps(all_results, indent=2, ensure_ascii=False)),
        (md_path, "\n".join(md_lines) + "\n"),
        (fail_path, "\n".join(fail_lines) + "\n"),
    ):
        tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, target_path)
    return json_path, md_path, fail_path


async def run_benchmark(
    *,
    upstream_url: str,
    models: list[str],
    suite: str = "core",
    categories: list[str] | None = None,
    limit: int | None = None,
    temperature: float = 0.0,
    max_tokens: int | None = 1024,
    timeout: float = 45.0,
    output_dir: Path | None = None,
    resume: bool = False,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Run the benchmark suite DIRECT vs THROUGH CALLBRACE for each model."""
    console = Console()
    cases = get_bench_cases(suite=suite)
    if categories:
        allowed = set(categories)
        cases = [c for c in cases if c.category in allowed]
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(f"Invalid benchmark timeout={timeout!r}: must be a finite number > 0")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError(f"Invalid benchmark temperature={temperature!r}: must be a finite number >= 0")
    if max_tokens is not None and max_tokens < 1:
        raise ValueError(f"Invalid benchmark max_tokens={max_tokens!r}: must be >= 1 or None")
    if limit is not None:
        if limit < 1:
            raise ValueError(f"Invalid benchmark limit={limit!r}: must be >= 1")
        cases = cases[:limit]

    cfg = ProxyConfig(upstream_url=upstream_url, timeout=timeout, api_key=api_key, log_repairs=False)
    app = create_app(cfg)

    headers: dict[str, str] = {"content-type": "application/json"}
    if api_key:
        headers["authorization"] = f"Bearer {api_key}"

    all_results: dict[str, Any] = {
        "upstream": cfg.normalized_upstream,
        "suite": suite,
        "categories": sorted(set(categories)) if categories else None,
        "total_cases": len(cases),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "timeout": timeout,
        "limit": limit,
        "models": {},
    }

    if resume and output_dir is not None:
        existing_json = output_dir / "bench_results.json"
        if existing_json.exists():
            try:
                loaded = json.loads(existing_json.read_text(encoding="utf-8"))
                meta_match = (
                    loaded.get("upstream") == all_results["upstream"]
                    and loaded.get("suite") == all_results["suite"]
                    and loaded.get("categories") == all_results["categories"]
                    and loaded.get("total_cases") == all_results["total_cases"]
                    and loaded.get("temperature") == all_results["temperature"]
                    and loaded.get("max_tokens") == all_results["max_tokens"]
                    and loaded.get("timeout") == all_results["timeout"]
                    and loaded.get("limit") == all_results["limit"]
                )
                if not meta_match:
                    console.print(
                        f"[yellow]Ignoring stale checkpoint {existing_json}[/yellow] "
                        "(upstream/suite/total_cases/max_tokens mismatch)."
                    )
                elif isinstance(loaded.get("models"), dict):
                    valid_models: dict[str, Any] = {}
                    for m_name, m_data in loaded["models"].items():
                        if (
                            isinstance(m_name, str)
                            and isinstance(m_data, dict)
                            and isinstance(m_data.get("direct"), dict)
                            and isinstance(m_data.get("callbrace"), dict)
                            and isinstance(m_data["direct"].get("cases"), list)
                            and isinstance(m_data["callbrace"].get("cases"), list)
                        ):
                            valid_models[m_name] = m_data
                    all_results["models"].update(valid_models)
                    console.print(
                        f"[yellow]Resuming from {existing_json}[/yellow]: "
                        f"skipping {len(all_results['models'])} completed model(s)."
                    )
            except Exception as exc:
                console.print(f"[red]Warning: could not read existing checkpoint ({exc})[/red]")

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            base_url=cfg.normalized_upstream,
            timeout=httpx.Timeout(timeout),
            headers=headers,
            follow_redirects=False,
            event_hooks={"request": [ssrf_connect_guard]},
        ) as direct_client, httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8787",
            timeout=httpx.Timeout(timeout),
            headers=headers,
        ) as proxy_client:
            for model in models:
                if resume and model in all_results["models"]:
                    console.print(f"\n[dim]Skipping {model} (already in checkpoint)[/dim]")
                    continue

                console.print(
                    f"\n[bold cyan]Benchmarking {model}[/bold cyan] "
                    f"({len(cases)} cases, max_tokens={max_tokens}, timeout={timeout}s)..."
                )
                direct_outcomes: list[CaseOutcome] = []
                proxy_outcomes: list[CaseOutcome] = []

                for idx, case in enumerate(cases, start=1):
                    d_res = await _run_single_case(
                        direct_client, model, case, "direct", temperature, max_tokens
                    )
                    p_res = await _run_single_case(
                        proxy_client, model, case, "callbrace", temperature, max_tokens
                    )
                    direct_outcomes.append(d_res)
                    proxy_outcomes.append(p_res)

                    d_mark = "[green]PASS[/green]" if d_res.passed else "[red]FAIL[/red]"
                    p_mark = "[green]PASS[/green]" if p_res.passed else "[red]FAIL[/red]"
                    extra = f" ({', '.join(p_res.rules_applied)})" if p_res.rules_applied else ""
                    if not p_res.passed and p_res.error:
                        extra += f" [dim red]| {p_res.error[:70]}[/dim red]"
                    console.print(
                        f"  [{idx:02d}/{len(cases):02d}] {case.case_id:<28} direct={d_mark}  callbrace={p_mark}{extra}"
                    )

                direct_pass = sum(1 for o in direct_outcomes if o.passed)
                proxy_pass = sum(1 for o in proxy_outcomes if o.passed)
                all_results["models"][model] = {
                    "direct_pass": direct_pass,
                    "callbrace_pass": proxy_pass,
                    "total": len(cases),
                    "direct_pct": round(100.0 * direct_pass / len(cases), 1) if cases else 0.0,
                    "callbrace_pct": round(100.0 * proxy_pass / len(cases), 1) if cases else 0.0,
                    "delta_pct": round(100.0 * (proxy_pass - direct_pass) / len(cases), 1) if cases else 0.0,
                    "direct_cases": [asdict(o) for o in direct_outcomes],
                    "callbrace_cases": [asdict(o) for o in proxy_outcomes],
                }

                # Save incremental checkpoint after every model!
                if output_dir is not None:
                    json_path, _, fail_path = _write_checkpoint(output_dir, all_results)
                    console.print(f"  [dim]Checkpoint saved -> {json_path} (+ {fail_path.name})[/dim]")

    # Render Rich summary table
    table = Table(title="CallBrace Benchmark Summary (Direct vs CallBrace)")
    table.add_column("Model", style="bold")
    table.add_column("Direct", justify="right")
    table.add_column("CallBrace", justify="right")
    table.add_column("Delta", justify="right", style="bold green")

    for model, mdata in all_results["models"].items():
        d_str = f"{mdata['direct_pass']}/{mdata['total']} ({mdata['direct_pct']}%)"
        p_str = f"{mdata['callbrace_pass']}/{mdata['total']} ({mdata['callbrace_pct']}%)"
        sign = "+" if mdata["delta_pct"] >= 0 else ""
        delta_str = f"{sign}{mdata['delta_pct']}%"
        table.add_row(model, d_str, p_str, delta_str)

    console.print()
    console.print(table)

    if output_dir is not None:
        json_path, md_path, fail_path = _write_checkpoint(output_dir, all_results)
        console.print(f"\nSaved [bold]{json_path}[/bold], [bold]{md_path}[/bold], and [bold]{fail_path}[/bold]")

    return all_results


def run_benchmark_sync(**kwargs: Any) -> dict[str, Any]:
    return asyncio.run(run_benchmark(**kwargs))
