# CallBrace

[![PyPI version](https://img.shields.io/pypi/v/callbrace.svg)](https://pypi.org/project/callbrace/)
[![Python 3.10+](https://img.shields.io/pypi/pyversions/callbrace.svg)](https://pypi.org/project/callbrace/)
[![CI Tests](https://github.com/gorbenborgen-maker/callbrace/actions/workflows/ci.yml/badge.svg)](https://github.com/gorbenborgen-maker/callbrace/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Drop-in OpenAI-compatible repair proxy and multi-backend router for local LLM tool calling and MCP schemas.**

Sit CallBrace between your OpenAI-compatible client (tested live with **OpenCode Desktop**, **Continue** in VS Code Agent mode, and **Open WebUI**) and your local inference servers (tested live with **Ollama**, **`llama-server`**, and **LM Studio**; compatible with any OpenAI-style backend) to catch and repair the protocol bugs that make local agents crash, return HTTP 400/500, loop endlessly, or leak tool calls as raw text.

100% local, zero telemetry, zero external LLM calls, MIT licensed.

```bash
pip install callbrace
callbrace serve --upstream http://127.0.0.1:11434 --port 8787 --trace
```

## What's New in v2.1.0

- **Smart Stream Buffering (`--smart-stream`):** Streams plain-text answers live token-by-token instead of holding the full response when `tools` are attached, while still buffering and repairing tool calls automatically.
- **Structured Outputs Repair (`response_format`: `json_object` & `json_schema`):** Sanitizes `json_schema` for local GBNF backends, strips `<think>`/fences, repairs malformed JSON/Python dicts, and runs a 1-shot self-healing retry if required fields are missing.
- **`tool_choice` Enforcement (`none`, `required`, specific function):** Enforces explicit tool choices in both `prompt_tools` mode and 1-shot self-healing retries.
- **Auto-Detect Config (`callbrace init-config --detect`) & Hot-Reload:** Probes local Ollama, `llama-server`, LM Studio, and vLLM ports to write `callbrace.toml` automatically, and hot-reloads config changes without restarting `callbrace serve`.
- **Web Inspector Context Warnings & Sanitized Trace Export:** Shows `prompt_tokens` and **Context truncation risk** warnings in `/_callbrace/ui` and `--trace`, plus **Copy Sanitized Trace** / **Download JSON** (`/_callbrace/traces/{id}/export`) with automatic API-key redaction for bug reports.
- **GHCR Docker Image & Compose Stack:** Added `.github/workflows/docker.yml` (`ghcr.io/gorbenborgen-maker/callbrace:latest`) and a ready-to-run `docker-compose.yml` for CallBrace + Open WebUI.

### Also in v2.0.0

- **Available on PyPI (`pip install callbrace`):** Install in one command on Python 3.10+ or run via the included non-root `Dockerfile`.
- **Multi-Backend Router & `callbrace.toml`:** Route Ollama (`11434`), `llama-server` (`8080`), and LM Studio (`1234`) behind a single `http://127.0.0.1:8787/v1` endpoint using `<backend>/<model>` prefixes (e.g. `ollama/gemma3:12b`, `lmstudio/gemma-3-12b-it`), per-model glob overrides (`prompt_tools`, `max_retries`, `timeout`), live `/v1/models` aggregation, and `callbrace check --config callbrace.toml`.
- **Built-In Live Web Inspector (`/_callbrace/ui`) + CLI `--trace`:** Zero-CDN dark-mode web UI and Rich terminal panels showing every request, which repair rules fired, and a side-by-side diff of raw upstream output vs. repaired `tool_calls`.
- **Hard MCP & Agent Benchmark Suite (`--suite mcp-hard`):** 12 harder real-world cases (Continue-style content-part arrays, deeply nested `$defs`/`$ref`+`anyOf`+empty-object MCP schemas, parallel multi-tool calls, and Turn-3 chains) alongside the 30-case `--suite core`.
- **Open WebUI Native Function Calling & Parallel `tool_call` Fixes:** Verified end-to-end with Open WebUI (Docker) and `ollama/gemma3:12b`, adding Turn-2 anti-loop `<tool_result>` guidance and parallel ```` ```tool_call ```` fence extraction.

## Real-World Benchmark (`--suite core`, 28 Runs Across 3 Backends, 840 Cases)

Every number below was measured on a single local machine (**RTX 5080**, `temperature=0.0`, `max_tokens=1024`) using CallBrace's built-in 30-case `core` agentic & MCP suite (6 categories: basic agent actions, nested JSON arguments, quirky MCP schemas, multi-turn tool histories, multi-tool & negative selection, and tricky code/regex escaping).

- **Combined (28 runs, 840 cases):** `423/840 (50.4%)` Direct -> **`825/840 (98.2%)` CallBrace** (**+402 rescued, +47.9 pp**)
- **Ollama (20 models, 600 cases):** `365/600 (60.8%)` Direct -> **`591/600 (98.5%)` CallBrace** (**+226 rescued, +37.7 pp**; 16/20 at 30/30, all 20 >= 90%)
- **`llama.cpp` (`llama-server --jinja`, 6 GGUF families, 180 cases):** `56/180 (31.1%)` Direct -> **`174/180 (96.7%)` CallBrace** (**+118 rescued, +65.6 pp**; 3/6 at 30/30, all 6 >= 90%)
- **LM Studio (`0.4.32`, 2 GGUF models, 60 cases):** `2/60 (3.3%)` Direct -> **`60/60 (100.0%)` CallBrace** (**+58 rescued, +96.7 pp**; 2/2 at 30/30)

### Ollama (20 Models)

![CallBrace Ollama 20-Model Benchmark](docs/assets/benchmark_ollama_20.png)

| Model | Direct | CallBrace | Delta |
| :--- | :---: | :---: | :---: |
| `gemma3:12b` | 0/30 (0.0%) | **30/30 (100.0%)** | +100.0 pp |
| `qwen2.5-coder:7b` | 1/30 (3.3%) | **30/30 (100.0%)** | +96.7 pp |
| `qwen2.5-coder:14b` | 1/30 (3.3%) | **30/30 (100.0%)** | +96.7 pp |
| `deepseek-r1:8b` | 1/30 (3.3%) | **30/30 (100.0%)** | +96.7 pp |
| `deepseek-r1:14b` | 1/30 (3.3%) | **30/30 (100.0%)** | +96.7 pp |
| `phi4-mini:3.8b` | 5/30 (16.7%) | **30/30 (100.0%)** | +83.3 pp |
| `llama3.2:3b` | 14/30 (46.7%) | **27/30 (90.0%)** | +43.3 pp |
| `qwen2.5:3b` | 21/30 (70.0%) | **28/30 (93.3%)** | +23.3 pp |
| `mistral:7b` | 24/30 (80.0%) | **30/30 (100.0%)** | +20.0 pp |
| `llama3.1:8b` | 22/30 (73.3%) | **28/30 (93.3%)** | +20.0 pp |
| `gemma4:12b` | 27/30 (90.0%) | **30/30 (100.0%)** | +10.0 pp |
| `qwen2.5:7b` | 27/30 (90.0%) | **30/30 (100.0%)** | +10.0 pp |
| `qwen3:8b` | 27/30 (90.0%) | **30/30 (100.0%)** | +10.0 pp |
| `qwen3.5:9b` | 28/30 (93.3%) | **30/30 (100.0%)** | +6.7 pp |
| `mistral-small:24b` | 28/30 (93.3%) | **30/30 (100.0%)** | +6.7 pp |
| `lfm3:1.7b` | 28/30 (93.3%) | **30/30 (100.0%)** | +6.7 pp |
| `gpt-oss:20b` | 28/30 (93.3%) | **30/30 (100.0%)** | +6.7 pp |
| `devstral:24b` | 28/30 (93.3%) | **30/30 (100.0%)** | +6.7 pp |
| `ministral-3:14b` | 28/30 (93.3%) | **30/30 (100.0%)** | +6.7 pp |
| `ministral-3:8b` | 26/30 (86.7%) | **28/30 (93.3%)** | +6.7 pp |
| **Total (20 models)** | **365/600 (60.8%)** | **591/600 (98.5%)** | **+37.7 pp** |

### `llama.cpp` (`llama-server --jinja`, 6 GGUF Models)

![CallBrace llama.cpp 6-Model Benchmark](docs/assets/benchmark_llamacpp_6.png)

| Model (GGUF Q4_K_M) | Direct | CallBrace | Delta |
| :--- | :---: | :---: | :---: |
| `bartowski/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M` | 1/30 (3.3%) | **30/30 (100.0%)** | +96.7 pp |
| `bartowski/google_gemma-3-12b-it-GGUF:Q4_K_M` | 1/30 (3.3%) | **30/30 (100.0%)** | +96.7 pp |
| `bartowski/Mistral-7B-Instruct-v0.3-GGUF:Q4_K_M` | 1/30 (3.3%) | **29/30 (96.7%)** | +93.3 pp |
| `bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF:Q4_K_M` | 1/30 (3.3%) | **27/30 (90.0%)** | +86.7 pp |
| `Qwen/Qwen3-8B-GGUF:Q4_K_M` | 27/30 (90.0%) | **30/30 (100.0%)** | +10.0 pp |
| `bartowski/Meta-Llama-3.1-8B-Instruct-GGUF:Q4_K_M` | 25/30 (83.3%) | **28/30 (93.3%)** | +10.0 pp |
| **Total (6 models)** | **56/180 (31.1%)** | **174/180 (96.7%)** | **+65.6 pp** |

### LM Studio (`0.4.32`, 2 GGUF Models)

| Model (GGUF Q4_K_M) | Direct | CallBrace | Delta |
| :--- | :---: | :---: | :---: |
| `qwen2.5-coder-7b-instruct` | 1/30 (3.3%) | **30/30 (100.0%)** | +96.7 pp |
| `gemma-3-12b-it` | 1/30 (3.3%) | **30/30 (100.0%)** | +96.7 pp |
| **Total (2 models)** | **2/60 (3.3%)** | **60/60 (100.0%)** | **+96.7 pp** |

## Hard MCP & Agent Benchmark (`--suite mcp-hard`, 8 Ollama Models, 96 Cases)

![CallBrace Benchmark — mcp-hard (8 Ollama Models)](docs/assets/benchmark_mcp_hard_8.png)

Tested on RTX 5080 (`temperature=0.0`, `max_tokens=1024`) across 12 harder real-world cases: deeply nested `$defs`/`$ref` + `anyOf` + empty-object MCP schemas, Continue-style content-part arrays, parallel multi-tool calls, broken Turn-3 histories, and negative no-tool Turn-3 checks.

**Combined (`--suite mcp-hard`):** `38/96 (39.6%)` Direct -> **`88/96 (91.7%)` CallBrace** (**+50 rescued, +52.1 pp**; all 8 remaining misses are genuine model errors — refusals, prose replies, missing second parallel tool, or redundant Turn-3 calls).

| Model | Direct | With CallBrace | Delta |
| :--- | :---: | :---: | :---: |
| `gemma3:12b` | 0/12 (0.0%) | **12/12 (100.0%)** | +100.0 pp |
| `qwen2.5-coder:7b` | 1/12 (8.3%) | **11/12 (91.7%)** | +83.3 pp |
| `qwen2.5-coder:14b` | 1/12 (8.3%) | **11/12 (91.7%)** | +83.3 pp |
| `deepseek-r1:8b` | 1/12 (8.3%) | **10/12 (83.3%)** | +75.0 pp |
| `qwen3:8b` | 9/12 (75.0%) | **12/12 (100.0%)** | +25.0 pp |
| `gemma4:12b` | 9/12 (75.0%) | **12/12 (100.0%)** | +25.0 pp |
| `llama3.1:8b` | 9/12 (75.0%) | **11/12 (91.7%)** | +16.7 pp |
| `mistral:7b` | 8/12 (66.7%) | **9/12 (75.0%)** | +8.3 pp |

## Verified Live Coding Agents & Clients

We only list clients we actually tested end-to-end on real workspaces:

| Client | Status | Verified Models & Observations |
| :--- | :---: | :--- |
| **OpenCode Desktop (v2)** | Verified | Tested with `gemma3:12b` (fails directly on Ollama with `does not support tools`), `qwen2.5-coder:7b`, and `deepseek-r1:8b`. All three invoked OpenCode's native `Glob` tool and summarized the workspace through CallBrace. |
| **Continue (VS Code, Agent mode)** | Verified | Tested with `gemma3:12b` invoking Continue's native `ls` tool cleanly. Live testing caught Continue sending OpenAI content-part arrays (`[{"type": "text", "text": "..."}]`), fixed via `req_flatten_text_content_parts`. |
| **Open WebUI (Docker, Native Function Calling)** | Verified | Tested with `ollama/gemma3:12b` via `http://host.docker.internal:8787/v1`. CallBrace sanitized Open WebUI's tool schema, executed `get_current_time`, and returned a clean Turn-2 answer (live testing also caught and fixed a Turn-2 `<tool_result>` repeat-call loop in `prompt_tools.py`). |
| **Cline (VS Code)** | Known Upstream Blocker | Cline's `OpenAI Compatible` provider currently throws `Invalid URL` on `http://127.0.0.1` / `http://localhost` due to an upstream Cline URL validator bug ([cline/cline#11216](https://github.com/cline/cline/issues/11216)), unrelated to CallBrace. |

## Setup & Usage Guides

### Step 1: Install CallBrace

Requires Python 3.10+. Install directly from PyPI:

```bash
pip install callbrace
# or run without installing globally via uv:
uvx callbrace serve --upstream http://127.0.0.1:11434 --port 8787 --smart-stream --trace
```

Or install from source:

```bash
git clone https://github.com/gorbenborgen-maker/callbrace.git
cd callbrace
pip install -e .
```

Or run in Docker (prebuilt GHCR image or local `docker-compose.yml` with Open WebUI):

```bash
docker run --rm -p 8787:8787 ghcr.io/gorbenborgen-maker/callbrace:latest serve --host 0.0.0.0 --upstream http://host.docker.internal:11434 --smart-stream

# Or start CallBrace + Open WebUI together:
docker compose up -d
```

### Step 2: Start CallBrace

#### Option A: Single Backend (Fastest Start)

For **Ollama** — set `OLLAMA_CONTEXT_LENGTH=32768` first so coding agents don't silently truncate long tool schemas:

```bash
# Linux / macOS
export OLLAMA_CONTEXT_LENGTH=32768

# Windows PowerShell (persistent user env var, then restart Ollama)
[Environment]::SetEnvironmentVariable("OLLAMA_CONTEXT_LENGTH", "32768", "User")

callbrace check --upstream http://127.0.0.1:11434
callbrace serve --upstream http://127.0.0.1:11434 --port 8787 --trace
```

For **`llama-server`**:

```bash
llama-server -hf bartowski/google_gemma-3-12b-it-GGUF:Q4_K_M --jinja -c 32768 --port 8080
callbrace serve --upstream http://127.0.0.1:8080 --port 8787 --trace
```

For **LM Studio (`0.4.32`)** — open **Model Server** in the left sidebar and toggle **Running** on port `1234`:

```bash
callbrace check --upstream http://127.0.0.1:1234
callbrace serve --upstream http://127.0.0.1:1234 --port 8787 --trace
```

#### Option B: Multi-Backend Router (`callbrace.toml`)

Route Ollama, `llama-server`, and LM Studio behind one `http://127.0.0.1:8787/v1` endpoint with per-model overrides and live `/v1/models` aggregation:

```bash
callbrace init-config --detect
callbrace check --config callbrace.toml
callbrace serve --config callbrace.toml --trace
```

Edits to `callbrace.toml` are hot-reloaded automatically without restarting CallBrace.

Example `callbrace.toml` (full template in [`callbrace.example.toml`](callbrace.example.toml)):

```toml
[server]
upstream = "http://127.0.0.1:11434"   # default fallback backend

[backends.ollama]
url = "http://127.0.0.1:11434"

[backends.llamacpp]
url = "http://127.0.0.1:8080"

[backends.lmstudio]
url = "http://127.0.0.1:1234"

[models."gemma-3-*"]
backend = "lmstudio"
prompt_tools = true
```

Request any model with a `<backend>/<model>` prefix (such as `ollama/gemma3:12b`, `lmstudio/gemma-3-12b-it`, or `llamacpp/Qwen3-8B`), or omit the prefix to route to `[server].upstream` (or a matching `[models."..."]` rule).

### Step 3: Inspect Live Repairs (Web Inspector & CLI `--trace`)

![CallBrace Live Web Inspector](docs/inspector_ui.png)

While CallBrace is running, open the zero-CDN local Web Inspector:

```text
http://127.0.0.1:8787/_callbrace/ui
```

Useful local inspection endpoints:
- `/_callbrace/ui` — live dark-mode Web Inspector with raw-vs-repaired diffs
- `/_callbrace/stats` — cumulative repair counters and rescue metrics
- `/_callbrace/routes` — active backend routing table (API keys masked)
- `/_callbrace/traces` — recent trace ring buffer with `prompt_tokens` and context truncation warnings (`GET` to inspect, `DELETE` to clear)
- `/_callbrace/traces/{id}/export` — redacted, GitHub-Issue-ready JSON export (also available via **Copy Sanitized Trace** in the UI)

### Step 4: Connect Your Client

Point any OpenAI-compatible client to `http://127.0.0.1:8787/v1` with any non-empty placeholder API key (e.g. `callbrace`).

#### OpenCode Desktop (`~/.config/opencode/opencode.jsonc`)

Create or update `~/.config/opencode/opencode.jsonc` (on Windows, save as UTF-8 without BOM):

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "callbrace": {
      "name": "CallBrace Local",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "http://127.0.0.1:8787/v1",
        "apiKey": "callbrace"
      },
      "models": {
        "gemma3:12b": {
          "name": "gemma3:12b (CallBrace)",
          "tool_call": true
        },
        "qwen2.5-coder:7b": {
          "name": "qwen2.5-coder:7b (CallBrace)",
          "tool_call": true
        },
        "deepseek-r1:8b": {
          "name": "deepseek-r1:8b (CallBrace)",
          "tool_call": true
        }
      }
    }
  }
}
```

#### Continue (VS Code, Agent mode — `~/.continue/config.yaml`)

```yaml
name: Local CallBrace Config
version: 1.0.0
schema: v1
models:
  - name: CallBrace gemma3:12b
    provider: openai
    model: gemma3:12b
    apiBase: http://127.0.0.1:8787/v1
    apiKey: callbrace
    roles:
      - chat
      - edit
      - apply
    capabilities:
      - tool_use
```

#### Open WebUI (Docker — Native Function Calling)

Bind CallBrace to `0.0.0.0` so the Docker container can reach it:

```bash
callbrace serve --host 0.0.0.0 --config callbrace.toml --trace
```

In Open WebUI:
1. Go to **Admin Panel -> Settings -> Connections -> OpenAI API** and add `http://host.docker.internal:8787/v1` with any placeholder API key (e.g. `local`).
2. Select a routed model such as `ollama/gemma3:12b`.
3. Under **Controls -> Advanced Params -> Function Calling**, select **Native**.

#### Python / OpenAI SDK (Custom Agents & MCP Clients)

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8787/v1",
    api_key="callbrace",
)

resp = client.chat.completions.create(
    model="gemma3:12b",  # or "ollama/gemma3:12b" when using --config callbrace.toml
    messages=[{"role": "user", "content": "List files in the current directory"}],
    tools=[...],
)
```

### Step 5: Run Your Own Benchmark

```bash
# Core 30-case suite
callbrace bench --upstream http://127.0.0.1:11434 --models gemma3:12b --suite core

# Hard 12-case MCP & parallel-tool torture suite
callbrace bench --upstream http://127.0.0.1:11434 --models gemma3:12b --suite mcp-hard

# Full 42-case suite
callbrace bench --upstream http://127.0.0.1:11434 --models gemma3:12b --suite all
```

## What CallBrace Fixes Automatically

| Layer | Failure Mode | What CallBrace Does |
| :--- | :--- | :--- |
| **MCP & GBNF Schemas** | `llama-server` crashes or locks out keys on missing `type`, `{"not": {}}`, `anyOf` nullable, `$defs`/`$ref`, `type: ["string", "null"]`, or nested `{"type": "object", "properties": {}}` | Sanitizes schemas and opens empty nested object properties (`additionalProperties: true`) before forwarding upstream |
| **Turn-2 History & Content Parts** | Ollama HTTP 400 on object `arguments` in history; strict Jinja templates rejecting orphaned `role: "tool"` or consecutive `user` turns; clients like Continue sending text-only OpenAI content-part arrays `[{"type": "text", "text": "..."}]` | Normalizes historical `arguments` to JSON strings, links missing `tool_call_id`s, rescues orphaned tool outputs, merges consecutive roles, and flattens text-only content-part arrays (preserving multimodal `image_url` parts) |
| **Unsupported Native `tools` & Turn-2 Loops** | Models/templates that return HTTP 400 (`does not support tools`, `unable to generate parser for this template`), silently ignore `tools`, or infinitely re-call a tool after `<tool_result>` (`gemma3`, `deepseek-r1`, `phi4-mini`, `Mistral-7B-Instruct-v0.3` GGUF) | Automatically switches to compact `<tool_call>` prompt-tools mode with explicit post-`<tool_result>` stop guidance and caches the fallback per model |
| **Leaked Inline & Parallel Calls** | Local models emit `<tool_call>...</tool_call>`, nested XML `<name>...</name><arguments>...</arguments>`, `<function name="..." arguments='...'/>`, `<function=name>{...}</function>`, `[TOOL_CALLS]`, `tool_name[ARGS]{...}`, fenced ```` ```tool_call ````/```` ```json ````, or bare JSON in `content` / `reasoning_content` | Extracts single and parallel calls into spec-compliant OpenAI `tool_calls` with `finish_reason: "tool_calls"` |
| **Malformed JSON & Python Dicts** | Trailing commas, unescaped newlines or inner quotes in code strings, truncated braces, double-encoded JSON, Python single-quoted dicts, mixed JSON `true`/`false`/`null` + single quotes | Zero-dependency deterministic JSON repair, optional-`null` stripping, nested-args unwrapping, and scalar type coercion (`"42"` -> `42`, `"false"` -> `false`) |
| **Upstream HTTP 500 Parse Crashes** | Local servers return HTTP 500 when a model emits invalid JSON inside a native tool call | Catches retryable backend parser 500s and runs a 1-shot RFC-8259 self-healing retry |
| **Streaming Drops** | Local backends drop or corrupt `tool_calls` delta chunks on `stream: true` | Unstreams tool requests upstream, repairs cleanly, and re-emits valid OpenAI SSE chunks |
| **Schema Violations & Empty Replies** | Missing required params, schema-echo responses, minor tool-name typos (`readFile` vs `read_file`), or empty completions | Fuzzy-matches unambiguous tool names and runs a 1-shot silent self-healing retry with exact validation errors |

## What CallBrace Intentionally Does NOT Fix

CallBrace is a **protocol repair layer**, not a benchmark cheat. The remaining **15/840 failures (1.8%)** on `core` and **8/96 failures (8.3%)** on `mcp-hard` are genuine model reasoning mistakes that a proxy should never mask:

- **Tool hallucinations on general-knowledge or already-answered Turn-3 questions:** Models like `llama3.1:8b`, `llama3.2:3b`, and `mistral:7b` occasionally invent a redundant tool call instead of answering in plain text.
- **Wrong tool choice, missing parallel call, or prose refusal:** Smaller models sometimes call `list_dir` instead of `read_file`/`grep_search`, emit only one of two requested parallel calls, or answer in prose instead of calling a tool.
- **Truncated string content:** `llama3.2:3b` and `Meta-Llama-3.1-8B-Instruct-GGUF` occasionally truncate code strings mid-token (`"msg = "`).
- **Wrong argument value:** `DeepSeek-R1-Distill-Qwen-7B-GGUF` passed an incorrect regex pattern on `basic_03` and wrapped an enum string in extra quotes on `select_03`.

## Changelog & Tests

See [`CHANGELOG.md`](CHANGELOG.md) for the full release history.

```bash
python -m unittest discover -s tests -v
```

All 82 stdlib `unittest` regression tests run in ~0.35s with zero network calls.
