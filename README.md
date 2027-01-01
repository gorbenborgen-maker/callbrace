# CallBrace

[![PyPI version](https://img.shields.io/pypi/v/callbrace.svg)](https://pypi.org/project/callbrace/)
[![Python 3.10+](https://img.shields.io/pypi/pyversions/callbrace.svg)](https://pypi.org/project/callbrace/)
[![CI Tests](https://github.com/gorbenborgen-maker/callbrace/actions/workflows/ci.yml/badge.svg)](https://github.com/gorbenborgen-maker/callbrace/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/gorbenborgen-maker/callbrace/blob/main/LICENSE)

**Drop-in OpenAI / Anthropic / Responses repair proxy and multi-backend router for local LLM tool calling, MCP schemas, and Structured Outputs.**

Sit CallBrace between your coding agent or chat client (tested live with **OpenCode Desktop**, **Continue** in VS Code Agent mode, **Open WebUI**, and **Kilo Code** in VS Code; protocol adapters included for `/v1/responses` and `/v1/messages`) and your local inference servers (tested live with **Ollama**, **`llama-server`**, and **LM Studio**; compatible with any OpenAI-style backend) to catch and repair the protocol bugs that make local agents crash, return HTTP 400/500, loop endlessly, lose KV prefix cache, or leak tool calls as raw text.

100% local, zero telemetry, zero external LLM calls, zero heavy dependencies (no LiteLLM), Apache 2.0 licensed.

```bash
pip install callbrace
callbrace serve --upstream http://127.0.0.1:11434 --port 8787 --smart-stream --trace
```

## What's New in v2.2.0

- **OpenAI Responses API (`/v1/responses`) & Anthropic Messages API (`/v1/messages`) Adapters:** Zero-dependency native translators for Codex CLI / OpenAI Agents SDK and Claude Code / Anthropic SDK (including stateful SSE streaming and automatic re-roling of embedded `role: "system"` reminders inside Anthropic `messages[]` to preserve Ollama KV prefix caching).
- **`reasoning_content` Round-Trip Cache & `</think>` Firewall:** In-memory LRU cache re-injects stripped `reasoning_content` on Turn 2+ for thinking models (Qwen 3 / DeepSeek-R1), while a strict one-way `</think>` gate guarantees inline tool extraction never scans inside `<think>...</think>` or unclosed `<think>` blocks.
- **Streaming `tool_calls[].index` Re-Indexer & Stream Abort Guard:** Re-indexes parallel streaming tool-call deltas sequentially (`0, 1, 2...`) to fix Ollama's duplicate `index: 0` overwrite bug, and cleanly terminates streams if upstream drops before `[DONE]`.
- **KV-Cache Stability & Prefix Cache-Diff in Web Inspector:** Deterministic JSON key sorting for tool schemas + live `KV: HIT` / `KV: MISS` badges and diff banners in `/_callbrace/ui` and `--trace` (`X-CallBrace-Prefix-Cache`).
- **Loop Circuit Breaker (`--loop-guard 3`):** Automatically detects and halts N identical consecutive `(tool_name, args)` calls with clear stop guidance (`X-CallBrace-Loop-Detected: true` and red `LOOP` badge in Web Inspector; pass `--loop-guard 0` to disable).
- **MCP Schema Diet (`--compact-tools`):** Compresses verbose multi-line MCP tool and parameter descriptions to shrink verbose MCP tool schemas while keeping parameter names, types, and `required` fields untouched.
- **Hardened Schema & Argument Guards:** Strips `maxLength > 2000` (fixes `llama.cpp` GBNF crashes), strips `strict: true` by default (`--no-strip-strict` to keep), forces `parallel_tool_calls: false` on forced single-function `tool_choice`, handles duplicate `</parameter>` XML tags, unquotes double-quoted `enum`/`const` strings, drops fail-closed `null` tool names, guards truncated `finish_reason == "length"` calls, and adds fuzzy `did you mean '...'?` validation hints.

### Also in v2.1.0 & v2.0.0

- **Smart Stream Buffering (`--smart-stream`):** Streams plain-text answers live token-by-token when `tools` are attached while buffering and repairing tool calls automatically.
- **Structured Outputs Repair (`response_format`: `json_object` & `json_schema`):** Sanitizes `json_schema`, strips `<think>`/fences, repairs malformed JSON/Python dicts, and runs a 1-shot self-healing retry on missing required fields.
- **Multi-Backend Router (`callbrace.toml`), Auto-Detect (`callbrace init-config --detect`), & Hot-Reload:** Route Ollama, `llama-server`, LM Studio, and vLLM behind one `http://127.0.0.1:8787/v1` endpoint with live `/v1/models` aggregation and automatic config hot-reload.
- **Built-In Live Web Inspector (`/_callbrace/ui`), Context Warnings & Sanitized Trace Export:** Zero-CDN dark-mode UI showing raw vs. repaired diffs, `prompt_tokens` truncation warnings, and 1-click secret-redacted trace export (`/_callbrace/traces/{id}/export`).
- **GHCR Docker Image & Compose Stack:** `ghcr.io/gorbenborgen-maker/callbrace:latest` and a ready-to-run `docker-compose.yml` for CallBrace + Open WebUI.

## Real-World Benchmark (`--suite core`, 28 Runs Across 3 Backends, 840 Cases)

Every number below was measured on a single local machine (**RTX 5080**, `temperature=0.0`, `max_tokens=1024`) using CallBrace's built-in 30-case `core` agentic & MCP suite (6 categories: basic agent actions, nested JSON arguments, quirky MCP schemas, multi-turn tool histories, multi-tool & negative selection, and tricky code/regex escaping).

- **Combined (28 runs, 840 cases):** `423/840 (50.4%)` Direct -> **`825/840 (98.2%)` CallBrace** (**+402 rescued, +47.9 pp**)
- **Ollama (20 models, 600 cases):** `365/600 (60.8%)` Direct -> **`591/600 (98.5%)` CallBrace** (**+226 rescued, +37.7 pp**; 16/20 at 30/30, all 20 >= 90%)
- **`llama.cpp` (`llama-server --jinja`, 6 GGUF families, 180 cases):** `56/180 (31.1%)` Direct -> **`174/180 (96.7%)` CallBrace** (**+118 rescued, +65.6 pp**; 3/6 at 30/30, all 6 >= 90%)
- **LM Studio (`0.4.32`, 2 GGUF models, 60 cases):** `2/60 (3.3%)` Direct -> **`60/60 (100.0%)` CallBrace** (**+58 rescued, +96.7 pp**; 2/2 at 30/30)

### Ollama (20 Models)

![CallBrace Ollama 20-Model Benchmark](https://raw.githubusercontent.com/gorbenborgen-maker/callbrace/main/docs/assets/benchmark_ollama_20.png)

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

![CallBrace llama.cpp 6-Model Benchmark](https://raw.githubusercontent.com/gorbenborgen-maker/callbrace/main/docs/assets/benchmark_llamacpp_6.png)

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

![CallBrace Benchmark — mcp-hard (8 Ollama Models)](https://raw.githubusercontent.com/gorbenborgen-maker/callbrace/main/docs/assets/benchmark_mcp_hard_8.png)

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
| **Kilo Code (VS Code)** | Verified | Tested with `gemma3:12b` via Custom Provider (`OpenAI Compatible`, `http://127.0.0.1:8787/v1`). CallBrace sanitized Kilo's 19K-token tool schemas, executed workspace `Glob` calls via prompt-tools fallback, preserved `KV: HIT` prefix reuse across turns (12.7s -> 0.56-1.3s), and streamed final prose via `smart_stream`. |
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
callbrace serve --upstream http://127.0.0.1:11434 --port 8787 --smart-stream --trace
```

For **`llama-server`**:

```bash
llama-server -hf bartowski/google_gemma-3-12b-it-GGUF:Q4_K_M --jinja -c 32768 --port 8080
callbrace serve --upstream http://127.0.0.1:8080 --port 8787 --smart-stream --trace
```

For **LM Studio (`0.4.32`)** — open **Model Server** in the left sidebar and toggle **Running** on port `1234`:

```bash
callbrace check --upstream http://127.0.0.1:1234
callbrace serve --upstream http://127.0.0.1:1234 --port 8787 --smart-stream --trace
```

#### Option B: Multi-Backend Router (`callbrace.toml`)

Route Ollama, `llama-server`, and LM Studio behind one `http://127.0.0.1:8787/v1` endpoint with per-model overrides and live `/v1/models` aggregation:

```bash
callbrace init-config --detect
callbrace check --config callbrace.toml
callbrace serve --config callbrace.toml --trace
```

Edits to `callbrace.toml` are hot-reloaded automatically without restarting CallBrace.

Example `callbrace.toml` (full template in [`callbrace.example.toml`](https://github.com/gorbenborgen-maker/callbrace/blob/main/callbrace.example.toml)):

```toml
[server]
upstream = "http://127.0.0.1:11434"   # default fallback backend

[repairs]
smart_stream = true
compact_tools = false                 # set true for MCP Schema Diet (strips verbose multi-line examples/code blocks)
loop_guard_max = 3                    # halt identical consecutive tool-call loops (0 disables)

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

![CallBrace Live Web Inspector](https://raw.githubusercontent.com/gorbenborgen-maker/callbrace/main/docs/inspector_ui.png)

While CallBrace is running, open the zero-CDN local Web Inspector:

```text
http://127.0.0.1:8787/_callbrace/ui
```

Useful local inspection endpoints:
- `/_callbrace/ui` — live dark-mode Web Inspector with raw-vs-repaired diffs, `KV: HIT/MISS` prefix badges, and `LOOP` warnings
- `/_callbrace/stats` — cumulative repair counters and rescue metrics
- `/_callbrace/routes` — active backend routing table (API keys masked)
- `/_callbrace/traces` — recent trace ring buffer with `prompt_tokens`, KV prefix diff, and context truncation warnings (`GET` to inspect, `DELETE` to clear)
- `/_callbrace/traces/{id}/export` — redacted, GitHub-Issue-ready JSON export (also available via **Copy Sanitized Trace** in the UI)

### Step 4: Connect Your Client

Point any OpenAI-compatible client to `http://127.0.0.1:8787/v1` (or Anthropic SDK / Claude Code to `http://127.0.0.1:8787` using `/v1/messages`, or Codex CLI / Responses API clients to `/v1/responses`) with any non-empty placeholder API key (e.g. `callbrace`).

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
| **MCP & GBNF Schemas** | `llama-server` crashes or locks out keys on missing `type`, `{"not": {}}`, `maxLength > 2000`, `strict: true`, `anyOf` nullable, `$defs`/`$ref`, `type: ["string", "null"]`, or nested `{"type": "object", "properties": {}}` | Sanitizes schemas, strips oversized bounds & `strict: true`, sorts keys for KV-cache stability, optionally compresses verbose descriptions (`--compact-tools`), and opens empty nested object properties (`additionalProperties: true`) |
| **Turn-2 History & Reasoning** | Ollama HTTP 400 on object `arguments` in history; clients stripping `reasoning_content` on Turn 2+; strict Jinja templates rejecting orphaned `role: "tool"` or consecutive `user` turns; Continue content-part arrays | Normalizes historical `arguments`, re-injects cached `reasoning_content` by `tool_call.id`, links missing `tool_call_id`s, rescues orphaned tool outputs, merges consecutive roles, and flattens text-only content-part arrays |
| **Protocol Adapters** | Codex CLI (`/v1/responses`) and Claude Code (`/v1/messages`) needing local OpenAI backends without LiteLLM; embedded Anthropic `role: "system"` busting Ollama prefix cache | Native zero-dependency `/v1/responses` and `/v1/messages` adapters with stateful SSE streaming and embedded system re-roling |
| **Unsupported Native `tools` & Loops** | Models/templates returning HTTP 400 (`does not support tools`), silently ignoring `tools`, or infinitely repeating identical tool calls | Automatically switches to compact `<tool_call>` prompt-tools mode and halts identical consecutive loops via the Loop Circuit Breaker (`--loop-guard`) |
| **Leaked Inline & Parallel Calls** | Local models emit `<tool_call>`, nested XML, `<function=name><parameter=k>v</parameter></function>` (including duplicate `</parameter>`), `[TOOL_CALLS]`, `tool_name[ARGS]{...}`, fenced ```` ```tool_call ````, or bare JSON | Enforces a strict `</think>` firewall, then extracts single and parallel calls into spec-compliant OpenAI `tool_calls` |
| **Malformed JSON & Arguments** | Trailing commas, unescaped newlines/quotes, truncated braces, double-quoted enums, `null` optional args, `null` tool names, or truncated `finish_reason: "length"` calls | Deterministic JSON repair, enum unquoting, optional-`null` stripping, fail-closed `null` tool-name filtering, scalar coercion, and truncated-call detection |
| **Streaming Drops & Index Overwrites** | Ollama emits parallel streaming `tool_calls` all with `index: 0`, or upstream closes before `[DONE]` | Re-indexes `delta.tool_calls[].index` sequentially (`0, 1, 2...`), guards premature EOF with clean `[DONE]`, and bridges/repairs tool streams |
| **Schema Violations & Empty Replies** | Missing required params, typos in keys (`pageNumber` vs `page_number`), schema-echo responses, or empty completions | Fuzzy-matches unambiguous tool names and runs a 1-shot self-healing retry with exact `did you mean '...'?` validation errors |

## What CallBrace Intentionally Does NOT Fix

CallBrace is a **protocol repair layer**, not a benchmark cheat. The remaining **15/840 failures (1.8%)** on `core` and **8/96 failures (8.3%)** on `mcp-hard` are genuine model reasoning mistakes that a proxy should never mask:

- **Tool hallucinations on general-knowledge or already-answered Turn-3 questions:** Models like `llama3.1:8b`, `llama3.2:3b`, and `mistral:7b` occasionally invent a redundant tool call instead of answering in plain text.
- **Wrong tool choice, missing parallel call, or prose refusal:** Smaller models sometimes call `list_dir` instead of `read_file`/`grep_search`, emit only one of two requested parallel calls, or answer in prose instead of calling a tool.
- **Truncated string content:** `llama3.2:3b` and `Meta-Llama-3.1-8B-Instruct-GGUF` occasionally truncate code strings mid-token (`"msg = "`).
- **Wrong argument value:** `DeepSeek-R1-Distill-Qwen-7B-GGUF` passed an incorrect regex pattern on `basic_03`.

## Changelog & Tests

See [`CHANGELOG.md`](https://github.com/gorbenborgen-maker/callbrace/blob/main/CHANGELOG.md) for the full release history.

```bash
python -m unittest discover -s tests -v
```

All stdlib `unittest` regression tests run in under 0.5s with zero network calls.
