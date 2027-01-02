# CallBrace

[![PyPI version](https://img.shields.io/pypi/v/callbrace.svg)](https://pypi.org/project/callbrace/)
[![Python 3.10+](https://img.shields.io/pypi/pyversions/callbrace.svg)](https://pypi.org/project/callbrace/)
[![CI Tests](https://github.com/gorbenborgen-maker/callbrace/actions/workflows/ci.yml/badge.svg)](https://github.com/gorbenborgen-maker/callbrace/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/gorbenborgen-maker/callbrace/blob/main/LICENSE)

**Drop-in OpenAI / Anthropic / Responses repair proxy and multi-backend router for local LLM tool calling, MCP schemas, and Structured Outputs.**

Sit CallBrace between your coding agent or chat client (tested live with **OpenCode Desktop**, **Continue** in VS Code Agent mode, **Open WebUI**, **Kilo Code**, and **Aider**; protocol adapters included for `/v1/responses` and `/v1/messages`) and your local inference servers (tested live with **Ollama**, **`llama-server`**, and **LM Studio**; compatible with any OpenAI-style backend) to catch and repair the protocol bugs that make local agents crash, return HTTP 400/500, loop endlessly, lose KV prefix cache, or leak tool calls as raw text.

100% local, zero telemetry, zero external LLM calls, zero heavy dependencies (no LiteLLM), Apache 2.0 licensed.

```bash
pip install callbrace
callbrace serve --upstream http://127.0.0.1:11434 --port 8787 --smart-stream --trace
```

## What's New in v2.4.x (v2.4.8)

- **Zero-Surprise Safe Defaults (v2.4.1–v2.4.2):** Removed truncated JSON auto-closing (`args_close_truncated_json`) so `max_tokens`-clipped arguments are never silently executed; preserved leading-zero strings (`"01234"`) in `coerce_types`; made `difflib` typo guessing (`fuzzy_tool_names = false`), bare-JSON extraction (`extract_bare_json = false`), and name-based `prompt_tools` (`auto_prompt_tools_by_name = false`) opt-in; raised `loop_guard_max` default to `5` with `tool_result` polling awareness; blocked mid-tool-chain model swaps (`fallback_on_tool_turns = false`); and preserved `strict: true` with `max_retries = 0` on `cloud` routes.
- **Hardcore Audit Hardening (v2.4.3):** Fixed Gemma 4 `<|call|>` / `<|call>` extraction fast-path, blocked Policy Firewall bypasses via encoded `/v1/{path:path}` passthrough, added cross-origin browser CSRF protection on data-plane endpoints, honored `CALLBRACE_ADMIN_TOKEN` without `--config`, hardened SSRF checks (6to4, Teredo, NAT64 `64:ff9b::/96`, `0.0.0.0`/`::`, userinfo credentials, CLI `--upstream`), eliminated `smart_stream` post-`[DONE]` hang and added whitespace-loop abort + memory bounds, enforced full repair/policy/loop-guard on streaming fallbacks, preserved CLI overrides across hot-reload, fixed string-aware trailing-comma repair & `<think>` firewall across all tool syntaxes, preserved multimodal `role: "tool"` content, and added an inline Inspector UI "Set Token" control.
- **Tool-Call Policy Firewall & Security Hardening (v2.4.0–v2.4.2):** Added `[policy]` (`--read-only`, `--deny-tools`, `--allow-tools`, `--block-dangerous-args`, `--wrap-tool-outputs`) across all `choices[]` and legacy `function_call`, SSRF validation covering IPv4-mapped IPv6/non-canonical IPv4/DNS resolution/`100.100.100.200`, `/v1/*` path-traversal rejection, strict loopback `Host` + CSRF + optional `--admin-token` protection on `/_callbrace/*`, redact-before-truncate trace scrubbing (including truncated PEM keys and JSON-escaped secrets), and atomic `0o600` SQLite permissions.
- **Ollama VRAM & Context Monitor + Beta/PCRE Sanitization:** Live `/_callbrace/vram` panel in Web Inspector, Anthropic beta/compaction field stripping, and PCRE-to-POSIX regex translation for `llama.cpp` GBNF.

### Also in v2.3.0

- **Ollama Native `num_ctx` & `keep_alive` Bridge (`--num-ctx 32768 --keep-alive 15m`):** Transparently bridges Ollama requests to native `/api/chat` when `num_ctx`/`keep_alive` are set so Ollama never silently truncates context to 4K/8K on `/v1/chat/completions`, while stripping Ollama-only fields on cloud/non-Ollama routes.
- **Stateful `/v1/responses` (`previous_response_id`) + Codex `namespace` & `custom` (`apply_patch`)** *(protocol-tested; live Codex CLI workspace verification in progress)*: Local LRU + optional SQLite `ResponseStore` chains multi-turn `previous_response_id` sessions (`GET`/`DELETE /v1/responses/{id}`), flattens Codex `type: "namespace"` MCP tool groups (`mcp__<server>__<tool>`), and translates `type: "custom"` (`apply_patch`) tools bidirectionally.
- **Unified Thinking Translator, Auto No-Thinking Fallback & Claude Code Compatibility** *(verified live against Ollama on `qwen3:8b`, `gemma4:12b`, `qwen2.5-coder:14b`, and `gemma3:12b`; standalone CLI workspace verification in progress)*: Translates `thinking`, `output_config.effort`, and `reasoning_effort` per backend (Ollama `think`, `llama.cpp`/vLLM `chat_template_kwargs.enable_thinking`, LM Studio `reasoning_effort`), automatically strips thinking flags and caches models that return HTTP 400 `"does not support thinking"`, filters Anthropic server-side tools without `input_schema`, strips `x-anthropic-billing-header`, aliases `reasoning` <-> `reasoning_content`, and fixes double-counted `cache_read_input_tokens`.
- **JSON Schema Sanitizer v2:** Caps recursive `$ref` depth (prevents CWE-674 server crashes), flattens `allOf`, merges `oneOf` + sibling `properties`, converts `const` -> `enum`, degrades `patternProperties`, and strips GBNF-breaking regex `pattern` assertions.
- **KV-Safe `tool_result` Truncation & BM25 Tool Pruning (`--max-tool-result-chars`, `--max-tools`):** Deterministically trims oversized MCP tool outputs (70/30 head+tail) without invalidating KV caches, and optionally prunes 50–100+ MCP toolboxes to top-K relevant tools via stdlib BM25.
- **Ordered Fallback Chains, Role Aliases & Agent Presets (`callbrace init-config --preset claude-code|codex`):** Automatic failover via `fallback = [...]` on connect error/timeout/5xx/OOM, `target_model` model aliasing, Gemma 4 `call:func{...}` extraction, XGrammar whitespace-loop SSE abort guard, empty-content salvage from reasoning, and live TPS + estimated cloud USD saved KPIs in `/_callbrace/ui`.

> **Security note for non-loopback deployments:** CallBrace binds to `127.0.0.1` by default. If you bind to `0.0.0.0` or expose the proxy on a LAN, place it behind an authenticating reverse proxy (or firewall `/_callbrace/*` endpoints).

### Also in v2.2.0

- **OpenAI Responses API (`/v1/responses`) & Anthropic Messages API (`/v1/messages`) Adapters:** Zero-dependency native translators for Codex CLI / OpenAI Agents SDK and Claude Code / Anthropic SDK (including stateful SSE streaming and automatic re-roling of embedded `role: "system"` reminders inside Anthropic `messages[]` to preserve Ollama KV prefix caching).
- **`reasoning_content` Round-Trip Cache & `</think>` Firewall:** In-memory LRU cache re-injects stripped `reasoning_content` on Turn 2+ for thinking models (Qwen 3 / DeepSeek-R1), while a strict one-way `</think>` gate guarantees inline tool extraction never scans inside `<think>...</think>` or unclosed `<think>` blocks.
- **Streaming `tool_calls[].index` Re-Indexer & Stream Abort Guard:** Re-indexes parallel streaming tool-call deltas sequentially (`0, 1, 2...`) to fix Ollama's duplicate `index: 0` overwrite bug, and cleanly terminates streams if upstream drops before `[DONE]`.
- **KV-Cache Stability & Prefix Cache-Diff in Web Inspector:** Deterministic JSON key sorting for tool schemas + live `KV: HIT` / `KV: MISS` badges and diff banners in `/_callbrace/ui` and `--trace` (`X-CallBrace-Prefix-Cache`).
- **Loop Circuit Breaker (`--loop-guard 5`):** Automatically detects and halts N identical consecutive `(tool_name, args)` calls with clear stop guidance (`X-CallBrace-Loop-Detected: true` and red `LOOP` badge in Web Inspector; pass `--loop-guard 0` to disable).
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

**Synthetic 50-MCP `--compact-tools` check (`gemma3:12b` on Ollama):** Full schemas used `8,576 prompt_tokens` (`2.41s`) vs. `--compact-tools` `3,883 prompt_tokens` (`1.65s`) — **`-4,693 tokens (-54.7%)`** and **31.5% faster prefill**, with both runs invoking `deploy_service({"service": "payments", "env": "staging"})` accurately.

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
| **Aider (`v0.86.2`)** | Verified | Tested with `ollama/qwen3:8b` via `OPENAI_API_BASE=http://127.0.0.1:8787/v1`. Clean repo inspection and edit turns routed through CallBrace with live tracing and KV prefix tracking. |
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
docker run --rm -p 127.0.0.1:8787:8787 ghcr.io/gorbenborgen-maker/callbrace:latest serve --host 0.0.0.0 --upstream http://host.docker.internal:11434 --smart-stream

# Or start CallBrace + Open WebUI together:
docker compose up -d
```

### Step 2: Start CallBrace

#### Option A: Single Backend (Fastest Start)

For **Ollama** — pass `--num-ctx 32768 --keep-alive 15m` so CallBrace transparently bridges requests to Ollama's native `/api/chat` and prevents silent 4K/8K context truncation (no global env var required):

```bash
callbrace check --upstream http://127.0.0.1:11434
callbrace serve --upstream http://127.0.0.1:11434 --port 8787 --num-ctx 32768 --keep-alive 15m --smart-stream --trace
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
# Auto-detect running local backends, or generate a tailored agent preset:
callbrace init-config --detect
callbrace init-config --preset claude-code --out callbrace.toml
callbrace init-config --preset codex --out callbrace.toml

callbrace check --config callbrace.toml
callbrace serve --config callbrace.toml --trace
```

Edits to `callbrace.toml` are hot-reloaded automatically without restarting CallBrace.

Example `callbrace.toml` (full template in [`callbrace.example.toml`](https://github.com/gorbenborgen-maker/callbrace/blob/main/callbrace.example.toml)):

```toml
[server]
upstream = "http://127.0.0.1:11434"   # default fallback backend
num_ctx = 32768                       # bridges Ollama to native /api/chat
keep_alive = "15m"

[repairs]
smart_stream = true
compact_tools = false                 # set true for MCP Schema Diet (-30-60% prompt tokens)
loop_guard_max = 5                    # halt identical consecutive tool-call loops (0 disables)
max_tool_result_chars = 16000         # KV-safe deterministic 70/30 head+tail tool_result trim
max_tools = 0                         # optional BM25 top-K tool pruning for 50-100+ MCP toolboxes

[backends.ollama]
url = "http://127.0.0.1:11434"
profile = "ollama"

[backends.llamacpp]
url = "http://127.0.0.1:8080"
profile = "llamacpp"

[backends.lmstudio]
url = "http://127.0.0.1:1234"
profile = "lmstudio"

[models."claude-sonnet*"]
backend = "ollama"
target_model = "qwen3:14b"
fallback = ["ollama/qwen3:8b", "llamacpp/Qwen3-8B"]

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
- `/_callbrace/stats` — cumulative repair counters, rescue metrics, live TPS (`avg_tps` / `last_tps`), and estimated cloud USD saved
- `/v1/responses/{id}` — stateful Responses API session inspection (`GET`) and cleanup (`DELETE`)
- `/_callbrace/routes` — active backend routing table (API keys masked)
- `/_callbrace/traces` — recent trace ring buffer with `prompt_tokens`, KV prefix diff, and context truncation warnings (`GET` to inspect, `DELETE` to clear)
- `/_callbrace/traces/{id}/export` — redacted, GitHub-Issue-ready JSON export (also available via **Copy Sanitized Trace** in the UI)

### Step 4: Connect Your Client

Point any OpenAI-compatible client to `http://127.0.0.1:8787/v1` (or Anthropic SDK / Claude Code to `http://127.0.0.1:8787` using `/v1/messages`, or Codex CLI / Responses API clients to `/v1/responses`) with any non-empty placeholder API key (e.g. `callbrace`).

#### Codex CLI (`~/.codex/config.toml`)

Point Codex CLI's Responses API (`wire_api = "responses"`) at CallBrace for stateful `previous_response_id`, `namespace` MCP tools, and `apply_patch` on local models:

```toml
model_provider = "callbrace"
model = "qwen3:8b"
model_context_window = 32768

[model_providers.callbrace]
name = "CallBrace Local"
base_url = "http://127.0.0.1:8787/v1"
wire_api = "responses"
requires_openai_auth = false
supports_websockets = false
```

```bash
# Interactive TUI (no OpenAI login required):
codex

# Non-interactive single-task run:
codex exec --skip-git-repo-check "Create hello.py and run it with python."
```

#### Claude Code (Local via `/v1/messages`)

Start CallBrace with `callbrace init-config --preset claude-code` (update `target_model` to your local Ollama models), optionally set `{"hasCompletedOnboarding": true}` in `~/.claude.json` to skip cloud OAuth login, and launch Claude Code:

```bash
# Linux / macOS
ANTHROPIC_BASE_URL=http://127.0.0.1:8787 \
ANTHROPIC_AUTH_TOKEN=callbrace \
ANTHROPIC_API_KEY="" \
CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 \
claude --model claude-sonnet-4-6

# Windows PowerShell
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:8787"
$env:ANTHROPIC_AUTH_TOKEN = "callbrace"
$env:ANTHROPIC_API_KEY = ""
$env:CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC = "1"
claude --model claude-sonnet-4-6
```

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
| **MCP & GBNF Schemas** | `llama-server` crashes or locks out keys on missing `type`, `{"not": {}}`, `maxLength > 2000`, `strict: true`, `anyOf` nullable, `$defs`/`$ref`, `type: ["string", "null"]`, or nested `{"type": "object", "properties": {}}` | Schema Sanitizer v2 flattens `allOf`/`oneOf`, caps recursive `$ref` depth (prevents CWE-674), converts `const` -> `enum`, strips GBNF-breaking regex `pattern` / `patternProperties` / `maxLength > 2000` / `strict: true`, sorts keys for KV-cache stability, and supports `--compact-tools` |
| **Turn-2 History & Reasoning** | Ollama HTTP 400 on object `arguments` in history; clients stripping `reasoning_content` on Turn 2+; strict Jinja templates rejecting orphaned `role: "tool"` or consecutive `user` turns; Continue content-part arrays | Normalizes historical `arguments`, re-injects cached `reasoning_content` by `tool_call.id`, links missing `tool_call_id`s, rescues orphaned tool outputs, merges consecutive roles, and flattens text-only content-part arrays |
| **Protocol Adapters** | Codex CLI (`/v1/responses`) and Claude Code (`/v1/messages`) needing local OpenAI backends without LiteLLM; embedded Anthropic `role: "system"` busting Ollama prefix cache | Native zero-dependency `/v1/responses` (stateful `previous_response_id` LRU/SQLite store, Codex `namespace` + `custom` `apply_patch`) and `/v1/messages` adapters with SSE streaming and embedded system re-roling |
| **Unsupported Native `tools` & Loops** | Models/templates returning HTTP 400 (`does not support tools`), silently ignoring `tools`, or infinitely repeating identical tool calls | Automatically switches to compact `<tool_call>` prompt-tools mode and halts identical consecutive loops via the Loop Circuit Breaker (`--loop-guard`) |
| **Leaked Inline & Parallel Calls** | Local models emit `<tool_call>`, nested XML, `<function=name><parameter=k>v</parameter></function>` (including duplicate `</parameter>`), `[TOOL_CALLS]`, `tool_name[ARGS]{...}`, fenced ```` ```tool_call ````, or bare JSON | Enforces a strict `</think>` firewall, then extracts single and parallel calls into spec-compliant OpenAI `tool_calls` |
| **Malformed JSON & Arguments** | Trailing commas, unescaped newlines/quotes, truncated braces, double-quoted enums, `null` optional args, `null` tool names, or truncated `finish_reason: "length"` calls | Deterministic JSON repair, enum unquoting, optional-`null` stripping, fail-closed `null` tool-name filtering, scalar coercion, and truncated-call detection |
| **Streaming Drops & Index Overwrites** | Ollama emits parallel streaming `tool_calls` all with `index: 0`, or upstream closes before `[DONE]` | Re-indexes `delta.tool_calls[].index` sequentially (`0, 1, 2...`), guards premature EOF with clean `[DONE]`, and bridges/repairs tool streams |
| **Schema Violations & Empty Replies** | Missing required params, typos in keys (`pageNumber` vs `page_number`), schema-echo responses, or empty completions | Fuzzy-matches unambiguous tool names, salvages final answers from `reasoning` when `content` is empty, and runs a 1-shot self-healing retry with exact `did you mean '...'?` validation errors |
| **Tool-Call Policy Firewall & Security** | Destructive shell/SQL args, prompt injection inside tool outputs, path smuggling, SSRF/DNS rebinding, or secrets leaking into traces | Enforces `[policy]` (`--read-only`, `--deny-tools`, `--allow-tools`, `--block-dangerous-args`, `--wrap-tool-outputs`) across all `choices[]`, blocks `/v1/*` path smuggling, guards SSRF/CSRF, protects `/_callbrace/*` with `--admin-token`, and scrubs secrets in linear time |
| **Ollama `num_ctx`, Thinking & Failover** | Ollama silently truncating context to 4K/8K on `/v1/chat/completions`; HTTP 400 `"does not support thinking"` on non-thinking models; cloud 400s on Ollama fields; Claude Code server tools & double-counted `cache_read_input_tokens`; GPU OOM / 5xx killing long sessions | Transparent Ollama `/api/chat` `num_ctx`/`keep_alive` bridge, unified thinking translator + automatic `no_thinking_models` fallback cache, Claude Code server-tool & billing-header stripping, KV-safe `tool_result` trimming + BM25 tool pruning, Gemma 4 `call:func{...}` parsing, XGrammar whitespace-loop SSE abort, and ordered `fallback = [...]` chains |

## What CallBrace Intentionally Does NOT Fix

CallBrace is a **protocol repair layer**, not a benchmark cheat. The remaining **15/840 failures (1.8%)** on `core` and **8/96 failures (8.3%)** on `mcp-hard` are genuine model reasoning mistakes that a proxy should never mask:

- **Tool hallucinations on general-knowledge or already-answered Turn-3 questions:** Models like `llama3.1:8b`, `llama3.2:3b`, and `mistral:7b` occasionally invent a redundant tool call instead of answering in plain text.
- **Wrong tool choice, missing parallel call, or prose refusal:** Smaller models sometimes call `list_dir` instead of `read_file`/`grep_search`, emit only one of two requested parallel calls, or answer in prose instead of calling a tool.
- **Truncated string content:** `llama3.2:3b` and `Meta-Llama-3.1-8B-Instruct-GGUF` occasionally truncate code strings mid-token (`"msg = "`).
- **Wrong argument value:** `DeepSeek-R1-Distill-Qwen-7B-GGUF` passed an incorrect regex pattern on `basic_03`.

## Changelog & Tests

See [`CHANGELOG.md`](https://github.com/gorbenborgen-maker/callbrace/blob/main/CHANGELOG.md) for the full release history.

```bash
python -W error -m unittest discover -s tests -v
```

All **334** stdlib `unittest` regression tests run in under 2 seconds with zero network calls and zero warnings.

## Part of the Local-First AI Agent Stack

Built and maintained by **[gorbenborgen-maker](https://github.com/gorbenborgen-maker)** — all 7 tools are **Apache-2.0**, offline-first, zero-telemetry, and verified together in a single Python 3.10–3.13 environment with **zero dependency conflicts**.

<p align="center">
  <a href="https://github.com/gorbenborgen-maker">
    <img src="https://raw.githubusercontent.com/gorbenborgen-maker/gorbenborgen-maker/main/stack-architecture.svg" alt="Local-First AI Agent Stack Architecture" width="100%">
  </a>
</p>

### Why connect `callbrace` with the rest of the stack?

- **Drop-in Bedrock + KV-cache chain (zero port collisions):** Put `converse-local` (`:8788`) and `prefixbrace` (`:8790`) in front of `CallBrace` (`:8787`) so local Ollama/llama.cpp models get AWS Bedrock Converse emulation, deterministic VCR cassettes, and real-time KV-cache drift auditing while `CallBrace` repairs malformed tool calls and kills infinite loops.
- **Defense-in-depth for MCP agents:** `CallBrace` guards the **LLM boundary** (schema diet + tool-call repair + policy firewall), while `mcpbrace` sandboxes the **MCP server boundary** (tool allowlists, secret env scrubbing, schema lockfiles, `audit.jsonl`).
- **Live visibility & safe model upgrades:** Watch context saturation and GPU VRAM in `ctxhud`, and verify local GGUF quantizations (`Q4` vs `Q8`/`FP16`) with `quantbrace` before routing production agent traffic through `CallBrace`.

```bash
# Install the entire stack in one clean venv (zero dependency conflicts)
pip install callbrace converse-local prefixbrace ctxhud sigdiff mcpbrace quantbrace

# Chain: Agent -> prefixbrace (:8790) -> converse-local (:8788) -> CallBrace (:8787) -> Ollama (:11434)
callbrace serve --upstream http://127.0.0.1:11434 --port 8787
converse-local serve --upstream http://127.0.0.1:8787/v1 --port 8788 --cassette-dir cassettes --cassette-mode record
prefixbrace proxy --upstream http://127.0.0.1:8788 --port 8790 --provider bedrock --trace trace.jsonl
```

| Project | Latest | Port / Mode | Role in the Stack |
| :--- | :---: | :---: | :--- |
| **[CallBrace](https://github.com/gorbenborgen-maker/callbrace)** *(this repo)* | `v2.4.8` | `:8787` | OpenAI/Anthropic/Responses tool-call repair proxy, MCP schema diet & loop guard |
| **[converse-local](https://github.com/gorbenborgen-maker/converse-local)** | `v0.3.6` | `:8788` | Local AWS Bedrock Converse / ConverseStream emulator, guardrails & VCR cassettes |
| **[prefixbrace](https://github.com/gorbenborgen-maker/prefixbrace)** | `v0.3.0` | `:8790 / CLI` | Runtime & CI prompt/KV-cache drift auditor (`PP001`–`PP012`, SARIF/JUnit) |
| **[ctxhud](https://github.com/gorbenborgen-maker/ctxhud)** | `v0.1.1` | `TUI / CLI` | Live terminal HUD, cache doctor, MCP bloat audit & HTML/SVG flamegraph |
| **[mcpbrace](https://github.com/gorbenborgen-maker/mcpbrace)** | `v1.0.0` | `stdio / CLI` | Zero-dependency sandbox, schema lockfile & policy firewall for local MCP servers |
| **[quantbrace](https://github.com/gorbenborgen-maker/quantbrace)** | `v1.0.0` | `CLI / CI` | Zero-dependency GGUF inspector & quantization-drift CI gate (JSON/tool/KL) |
| **[sigdiff](https://github.com/gorbenborgen-maker/sigdiff)** | `v1.0.0` | `CLI / CI` | Zero-dependency statistical CI regression gate (Wilson CI, McNemar, Bootstrap, SPRT) |
