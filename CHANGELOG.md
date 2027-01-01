# Changelog

All notable changes to CallBrace are documented in this file.

## [2.3.0] - 2026-12-31

Install directly from PyPI: `pip install callbrace` (or `uvx callbrace serve`)

### Added
- **Automatic No-Thinking Fallback & Cache (`compat_no_thinking_fallback` / `compat_no_thinking_cached`):** Automatically strips `think`/`reasoning_effort`/`enable_thinking` and retries when Ollama or another backend rejects a non-thinking model (e.g. `qwen2.5-coder:14b`, `gemma3:12b`) with HTTP 400 `"does not support thinking"`, then caches the model for Turn 2+.
- **Ollama Native `num_ctx` & `keep_alive` Bridge + Non-Ollama Field Stripper (`--num-ctx`, `--keep-alive`):** When `num_ctx` or `keep_alive` is configured on an Ollama backend, CallBrace transparently bridges requests to Ollama's native `/api/chat` (preserving multimodal images, tools, and thinking) so Ollama never silently truncates context to 4K/8K on `/v1/chat/completions`; automatically strips Ollama-only fields (`num_ctx`, `keep_alive`, `options`) before forwarding to non-Ollama or cloud backends.
- **Stateful `/v1/responses` (`previous_response_id`) + Codex `namespace` & `custom` (`apply_patch`) Support** *(live-verified with OpenAI Codex CLI `v0.180.0` on Ollama `qwen3:8b`)*: Local LRU + optional SQLite `ResponseStore` (`responses_db_path`) chains multi-turn `previous_response_id` conversations automatically, adds `GET`/`DELETE /v1/responses/{id}`, flattens Codex `type: "namespace"` MCP tool groups into `mcp__<server>__<tool>`, and translates Codex `type: "custom"` (`apply_patch`) tools bidirectionally.
- **Unified Thinking/Reasoning Translator & Claude Code Compatibility** *(live-verified with Claude Code CLI on Ollama `qwen3:8b` and `qwen2.5-coder:14b`)*: Translates `thinking` (`adaptive`/`enabled`/`disabled` + `budget_tokens`), `output_config.effort`, and `reasoning_effort` per backend (`think`/`reasoning_effort` on Ollama, `chat_template_kwargs.enable_thinking` on `llama.cpp`/vLLM, `reasoning_effort` on LM Studio); safely filters Anthropic server-side tools without `input_schema` (`web_search_20250305`, `computer_*`); strips `x-anthropic-billing-header` system blocks; aliases `reasoning` <-> `reasoning_content`; normalizes double-counted `cache_read_input_tokens` in Anthropic `usage.input_tokens`; and emits non-empty thinking block signatures.
- **JSON Schema Sanitizer v2 (`schema_sanitizer.py`):** Caps recursive `$ref` depth (CWE-674 crash protection), flattens `allOf`, merges `oneOf` with sibling `properties` and multi-object `oneOf` branches, converts `const` -> `enum`, degrades `patternProperties` -> `additionalProperties`, and strips GBNF-breaking regex `pattern` assertions (lookaheads/backreferences).
- **KV-Safe `tool_result` Truncation & BM25 Dynamic Tool Pruning (`--max-tool-result-chars`, `--max-tools`):** Deterministically truncates oversized `tool_result` payloads (70% head + 30% tail) without busting KV prefix caches, and optionally prunes giant MCP toolboxes to top-K relevant tools via stdlib BM25 while preserving original tool order and pinned/forced tools.
- **Ordered Fallback Chains, `target_model` Aliases & Agent Presets (`callbrace init-config --preset claude-code|codex`):** Routes can define ordered `fallback = [...]` backends/models for automatic failover on connect errors, timeouts, or 5xx/OOM responses, plus `target_model` role aliases (`claude-haiku*` -> 8B, `claude-sonnet*`/`opus*` -> 32B).
- **P2 Reliability Repairs & Live Inspector KPIs:** Empty-content salvage from `reasoning`/`reasoning_content` (sync + streaming), XGrammar 128-char whitespace loop abort guard in SSE, Turn 2+ XML/malformed `tool_calls.arguments` history repair, Gemma 4 `call:func{...}` / `<|"|>` extractor, Harmony/`gpt-oss` GBNF `response_format` bypass, explicit backend `profile` config (replacing port-8000 heuristics), and live TPS / fallback recoveries / estimated cloud USD saved KPIs in `/_callbrace/stats` and `/_callbrace/ui`.
- **Verified Live Client — Aider (`v0.86.2`):** Verified end-to-end with `ollama/qwen3:8b` through CallBrace; documented synthetic 50-MCP `--compact-tools` benchmark on `gemma3:12b` (`8,576 -> 3,883 prompt_tokens`, `-54.7%`, 31.5% faster prefill).

### Security
- **License:** Relicensed project from MIT to Apache License 2.0 (`LICENSE`, `pyproject.toml`, `README.md`).
- **Supply-Chain Hardening:** Pinned all GitHub Actions in `.github/workflows/{ci,docker,publish}.yml` to verified 40-char commit SHAs with default `permissions: {}` and `persist-credentials: false`, enabled GitHub `pypi` environment reviewer protection, and activated `Protect main` branch ruleset.

## [2.2.0] - 2026-12-31

Install directly from PyPI: `pip install callbrace` (or `uvx callbrace serve`)

### Added
- **OpenAI Responses API Adapter (`POST /v1/responses`):** Zero-dependency translator targeting Codex CLI and OpenAI Agents SDK wire formats (protocol-tested via unit & live HTTP tests on Ollama `gemma3:12b`; live Codex CLI workspace verification in progress) (`instructions`, `input`, `function_call`, `function_call_output`, `tools`, `text.format`) through CallBrace's full repair pipeline with both JSON and Responses SSE lifecycle streaming.
- **Anthropic Messages API Adapter (`POST /v1/messages`):** Zero-LiteLLM native translator targeting Claude Code and Anthropic SDK wire formats (includes `POST /v1/messages/count_tokens`; protocol-tested via unit & live HTTP tests on Ollama `gemma3:12b`; live Claude Code workspace verification in progress) with stateful SSE (`message_start` -> `content_block_start` -> `content_block_delta` -> `content_block_stop` -> `message_delta` -> `message_stop`) and automatic re-roling of embedded `role: "system"` reminders inside `messages[]` to `user` to preserve Ollama KV prefix-cache reuse (`ollama/ollama#18431`).
- **`reasoning_content` Round-Trip LRU Cache & `</think>` Firewall:** Caches `reasoning_content` keyed by `tool_call.id` and automatically re-injects it on Turn 2+ when clients (Open WebUI, OpenCode) strip it from assistant history; enforces a strict one-way `</think>` gate so inline extraction never scans inside `<think>...</think>` or unclosed `<think>` blocks.
- **Streaming `delta.tool_calls[].index` Re-Indexer & Stream Abort Guard:** Re-indexes parallel streaming tool-call chunks sequentially (`0, 1, 2...`) to fix Ollama's duplicate `index: 0` overwrite bug (`ollama/ollama#15457`, `#16212`), and synthesizes a clean terminal chunk + `data: [DONE]` if an upstream stream closes prematurely.
- **KV-Cache Stability & Prefix Cache-Diff in Web Inspector:** Deterministically sorts JSON keys in sanitized tool schemas (`canonicalize_tools = true`), tracks per-model prefix stability (`X-CallBrace-Prefix-Cache: hit|miss|cold`), and highlights system/tool prefix invalidations in `/_callbrace/ui` and `--trace`.
- **Loop Circuit Breaker (`--loop-guard N` / `loop_guard_max = 3`):** Detects N identical consecutive `(tool_name, args)` calls across agent turns, halts the loop with clear stop guidance, sets `X-CallBrace-Loop-Detected: true`, and displays a red `LOOP` banner in Web Inspector (`0` to disable).
- **MCP Schema Diet (`--compact-tools` / `compact_tools = true`):** Optional description compressor that strips verbose multi-line examples/code blocks from MCP tool & parameter descriptions to shrink verbose MCP tool schemas without altering parameter names, types, or `required` keys.
- **Argument, Schema & Truncated-Call Guards:** Strips `maxLength`/`minLength > 2000` (prevents `llama.cpp#25923` GBNF crashes), strips `strict: true` by default for Ollama/`llama.cpp` while auto-preserving it on `vllm` backends (`--no-strip-strict` to keep everywhere), auto-sets `parallel_tool_calls: false` on forced single-function `tool_choice`, supports duplicate `</parameter>` XML tags, unquotes double-quoted `enum`/`const` strings, drops fail-closed `null`/empty tool names, guards truncated `finish_reason == "length"` tool calls, and adds fuzzy `did you mean '...'?` key suggestions on validation errors.

- **Verified Live Client — Kilo Code (VS Code) & Updated Web Inspector Screenshot:** End-to-end verified with `gemma3:12b` on Windows 11 + Ollama (tool schema sanitization, `Glob` execution, `KV: HIT` prefix reuse, and `smart_stream` live prose passthrough); refreshed `docs/inspector_ui.png` with live `v2.2.0` traces.

### Fixed
- **PyPI README Images & Links:** Converted relative `docs/assets/*.png`, `docs/inspector_ui.png`, and repository links in `README.md` to absolute `raw.githubusercontent.com` / `github.com` URLs so PyPI renders all charts and links cleanly.

## [2.1.0] - 2026-12-31

Install directly from PyPI: `pip install callbrace` (or `uvx callbrace serve`)

### Added
- **Smart Stream Buffering (`--smart-stream` / `smart_stream = true`):** Streams plain-text replies live token-by-token instead of buffering the entire upstream response when `tools` are present, while still buffering and repairing tool calls when a tool-call delta or inline marker is detected.
- **Structured Outputs Repair (`response_format`: `json_object` & `json_schema`):** Sanitizes `json_schema` payloads for local GBNF backends (`$defs`/`$ref`, `anyOf` nullable, empty `not`), strips `<think>` blocks and markdown fences, deterministically repairs malformed JSON/Python dicts, and runs a 1-shot self-healing retry if required schema keys are still missing.
- **`tool_choice` Enforcement (`none`, `required`, specific function):** Injects explicit `tool_choice` directives in `prompt_tools` mode, disables inline tool extraction when `tool_choice="none"`, and triggers a 1-shot self-healing retry if a model ignores `tool_choice="required"` or calls the wrong function.
- **Auto-Detect Config (`callbrace init-config --detect`) & Live Hot-Reload:** Probes local Ollama (`11434`), `llama-server` (`8080`), LM Studio (`1234`), and vLLM (`8000`) ports to generate a tailored `callbrace.toml`, and automatically hot-reloads `callbrace.toml` changes while `callbrace serve --config` is running (safely keeping the last valid config if a file save has a syntax error).
- **Web Inspector Context Diagnostics & Sanitized Trace Export:** Displays `prompt_tokens` and yellow **Context truncation risk** warnings (in both `/_callbrace/ui` and CLI `--trace`, plus `X-CallBrace-Context-Warning` header), and adds **Copy Sanitized Trace** / **Download JSON** buttons backed by `GET /_callbrace/traces/{id}/export` with automatic secret/API-key redaction for GitHub bug reports.
- **GHCR Docker Automation & Compose Stack:** Added `.github/workflows/docker.yml` to publish `ghcr.io/gorbenborgen-maker/callbrace:latest` on release tags and a ready-to-run `docker-compose.yml` wiring CallBrace with Open WebUI.

## [2.0.0] - 2026-12-31

Install directly from PyPI: `pip install callbrace`

### Added
- **PyPI Package & Docker Support:** Published `callbrace==2.0.0` to PyPI (`pip install callbrace`), plus a non-root `Dockerfile` with healthcheck, `.dockerignore`, and split GitHub Actions CI (`ci.yml`) + PyPI Trusted Publisher workflow (`publish.yml`).
- **Multi-Backend Model Router (`callbrace.toml` & `callbrace init-config`):** Route requests across Ollama (`11434`), `llama-server` (`8080`), LM Studio (`1234`), or any OpenAI-compatible server using `<backend>/<model>` prefixes, per-model glob overrides (`[models."..."]`), live `/v1/models` aggregation, and masked `/_callbrace/routes`.
- **Built-In Live Web Inspector (`/_callbrace/ui`) & CLI `--trace`:** Zero-CDN dark-mode web inspector, in-memory trace ring buffer (`GET`/`DELETE /_callbrace/traces`), and Rich terminal panels showing raw upstream output vs. repaired `tool_calls`.
- **Multi-Backend Diagnostics (`callbrace check --config callbrace.toml`):** Probes all configured backends concurrently in a single Rich status table and checks `OLLAMA_CONTEXT_LENGTH`.
- **Hard MCP & Agent Benchmark Suite (`--suite mcp-hard` / `--suite all`):** 12 new real-world torture cases covering deeply nested `$defs`/`$ref` + `anyOf` + empty-object MCP schemas, Continue-style content-part arrays, parallel multi-tool calls, broken Turn-3 histories, and negative no-tool checks. Verified across 8 Ollama models: `38/96 (39.6%)` Direct -> **`88/96 (91.7%)` CallBrace** (+52.1 pp).
- **Verified Open WebUI (Docker) Integration:** End-to-end tested with Open WebUI Native Function Calling via `http://host.docker.internal:8787/v1` and `ollama/gemma3:12b`, documented in the setup guide.

### Fixed
- **Parallel ```` ```tool_call ```` fenced blocks (`response_repair.py`):** Broadened fenced tool-call extraction to match ```` ```tool_call ```` / ```` ```tool ```` fences and strip only matched spans (fixed `gemma3:12b` parallel tool calling from 11/12 to 12/12 on `mcp-hard`).
- **Open WebUI Turn-2 anti-loop fix (`prompt_tools.py`):** Added explicit post-`<tool_result>` stop guidance so non-native tool models like `gemma3:12b` execute a tool once and return a clean Turn-2 answer in Open WebUI's Native Function Calling mode.
- **Clean terminal logs (`proxy.py`):** Suppressed repetitive `GET /_callbrace/*` and `GET /favicon.ico` Uvicorn polling access logs and added `204 No Content` on `/favicon.ico`.

## [1.0.1] - 2026-12-30

### Fixed
- **Continue (VS Code) content-part flattening:** Flattened text-only `content: [{"type": "text", "text": "..."}]` arrays in `request_normalizer.py` and `prompt_tools.py` while preserving multimodal `image_url` parts.
- **Verified LM Studio (`0.4.32`) support:** Added live benchmark results for `qwen2.5-coder-7b-instruct` and `gemma-3-12b-it` (`2/60 -> 60/60`, 100%).

## [1.0.0] - 2026-12-28

### Added
- Initial stable release of CallBrace: OpenAI-compatible local repair proxy, MCP JSON Schema sanitizer, Turn-2 request normalizer, response repair + one-shot self-healing retry, streaming tool-call bridge, and 30-case `--suite core` benchmark verified across 20 Ollama and 6 `llama.cpp` models.
