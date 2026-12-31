# Changelog

All notable changes to CallBrace are documented in this file.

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
