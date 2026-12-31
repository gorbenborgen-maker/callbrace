# Changelog

All notable changes to CallBrace are documented in this file.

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
