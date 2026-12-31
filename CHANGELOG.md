# Changelog

All notable changes to CallBrace are documented in this file.

## [2.0.0] - 2026-12-31

### Added
- **Multi-backend model router (`callbrace.toml` & `callbrace init-config`):** Route requests across Ollama, `llama-server`, LM Studio, or any OpenAI-compatible server using `<backend>/<model>` prefixes, per-model glob overrides (`[models."..."]`), live `/v1/models` aggregation, and masked `/_callbrace/routes`.
- **Built-in Web Inspector (`/_callbrace/ui`) & CLI `--trace`:** Zero-CDN dark-mode web inspector, in-memory trace ring buffer (`GET`/`DELETE /_callbrace/traces`), and Rich terminal panels showing raw upstream output vs. repaired `tool_calls`.
- **Multi-backend diagnostics (`callbrace check --config callbrace.toml`):** Probes all configured backends concurrently in a single Rich status table and checks `OLLAMA_CONTEXT_LENGTH`.
- **Hard MCP & Agent benchmark suite (`--suite mcp-hard` / `--suite all`):** 12 new real-world cases covering deeply nested `$defs`/`$ref` + `anyOf` + empty-object MCP schemas, Continue-style content-part arrays, parallel multi-tool calls, broken Turn-3 histories, and negative no-tool checks. Verified across 8 Ollama models (`38/96 (39.6%)` Direct -> `88/96 (91.7%)` CallBrace).
- **Packaging & CI:** Non-root `Dockerfile`, `.dockerignore`, `callbrace.example.toml`, split GitHub Actions CI (`ci.yml`) and manual PyPI Trusted Publisher workflow (`publish.yml`).

### Fixed
- **Parallel ```` ```tool_call ```` fenced blocks:** Broadened fenced tool-call extraction in `response_repair.py` to match ```` ```tool_call ```` / ```` ```tool ```` tags and strip only matched spans (fixed `gemma3:12b` parallel tool calling from 11/12 to 12/12 on `mcp-hard`).
- **Open WebUI Turn-2 anti-loop fix (`prompt_tools.py`):** Added explicit post-`<tool_result>` stop guidance so non-native tool models like `gemma3:12b` execute a tool once and answer cleanly in Open WebUI's Native Function Calling mode.
- **Clean terminal logs:** Suppressed repetitive `GET /_callbrace/*` and `GET /favicon.ico` Uvicorn polling access logs and added `204 No Content` on `/favicon.ico`.

## [1.0.1] - 2026-12-30

### Fixed
- **Continue (VS Code) content-part flattening:** Flattened text-only `content: [{"type": "text", "text": "..."}]` arrays in `request_normalizer.py` and `prompt_tools.py` while preserving multimodal `image_url` parts.
- **Verified LM Studio (`0.4.32`) support:** Added live benchmark results for `qwen2.5-coder-7b-instruct` and `gemma-3-12b-it` (`2/60 -> 60/60`, 100%).

## [1.0.0] - 2026-12-28

### Added
- Initial stable release of CallBrace: OpenAI-compatible local repair proxy, MCP JSON Schema sanitizer, Turn-2 request normalizer, response repair + one-shot self-healing retry, streaming tool-call bridge, and 30-case `--suite core` benchmark verified across 20 Ollama and 6 `llama.cpp` models.
