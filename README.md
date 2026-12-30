# CallBrace

Drop-in OpenAI-compatible repair proxy for local LLM tool calling and MCP schemas.

Sit CallBrace between your OpenAI-compatible coding agent (tested live with **OpenCode** and **Continue** in VS Code Agent mode) and your local inference server (tested live with **Ollama**, **`llama-server`**, and **LM Studio**; compatible with any OpenAI-style local backend) to catch and repair the protocol bugs that make local agents crash, return HTTP 400/500, or leak tool calls as raw text.

100% local, zero telemetry, zero external LLM calls, MIT licensed.

## Real-World Benchmark (28 Runs Across 3 Backends, 840 Cases)

Every number below was measured on a single local machine (**RTX 5080**, `temperature=0.0`, `max_tokens=1024`) using CallBrace's built-in 30-case agentic & MCP suite (6 categories: basic agent actions, nested JSON arguments, quirky MCP schemas, multi-turn tool histories, multi-tool & negative selection, and tricky code/regex escaping).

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

## Verified Live Coding Agents & Clients

We only list clients we actually tested end-to-end on real workspaces:

| Client | Status | Verified Models & Observations |
| :--- | :---: | :--- |
| **OpenCode Desktop (v2)** | Verified | Tested with `gemma3:12b` (fails directly on Ollama with `does not support tools`), `qwen2.5-coder:7b`, and `deepseek-r1:8b`. All three invoked OpenCode's native `Glob` tool and summarized the workspace through CallBrace. |
| **Continue (VS Code, Agent mode)** | Verified | Tested with `gemma3:12b` invoking Continue's native `ls` tool cleanly. Live testing caught Continue sending OpenAI content-part arrays (`[{"type": "text", "text": "..."}]`), which we fixed in `v1.0.1` (`req_flatten_text_content_parts`). |
| **Cline (VS Code)** | Known Upstream Blocker | Cline's `OpenAI Compatible` provider currently throws `Invalid URL` on `http://127.0.0.1` / `http://localhost` due to an upstream Cline URL validator bug ([cline/cline#11216](https://github.com/cline/cline/issues/11216)), unrelated to CallBrace. |

## Setup & Usage Guides

### Step 1: Install CallBrace

Requires Python 3.10+.

```bash
git clone https://github.com/gorbenborgen-maker/callbrace.git
cd callbrace
pip install -e .
```

### Step 2: Start Your Local Backend & CallBrace

Pick the local server you already use, check connectivity, and launch CallBrace on port `8787`.

#### Option A: Ollama (default port `11434`)

Coding agents send large system prompts and tool schemas, so set Ollama's default context length to at least `32768` before starting Ollama:

```bash
# Linux / macOS
export OLLAMA_CONTEXT_LENGTH=32768

# Windows PowerShell (persistent user env var, then restart Ollama)
[Environment]::SetEnvironmentVariable("OLLAMA_CONTEXT_LENGTH", "32768", "User")
```

Verify and start the proxy:

```bash
callbrace check --upstream http://127.0.0.1:11434
callbrace serve --upstream http://127.0.0.1:11434 --port 8787
```

#### Option B: `llama.cpp` (`llama-server`, default port `8080`)

Start `llama-server` with `--jinja` and a 32K context window, then attach CallBrace:

```bash
llama-server -hf bartowski/google_gemma-3-12b-it-GGUF:Q4_K_M --jinja -c 32768 --port 8080
callbrace check --upstream http://127.0.0.1:8080
callbrace serve --upstream http://127.0.0.1:8080 --port 8787
```

#### Option C: LM Studio (`0.4.32`, default port `1234`)

1. Download and load your model in LM Studio (e.g. `qwen2.5-coder-7b-instruct` or `gemma-3-12b-it`, `Q4_K_M`).
2. Open **Model Server** in the left sidebar and toggle the server to **Running** (port `1234`).
3. Verify the exact model ID exposed by LM Studio and start CallBrace:

```bash
callbrace check --upstream http://127.0.0.1:1234
callbrace serve --upstream http://127.0.0.1:1234 --port 8787
```

### Step 3: Connect Your Coding Agent

Point any OpenAI-compatible client to `http://127.0.0.1:8787/v1` (any non-empty API key works, e.g. `callbrace`).

#### OpenCode Desktop (`~/.config/opencode/opencode.jsonc`)

Create or update `~/.config/opencode/opencode.jsonc` (on Windows: `C:\Users\<your-user>\.config\opencode\opencode.jsonc`, saved as UTF-8 without BOM):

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

Restart OpenCode and pick `gemma3:12b (CallBrace)` from the model selector. Replace model keys with the exact IDs shown by `callbrace check` if you are using LM Studio or `llama-server`.

#### Continue (VS Code, Agent mode — `~/.continue/config.yaml`)

Add a model entry to `~/.continue/config.yaml` (on Windows: `C:\Users\<your-user>\.continue\config.yaml`) with `capabilities: [tool_use]`:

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

Reload VS Code, switch Continue to **Agent** mode, select `CallBrace gemma3:12b`, and ask it to inspect files in your workspace.

#### Python / OpenAI SDK (Custom Agents & MCP Clients)

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8787/v1",
    api_key="callbrace",
)

resp = client.chat.completions.create(
    model="gemma3:12b",
    messages=[{"role": "user", "content": "List files in the current directory"}],
    tools=[...],
)
```

### Step 4: Inspect Live Repairs & Run Your Own Benchmark

Watch which repair rules fired in real time:

```bash
curl http://127.0.0.1:8787/_callbrace/stats
```

Or in Windows PowerShell:

```powershell
Invoke-RestMethod http://127.0.0.1:8787/_callbrace/stats | ConvertTo-Json -Depth 5
```

Run the built-in 30-case Direct vs CallBrace benchmark on your own GPU:

```bash
callbrace bench --upstream http://127.0.0.1:11434 --models gemma3:12b
```

This prints a terminal summary table and writes `bench_out/bench_results.json`, `bench_out/bench_failures.md`, and a ready-to-share `bench_out/reddit_table.md`.

## What CallBrace Fixes Automatically

| Layer | Failure Mode | What CallBrace Does |
| :--- | :--- | :--- |
| **MCP & GBNF Schemas** | `llama-server` crashes or locks out keys on missing `type`, `{"not": {}}`, `anyOf` nullable, `$defs`/`$ref`, `type: ["string", "null"]`, or nested `{"type": "object", "properties": {}}` | Sanitizes schemas and opens empty nested object properties (`additionalProperties: true`) before forwarding upstream |
| **Turn-2 History & Content Parts** | Ollama HTTP 400 on object `arguments` in history; strict Jinja templates rejecting orphaned `role: "tool"` or consecutive `user` turns; clients like Continue sending text-only OpenAI content-part arrays `[{"type": "text", "text": "..."}]` | Normalizes historical `arguments` to JSON strings, links missing `tool_call_id`s, rescues orphaned tool outputs, merges consecutive roles, and flattens text-only content-part arrays (preserving multimodal `image_url` parts) |
| **Unsupported Native `tools`** | Models/templates that return HTTP 400 (`does not support tools`, `unable to generate parser for this template`) or silently ignore `tools` (`gemma3`, `deepseek-r1`, `phi4-mini`, `Mistral-7B-Instruct-v0.3` GGUF) | Automatically switches to compact `<tool_call>` prompt-tools mode and caches the fallback per model |
| **Leaked Inline & Parallel Calls** | Local models emit `<tool_call>...</tool_call>`, nested XML `<name>...</name><arguments>...</arguments>`, `<function name="..." arguments='...'/>`, `<function=name>{...}</function>`, `[TOOL_CALLS]`, `tool_name[ARGS]{...}`, fenced JSON, or bare JSON in `content` / `reasoning_content` | Extracts single and parallel calls into spec-compliant OpenAI `tool_calls` with `finish_reason: "tool_calls"` |
| **Malformed JSON & Python Dicts** | Trailing commas, unescaped newlines or inner quotes in code strings, truncated braces, double-encoded JSON, Python single-quoted dicts, mixed JSON `true`/`false`/`null` + single quotes | Zero-dependency deterministic JSON repair, optional-`null` stripping, nested-args unwrapping, and scalar type coercion (`"42"` -> `42`, `"false"` -> `false`) |
| **Upstream HTTP 500 Parse Crashes** | Local servers return HTTP 500 when a model emits invalid JSON inside a native tool call | Catches retryable backend parser 500s and runs a 1-shot RFC-8259 self-healing retry |
| **Streaming Drops** | Local backends drop or corrupt `tool_calls` delta chunks on `stream: true` | Unstreams tool requests upstream, repairs cleanly, and re-emits valid OpenAI SSE chunks |
| **Schema Violations & Empty Replies** | Missing required params, schema-echo responses, minor tool-name typos (`readFile` vs `read_file`), or empty completions | Fuzzy-matches unambiguous tool names and runs a 1-shot silent self-healing retry with exact validation errors |

## What CallBrace Intentionally Does NOT Fix

CallBrace is a **protocol repair layer**, not a benchmark cheat. The remaining **15/840 failures (1.8%)** across the 28 tested runs are genuine model reasoning mistakes that a proxy should never mask:

- **Tool hallucinations on general-knowledge questions** (`select_05_negative_no_tool`): `llama3.1:8b`, `llama3.2:3b`, `Meta-Llama-3.1-8B-Instruct-GGUF`, and `Mistral-7B-Instruct-v0.3-GGUF` occasionally invent an `http_request` call instead of answering in plain text.
- **Wrong tool choice or prose refusal**: `qwen2.5:3b` and `ministral-3:8b` sometimes call `list_dir` instead of `read_file`/`grep_search`, or answer in prose instead of calling a tool.
- **Truncated string content**: `llama3.2:3b` and `Meta-Llama-3.1-8B-Instruct-GGUF` occasionally truncate code strings mid-token (`"msg = "`).
- **Wrong argument value**: `DeepSeek-R1-Distill-Qwen-7B-GGUF` passed an incorrect regex pattern on `basic_03` and wrapped an enum string in extra quotes on `select_03`.

## How It Compares

- **Native `llama-server --jinja` / Ollama / LM Studio**: Great when the model's Jinja template matches your client and your MCP server emits clean JSON Schema. Breaks on quirky MCP schemas (e.g. [llama.cpp#14227](https://github.com/ggml-org/llama.cpp/issues/14227)), non-tool templates, or leaked XML/JSON tool calls. CallBrace sits directly in front of them with zero model changes.
- **LiteLLM**: Full multi-provider gateway, not focused on local GGUF/Ollama tool-call edge cases (and has its own local tool-calling friction, e.g. [litellm#19742](https://github.com/BerriAI/litellm/issues/19742)). CallBrace is a tiny single-purpose sidecar you can run in front of Ollama, `llama-server`, or LM Studio in 10 seconds.
- **Dedicated tool-call proxies** ([toolbridge](https://github.com/oct4pie/toolbridge), [llm-toolcall-proxy](https://github.com/ziozzang/llm-toolcall-proxy)): Similar spirit; CallBrace combines request-side MCP/GBNF schema sanitization, Turn-2 history normalization, content-part flattening, automatic `prompt-tools` fallback, multi-format response extraction (Hermes XML, nested XML, `<function>`, Mistral `[ARGS]`, bare/fenced JSON, Python dicts), SSE bridging, and a built-in reproducible 30-case benchmark (`callbrace bench`).

## Running Tests

```bash
python -m unittest discover -s tests -v
```

All 62 stdlib `unittest` regression tests run in ~0.1s with zero network calls.
