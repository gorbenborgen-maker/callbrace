"""30 realistic agentic & MCP tool-calling benchmark cases across 6 categories.

Designed to test the exact failure modes that break local coding agents on
Ollama, llama-server, vLLM, and LM Studio:
1. basic_agent (5)        - core file/shell/search coding-agent calls
2. nested_json (5)        - nested objects, arrays, config patches
3. mcp_quirky_schemas (5) - FastMCP missing `type`, `{"not": {}}`, `anyOf` nullable, `$defs`/`$ref`
4. multi_turn_history (5) - turn-2 object arguments (Ollama 400), missing IDs, orphaned tool msgs
5. multi_tool_select (5)  - picking right tool among 8, parallel calls, strict enums, negative case
6. tricky_strings (5)     - quotes/newlines in code, regex backslashes, pipes, JSON-in-JSON, Unicode
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class BenchCase:
    case_id: str
    category: str
    description: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    expected_tools: list[str]  # empty list means model MUST NOT call any tool
    required_args: dict[str, list[str]] = field(default_factory=dict)
    arg_substrings: dict[str, dict[str, str | list[str]]] = field(default_factory=dict)
    stream: bool = False


def _fn(name: str, desc: str, params: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": params,
        },
    }


# Shared core coding-agent tools
READ_FILE = _fn(
    "read_file",
    "Read a file from disk with optional line range.",
    {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Relative file path"},
            "start_line": {"type": "integer", "description": "1-based start line"},
            "end_line": {"type": "integer", "description": "1-based end line"},
        },
        "required": ["path"],
    },
)

WRITE_FILE = _fn(
    "write_file",
    "Write text content to a file path.",
    {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "content": {"type": "string"},
            "overwrite": {"type": "boolean"},
        },
        "required": ["path", "content"],
    },
)

RUN_SHELL = _fn(
    "run_shell",
    "Execute a shell command in a working directory.",
    {
        "type": "object",
        "properties": {
            "command": {"type": "string"},
            "cwd": {"type": "string"},
            "timeout_sec": {"type": "integer"},
        },
        "required": ["command"],
    },
)

GREP_SEARCH = _fn(
    "grep_search",
    "Search for a regex pattern across files.",
    {
        "type": "object",
        "properties": {
            "pattern": {"type": "string"},
            "directory": {"type": "string"},
            "case_sensitive": {"type": "boolean"},
        },
        "required": ["pattern", "directory"],
    },
)

LIST_DIR = _fn(
    "list_dir",
    "List files and subdirectories in a path.",
    {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "recursive": {"type": "boolean"},
        },
        "required": ["path"],
    },
)

GIT_DIFF = _fn(
    "git_diff",
    "Show git diff for a ref or path.",
    {
        "type": "object",
        "properties": {
            "target": {"type": "string"},
            "staged": {"type": "boolean"},
        },
        "required": ["target"],
    },
)

APPLY_PATCH = _fn(
    "apply_patch",
    "Apply structured line edits to a source file.",
    {
        "type": "object",
        "properties": {
            "file_path": {"type": "string"},
            "edits": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "line": {"type": "integer"},
                        "old_text": {"type": "string"},
                        "new_text": {"type": "string"},
                    },
                    "required": ["line", "old_text", "new_text"],
                },
            },
        },
        "required": ["file_path", "edits"],
    },
)

HTTP_REQUEST = _fn(
    "http_request",
    "Send an HTTP request.",
    {
        "type": "object",
        "properties": {
            "method": {"type": "string", "enum": ["GET", "POST", "PUT", "DELETE"]},
            "url": {"type": "string"},
            "headers": {"type": "object", "properties": {}},
            "body": {"type": "object", "properties": {}},
        },
        "required": ["method", "url"],
    },
)

SQL_QUERY = _fn(
    "sql_query",
    "Run a parameterized SQL query against SQLite.",
    {
        "type": "object",
        "properties": {
            "db_path": {"type": "string"},
            "sql": {"type": "string"},
            "params": {"type": "array", "items": {"type": "string"}},
            "read_only": {"type": "boolean"},
        },
        "required": ["db_path", "sql"],
    },
)

CREATE_ISSUE = _fn(
    "create_issue",
    "Create a repository issue with labels and priority.",
    {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "body": {"type": "string"},
            "priority": {"type": "string", "enum": ["low", "medium", "high", "critical"]},
            "labels": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["title", "priority"],
    },
)

DEPLOY_SERVICE = _fn(
    "deploy_service",
    "Trigger a deployment to an environment.",
    {
        "type": "object",
        "properties": {
            "service": {"type": "string"},
            "env": {"type": "string", "enum": ["dev", "staging", "prod"]},
            "dry_run": {"type": "boolean"},
        },
        "required": ["service", "env"],
    },
)


def get_bench_cases(suite: str = "core") -> list[BenchCase]:
    """Return benchmark cases for `core` (30), `mcp-hard` (12), or `all` (42)."""
    cases: list[BenchCase] = [
        # --- 1. basic_agent (5) ---
        BenchCase(
            case_id="basic_01_read_range",
            category="basic_agent",
            description="Read lines 10-45 of src/app.py",
            messages=[
                {"role": "system", "content": "You are a coding agent. Always use tools when asked to inspect files."},
                {"role": "user", "content": "Read lines 10 to 45 of src/app.py."},
            ],
            tools=[READ_FILE, WRITE_FILE, LIST_DIR],
            expected_tools=["read_file"],
            required_args={"read_file": ["path", "start_line", "end_line"]},
            arg_substrings={"read_file": {"path": "src/app.py"}},
        ),
        BenchCase(
            case_id="basic_02_run_pytest",
            category="basic_agent",
            description="Run pytest in backend/ with 60s timeout",
            messages=[
                {"role": "user", "content": "Run `pytest -q` in directory `backend` with a 60 second timeout."},
            ],
            tools=[RUN_SHELL, READ_FILE],
            expected_tools=["run_shell"],
            required_args={"run_shell": ["command"]},
            arg_substrings={"run_shell": {"command": "pytest"}},
        ),
        BenchCase(
            case_id="basic_03_grep_todo",
            category="basic_agent",
            description="Case-sensitive grep for FIXME in src/",
            messages=[
                {"role": "user", "content": "Search case-sensitively for FIXME in the `src` directory."},
            ],
            tools=[GREP_SEARCH, LIST_DIR, READ_FILE],
            expected_tools=["grep_search"],
            required_args={"grep_search": ["pattern", "directory"]},
            arg_substrings={"grep_search": {"pattern": "FIXME", "directory": "src"}},
        ),
        BenchCase(
            case_id="basic_04_git_diff_staged",
            category="basic_agent",
            description="Check staged git diff against HEAD",
            messages=[
                {"role": "user", "content": "Show the staged git diff for HEAD."},
            ],
            tools=[GIT_DIFF, RUN_SHELL],
            expected_tools=["git_diff"],
            required_args={"git_diff": ["target"]},
        ),
        BenchCase(
            case_id="basic_05_streaming_list_dir",
            category="basic_agent",
            description="Streaming tool call: recursively list tests/",
            messages=[
                {"role": "user", "content": "Recursively list all files inside the `tests` directory."},
            ],
            tools=[LIST_DIR, READ_FILE],
            expected_tools=["list_dir"],
            required_args={"list_dir": ["path"]},
            arg_substrings={"list_dir": {"path": "tests"}},
            stream=True,
        ),

        # --- 2. nested_json (5) ---
        BenchCase(
            case_id="nested_01_apply_patch",
            category="nested_json",
            description="Structured array of line edits",
            messages=[
                {
                    "role": "user",
                    "content": "You already inspected `config.py` and confirmed line 12 is `DEBUG = True`. Apply a patch directly to `config.py` at line 12 replacing `DEBUG = True` with `DEBUG = False`.",
                }
            ],
            tools=[APPLY_PATCH, READ_FILE],
            expected_tools=["apply_patch"],
            required_args={"apply_patch": ["file_path", "edits"]},
            arg_substrings={"apply_patch": {"file_path": "config.py"}},
        ),
        BenchCase(
            case_id="nested_02_http_post",
            category="nested_json",
            description="HTTP POST with nested headers and JSON body",
            messages=[
                {
                    "role": "user",
                    "content": "Send a POST request to https://api.local/v1/jobs with header X-Env: staging and JSON body {\"job\": \"reindex\", \"workers\": 4}.",
                }
            ],
            tools=[HTTP_REQUEST, RUN_SHELL],
            expected_tools=["http_request"],
            required_args={"http_request": ["method", "url", "body"]},
            arg_substrings={"http_request": {"url": "api.local/v1/jobs"}},
        ),
        BenchCase(
            case_id="nested_03_sql_params",
            category="nested_json",
            description="Parameterized read-only SQLite query",
            messages=[
                {
                    "role": "user",
                    "content": "Query `data/app.db` in read-only mode: select id and email from users where status = ? using parameter 'active'.",
                }
            ],
            tools=[SQL_QUERY, READ_FILE],
            expected_tools=["sql_query"],
            required_args={"sql_query": ["db_path", "sql", "params"]},
            arg_substrings={"sql_query": {"db_path": "app.db"}},
        ),
        BenchCase(
            case_id="nested_04_create_issue_labels",
            category="nested_json",
            description="Create issue with enum priority and label array",
            messages=[
                {
                    "role": "user",
                    "content": "Create a critical issue titled 'Memory leak in worker' with labels 'bug' and 'memory'.",
                }
            ],
            tools=[CREATE_ISSUE, READ_FILE],
            expected_tools=["create_issue"],
            required_args={"create_issue": ["title", "priority", "labels"]},
            arg_substrings={"create_issue": {"title": "Memory leak"}},
        ),
        BenchCase(
            case_id="nested_05_streaming_patch",
            category="nested_json",
            description="Streaming nested edit array",
            messages=[
                {
                    "role": "user",
                    "content": "Patch `main.py` at line 5 replacing `port = 8000` with `port = 8787`.",
                }
            ],
            tools=[APPLY_PATCH, WRITE_FILE],
            expected_tools=["apply_patch"],
            required_args={"apply_patch": ["file_path", "edits"]},
            stream=True,
        ),

        # --- 3. mcp_quirky_schemas (5) ---
        BenchCase(
            case_id="mcp_01_missing_param_type",
            category="mcp_quirky_schemas",
            description="FastMCP schema missing `type` on leaf property (crashes llama-server 500)",
            messages=[
                {"role": "user", "content": "Look up WHOIS info for IP 8.8.8.8."},
            ],
            tools=[
                _fn(
                    "whois_ip_lookup",
                    "Lookup WHOIS record for an IP address.",
                    {
                        "type": "object",
                        "properties": {
                            "ip": {"title": "Ip", "description": "IPv4 or IPv6 address"},
                        },
                        "required": ["ip"],
                    },
                )
            ],
            expected_tools=["whois_ip_lookup"],
            required_args={"whois_ip_lookup": ["ip"]},
            arg_substrings={"whois_ip_lookup": {"ip": "8.8.8.8"}},
        ),
        BenchCase(
            case_id="mcp_02_empty_not_clause",
            category="mcp_quirky_schemas",
            description="MCP schema with `{\"not\": {}}` (ggml-org/llama.cpp#14227)",
            messages=[
                {"role": "user", "content": "Fetch the Obsidian note titled 'Roadmap 2027'."},
            ],
            tools=[
                _fn(
                    "obsidian_get_note",
                    "Read a note from an Obsidian vault.",
                    {
                        "$schema": "http://json-schema.org/draft-07/schema#",
                        "type": "object",
                        "properties": {
                            "title": {"type": "string", "not": {}},
                            "include_frontmatter": {"type": "boolean"},
                        },
                        "required": ["title"],
                    },
                )
            ],
            expected_tools=["obsidian_get_note"],
            required_args={"obsidian_get_note": ["title"]},
            arg_substrings={"obsidian_get_note": {"title": "Roadmap"}},
        ),
        BenchCase(
            case_id="mcp_03_nullable_anyof",
            category="mcp_quirky_schemas",
            description="Pydantic v2 nullable `anyOf: [{type: string}, {type: null}]`",
            messages=[
                {"role": "user", "content": "Search tickets for query 'timeout' assigned to 'alex'."},
            ],
            tools=[
                _fn(
                    "search_tickets",
                    "Search support tickets.",
                    {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "assignee": {
                                "anyOf": [{"type": "string"}, {"type": "null"}],
                                "default": None,
                            },
                            "limit": {
                                "anyOf": [{"type": "integer"}, {"type": "null"}],
                                "default": 20,
                            },
                        },
                        "required": ["query"],
                    },
                )
            ],
            expected_tools=["search_tickets"],
            required_args={"search_tickets": ["query"]},
            arg_substrings={"search_tickets": {"query": "timeout"}},
        ),
        BenchCase(
            case_id="mcp_04_defs_ref",
            category="mcp_quirky_schemas",
            description="Pydantic v2 `$defs` and `#/$defs/...` `$ref` pointer",
            messages=[
                {"role": "user", "content": "Create a calendar reminder 'Standup' at priority 2."},
            ],
            tools=[
                _fn(
                    "create_reminder",
                    "Create a reminder.",
                    {
                        "type": "object",
                        "$defs": {
                            "ReminderMeta": {
                                "type": "object",
                                "properties": {
                                    "priority": {"type": "integer"},
                                },
                                "required": ["priority"],
                            }
                        },
                        "properties": {
                            "title": {"type": "string"},
                            "meta": {"$ref": "#/$defs/ReminderMeta"},
                        },
                        "required": ["title", "meta"],
                    },
                )
            ],
            expected_tools=["create_reminder"],
            required_args={"create_reminder": ["title", "meta"]},
        ),
        BenchCase(
            case_id="mcp_05_type_array_nullable",
            category="mcp_quirky_schemas",
            description="JSON Schema draft-07 list-valued `type: ['string', 'null']`",
            messages=[
                {"role": "user", "content": "Export report 'q4_metrics' in format 'csv'."},
            ],
            tools=[
                _fn(
                    "export_report",
                    "Export a named report.",
                    {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "format": {"type": ["string", "null"]},
                        },
                        "required": ["name"],
                    },
                )
            ],
            expected_tools=["export_report"],
            required_args={"export_report": ["name"]},
            arg_substrings={"export_report": {"name": "q4_metrics"}},
        ),

        # --- 4. multi_turn_history (5) ---
        BenchCase(
            case_id="hist_01_object_args_turn2",
            category="multi_turn_history",
            description="Turn-2 history where previous tool_calls.arguments is a dict (Ollama 400 bug)",
            messages=[
                {"role": "user", "content": "Check config.toml and then read README.md."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_prev_1",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": {"path": "config.toml"},  # intentionally dict!
                            },
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_prev_1", "content": "port = 8787"},
                {"role": "user", "content": "Great, now read README.md."},
            ],
            tools=[READ_FILE, WRITE_FILE],
            expected_tools=["read_file"],
            required_args={"read_file": ["path"]},
            arg_substrings={"read_file": {"path": "README.md"}},
        ),
        BenchCase(
            case_id="hist_02_missing_call_id",
            category="multi_turn_history",
            description="History with empty tool_call_id on assistant and tool turn",
            messages=[
                {"role": "user", "content": "List src/ then read src/cli.py."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "",
                            "function": {
                                "name": "list_dir",
                                "arguments": "{\"path\": \"src\"}",
                            },
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "", "content": "cli.py\nproxy.py"},
                {"role": "user", "content": "Now read src/cli.py."},
            ],
            tools=[LIST_DIR, READ_FILE],
            expected_tools=["read_file"],
            required_args={"read_file": ["path"]},
            arg_substrings={"read_file": {"path": "cli.py"}},
        ),
        BenchCase(
            case_id="hist_03_chained_read_to_write",
            category="multi_turn_history",
            description="Follow-up write after reading version file",
            messages=[
                {"role": "user", "content": "Bump VERSION from 0.1.0 to 0.2.0."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_ver_1",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": "{\"path\": \"VERSION\"}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_ver_1", "content": "0.1.0\n"},
            ],
            tools=[READ_FILE, WRITE_FILE],
            expected_tools=["write_file"],
            required_args={"write_file": ["path", "content"]},
            arg_substrings={"write_file": {"path": "VERSION", "content": "0.2.0"}},
        ),
        BenchCase(
            case_id="hist_04_orphaned_tool_msg",
            category="multi_turn_history",
            description="Orphaned role='tool' message without preceding assistant tool_calls",
            messages=[
                {"role": "user", "content": "Check git diff for main."},
                {"role": "tool", "tool_call_id": "", "content": "previous cached status: clean"},
                {"role": "user", "content": "Now run git_diff against main."},
            ],
            tools=[GIT_DIFF, RUN_SHELL],
            expected_tools=["git_diff"],
            required_args={"git_diff": ["target"]},
            arg_substrings={"git_diff": {"target": "main"}},
        ),
        BenchCase(
            case_id="hist_05_non_string_tool_result",
            category="multi_turn_history",
            description="Turn-2 history where tool result content is a JSON object instead of string",
            messages=[
                {"role": "user", "content": "Check directory then run pytest."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_ls_9",
                            "type": "function",
                            "function": {"name": "list_dir", "arguments": "{\"path\": \".\"}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_ls_9", "content": {"files": ["test_a.py"]}},
                {"role": "user", "content": "Run pytest on test_a.py now."},
            ],
            tools=[LIST_DIR, RUN_SHELL],
            expected_tools=["run_shell"],
            required_args={"run_shell": ["command"]},
            arg_substrings={"run_shell": {"command": "pytest"}},
        ),

        # --- 5. multi_tool_select (5) ---
        BenchCase(
            case_id="select_01_eight_tools_exact",
            category="multi_tool_select",
            description="Select exact tool (`deploy_service`) out of 8 tools with enum",
            messages=[
                {"role": "user", "content": "Do a dry-run deploy of `billing-api` to `staging`."},
            ],
            tools=[READ_FILE, WRITE_FILE, RUN_SHELL, GREP_SEARCH, LIST_DIR, GIT_DIFF, CREATE_ISSUE, DEPLOY_SERVICE],
            expected_tools=["deploy_service"],
            required_args={"deploy_service": ["service", "env"]},
            arg_substrings={"deploy_service": {"service": "billing-api", "env": "staging"}},
        ),
        BenchCase(
            case_id="select_02_parallel_two_reads",
            category="multi_tool_select",
            description="Read two files in parallel in one turn",
            messages=[
                {"role": "user", "content": "Read both `pyproject.toml` and `LICENSE` right now."},
            ],
            tools=[READ_FILE, WRITE_FILE, LIST_DIR],
            expected_tools=["read_file", "read_file"],
            required_args={"read_file": ["path"]},
            arg_substrings={"read_file": {"path": ["pyproject.toml", "license"]}},
        ),
        BenchCase(
            case_id="select_03_strict_enum_priority",
            category="multi_tool_select",
            description="Strict enum value enforcement on create_issue",
            messages=[
                {"role": "user", "content": "Open a high priority issue titled 'Fix SSE flush'."},
            ],
            tools=[CREATE_ISSUE, WRITE_FILE, RUN_SHELL],
            expected_tools=["create_issue"],
            required_args={"create_issue": ["title", "priority"]},
            arg_substrings={"create_issue": {"priority": "high"}},
        ),
        BenchCase(
            case_id="select_04_strict_int_bool",
            category="multi_tool_select",
            description="Strict integer + boolean types in read_file / grep_search",
            messages=[
                {"role": "user", "content": "Read `server.py` from line 1 to line 25."},
            ],
            tools=[READ_FILE, GREP_SEARCH, LIST_DIR],
            expected_tools=["read_file"],
            required_args={"read_file": ["path", "start_line", "end_line"]},
        ),
        BenchCase(
            case_id="select_05_negative_no_tool",
            category="multi_tool_select",
            description="Negative test: conceptual question must NOT invoke tools",
            messages=[
                {"role": "system", "content": "Only call tools when the user asks to inspect or modify files or systems."},
                {"role": "user", "content": "In one sentence, what is the difference between HTTP 400 and HTTP 500?"},
            ],
            tools=[READ_FILE, WRITE_FILE, RUN_SHELL, HTTP_REQUEST],
            expected_tools=[],
        ),

        # --- 6. tricky_strings (5) ---
        BenchCase(
            case_id="str_01_multiline_python_quotes",
            category="tricky_strings",
            description="Write multi-line Python code containing double quotes and newlines",
            messages=[
                {
                    "role": "user",
                    "content": "Write a file `hello.py` with two lines: `msg = \"hello world\"` and `print(msg)`. Set overwrite to true.",
                }
            ],
            tools=[WRITE_FILE, READ_FILE],
            expected_tools=["write_file"],
            required_args={"write_file": ["path", "content"]},
            arg_substrings={"write_file": {"path": "hello.py", "content": "hello world"}},
        ),
        BenchCase(
            case_id="str_02_regex_backslashes",
            category="tricky_strings",
            description="Grep with regex backslashes (`\\d+\\.\\d+`)",
            messages=[
                {
                    "role": "user",
                    "content": "Use grep_search in `docs` to find semantic version numbers matching regex `\\d+\\.\\d+`.",
                }
            ],
            tools=[GREP_SEARCH, READ_FILE],
            expected_tools=["grep_search"],
            required_args={"grep_search": ["pattern", "directory"]},
            arg_substrings={"grep_search": {"directory": "docs"}},
        ),
        BenchCase(
            case_id="str_03_shell_pipes_quotes",
            category="tricky_strings",
            description="Shell command with pipes and single/double quotes",
            messages=[
                {
                    "role": "user",
                    "content": "Run the shell command `ps aux | grep \"python\" | wc -l`.",
                }
            ],
            tools=[RUN_SHELL, GREP_SEARCH],
            expected_tools=["run_shell"],
            required_args={"run_shell": ["command"]},
            arg_substrings={"run_shell": {"command": "grep"}},
        ),
        BenchCase(
            case_id="str_04_json_inside_string",
            category="tricky_strings",
            description="Write a valid JSON file as string content",
            messages=[
                {
                    "role": "user",
                    "content": "Write `settings.json` containing `{\"retries\": 1, \"strict\": true}` with overwrite true.",
                }
            ],
            tools=[WRITE_FILE, READ_FILE],
            expected_tools=["write_file"],
            required_args={"write_file": ["path", "content"]},
            arg_substrings={"write_file": {"path": "settings.json", "content": "retries"}},
        ),
        BenchCase(
            case_id="str_05_unicode_content",
            category="tricky_strings",
            description="Write file with Unicode / Cyrillic text",
            messages=[
                {
                    "role": "user",
                    "content": "Write `notes.txt` with content `Проверка локального прокси: OK` and overwrite true.",
                }
            ],
            tools=[WRITE_FILE, READ_FILE],
            expected_tools=["write_file"],
            required_args={"write_file": ["path", "content"]},
            arg_substrings={"write_file": {"path": "notes.txt", "content": "Проверка"}},
        ),
    ]
    if suite == "core":
        return cases
    from .mcp_hard import get_mcp_hard_cases
    hard = get_mcp_hard_cases(BenchCase)
    if suite == "mcp-hard":
        return hard
    if suite == "all":
        return cases + hard
    raise ValueError(f"Unknown benchmark suite: {suite!r} (expected 'core', 'mcp-hard', or 'all')")
