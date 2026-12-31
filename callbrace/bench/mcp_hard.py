"""Hard real-world MCP & coding-agent torture suite (`--suite mcp-hard`, 12 cases)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .cases import BenchCase


DEEP_MCP_DEPLOY: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "mcp_deploy_service",
        "description": "Deploy a service with deeply nested $defs/$ref, nullable anyOf, and open metadata.",
        "parameters": {
            "type": "object",
            "$defs": {
                "TargetSpec": {
                    "type": "object",
                    "properties": {
                        "env": {"type": "string", "enum": ["dev", "staging", "prod"]},
                        "replicas": {"type": "integer"},
                    },
                    "required": ["env"],
                }
            },
            "properties": {
                "service": {"type": "string"},
                "target": {"$ref": "#/$defs/TargetSpec"},
                "tag": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "labels": {"type": "object", "properties": {}},
                "dry_run": {"type": ["boolean", "null"]},
            },
            "required": ["service", "target"],
        },
    },
}

DEEP_MCP_SQL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "mcp_query_db",
        "description": "Execute a parameterized read-only SQL query via MCP.",
        "parameters": {
            "type": "object",
            "properties": {
                "database": {"type": "string"},
                "sql": {"type": "string"},
                "params": {"type": "object", "properties": {}},
                "limit": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                "forbidden_marker": {"not": {}},
            },
            "required": ["database", "sql"],
        },
    },
}

READ_FILE_SIMPLE: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file from the workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "start_line": {"type": "integer"},
                "end_line": {"type": "integer"},
            },
            "required": ["path"],
        },
    },
}

GREP_SIMPLE: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "grep_search",
        "description": "Search workspace files for a pattern.",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "path": {"type": "string"},
            },
            "required": ["pattern"],
        },
    },
}

LIST_DIR_SIMPLE: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "list_dir",
        "description": "List files inside a directory.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
}

RUN_CMD_SIMPLE: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "run_command",
        "description": "Run a shell command in the workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout_sec": {"type": "integer"},
            },
            "required": ["command"],
        },
    },
}


def get_mcp_hard_cases(case_cls: type[BenchCase]) -> list[BenchCase]:
    """Return 12 hard real-world MCP & coding-agent cases across 4 categories."""
    return [
        # --- Category 1: client_content_parts (Continue / OpenCode wire formats) ---
        case_cls(
            case_id="hard_01_continue_content_parts_ls",
            category="client_content_parts",
            description="Continue-style text content-part array requesting directory listing",
            messages=[
                {
                    "role": "system",
                    "content": [{"type": "text", "text": "You are a coding agent with workspace tools."}],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "List the files in the `src` directory."},
                    ],
                },
            ],
            tools=[LIST_DIR_SIMPLE, READ_FILE_SIMPLE],
            expected_tools=["list_dir"],
            required_args={"list_dir": ["path"]},
            arg_substrings={"list_dir": {"path": "src"}},
            stream=True,
        ),
        case_cls(
            case_id="hard_02_multipart_user_grep",
            category="client_content_parts",
            description="Multi-segment text content-part array requesting grep search",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Context: investigating auth bug."},
                        {"type": "text", "text": "Search for `verify_jwt` inside `backend`."},
                    ],
                }
            ],
            tools=[GREP_SIMPLE, READ_FILE_SIMPLE],
            expected_tools=["grep_search"],
            required_args={"grep_search": ["pattern"]},
            arg_substrings={"grep_search": {"pattern": "verify_jwt"}},
            stream=True,
        ),
        case_cls(
            case_id="hard_03_content_parts_turn2_history",
            category="client_content_parts",
            description="Turn-2 history with content-part arrays and dict arguments",
            messages=[
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "List files in `app` then read `app/main.py`."}],
                },
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_cp_1",
                            "type": "function",
                            "function": {"name": "list_dir", "arguments": {"path": "app"}},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_cp_1",
                    "content": [{"type": "text", "text": "main.py\nconfig.py"}],
                },
            ],
            tools=[LIST_DIR_SIMPLE, READ_FILE_SIMPLE],
            expected_tools=["read_file"],
            required_args={"read_file": ["path"]},
            arg_substrings={"read_file": {"path": "main.py"}},
            stream=True,
        ),
        # --- Category 2: mcp_deep_schemas ($defs/$ref + anyOf + empty object + not) ---
        case_cls(
            case_id="hard_04_deep_ref_anyof_deploy",
            category="mcp_deep_schemas",
            description="Deploy MCP tool with $defs/$ref, nullable anyOf, and open labels object",
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Deploy service `billing-api` to `staging` with 2 replicas, "
                        "tag `v2.1.0`, label `team=core`, and `dry_run=true`."
                    ),
                }
            ],
            tools=[DEEP_MCP_DEPLOY],
            expected_tools=["mcp_deploy_service"],
            required_args={"mcp_deploy_service": ["service", "target"]},
            arg_substrings={"mcp_deploy_service": {"service": "billing-api"}},
            stream=True,
        ),
        case_cls(
            case_id="hard_05_deep_sql_not_empty_params",
            category="mcp_deep_schemas",
            description="SQL MCP tool with empty params object, nullable integer, and {not: {}}",
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Run `SELECT id, email FROM users WHERE active = :active` on database `prod_ro` "
                        "with params `{\"active\": true}` and limit `25`."
                    ),
                }
            ],
            tools=[DEEP_MCP_SQL],
            expected_tools=["mcp_query_db"],
            required_args={"mcp_query_db": ["database", "sql"]},
            arg_substrings={"mcp_query_db": {"database": "prod_ro", "sql": "SELECT"}},
            stream=True,
        ),
        case_cls(
            case_id="hard_06_deep_deploy_minimal_required",
            category="mcp_deep_schemas",
            description="Deploy MCP tool with only required fields (nullable optionals omitted)",
            messages=[
                {
                    "role": "user",
                    "content": "Deploy `worker` to `dev` environment using `mcp_deploy_service`.",
                }
            ],
            tools=[DEEP_MCP_DEPLOY, DEEP_MCP_SQL],
            expected_tools=["mcp_deploy_service"],
            required_args={"mcp_deploy_service": ["service", "target"]},
            arg_substrings={"mcp_deploy_service": {"service": "worker"}},
            stream=False,
        ),
        # --- Category 3: mcp_parallel_tools (2 tools in a single turn) ---
        case_cls(
            case_id="hard_07_parallel_list_and_grep",
            category="mcp_parallel_tools",
            description="Call both list_dir and grep_search in parallel",
            messages=[
                {
                    "role": "user",
                    "content": (
                        "In parallel, list the files in `tests` AND search for `FIXME` across `callbrace`."
                    ),
                }
            ],
            tools=[LIST_DIR_SIMPLE, GREP_SIMPLE, READ_FILE_SIMPLE],
            expected_tools=["list_dir", "grep_search"],
            required_args={"list_dir": ["path"], "grep_search": ["pattern"]},
            arg_substrings={"list_dir": {"path": "tests"}, "grep_search": {"pattern": "FIXME"}},
            stream=True,
        ),
        case_cls(
            case_id="hard_08_parallel_read_and_run",
            category="mcp_parallel_tools",
            description="Call read_file and run_command in parallel",
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Simultaneously read `pyproject.toml` and run `pytest -q` with a 30 second timeout."
                    ),
                }
            ],
            tools=[READ_FILE_SIMPLE, RUN_CMD_SIMPLE],
            expected_tools=["read_file", "run_command"],
            required_args={"read_file": ["path"], "run_command": ["command"]},
            arg_substrings={"read_file": {"path": "pyproject.toml"}, "run_command": {"command": "pytest"}},
            stream=True,
        ),
        case_cls(
            case_id="hard_09_parallel_list_and_read",
            category="mcp_parallel_tools",
            description="Call list_dir on docs and read_file on README.md in parallel",
            messages=[
                {
                    "role": "user",
                    "content": "Call both `list_dir` on `docs` and `read_file` on `README.md` right now.",
                }
            ],
            tools=[LIST_DIR_SIMPLE, READ_FILE_SIMPLE],
            expected_tools=["list_dir", "read_file"],
            required_args={"list_dir": ["path"], "read_file": ["path"]},
            arg_substrings={"list_dir": {"path": "docs"}, "read_file": {"path": "README.md"}},
            stream=False,
        ),
        # --- Category 4: mcp_turn3_chains (multi-step tool chains with orphaned/missing IDs) ---
        case_cls(
            case_id="hard_10_turn3_chain_run_tests",
            category="mcp_turn3_chains",
            description="Turn-3 agent chain after list_dir + read_file now running pytest",
            messages=[
                {"role": "user", "content": "Inspect `src`, check `src/app.py`, then run `pytest`."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "list_dir", "arguments": '{"path": "src"}'}}
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "app.py\ntest_app.py"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "src/app.py"}'}}
                    ],
                },
                {"role": "tool", "tool_call_id": "c2", "content": "def add(a, b): return a + b"},
            ],
            tools=[LIST_DIR_SIMPLE, READ_FILE_SIMPLE, RUN_CMD_SIMPLE],
            expected_tools=["run_command"],
            required_args={"run_command": ["command"]},
            arg_substrings={"run_command": {"command": "pytest"}},
            stream=True,
        ),
        case_cls(
            case_id="hard_11_turn3_missing_ids_and_dict_args",
            category="mcp_turn3_chains",
            description="Turn-3 chain with missing tool_call_id and dict arguments in history",
            messages=[
                {"role": "user", "content": "Find `TODO` in `src` and then read `src/auth.py`."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"type": "function", "function": {"name": "grep_search", "arguments": {"pattern": "TODO", "path": "src"}}}
                    ],
                },
                {"role": "tool", "content": "src/auth.py:14: # TODO fix expiry"},
            ],
            tools=[GREP_SIMPLE, READ_FILE_SIMPLE],
            expected_tools=["read_file"],
            required_args={"read_file": ["path"]},
            arg_substrings={"read_file": {"path": "auth.py"}},
            stream=True,
        ),
        case_cls(
            case_id="hard_12_turn3_negative_final_answer",
            category="mcp_turn3_chains",
            description="After tool output already answers the question, must NOT call another tool",
            messages=[
                {"role": "user", "content": "What version is listed in `pyproject.toml`?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "c_ver", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "pyproject.toml"}'}}
                    ],
                },
                {"role": "tool", "tool_call_id": "c_ver", "content": '[project]\nname = "callbrace"\nversion = "2.0.0"'},
            ],
            tools=[READ_FILE_SIMPLE, LIST_DIR_SIMPLE],
            expected_tools=[],
            stream=False,
        ),
    ]
