"""Tool schemas exposed to the LLM.

Each entry describes a tool in the OpenAI function-calling format. Keeping the
schemas declarative and separate from their implementations makes it easy to
review what the agent can do without wading through the imperative code.
"""

from openai.types.chat import ChatCompletionFunctionToolParam

# Every entry is a function-calling ``ChatCompletionFunctionToolParam``. Annotating
# the list lets the type checker validate each schema against the OpenAI SDK's
# expected shape (see `make lint` / `ty check`).
TOOLS: list[ChatCompletionFunctionToolParam] = [
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Execute a shell command (e.g., run python scripts, pytest, ls, git).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The bash command to run",
                    }
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write or overwrite a file with given content. Creates parent directories if needed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"},
                    "content": {"type": "string", "description": "Content to write"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file. Optionally read only a range of lines using the 1-indexed start_line and end_line (both inclusive). If only one is given, the range extends to the end/beginning of the file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"},
                    "start_line": {
                        "type": "integer",
                        "description": "Optional 1-indexed starting line (inclusive)",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "Optional 1-indexed ending line (inclusive)",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Edit a file. Either replace the first occurrence of old_string with new_string (old_string must be unique), or replace the line range start_line..end_line (1-indexed, inclusive) with new_string. Provide either the string pair or the line range, not both.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"},
                    "old_string": {
                        "type": "string",
                        "description": "Exact text to find. Must be unique in the file. Mutually exclusive with start_line/end_line.",
                    },
                    "new_string": {
                        "type": "string",
                        "description": "Replacement text. Required for both editing modes.",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "Optional 1-indexed starting line (inclusive) for a line-range edit.",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "Optional 1-indexed ending line (inclusive) for a line-range edit.",
                    },
                },
                "required": ["path", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "glob",
            "description": "Find files matching a glob pattern (e.g. '**/*.py' or 'config/*.json').",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Glob pattern to match",
                    },
                    "path": {
                        "type": "string",
                        "description": "Optional base directory to search within (defaults to the current directory)",
                    },
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List the entries in a directory, marking each as a directory or a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Optional directory to list (defaults to the current directory)",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "append_file",
            "description": "Append content to a file, creating it if it does not exist. Does not modify existing content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"},
                    "content": {"type": "string", "description": "Content to append"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "multi_edit",
            "description": "Apply multiple independent string replacements to a single file in one call. Each entry in 'edits' replaces the first occurrence of its 'old_string' with its 'new_string'; replacements are applied in order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"},
                    "edits": {
                        "type": "array",
                        "description": "List of edits to apply, in order. Each replaces the first unique occurrence of 'old_string' with 'new_string'.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "old_string": {
                                    "type": "string",
                                    "description": "Exact text to find. Must be unique in the file.",
                                },
                                "new_string": {
                                    "type": "string",
                                    "description": "Replacement text.",
                                },
                            },
                            "required": ["old_string", "new_string"],
                        },
                    },
                },
                "required": ["path", "edits"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Search file contents for a regex pattern, returning matching lines as 'path:line:content'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Regular expression to search for",
                    },
                    "path": {
                        "type": "string",
                        "description": "Optional base directory to search within (defaults to the current directory)",
                    },
                    "glob": {
                        "type": "string",
                        "description": "Optional glob limiting which files to search (defaults to '**/*')",
                    },
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_file",
            "description": "Delete a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to delete"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_patch",
            "description": "Apply a unified-diff (diff/patch) to a file. The 'patch' text uses standard 'a/' and 'b/' file headers; the changes are written to 'path'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to patch"},
                    "patch": {
                        "type": "string",
                        "description": "Unified diff (unified_69742) text to apply",
                    },
                },
                "required": ["path", "patch"],
            },
        },
    },
]
