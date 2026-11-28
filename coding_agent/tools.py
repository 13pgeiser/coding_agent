"""Tool definitions and their local implementations."""

import subprocess
from typing import Any

# Tool definitions sent to the model. These are raw API-shaped dicts; typed as
# `Any` because OpenAI's parameter union is stricter than hand-built payloads.
TOOLS: list[Any] = [
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Execute a shell command (e.g., run python scripts, pytest, ls, git).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The bash command to run"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write or overwrite a file with given content.",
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
            "description": "Read the contents of a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"},
                },
                "required": ["path"],
            },
        },
    },
]

# Timeout (seconds) for run_shell.
SHELL_TIMEOUT = 240


def execute_tool(name: str, args: dict) -> str:
    """Run a tool locally and return its output as text."""
    try:
        if name == "run_shell":
            res = subprocess.run(args["command"], shell=True, capture_output=True, text=True, timeout=SHELL_TIMEOUT)
            return f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        elif name == "write_file":
            with open(args["path"], "w", encoding="utf-8") as f:
                f.write(args["content"])
            return f"Successfully wrote to {args['path']}"
        elif name == "read_file":
            with open(args["path"], "r", encoding="utf-8") as f:
                return f.read()
        return f"Unknown tool: {name}"
    except Exception as e:
        return f"Error executing {name}: {str(e)}"
