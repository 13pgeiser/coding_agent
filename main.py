import glob as glob_module
import json
import os
import subprocess
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:9931/v1",
    api_key="ignored-locally",
)

# Model name must match what your local proxy (localhost:9931) exposes.
MODEL = "local"

# 1. Define the tools the agent can use
tools = [
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Execute a shell command (e.g., run python scripts, pytest, ls, git).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The bash command to run"}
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
                    "pattern": {"type": "string", "description": "Glob pattern to match"},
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
]


def _resolve_pattern(pattern: str, base: str) -> str:
    """Combine a glob pattern with a base directory into a single pattern.

    Absolute patterns are used as-is. Otherwise the pattern is anchored under
    ``base`` (or the current directory when ``base`` is '.' or empty).
    """
    if os.path.isabs(pattern):
        return pattern
    if base in ("", "."):
        return pattern
    return os.path.join(base, pattern)


# 2. Implement the tool functions locally
def execute_tool(name: str, args: dict) -> str:
    try:
        if name == "run_shell":
            res = subprocess.run(
                args["command"], shell=True, capture_output=True, text=True, timeout=240
            )
            return f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        elif name == "write_file":
            path = args["path"]
            directory = os.path.dirname(path)
            if directory:
                os.makedirs(directory, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(args["content"])
            return f"Successfully wrote {len(args['content'])} characters to {path}"
        elif name == "read_file":
            with open(args["path"], "r", encoding="utf-8") as f:
                lines = f.readlines()
            return _read_range(lines, args)
        elif name == "edit_file":
            path = args["path"]
            old_string = args.get("old_string")
            new_string = args.get("new_string")
            start_line = args.get("start_line")
            end_line = args.get("end_line")

            if new_string is None:
                raise ValueError("edit_file requires new_string")

            with open(path, "r", encoding="utf-8") as f:
                content = f.read()

            if old_string is not None:
                # String replacement mode: old_string must appear exactly once.
                if start_line is not None or end_line is not None:
                    raise ValueError(
                        "Provide either old_string/new_string or start_line/end_line, not both"
                    )
                count = content.count(old_string)
                if count == 0:
                    raise ValueError(f"old_string not found in {path}")
                if count > 1:
                    raise ValueError(
                        f"old_string found {count} times in {path}; it must be unique"
                    )
                content = content.replace(old_string, new_string, 1)
            elif start_line is not None or end_line is not None:
                # Line-range mode: replace lines start_line..end_line (inclusive).
                lines = content.splitlines(keepends=True)
                _validate_range(start_line, end_line, len(lines))
                start = max((start_line - 1) if start_line is not None else 0, 0)
                end = min(end_line if end_line is not None else len(lines), len(lines))
                lines[start:end] = [new_string]
                content = "".join(lines)
            else:
                raise ValueError(
                    "edit_file requires either (old_string + new_string) or (start_line + end_line)"
                )

            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            return f"Successfully edited {path}"
        elif name == "glob":
            pattern = args["pattern"]
            base = args.get("path") or "."
            full_pattern = _resolve_pattern(pattern, base)
            matches = sorted(glob_module.glob(full_pattern, recursive=True))
            if not matches:
                return f"No files matched pattern {pattern!r}"
            return "\n".join(matches)
        elif name == "list_dir":
            path = args.get("path") or "."
            entries = sorted(os.listdir(path))
            if not entries:
                return f"{path} is empty"
            lines = []
            for name in entries:
                full = os.path.join(path, name)
                kind = "dir" if os.path.isdir(full) else "file"
                lines.append(f"{kind}: {name}")
            return "\n".join(lines)
        return f"Unknown tool: {name}"
    except Exception as e:
        return f"Error executing {name}: {str(e)}"


def _validate_range(start_line, end_line, n_lines):
    """Validate a 1-indexed, inclusive line range against a file's line count."""
    if start_line is not None and start_line < 1:
        raise ValueError(f"start_line must be >= 1 (got {start_line})")
    if end_line is not None and end_line < 1:
        raise ValueError(f"end_line must be >= 1 (got {end_line})")
    if start_line is not None and start_line > n_lines:
        raise ValueError(
            f"start_line {start_line} is out of range (file has {n_lines} lines)"
        )
    if end_line is not None and end_line > n_lines:
        raise ValueError(
            f"end_line {end_line} is out of range (file has {n_lines} lines)"
        )


def _read_range(lines, args):
    """Apply the optional start_line/end_line range to file lines."""
    start_line = args.get("start_line")
    end_line = args.get("end_line")
    if start_line is None and end_line is None:
        return "".join(lines)
    _validate_range(start_line, end_line, len(lines))
    start = max((start_line - 1) if start_line is not None else 0, 0)
    end = min(end_line if end_line is not None else len(lines), len(lines))
    return "".join(lines[start:end])

# 3. The Agent Loop
def run_agent(task: str, max_steps: int = 100):
    messages = [
        {
            "role": "system",
            "content": "You are an autonomous coding agent. Use the provided tools to write, test, and debug code until the user's task is fully verified.",
        },
        {"role": "user", "content": task},
    ]

    for step in range(max_steps):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
        )

        msg = response.choices[0].message
        messages.append(msg)

        # If the model didn't call a tool, it's finished and replying to the user
        if not msg.tool_calls:
            print(f"\n[Done]: {msg.content}")
            return

        # Execute every tool the model requested
        for tool_call in msg.tool_calls:
            func_name = tool_call.function.name
            func_args = json.loads(tool_call.function.arguments)
            print(f"[Step {step+1}] Calling {func_name}({func_args})")

            result = execute_tool(func_name, func_args)

            # Feed the tool output back into the conversation history
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })

    print("\n[Stopped]: Reached maximum steps.")

if __name__ == "__main__":
    prompt = "Move the python code in a package (coding_agent) and reorganize the code to make it more maintainable. Commit when you've finished."
    run_agent(prompt)
