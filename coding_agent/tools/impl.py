"""Local implementations of the agent's tools.

Each tool is implemented as its own function; :func:`execute_tool` dispatches to
them by name and normalizes any error into the ``"Error executing {name}: ..."``
format the agent loop expects.
"""

import glob as glob_module
import os
import subprocess
from collections.abc import Callable
from typing import Any


# --------------------------------------------------------------------------- #
# Individual tool implementations
# --------------------------------------------------------------------------- #
def _run_shell(args: dict[str, Any]) -> str:
    res = subprocess.run(
        args["command"],
        shell=True,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    return f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def _write_file(args: dict[str, Any]) -> str:
    path = args["path"]
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(args["content"])
    return f"Successfully wrote {len(args['content'])} characters to {path}"


def _read_file(args: dict[str, Any]) -> str:
    with open(args["path"], encoding="utf-8") as f:
        lines = f.readlines()
    return _read_range(lines, args)


def _edit_file(args: dict[str, Any]) -> str:
    path = args["path"]
    old_string = args.get("old_string")
    new_string = args.get("new_string")
    start_line = args.get("start_line")
    end_line = args.get("end_line")

    if new_string is None:
        raise ValueError("edit_file requires new_string")

    with open(path, encoding="utf-8") as f:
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


def _glob(args: dict[str, Any]) -> str:
    pattern = args["pattern"]
    base = args.get("path") or "."
    full_pattern = _resolve_pattern(pattern, base)
    matches = sorted(glob_module.glob(full_pattern, recursive=True))
    if not matches:
        return f"No files matched pattern {pattern!r}"
    return "\n".join(matches)


def _list_dir(args: dict[str, Any]) -> str:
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


# --------------------------------------------------------------------------- #
# Dispatch table (built after the implementations so the names resolve)
# --------------------------------------------------------------------------- #
TOOL_FUNCTIONS: dict[str, Callable[[dict[str, Any]], str]] = {
    "run_shell": _run_shell,
    "write_file": _write_file,
    "read_file": _read_file,
    "edit_file": _edit_file,
    "glob": _glob,
    "list_dir": _list_dir,
}


def execute_tool(name: str, args: dict[str, Any]) -> str:
    """Run a named tool with the given arguments and return its result string."""
    try:
        handler = TOOL_FUNCTIONS.get(name)
        if handler is None:
            return f"Unknown tool: {name}"
        return handler(args)
    except Exception as e:  # noqa: BLE001 - surfaced to the model as tool output
        return f"Error executing {name}: {e!s}"


# --------------------------------------------------------------------------- #
# Helpers shared by the tools above
# --------------------------------------------------------------------------- #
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


def _read_range(lines: list[str], args: dict[str, Any]) -> str:
    """Apply the optional start_line/end_line range to file lines."""
    start_line = args.get("start_line")
    end_line = args.get("end_line")
    if start_line is None and end_line is None:
        return "".join(lines)
    _validate_range(start_line, end_line, len(lines))
    start = max((start_line - 1) if start_line is not None else 0, 0)
    end = min(end_line if end_line is not None else len(lines), len(lines))
    return "".join(lines[start:end])
