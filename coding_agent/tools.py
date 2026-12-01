"""Tool definitions and their local implementations."""

import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime
from typing import Any

from coding_agent.config import SHELL_TIMEOUT

# Directories `search` never descends into.
SEARCH_IGNORE_DIRS = {
    ".git",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
}
# Files larger than this are skipped by `search`.
SEARCH_MAX_FILE_BYTES = 2_000_000
# Hard cap on lines `search` returns so it can't flood the context.
SEARCH_MAX_RESULTS = 100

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
            "name": "edit_file",
            "description": (
                "Edit a file by replacing an exact old_string with new_string, or a 1-based line range "
                "(start_line/end_line). old_string must occur exactly once; the call fails loudly "
                "otherwise. Writes atomically and writes a path.bak backup. Prefer over write_file."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File to edit (must already exist)"},
                    "old_string": {"type": "string", "description": "Exact text to find; must occur exactly once"},
                    "new_string": {"type": "string", "description": "Replacement text"},
                    "start_line": {"type": "integer", "description": "1-based start line for a line-range replace"},
                    "end_line": {
                        "type": "integer",
                        "description": "1-based end line (inclusive) for a line-range replace",
                    },
                    "backup": {"type": "boolean", "description": "Write a path.bak backup first (default true)"},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": (
                "Regex search across files under a root, returning 'path:line: match' lines. Skips "
                "binary files, large files, dotfiles, and ignored dirs (node_modules, .venv, .git). "
                "Caps results so it cannot flood context. Prefer over reading whole files."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regular expression to match"},
                    "root": {"type": "string", "description": "Directory to search within (default '.')"},
                    "max_results": {"type": "integer", "description": "Max matching lines to return (default 100)"},
                    "ignore_dirs": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Extra directory names to skip",
                    },
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git",
            "description": (
                "Structured, safe git operations: status, diff, stash, restore_stash. Runs from the "
                "repository root. Fails if not inside a git repository. Use stash before a risky "
                "operation so changes are recoverable."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["status", "diff", "stash", "restore_stash"],
                        "description": "Operation to run (default 'status')",
                    },
                    "message": {"type": "string", "description": "Message for stash (auto-generated if omitted)"},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ls",
            "description": (
                "List a directory as a bounded, indented tree. Directories are suffixed with '/'. "
                "Caps depth and entries so it cannot flood context. Fails if the path does not exist."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory to list (default '.')"},
                    "max_depth": {"type": "integer", "description": "Max levels below path to show (default 3)"},
                    "max_entries": {"type": "integer", "description": "Max lines to return (default 200)"},
                    "show_hidden": {"type": "boolean", "description": "Include dotfiles (default false)"},
                },
                "required": ["path"],
            },
        },
    },
]


# --------------------------------------------------------------------------- #
# Local implementations                                                        #
# --------------------------------------------------------------------------- #
def _atomic_write(path: str, content: str, backup: bool) -> None:
    """Write content to path atomically, optionally backing up the previous file.

    Writes to a temp file in the same directory then os.replace()s it into place
    so a crash can never leave a half-written file. The backup is a sibling
    ``<path>.bak`` so recoverability does not depend on git.
    """
    if backup and os.path.exists(path) and not path.endswith(".bak"):
        shutil.copy2(path, f"{path}.bak")
    directory = os.path.dirname(path) or "."
    fd, tmp_path = tempfile.mkstemp(dir=directory, prefix=".edit-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _edit_file(args: dict) -> str:
    """Replace a unique snippet (or a 1-based line range) in a file.

    Fails loudly when old_string is missing or occurs more than once, so the
    model can never silently edit the wrong location.
    """
    path = args["path"]
    old_string = args.get("old_string", "")
    new_string = args.get("new_string", "")
    start_line = args.get("start_line")
    end_line = args.get("end_line")
    backup = args.get("backup", True)

    try:
        with open(path, "r", encoding="utf-8") as handle:
            content = handle.read()
    except FileNotFoundError:
        raise FileNotFoundError(f"{path} does not exist")
    except IsADirectoryError:
        raise ValueError(f"{path} is a directory, not a file")

    if start_line is not None or end_line is not None:
        return _edit_line_range(path, content, start_line, end_line, new_string, backup)

    if not old_string:
        raise ValueError("old_string must not be empty")
    occurrences = content.count(old_string)
    if occurrences == 0:
        raise ValueError(f"old_string not found in {path}; nothing was edited")
    if occurrences > 1:
        raise ValueError(f"old_string occurs {occurrences} times in {path}; make it unique")

    new_content = content.replace(old_string, new_string, 1)
    _atomic_write(path, new_content, backup)
    return f"Edited {path}: replaced 1 occurrence."


def _edit_line_range(path: str, content: str, start_line: Any, end_line: Any, new_string: str, backup: bool) -> str:
    """Replace the 1-based inclusive [start_line, end_line] range with new_string."""
    lines = content.splitlines(keepends=True)
    total = len(lines)
    start = int(start_line) if start_line is not None else 1
    end = int(end_line) if end_line is not None else total
    if start < 1 or end > total or start > end:
        raise ValueError(f"line range {start}-{end} is out of bounds (file has {total} lines)")

    if new_string:
        replacement = [new_string if new_string.endswith("\n") else new_string + "\n"]
    else:
        replacement = []
    new_content = "".join(lines[: start - 1] + replacement + lines[end:])
    _atomic_write(path, new_content, backup)
    return f"Edited {path}: replaced lines {start}-{end}."


def _bounded(matches: list[str], max_results: int) -> str:
    """Join matches, appending a cap notice when results were truncated."""
    if len(matches) >= max_results:
        return "\n".join(matches[:max_results]) + f"\n... (capped at {max_results} results)"
    return "\n".join(matches)


def _search(args: dict) -> str:
    """Regex search across files under `root`, returning capped 'path:line: match' lines."""
    pattern = args["pattern"]
    root = args.get("root", ".")
    max_results = int(args.get("max_results", SEARCH_MAX_RESULTS))
    extra_ignored = set(args.get("ignore_dirs") or [])

    try:
        regex = re.compile(pattern)
    except re.error as error:
        raise ValueError(f"invalid regex {pattern!r}: {error}")

    if not os.path.isdir(root):
        raise ValueError(f"root '{root}' is not a directory")

    ignore = SEARCH_IGNORE_DIRS | {d for d in extra_ignored if d}
    matches: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        # Prune ignored/dot directories in place so os.walk does not descend.
        dirnames[:] = sorted(d for d in dirnames if d not in ignore and not d.startswith("."))
        for filename in sorted(filenames):
            if filename.startswith("."):
                continue
            full = os.path.join(dirpath, filename)
            try:
                if os.path.getsize(full) > SEARCH_MAX_FILE_BYTES:
                    continue
                with open(full, "r", encoding="utf-8", errors="replace") as handle:
                    text = handle.read()
            except OSError:
                continue
            if "\x00" in text[:8192]:  # binary file
                continue
            for lineno, line in enumerate(text.splitlines(), 1):
                if regex.search(line):
                    matches.append(f"{os.path.relpath(full, root)}:{lineno}:{line.strip()}")
                    if len(matches) >= max_results:
                        return _bounded(matches, max_results)
    if not matches:
        return f"No matches for pattern {pattern!r} under {root}."
    return _bounded(matches, max_results)


def _git(args: dict) -> str:
    """Structured, safe git operations (status/diff/stash/restore_stash)."""
    action = args.get("action", "status")
    allowed = ("status", "diff", "stash", "restore_stash")
    if action not in allowed:
        raise ValueError(f"unknown git action {action!r}; choose from {allowed}")

    root = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        timeout=SHELL_TIMEOUT,
    )
    if root.returncode != 0:
        raise RuntimeError("not inside a git repository")
    repo_root = root.stdout.strip()

    def run(*git_args: str, cap: int = 40) -> str:
        result = subprocess.run(
            ["git", "-C", repo_root, *git_args],
            capture_output=True,
            text=True,
            timeout=SHELL_TIMEOUT,
        )
        body = (result.stdout or "").strip()
        if result.stderr.strip():
            body = f"{body}\n{result.stderr.strip()}".lstrip("\n")
        lines = body.splitlines()
        if len(lines) > cap:
            body = "\n".join(lines[:cap]) + f"\n... (capped at {cap} lines)"
        return body

    if action == "status":
        return run("status", "-s") or "No changes."
    if action == "diff":
        return run("diff") or "No staged or unstaged changes."
    if action == "stash":
        message = args.get("message") or f"agent snapshot {datetime.now():%Y-%m-%d %H:%M:%S}"
        result = subprocess.run(
            ["git", "-C", repo_root, "stash", "push", "-m", message],
            capture_output=True,
            text=True,
            timeout=SHELL_TIMEOUT,
        )
        if result.returncode != 0:
            raise RuntimeError((result.stderr or "git stash failed").strip())
        listing = subprocess.run(
            ["git", "-C", repo_root, "stash", "list"],
            capture_output=True,
            text=True,
            timeout=SHELL_TIMEOUT,
        )
        stash_ref = next(
            (line.split(":")[0] for line in listing.stdout.splitlines() if line.startswith("stash@")),
            "stash@{0}",
        )
        return f"Stashed changes as {stash_ref}."
    # restore_stash
    result = subprocess.run(
        ["git", "-C", repo_root, "stash", "pop"],
        capture_output=True,
        text=True,
        timeout=SHELL_TIMEOUT,
    )
    if result.returncode != 0:
        raise RuntimeError((result.stderr or "git stash pop failed").strip())
    return "Restored the latest stash."


def _ls(args: dict) -> str:
    """List a directory as a bounded, indented tree. Directories get a trailing '/'."""
    path = args.get("path", ".")
    max_depth = int(args.get("max_depth", 3))
    max_entries = int(args.get("max_entries", 200))
    show_hidden = args.get("show_hidden", False)

    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} does not exist")

    base_depth = path.rstrip("/").count("/")
    lines: list[str] = [f"{path}/"]
    count = 0
    for dirpath, dirnames, filenames in os.walk(path):
        depth = dirpath.rstrip("/").count("/") - base_depth
        if depth + 1 >= max_depth:
            dirnames[:] = []
        if not show_hidden:
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for name in sorted(dirnames):
            lines.append(f"{'  ' * depth}{name}/")
            count += 1
            if count >= max_entries:
                return "\n".join(lines) + f"\n... (capped at {max_entries} entries)"
        for name in sorted(f for f in filenames if show_hidden or not f.startswith(".")):
            lines.append(f"{'  ' * depth}{name}")
            count += 1
            if count >= max_entries:
                return "\n".join(lines) + f"\n... (capped at {max_entries} entries)"
    if len(lines) == 1:
        return f"{path}/ is empty."
    return "\n".join(lines)


def execute_tool(name: str, args: dict) -> str:
    """Run a tool locally and return its output as text."""
    try:
        if name == "run_shell":
            res = subprocess.run(args["command"], shell=True, capture_output=True, text=True, timeout=SHELL_TIMEOUT)
            return f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        elif name == "read_file":
            with open(args["path"], "r", encoding="utf-8") as f:
                return f.read()
        elif name == "write_file":
            with open(args["path"], "w", encoding="utf-8") as f:
                f.write(args["content"])
            return f"Successfully wrote to {args['path']}"
        elif name == "edit_file":
            return _edit_file(args)
        elif name == "search":
            return _search(args)
        elif name == "git":
            return _git(args)
        elif name == "ls":
            return _ls(args)
        return f"Unknown tool: {name}"
    except Exception as e:
        return f"Error executing {name}: {str(e)}"
