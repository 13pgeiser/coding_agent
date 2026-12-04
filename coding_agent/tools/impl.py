"""Local implementations of the agent's tools.

Each tool is implemented as its own function; :func:`execute_tool` dispatches to
them by name, normalizes any error into the ``"Error executing {name}: ..."``
format the agent loop expects, and bounds every result to
``config.py:OUTPUT_MARGIN`` tokens so a single tool output can never overflow
the proxy's context window (see :func:`_bound_output`).
"""

import glob as glob_module
import os
import re
import signal
import subprocess
from collections.abc import Callable
from contextlib import suppress
from typing import Any

from .. import logger
from ..config import OUTPUT_MARGIN, SHELL_TIMEOUT
from ..tokenizer import count_tokens

# Matches a unified-diff hunk header, e.g. ``@@ -1,3 +1,4 @@``.
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


# --------------------------------------------------------------------------- #
# Individual tool implementations
# --------------------------------------------------------------------------- #
def _run_shell(args: dict[str, Any]) -> str:
    """Run ``command`` in a shell, bounded by ``SHELL_TIMEOUT`` seconds.

    The command runs in its own process group so that, when it overruns the
    timeout, not only the shell but the entire subtree of processes it spawned
    can be signalled and guaranteed to exit before the next step runs. On
    timeout a clear, unambiguous error is returned (including the elapsed time
    and the command) so the model can react; any captured stdout/stderr so far
    is included for context.
    """
    command = args["command"]
    try:
        proc = subprocess.Popen(
            command,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,  # own process group -> we can kill the whole tree
        )
    except Exception as e:  # noqa: BLE001 - defensive; surfaced below
        return f"Error executing run_shell: {e!s}"

    try:
        stdout, stderr = proc.communicate(timeout=SHELL_TIMEOUT)
    except subprocess.TimeoutExpired:
        # Kill the whole process group (the shell and every child it started)
        # rather than just the direct child, so nothing keeps running between
        # steps. ``start_new_session`` put the child in its own group.
        _kill_process_group(proc)
        try:
            stdout, stderr = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:  # pragma: no cover - last-resort guard
            _kill_process_group(proc)
            stdout, stderr = "", ""

        err = (
            f"Error executing run_shell: command timed out after "
            f"{SHELL_TIMEOUT}s.\n"
            f"Command: {command}\n"
            f"All processes started by this command were terminated.\n"
        )
        if stdout:
            err += f"\nSTDOUT so far:\n{stdout}"
        if stderr:
            err += f"\nSTDERR so far:\n{stderr}"
        return err

    return f"STDOUT:\n{stdout}\nSTDERR:\n{stderr}"


def _kill_process_group(proc: subprocess.Popen) -> None:
    """Terminate ``proc`` and every process in its group, waiting for exit.

    Uses ``SIGKILL`` (via the whole process group) so even a shell that is
    ignoring ``SIGTERM`` and any uncooperative children are guaranteed to stop,
    ensuring no process from this step survives into the next one.
    """
    pgid = os.getpgid(proc.pid)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return
        # Wait briefly for the group to die; escalate to SIGKILL if it doesn't.
        for _ in range(20):  # up to ~2s
            try:
                proc.wait(timeout=0.1)
                return
            except subprocess.TimeoutExpired:
                continue
    # Final safety net in case the group was not ours to signal.
    with suppress(ProcessLookupError):
        proc.kill()
    proc.wait()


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


def _append_file(args: dict[str, Any]) -> str:
    path = args["path"]
    with open(path, "a", encoding="utf-8") as f:
        f.write(args["content"])
    return f"Successfully appended {len(args['content'])} characters to {path}"


def _multi_edit(args: dict[str, Any]) -> str:
    path = args["path"]
    edits = args.get("edits")
    if not edits:
        raise ValueError("multi_edit requires a non-empty 'edits' list")
    with open(path, encoding="utf-8") as f:
        content = f.read()
    for i, edit in enumerate(edits, start=1):
        old_string = edit.get("old_string")
        new_string = edit.get("new_string")
        if old_string is None or new_string is None:
            raise ValueError(f"edit {i} requires 'old_string' and 'new_string'")
        count = content.count(old_string)
        if count == 0:
            raise ValueError(f"old_string not found in {path}")
        if count > 1:
            raise ValueError(
                f"old_string found {count} times in {path}; it must be unique"
            )
        content = content.replace(old_string, new_string, 1)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Successfully applied {len(edits)} edit(s) to {path}"


def _grep(args: dict[str, Any]) -> str:
    pattern = args["pattern"]
    base = args.get("path") or "."
    glob_pattern = args.get("glob") or "**/*"
    compiled = re.compile(pattern)
    full_pattern = _resolve_pattern(glob_pattern, base)
    matches = sorted(glob_module.glob(full_pattern, recursive=True))
    hits: list[str] = []
    for path in matches:
        if not os.path.isfile(path):
            continue
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                for lineno, line in enumerate(f, start=1):
                    if compiled.search(line):
                        hits.append(f"{path}:{lineno}:{line.rstrip(chr(10))}")
        except OSError:
            continue
    if not hits:
        return f"No matches for pattern {pattern!r}"
    return "\n".join(hits)


def _delete_file(args: dict[str, Any]) -> str:
    path = args["path"]
    if not os.path.exists(path):
        raise FileNotFoundError(f"no such file: {path}")
    os.remove(path)
    return f"Successfully deleted {path}"


def _apply_patch(args: dict[str, Any]) -> str:
    path = args["path"]
    patch = args["patch"]
    with open(path, encoding="utf-8") as f:
        original = f.read()
    result = _apply_unified_diff(original, patch)
    with open(path, "w", encoding="utf-8") as f:
        f.write(result)
    return f"Successfully applied patch to {path}"


def _apply_unified_diff(original: str, patch: str) -> str:
    """Apply a minimal unified-diff ``patch`` to ``original`` text.

    Supports the standard ``@@ -a,b +c,d @@`` hunk headers with context,
    removal (``-``), and addition (``+``) lines. Raises ``ValueError`` when a
    hunk does not line up with the current file contents.
    """
    lines = original.splitlines(keepends=True)
    patch_lines = patch.splitlines()
    out: list[str] = []
    src_idx = 0
    patch_idx = 0
    n = len(patch_lines)

    while patch_idx < n:
        header = patch_lines[patch_idx]
        if not header.startswith("@@"):
            patch_idx += 1
            continue
        m = _HUNK_RE.match(header)
        if not m:
            raise ValueError(f"Unparseable hunk header: {header!r}")
        old_start = int(m.group(1)) - 1
        old_count = int(m.group(2)) if m.group(2) is not None else 1
        patch_idx += 1

        # Copy any skipped context lines before this hunk.
        while src_idx < old_start:
            out.append(lines[src_idx])
            src_idx += 1

        consumed = 0
        while patch_idx < n:
            cur = patch_lines[patch_idx]
            if cur.startswith(("@@", "--- ", "+++ ")):
                break
            if cur.startswith("\\"):
                patch_idx += 1
                continue
            if cur.startswith("-"):
                _assert_match(lines, src_idx, cur[1:])
                src_idx += 1
                consumed += 1
                patch_idx += 1
            elif cur.startswith("+"):
                added = cur[1:]
                if not added.endswith("\n"):
                    added += "\n"
                out.append(added)
                patch_idx += 1
            else:  # context line (leading space, or unspaced)
                _assert_match(lines, src_idx, cur.removeprefix(" "))
                out.append(lines[src_idx])
                src_idx += 1
                consumed += 1
                patch_idx += 1
        if consumed != old_count:
            raise ValueError(
                f"Hunk expects {old_count} original line(s) but consumed {consumed}"
            )

    out.extend(lines[src_idx:])
    result = "".join(out)
    # Preserve the original file's trailing-newline state: a file that had no
    # trailing newline should not gain one just because its final line changed.
    if original and not original.endswith("\n") and result.endswith("\n"):
        result = result[:-1]
    return result


def _assert_match(lines: list[str], idx: int, expected: str) -> None:
    """Assert that ``lines[idx]`` (minus trailing newline) equals ``expected``."""
    if idx >= len(lines):
        raise ValueError(f"expected line {idx + 1} but file ended")
    actual = lines[idx].rstrip("\n")
    if actual != expected:
        raise ValueError(
            f"line {idx + 1} mismatch: expected {expected!r}, got {actual!r}"
        )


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
    "append_file": _append_file,
    "multi_edit": _multi_edit,
    "grep": _grep,
    "delete_file": _delete_file,
    "apply_patch": _apply_patch,
}


def execute_tool(name: str, args: dict[str, Any]) -> str:
    """Run a named tool with the given arguments and return its result string.

    Every result is bounded by :func:`_bound_output` before it is returned, so
    no tool can hand back an output larger than ``config.py:OUTPUT_MARGIN``
    tokens.
    """
    logger.log(f"tool call: {name}({args!r})")
    handler = TOOL_FUNCTIONS.get(name)
    try:
        if handler is None:
            result = f"Unknown tool: {name}"
            logger.log(f"tool result: {name} ->\n{result}")
            return result
        result = handler(args)
    except Exception as e:  # noqa: BLE001 - surfaced to the model as tool output
        # Log the failure with its full traceback for later debugging sessions;
        # the model still gets the usual short error message.
        logger.log_exception(f"tool {name} raised: {e!s}")
        return f"Error executing {name}: {e!s}"
    logger.log(f"tool result: {name} ->\n{result}")
    return _bound_output(name, result)


def _bound_output(name: str, result: str) -> str:
    """Return ``result`` unchanged, unless it exceeds ``OUTPUT_MARGIN`` tokens.

    An over-budget result is replaced by a clear error (in the same
    ``"Error executing {name}: ..."`` format every tool uses) that tells the
    model how big the output was, why it was discarded, and how to retry with
    a smaller, more targeted call -- so the model always knows exactly what
    happened and can recover instead of getting nothing back.
    """
    tokens = count_tokens(result)
    if tokens <= OUTPUT_MARGIN:
        return result
    logger.log(
        f"tool {name} output was {tokens} tokens, exceeding the {OUTPUT_MARGIN}-"
        "token OUTPUT_MARGIN budget; the result was replaced with an error"
    )
    return (
        f"Error executing {name}: output was {tokens} tokens, exceeding the "
        f"{OUTPUT_MARGIN}-token OUTPUT_MARGIN budget, so it was discarded to "
        "keep the conversation within the proxy's context window. Retry with "
        "a smaller, more targeted call: read a line range instead of the whole "
        "file, pipe through head/tail/grep, narrow the glob pattern, or "
        "redirect the output to a file and read it in parts."
    )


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
