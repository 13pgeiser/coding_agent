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
import threading
from collections.abc import Callable
from contextlib import suppress
from typing import Any

from .. import logger
from ..compaction import condense_tool_output
from ..config import OUTPUT_MARGIN, SHELL_KILL_GRACE, SHELL_TIMEOUT

# Matches a unified-diff hunk header, e.g. ``@@ -1,3 +1,4 @@``.
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


# --------------------------------------------------------------------------- #
# Individual tool implementations
# --------------------------------------------------------------------------- #
def _run_shell(args: dict[str, Any]) -> str:
    """Run ``command`` in a shell, bounded precisely by ``SHELL_TIMEOUT`` seconds.

    The command runs in its own process group (``start_new_session=True``) so
    the whole subtree of processes it spawns share one group and can be
    signalled together. The bound is made *precise* rather than "about
    ``SHELL_TIMEOUT``-ish": a dedicated watchdog thread SIGKILLs that process
    group the instant ``SHELL_TIMEOUT`` elapses, and the capturing thread's
    ``communicate`` call is unblocked at the same moment. Whatever stdout/stderr
    was captured before the kill is returned for context.

    Because ``communicate`` blocks on I/O, capturing a hung process's already
    buffered output can itself take a little time after the group is killed --
    so the true wall-clock bound is ``SHELL_TIMEOUT + time-to-capture``. Killing
    the process group up front guarantees the command cannot *keep running* past
    the cap even while its output is being drained. On timeout a clear,
    unambiguous error is returned (naming the timeout and the command) so the
    model can react, and the whole process tree is guaranteed to be gone before
    the next step runs.
    """
    command = args["command"]
    try:
        proc = subprocess.Popen(
            command,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            # Decode with utf-8 + errors="replace" (the same permissive
            # family _grep uses) instead of text=True, whose default
            # strict decoding raises UnicodeDecodeError on non-UTF-8
            # output (e.g. a binary file via cat). That exception would
            # be swallowed inside the worker thread and the tool would
            # report empty output as if the command had succeeded.
            encoding="utf-8",
            errors="replace",
            start_new_session=True,  # own process group -> we can kill the whole tree
        )
    except Exception as e:  # noqa: BLE001 - defensive; surfaced below
        return f"Error executing run_shell: {e!s}"

    stdout, stderr, timed_out = _communicate_with_watchdog(proc, command, SHELL_TIMEOUT)
    if timed_out:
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


def _communicate_with_watchdog(
    proc: subprocess.Popen, command: str, timeout: float
) -> tuple[str, str, bool]:
    """Run ``proc.communicate(timeout=...)`` under an independent watchdog.

    Returns ``(stdout, stderr, timed_out)``; ``timed_out`` is ``True`` when the
    command did not finish within ``timeout`` seconds and its process group has
    been SIGKILLed. (``command`` is accepted for parity with the caller; it is
    only referenced in the timeout error ``_run_shell`` builds.)

    A worker thread owns ``communicate`` -- so it never blocks the watchdog on
    the GIL or on I/O. The main thread simply waits up to ``timeout`` seconds
    for the worker. When the deadline passes the watchdog SIGKILLs the whole
    process group *immediately*, so the command cannot keep running a single
    moment past the cap even if it is buffering output or ``communicate`` is
    otherwise slow to observe the process dying; only then does it join the
    worker -- with a *bounded* wait -- to unblock the capture. The kill is not
    absolute: a grandchild that escaped the process group (double-fork, setsid,
    ``nohup ... &``, ``disown``) can still hold the inherited pipe fds, so
    ``communicate`` may never see EOF. In that case the worker is abandoned
    (it is a daemon thread) and the partial capture is returned with
    ``timed_out=True``, so a hanging command can never wedge the agent loop.

    ``communicate`` raises :class:`subprocess.TimeoutExpired` on the deadline,
    carrying whatever stdout/stderr was captured so far in its ``.stdout`` /
    ``.stderr`` -- so on timeout we return that partial output (decoded) rather
    than nothing, and swallow the exception in the worker so it never surfaces
    as an unrelated traceback from the daemon thread.

    Any *other* exception ``communicate`` raises (it must not be lost inside
    the daemon thread, where it would only print a raw traceback while the
    tool still reports a successful empty run) is recorded and re-raised on
    the main thread, where ``execute_tool`` normalizes it to the usual
    ``Error executing run_shell: ...`` message.
    """
    captured: list[str] = ["", ""]
    worker_error: list[Exception] = []

    def _worker() -> None:
        try:
            captured[0], captured[1] = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as e:
            # The deadline really passed. Capture whatever was buffered before
            # it (the exception carries it in ``.stdout`` / ``.stderr``), then
            # swallow it so the daemon thread exits quietly without a spurious
            # traceback, and mark that we must kill the process group.
            captured[0] = captured[0] or (
                e.stdout.decode(errors="replace") if e.stdout else ""
            )
            captured[1] = captured[1] or (
                e.stderr.decode(errors="replace") if e.stderr else ""
            )
            nonlocal timed_out
            timed_out = True
        except Exception as e:  # noqa: BLE001 - surfaced on the main thread below
            # Never let a capture failure die silently in the daemon thread:
            # record it so the main thread can re-raise it instead of
            # reporting an empty, apparently successful run.
            worker_error.append(e)

    timed_out = False
    worker = threading.Thread(target=_worker, daemon=True)
    worker.start()
    worker.join(timeout=timeout)

    # The deadline passed if the worker raised (a real timeout whose
    # ``communicate`` already fired) -- or, less common, if it is still running
    # and blocked on I/O (e.g. a command that is buffering output and never
    # flushes, so ``communicate`` has not yet noticed the deadline). In both
    # cases we kill the process group; the liveness check also covers the case
    # where the group was killed after the deadline and ``communicate`` then
    # returned normally rather than raising.
    if timed_out or worker.is_alive():
        # Past the deadline: kill the process group the instant the wall-clock
        # limit is hit, then release the worker's hold on the pipes.
        _kill_process_group(proc)
        # Bound the post-kill join: if an escaped grandchild still holds the
        # inherited pipe fds, ``communicate`` never sees EOF and the worker
        # would block forever, wedging the agent. The worker is a daemon
        # thread, so abandoning it is safe; return the partial capture and let
        # the loop move on with ``timed_out=True``.
        worker.join(timeout=SHELL_KILL_GRACE)
        if worker.is_alive():
            logger.log(
                f"run_shell: capture worker still alive {SHELL_KILL_GRACE}s "
                "after the process group was killed (a process outside the "
                "group is likely still holding the inherited pipe fds); "
                "abandoning the daemon worker and returning the partial capture"
            )
        if worker_error:
            raise worker_error[0]
        return captured[0], captured[1], True

    if worker_error:
        raise worker_error[0]
    return captured[0], captured[1], False


def _kill_process_group(proc: subprocess.Popen) -> None:
    """Terminate ``proc`` and every process in its group, waiting for exit.

    Signals the whole process group with ``SIGTERM``, escalating to ``SIGKILL``
    if it does not exit quickly, so even a shell ignoring ``SIGTERM`` and any
    uncooperative children are guaranteed to stop -- ensuring no process from
    this step survives into the next one.

    Every wait is bounded: a direct child stuck in uninterruptible sleep
    (D state, e.g. blocked on NFS) cannot be SIGKILLed, so ``proc.wait`` would
    otherwise hang forever. If the child is still alive after SIGKILL plus the
    grace period it is logged and treated as gone-for-our-purposes.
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
    try:
        proc.wait(timeout=SHELL_KILL_GRACE)
    except subprocess.TimeoutExpired:
        # Still alive after SIGKILL + grace: e.g. a child stuck in
        # uninterruptible sleep (D state, e.g. blocked on NFS) that the kernel
        # cannot kill. It has received the signal and we can do nothing more,
        # so treat it as gone-for-our-purposes (and log it) instead of
        # letting the agent hang on an unbounded wait.
        logger.log(
            f"run_shell: process {proc.pid} still alive after SIGKILL + "
            f"{SHELL_KILL_GRACE}s grace period (likely stuck in "
            "uninterruptible sleep); treating it as gone for our purposes"
        )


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

    Every result is bounded by :func:`_bound_output` before it is returned, so no
    tool can hand back an output larger than ``config.py:OUTPUT_MARGIN`` tokens:
    an over-budget result is *condensed* to a bounded head/tail summary (see
    :func:`coding_agent.compaction.condense_tool_output`) instead of being fed to
    the model verbatim, which is what keeps any single tool result small enough
    for compaction to be able to compact the conversation around it.

    The *only* results exempt from the bound are the ones **this function**
    produced itself -- the ``Unknown tool`` message and the normalised
    ``Error executing ...`` of the except-branch (and the loop's truncation
    errors, which never pass through here). A tool's own output is never exempt
    on the strength of its text: a result that merely *starts with* the error
    prefix (a ``grep`` over the project's source, say) is still an ordinary,
    untrusted, possibly huge result and is bounded like any other.
    """
    logger.log(f"tool call: {name}({args!r})")
    handler = TOOL_FUNCTIONS.get(name)
    try:
        if handler is None:
            result = f"Unknown tool: {name}"
            logger.log(f"tool result: {name} ->\n{result}")
            return _bound_output(name, result, is_error=False)
        result = handler(args)
    except Exception as e:  # noqa: BLE001 - surfaced to the model as tool output
        # Log the failure with its full traceback for later debugging sessions;
        # the model still gets the usual short error message. The exemption is
        # by *provenance* (this string was built here, not returned by the
        # tool), so an unbounded failure message can never hide an oversized
        # result behind its prefix.
        logger.log_exception(f"tool {name} raised: {e!s}")
        return _bound_output(name, f"Error executing {name}: {e!s}", is_error=True)
    logger.log(f"tool result: {name} ->\n{result}")
    return _bound_output(name, result, is_error=False)


def _bound_output(name: str, result: str, *, is_error: bool) -> str:
    """Return ``result`` unchanged, unless it exceeds ``OUTPUT_MARGIN`` tokens.

    ``is_error`` marks a failure message *built by :func:`execute_tool` itself*
    (never one produced by a tool), which is the only exemption from the bound --
    see the docstring below for why the exemption is provenance-based.

    An over-budget result is **condensed**, not discarded: it keeps the beginning
    and the end of its text (where the command, its first results and the error
    live), states how many tokens were dropped, and tells the model how to ask for
    the rest -- so the model still learns something from the call it made instead
    of only that its output was too big.

    Discarding it outright was the other half of the compaction bug: a conversation
    that had grown to hundreds of thousands of tokens could not be trimmed into the
    proxy's window at all, so the loop had to stop with "the conversation still
    exceeds the compaction budget". Condensing at ingestion time keeps the
    conversation trimmable by construction. The full output is always in the log
    (``log.txt``), which is uncapped by design.

    Tool *errors built by :func:`execute_tool` itself (``is_error=True``) are
    exempt: they are never large (this module produces them), and replacing one
    with a bound error would hide what actually went wrong. The exemption is
    decided by that provenance flag, never by sniffing the result's prefix: a
    tool's own output is untrusted text and may legitimately *start with*
    ``"Error executing "`` (a ``grep`` over the project's own source, a test
    fixture that quotes the prefix), and such a result is bounded like any
    other -- otherwise a single line of prefix would smuggle an arbitrarily
    large result past the bound and break the "compactable by construction"
    invariant.
    """
    if is_error:
        return result
    return condense_tool_output(name, result, OUTPUT_MARGIN)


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
