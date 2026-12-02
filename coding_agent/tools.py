"""Tool definitions and their local implementations."""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime
from html import unescape
from typing import Any
from urllib.parse import quote, urlparse

from coding_agent.config import (
    DIAG_MAX_RESULTS,
    FETCH_MAX_BYTES,
    FETCH_TIMEOUT,
    NETWORK_MAX_ATTEMPTS,
    SCRATCHPAD_MAX_CHARS,
    SCRATCHPAD_PATH,
    SHELL_TIMEOUT,
)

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
                "Structured, safe git operations: status, diff, commit, push, stash, restore_stash. "
                "Runs from the repository root. Fails if not inside a git repository. Use stash before "
                "a risky operation so changes are recoverable."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["status", "diff", "commit", "push", "stash", "restore_stash"],
                        "description": "Operation to run (default 'status')",
                    },
                    "message": {
                        "type": "string",
                        "description": "Commit or stash message (auto-generated for stash if omitted)",
                    },
                    "all": {
                        "type": "boolean",
                        "description": (
                            "commit: stage all changes (including new files) before committing "
                            "(git add -A); default true, set false to commit only what's already staged"
                        ),
                    },
                    "remote": {
                        "type": "string",
                        "description": "push: remote name to push to (default 'origin')",
                    },
                    "branch": {
                        "type": "string",
                        "description": "push: branch to push; defaults to the current branch",
                    },
                    "set_upstream": {
                        "type": "boolean",
                        "description": "push: pass -u to set the upstream; default false",
                    },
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
    {
        "type": "function",
        "function": {
            "name": "notes",
            "description": (
                "Persistent scratchpad for the agent's plan, findings, and 'don't do X again' notes. "
                "Keeps long-term memory outside the conversation so the plan survives past the context "
                "window / step budget. Use read to refresh, append to record, reset to clear."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["read", "append", "reset"],
                        "description": "read returns current notes; append adds an entry; reset replaces all content.",
                    },
                    "content": {"type": "string", "description": "Notes to append (append) or store (reset)"},
                    "path": {"type": "string", "description": "Scratchpad file path (default .agent_scratchpad.md)"},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "diagnostics",
            "description": (
                "Run a known static checker and return a bounded, structured summary "
                "('file:line: severity: message'). Actions: ruff (lint), ty (type check), "
                "pytest (run tests). Reports cleanly when there are no issues."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["ruff", "ty", "pytest"],
                        "description": "Checker to run",
                    },
                    "scope": {
                        "type": "string",
                        "description": "Optional file/dir to limit the checker to (default: all)",
                    },
                    "max_results": {"type": "integer", "description": "Max lines to return (default 50)"},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch",
            "description": (
                "Fetch a URL and return its text/Markdown, bounded by a timeout and size cap. "
                "Use to look up docs or current signatures. Returns clear errors on network/DNS/"
                "HTTP failure. Needs network egress."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "The http(s) URL to fetch"},
                    "max_bytes": {"type": "integer", "description": "Max text bytes to return (default 20000)"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Lightweight web search (DuckDuckGo HTML), returning up to N 'title — url — snippet' "
                "results. Best-effort; surface a clear message if it returns nothing."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query"},
                    "max_results": {"type": "integer", "description": "Max results to return (default 5)"},
                },
                "required": ["query"],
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
    """Structured, safe git operations (status/diff/commit/push/stash/restore_stash)."""
    action = args.get("action", "status")
    allowed = ("status", "diff", "commit", "push", "stash", "restore_stash")
    if action not in allowed:
        raise ValueError(f"unknown git action {action!r}; choose from {allowed}")

    root = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        timeout=SHELL_TIMEOUT,
        stdin=subprocess.DEVNULL,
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
            stdin=subprocess.DEVNULL,
        )
        body = (result.stdout or "").strip()
        if result.stderr.strip():
            body = f"{body}\n{result.stderr.strip()}".lstrip("\n")
        lines = body.splitlines()
        if len(lines) > cap:
            body = "\n".join(lines[:cap]) + f"\n... (capped at {cap} lines)"
        return body

    def _current_branch() -> str:
        branch = subprocess.run(
            ["git", "-C", repo_root, "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            timeout=SHELL_TIMEOUT,
            stdin=subprocess.DEVNULL,
        )
        return branch.stdout.strip()

    if action == "status":
        return run("status", "-s") or "No changes."
    if action == "diff":
        return run("diff") or "No staged or unstaged changes."
    if action == "commit":
        message = args.get("message") or "agent commit"
        # Stage everything by default (a bare "commit" should capture the change
        # the user is looking at). Only skip staging when explicitly all=False,
        # so `args.get("all")` being None/absent still stages.
        if args.get("all") is not False:
            add = subprocess.run(
                ["git", "-C", repo_root, "add", "-A"],
                capture_output=True,
                text=True,
                timeout=SHELL_TIMEOUT,
                stdin=subprocess.DEVNULL,
            )
            if add.returncode != 0:
                raise RuntimeError((add.stderr or "git add failed").strip())
        result = subprocess.run(
            ["git", "-C", repo_root, "commit", "-m", message],
            capture_output=True,
            text=True,
            timeout=SHELL_TIMEOUT,
            stdin=subprocess.DEVNULL,
        )
        if result.returncode != 0:
            raise RuntimeError((result.stderr or "git commit failed").strip())
        commit = subprocess.run(
            ["git", "-C", repo_root, "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=SHELL_TIMEOUT,
            stdin=subprocess.DEVNULL,
        )
        branch = _current_branch()
        return f"Committed on {branch}: {commit.stdout.strip()}."
    if action == "push":
        remote = args.get("remote", "origin")
        branch = args.get("branch") or _current_branch()
        cmd = ["push", remote, branch]
        if args.get("set_upstream"):
            cmd.insert(1, "-u")  # git -u <remote> <branch>
        result = subprocess.run(
            ["git", "-C", repo_root, *cmd],
            capture_output=True,
            text=True,
            timeout=SHELL_TIMEOUT,
            stdin=subprocess.DEVNULL,
        )
        if result.returncode != 0:
            raise RuntimeError((result.stderr or "git push failed").strip())
        return "Pushed."
    if action == "stash":
        message = args.get("message") or f"agent snapshot {datetime.now():%Y-%m-%d %H:%M:%S}"
        result = subprocess.run(
            ["git", "-C", repo_root, "stash", "push", "-m", message],
            capture_output=True,
            text=True,
            timeout=SHELL_TIMEOUT,
            stdin=subprocess.DEVNULL,
        )
        if result.returncode != 0:
            raise RuntimeError((result.stderr or "git stash failed").strip())
        listing = subprocess.run(
            ["git", "-C", repo_root, "stash", "list"],
            capture_output=True,
            text=True,
            timeout=SHELL_TIMEOUT,
            stdin=subprocess.DEVNULL,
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
        stdin=subprocess.DEVNULL,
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


# --------------------------------------------------------------------------- #
# Memory / scratchpad                                                        #
# --------------------------------------------------------------------------- #
def _notes(args: dict) -> str:
    """Read / append / reset the persistent scratchpad.

    Gives the agent long-term memory outside the conversation so its plan and
    findings survive past the context window / step budget. The file is read on
    every append, so restarts never silently duplicate prior entries; an append
    also refuses to grow past the cap rather than silently truncating.
    """
    action = args.get("action", "read")
    path = args.get("path") or SCRATCHPAD_PATH
    content = args.get("content", "")

    try:
        with open(path, "r", encoding="utf-8") as handle:
            existing = handle.read()
    except FileNotFoundError:
        existing = ""

    if action == "read":
        if not existing.strip():
            return "Scratchpad is empty."
        return existing.strip()

    if action == "reset":
        _atomic_write(path, content, backup=False)
        return f"Scratchpad reset ({len(content)} characters)."

    if action == "append":
        if not content.strip():
            raise ValueError("content must not be empty when action is 'append'")
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        entry = f"[{stamp}]\n{content.strip()}"
        candidate = (existing.rstrip("\n") + "\n---\n" + entry) if existing.strip() else entry
        if len(candidate) > SCRATCHPAD_MAX_CHARS:
            raise ValueError(
                f"scratchpad at {path} is {len(existing)} of {SCRATCHPAD_MAX_CHARS} chars; "
                "append would overflow — action='read' then action='reset' to consolidate."
            )
        _atomic_write(path, candidate, backup=False)
        return f"Appended {len(content)} chars; scratchpad is now {len(candidate)} chars."

    raise ValueError(f"unknown notes action {action!r}; choose from 'read', 'append', 'reset'")


# --------------------------------------------------------------------------- #
# Web / HTTP fetch                                                             #
# --------------------------------------------------------------------------- #
_DDG_TITLE_RE = re.compile(r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', re.DOTALL | re.IGNORECASE)
_DDG_SNIPPET_RE = re.compile(r'<a[^>]*class="result__snippet"[^>]*>(.*?)</a>', re.DOTALL | re.IGNORECASE)


def _strip_html(fragment: str) -> str:
    """Strip tags and unescape a fragment of HTML text."""
    return unescape(re.sub(r"<[^>]+>", "", fragment)).strip()


def _parse_ddg_html(html_text: str, limit: int) -> list[str]:
    """Parse DuckDuckGo HTML result blocks into 'title — url — snippet' lines."""
    titles = _DDG_TITLE_RE.findall(html_text)
    snippets = _DDG_SNIPPET_RE.findall(html_text)
    results: list[str] = []
    for i, (href, inner) in enumerate(titles[:limit]):
        snippet = snippets[i] if i < len(snippets) else ""
        results.append(f"{i + 1}. {_strip_html(inner)}\n   {href}\n   {_strip_html(snippet)}")
    return results


_USER_AGENT = "Mozilla/5.0 (compatible; coding-agent)"


class _NetworkError(Exception):
    """A fetch failed after exhausting all retries."""


def _http_get(url: str, *, timeout: int, max_bytes: int) -> tuple[int, str, bytes]:
    """GET ``url`` with retries on transient failures.

    Returns ``(status, content_type, body_bytes)``. 4xx client errors are
    surfaced immediately (retrying won't fix them); 5xx responses, timeouts, and
    connection errors are retried up to ``NETWORK_MAX_ATTEMPTS`` times with a
    short exponential backoff. Raises ``_NetworkError`` when every attempt
    fails, so the caller can turn it into a clear, typed tool error.
    """
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    last_exc: BaseException | None = None
    for attempt in range(1, NETWORK_MAX_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = response.read(max_bytes * 8)
                return response.status, response.headers.get("Content-Type", ""), data
        except urllib.error.HTTPError as e:
            if e.code < 500:  # 4xx: client problem, don't retry.
                raise _NetworkError(f"HTTP {e.code}: {e.reason}") from e
            last_exc = e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last_exc = e
        if attempt < NETWORK_MAX_ATTEMPTS:
            time.sleep(min(0.2 * (2 ** (attempt - 1)), 2.0))
    raise _NetworkError(f"{type(last_exc).__name__}: {last_exc}")


def _fetch(args: dict) -> str:
    """Fetch an http(s) URL and return its text/markdown, bounded in time and size.

    stdlib-only (urllib). Returns clear, typed errors on a bad scheme or a
    network / DNS / HTTP failure so the model can react instead of rubber-stamping.
    """
    url = args.get("url", "")
    max_bytes = int(args.get("max_bytes", FETCH_MAX_BYTES))
    if not url:
        raise ValueError("url is required")

    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"unsupported URL scheme {parsed.scheme!r}; only http/https are allowed")

    try:
        status, content_type, data = _http_get(url, timeout=FETCH_TIMEOUT, max_bytes=max_bytes)
    except _NetworkError as e:
        return f"fetch error: {e}"

    text = data.decode("utf-8", errors="replace")
    if len(text) > max_bytes:
        body = text[:max_bytes] + f"\n... (truncated at {max_bytes} of {len(text)} bytes)"
    else:
        body = text
    return f"HTTP {status} [{content_type}] {len(text)} bytes\n\n{body}"


def _web_search(args: dict) -> str:
    """Lightweight web search over DuckDuckGo's HTML endpoint (best-effort).

    No API key or dependency; returns 'title — url — snippet' lines. Surfaces a
    clear message if it gets nothing back.
    """
    query = args.get("query", "")
    max_results = int(args.get("max_results", 5))
    if not query.strip():
        raise ValueError("query is required")

    url = f"https://html.duckduckgo.com/html/?q={quote(query)}"
    try:
        _status, _content_type, data = _http_get(url, timeout=FETCH_TIMEOUT, max_bytes=FETCH_MAX_BYTES)
    except _NetworkError as e:
        return f"web_search error: {e}"
    html_text = data.decode("utf-8", errors="replace")

    results = _parse_ddg_html(html_text, max_results)
    if not results:
        return "web_search: no results (the result page format may have changed)."
    return "\n".join(results)


# --------------------------------------------------------------------------- #
# Structured diagnostics                                                       #
# --------------------------------------------------------------------------- #
def _diag_env() -> dict:
    """Env for checker subprocesses, with the current interpreter's bin dir on
    PATH so ruff/ty (installed alongside the agent) are found."""
    env = dict(os.environ)
    # Use abspath (not realpath) so a venv whose `python` symlink points at the
    # system interpreter still resolves to the venv's bin dir on PATH.
    bin_dir = os.path.dirname(os.path.abspath(sys.executable))
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    return env


def _cap(lines: list[str], max_results: int) -> str:
    """Join lines, appending a cap notice when the set was truncated."""
    if len(lines) > max_results:
        return "\n".join(lines[:max_results]) + f"\n... (capped at {max_results} lines)"
    return "\n".join(lines)


def _diag_ruff(scope: str | None, max_results: int) -> str:
    """Run ruff and return a structured, bounded 'file:line: severity: code: message' summary."""
    cmd = ["ruff", "check", "--output-format", "json"]
    if scope:
        cmd.append(scope)
    result = subprocess.run(
        cmd, capture_output=True, text=True, timeout=SHELL_TIMEOUT, env=_diag_env(), stdin=subprocess.DEVNULL
    )
    stdout = (result.stdout or "").strip()
    if stdout in ("", "[]"):
        return "ruff: clean (0 issues)"

    try:
        issues = json.loads(stdout)
    except json.JSONDecodeError:
        return "ruff: could not parse output:\n" + (stdout or result.stderr)[:1000]

    lines: list[str] = []
    seen: set[tuple] = set()
    for issue in issues:
        loc = issue.get("location") or {}
        code = issue.get("code") or issue.get("name") or "?"
        sev = (issue.get("severity") or "warning").capitalize()
        message = " ".join((issue.get("message") or "").split())
        key = (issue.get("filename"), loc.get("row"), code, message)
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"{issue.get('filename', '?')}:{loc.get('row', 0)}:{loc.get('column', 0)}:{sev}:{code}: {message}")
    return _cap(lines, max_results)


def _diag_ty(scope: str | None, max_results: int) -> str:
    """Run ty and return a structured, bounded 'file:line: severity: rule: message' summary."""
    cmd = ["ty", "check", "--output-format", "gitlab"]
    if scope:
        cmd.append(scope)
    result = subprocess.run(
        cmd, capture_output=True, text=True, timeout=SHELL_TIMEOUT, env=_diag_env(), stdin=subprocess.DEVNULL
    )
    stdout = (result.stdout or "").strip()
    if stdout in ("", "[]", "No diagnostics found."):
        return "ty: clean (0 issues)"

    try:
        issues = json.loads(stdout)
    except json.JSONDecodeError:
        return "ty: could not parse output:\n" + (stdout or result.stderr)[:1000]

    lines: list[str] = []
    seen: set[tuple] = set()
    for issue in issues:
        loc = issue.get("location") or {}
        begin = (loc.get("positions") or {}).get("begin") or {}
        name = issue.get("check_name") or "?"
        sev = (issue.get("severity") or "major").capitalize()
        desc = " ".join((issue.get("description") or "").split())
        key = (loc.get("path"), begin.get("line"), name, desc)
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"{loc.get('path', '?')}:{begin.get('line', 0)}:{begin.get('column', 0)}:{sev}:{name}: {desc}")
    return _cap(lines, max_results)


def _diag_pytest(scope: str | None, max_results: int) -> str:
    """Run pytest and return a clean/has-issues verdict plus the summary and failure lines."""
    cmd = [sys.executable, "-m", "pytest", "-q"]
    if scope:
        cmd.append(scope)
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=SHELL_TIMEOUT, stdin=subprocess.DEVNULL)
    output = (result.stdout or "") + (result.stderr or "")

    summary = ""
    for line in output.splitlines()[::-1]:
        if "passed" in line or "failed" in line:
            summary = line.strip()
            break

    has_issues = "failed" in output or "error" in output.lower()
    prefix = "pytest: clean" if not has_issues else "pytest: has issues"
    lines = [f"{prefix}: {summary}" if summary else prefix]

    if has_issues:
        relevant = [
            line.strip() for line in output.splitlines() if "FAILED" in line or "ERROR" in line or "assert" in line
        ]
        lines += relevant

    return _cap(lines, max_results)


def _diagnostics(args: dict) -> str:
    """Run a known checker (ruff / ty / pytest) and return a bounded structured summary."""
    action = args.get("action", "ruff")
    if action not in ("ruff", "ty", "pytest"):
        raise ValueError(f"unknown diagnostics action {action!r}; choose from 'ruff', 'ty', 'pytest'")
    scope = args.get("scope")
    max_results = int(args.get("max_results", DIAG_MAX_RESULTS))
    if action == "ruff":
        return _diag_ruff(scope, max_results)
    if action == "ty":
        return _diag_ty(scope, max_results)
    return _diag_pytest(scope, max_results)


def execute_tool(name: str, args: dict) -> str:
    """Run a tool locally and return its output as text."""
    try:
        if name == "run_shell":
            res = subprocess.run(
                args["command"],
                shell=True,
                capture_output=True,
                text=True,
                timeout=SHELL_TIMEOUT,
                stdin=subprocess.DEVNULL,
            )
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
        elif name == "notes":
            return _notes(args)
        elif name == "diagnostics":
            return _diagnostics(args)
        elif name == "fetch":
            return _fetch(args)
        elif name == "web_search":
            return _web_search(args)
        return f"Unknown tool: {name}"
    except Exception as e:
        return f"Error executing {name}: {str(e)}"
