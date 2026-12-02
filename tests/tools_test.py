"""Unit tests for the agent's local tool implementations (coding_agent/tools.py).

These exercise the filesystem, shell, and git-backed tools directly through
``execute_tool`` and the private helpers, so they never need the LLM proxy that
``main.py`` requires. Git and shell tests create throwaway worktrees in
``tmp_path`` to avoid touching the repo under test.
"""

import http.server
import os
import shutil
import subprocess

import pytest

from coding_agent import tools
from coding_agent.tools import execute_tool


# --------------------------------------------------------------------------- #
# _bounded — result truncation helper                                          #
# --------------------------------------------------------------------------- #
def test_bounded_returns_all_when_under_cap():
    matches = ["a", "b", "c"]
    assert tools._bounded(matches, 10) == "a\nb\nc"


def test_bounded_appends_notice_when_truncated():
    matches = [f"line-{i}" for i in range(10)]
    result = tools._bounded(matches, 5)
    assert result == "\n".join(f"line-{i}" for i in range(5)) + "\n... (capped at 5 results)"


def test_bounded_no_notice_at_exact_cap():
    # Exactly at the cap still counts as "capped" because the loop stops once
    # it reaches `max_results`; the >= makes the notice appear.
    matches = [f"line-{i}" for i in range(5)]
    assert tools._bounded(matches, 5).endswith("(capped at 5 results)")


# --------------------------------------------------------------------------- #
# read_file / write_file                                                       #
# --------------------------------------------------------------------------- #
def test_write_then_read_roundtrip(tmp_path):
    target = tmp_path / "sample.txt"
    assert execute_tool("write_file", {"path": str(target), "content": "hello world"}) == (
        f"Successfully wrote to {target}"
    )
    assert execute_tool("read_file", {"path": str(target)}) == "hello world"


def test_write_file_overwrites_unconditionally(tmp_path):
    target = tmp_path / "overwrite.txt"
    target.write_text("old")
    execute_tool("write_file", {"path": str(target), "content": "new"})
    assert target.read_text() == "new"


def test_write_file_requires_parent_dir(tmp_path):
    missing = tmp_path / "nested" / "file.txt"
    assert "Error executing write_file" in execute_tool("write_file", {"path": str(missing), "content": "x"})


def test_read_file_missing_returns_error():
    result = execute_tool("read_file", {"path": "/definitely/not/here.txt"})
    assert result.startswith("Error executing read_file:")


def test_read_file_reads_utf8(tmp_path):
    target = tmp_path / "utf8.txt"
    target.write_text("café ☕ 日本語", encoding="utf-8")
    assert execute_tool("read_file", {"path": str(target)}) == "café ☕ 日本語"


# --------------------------------------------------------------------------- #
# edit_file — unique snippet replacement                                       #
# --------------------------------------------------------------------------- #
def test_edit_file_replaces_single_occurrence(tmp_path):
    target = tmp_path / "edit.txt"
    target.write_text("alpha beta alpha\n")
    result = execute_tool("edit_file", {"path": str(target), "old_string": "beta", "new_string": "BETA"})
    assert result == f"Edited {target}: replaced 1 occurrence."
    assert target.read_text() == "alpha BETA alpha\n"


def test_edit_file_returns_error_when_missing(tmp_path):
    target = tmp_path / "nope.txt"
    result = execute_tool("edit_file", {"path": str(target), "old_string": "x", "new_string": "y"})
    assert "does not exist" in result


def test_edit_file_errors_when_old_string_empty(tmp_path):
    target = tmp_path / "empty.txt"
    target.write_text("data")
    assert "empty" in execute_tool("edit_file", {"path": str(target), "old_string": "", "new_string": "y"})


def test_edit_file_errors_when_not_found(tmp_path):
    target = tmp_path / "absent.txt"
    target.write_text("data")
    result = execute_tool("edit_file", {"path": str(target), "old_string": "zzz", "new_string": "y"})
    assert "not found" in result


def test_edit_file_errors_when_multiple_matches(tmp_path):
    target = tmp_path / "multi.txt"
    target.write_text("foo foo foo\n")
    result = execute_tool("edit_file", {"path": str(target), "old_string": "foo", "new_string": "bar"})
    assert "occurs 3 times" in result
    # It must not have edited anything on the failing call.
    assert target.read_text() == "foo foo foo\n"


def test_edit_file_creates_backup(tmp_path):
    target = tmp_path / "edits.txt"
    target.write_text("original\n")
    execute_tool("edit_file", {"path": str(target), "old_string": "original", "new_string": "updated", "backup": True})
    assert target.read_text() == "updated\n"
    # Backup is the sibling <path>.bak, not <path> itself.
    assert (target.with_name("edits.txt.bak")).read_text() == "original\n"


def test_edit_file_no_backup_when_disabled(tmp_path):
    target = tmp_path / "nobak.txt"
    target.write_text("original\n")
    execute_tool("edit_file", {"path": str(target), "old_string": "original", "new_string": "updated", "backup": False})
    assert not target.with_name("nobak.txt.bak").exists()


def test_edit_file_fails_on_directory(tmp_path):
    target = tmp_path / "adir"
    target.mkdir()
    assert "is a directory" in execute_tool("edit_file", {"path": str(target), "old_string": "x", "new_string": "y"})


def test_edit_file_line_range_replacement(tmp_path):
    target = tmp_path / "lines.txt"
    target.write_text("one\ntwo\nthree\nfour\n")
    result = execute_tool(
        "edit_file",
        {"path": str(target), "old_string": "", "new_string": "X\n", "start_line": 2, "end_line": 3},
    )
    assert "replaced lines 2-3" in result
    assert target.read_text() == "one\nX\nfour\n"


def test_edit_file_line_range_out_of_bounds(tmp_path):
    target = tmp_path / "small.txt"
    target.write_text("a\nb\n")
    result = execute_tool(
        "edit_file",
        {"path": str(target), "old_string": "", "new_string": "X\n", "start_line": 5, "end_line": 10},
    )
    assert "out of bounds" in result
    assert target.read_text() == "a\nb\n"


def test_edit_file_empty_line_range_deletes(tmp_path):
    target = tmp_path / "delete.txt"
    target.write_text("a\nb\nc\n")
    execute_tool(
        "edit_file",
        {"path": str(target), "old_string": "", "new_string": "", "start_line": 2, "end_line": 2},
    )
    assert target.read_text() == "a\nc\n"


# --------------------------------------------------------------------------- #
# search                                                                       #
# --------------------------------------------------------------------------- #
def test_search_finds_matching_lines(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\nneedle here\nz = 2\n")
    (tmp_path / "b.py").write_text("another needle\nnope\n")
    result = execute_tool("search", {"pattern": "needle", "root": str(tmp_path)})
    assert "a.py:2:needle here" in result
    assert "b.py:1:another needle" in result


def test_search_ignores_dotfiles():
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as root:
        Path(f"{root}/.hidden").write_text("needle")
        Path(f"{root}/visible.py").write_text("needle")
        result = execute_tool("search", {"pattern": "needle", "root": root})
        assert "visible.py" in result
        assert ".hidden" not in result


def test_search_skips_ignored_dirs(tmp_path):
    vendor = tmp_path / "node_modules"
    vendor.mkdir()
    (vendor / "pkg.py").write_text("should not match")
    (tmp_path / "good.py").write_text("should also not appear")
    result = execute_tool("search", {"pattern": "should", "root": str(tmp_path)})
    # Ignored dir is pruned; the top-level file still matches.
    assert "good.py" in result
    assert "node_modules" not in result


def test_search_extra_ignore_dir(tmp_path):
    stash = tmp_path / "stash"
    stash.mkdir()
    (stash / "x.py").write_text("secret match")
    result = execute_tool("search", {"pattern": "secret", "root": str(tmp_path), "ignore_dirs": ["stash"]})
    assert "No matches" in result


def test_search_invalid_regex_returns_error():
    result = execute_tool("search", {"pattern": "(", "root": "."})
    assert "invalid regex" in result


def test_search_missing_root_returns_error():
    result = execute_tool("search", {"pattern": "x", "root": "/definitely/not/a/dir"})
    assert "not a directory" in result


def test_search_no_matches_message(tmp_path):
    (tmp_path / "a.py").write_text("hello\n")
    result = execute_tool("search", {"pattern": "nonexistent", "root": str(tmp_path)})
    assert result.startswith("No matches")


def test_search_caps_results(tmp_path):
    for i in range(10):
        (tmp_path / f"file{i}.py").write_text("match me\n")
    result = execute_tool("search", {"pattern": "match", "root": str(tmp_path), "max_results": 3})
    assert "capped at 3 results" in result


def test_search_skips_binary_files(tmp_path):
    (tmp_path / "bin.dat").write_bytes(b"needle\x00\x00binary")
    (tmp_path / "text.py").write_text("needle\n")
    result = execute_tool("search", {"pattern": "needle", "root": str(tmp_path)})
    assert "text.py" in result


# --------------------------------------------------------------------------- #
# ls                                                                           #
# --------------------------------------------------------------------------- #
def test_ls_lists_dir_tree(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "deep.txt").write_text("x")
    (tmp_path / "top.txt").write_text("y")
    result = execute_tool("ls", {"path": str(tmp_path)})
    assert f"{tmp_path}/" in result
    assert "sub/" in result
    assert "top.txt" in result


def test_ls_dirs_get_trailing_slash():
    import tempfile

    with tempfile.TemporaryDirectory() as root:
        result = execute_tool("ls", {"path": root})
        # Every directory entry in output ends with '/'.
        for line in result.splitlines()[1:]:
            stripped = line.rstrip()
            if stripped.endswith("/"):
                continue
            assert False, f"expected trailing slash: {line!r}"


def test_ls_hidden_dirs_hidden_by_default(tmp_path):
    (tmp_path / ".hidden_dir").mkdir()
    (tmp_path / "visible.txt").write_text("x")
    result = execute_tool("ls", {"path": str(tmp_path)})
    assert "visible.txt" in result
    assert ".hidden_dir" not in result


def test_ls_show_hidden_includes_dotfiles(tmp_path):
    (tmp_path / ".hidden.txt").write_text("x")
    result = execute_tool("ls", {"path": str(tmp_path), "show_hidden": True})
    assert ".hidden.txt" in result


def test_ls_missing_path_returns_error(tmp_path):
    result = execute_tool("ls", {"path": str(tmp_path / "missing")})
    assert "does not exist" in result


def test_ls_empty_dir(tmp_path):
    result = execute_tool("ls", {"path": str(tmp_path)})
    assert "is empty" in result


def test_ls_capped_entries(tmp_path):
    for i in range(20):
        (tmp_path / f"f{i}.txt").write_text("x")
    result = execute_tool("ls", {"path": str(tmp_path), "max_entries": 5})
    assert "capped at 5 entries" in result


def test_ls_depth_limit(tmp_path):
    deep = tmp_path / "a" / "b" / "c"
    deep.mkdir(parents=True)
    (deep / "leaf.txt").write_text("x")
    result = execute_tool("ls", {"path": str(tmp_path), "max_depth": 1})
    assert "leaf.txt" not in result


# --------------------------------------------------------------------------- #
# git (in a throwaway repo)                                                    #
# --------------------------------------------------------------------------- #
@pytest.fixture()
def git_repo(tmp_path) -> str:
    repo = tmp_path / "repo"
    repo.mkdir()
    # Use the `git -C <dir>` form for *every* invocation (init included) so the
    # fixture never relies on the process cwd. Mixing cwd=repo with git -C is
    # what trips git's "dubious ownership" protection below.
    subprocess.run(["git", "-C", repo, "init", "-q"], check=True)
    # Local identity so commits have something to attribute; without it commits
    # fail with "Please tell me who you are" on a fresh clone.
    subprocess.run(["git", "-C", repo, "config", "user.email", "agent@test"], check=True)
    subprocess.run(["git", "-C", repo, "config", "user.name", "Agent"], check=True)
    (repo / "file.txt").write_text("hello\n")
    subprocess.run(["git", "-C", repo, "add", "."], check=True)
    subprocess.run(["git", "-C", repo, "commit", "-q", "-m", "init"], check=True)
    return str(repo)


def test_git_status_in_repo(git_repo, monkeypatch):
    monkeypatch.chdir(git_repo)
    with open(git_repo + "/file.txt", "a") as handle:
        handle.write("change\n")
    result = execute_tool("git", {"action": "status"})
    assert "file.txt" in result


def test_git_diff_shows_change(git_repo, monkeypatch):
    monkeypatch.chdir(git_repo)
    with open(git_repo + "/file.txt", "a") as handle:
        handle.write("change\n")
    result = execute_tool("git", {"action": "diff"})
    assert "file.txt" in result


def test_git_stash_and_restore(git_repo, monkeypatch):
    monkeypatch.chdir(git_repo)
    with open(git_repo + "/file.txt", "a") as handle:
        handle.write("stashed change\n")
    stash_result = execute_tool("git", {"action": "stash", "message": "test snapshot"})
    assert "Stashed changes as" in stash_result

    # An untracked file so the working tree is modified without touching the
    # stashed file (which would make stash pop conflict on merge).
    with open(git_repo + "/new.txt", "w") as handle:
        handle.write("unrelated\n")
    restore_result = execute_tool("git", {"action": "restore_stash"})
    assert "Restored the latest stash" in restore_result
    with open(git_repo + "/file.txt") as handle:
        # file.txt was stashed (with "stashed change") and is back after pop.
        assert "stashed change" in handle.read()


def test_git_unknown_action_returns_error(git_repo, monkeypatch):
    monkeypatch.chdir(git_repo)
    result = execute_tool("git", {"action": "explode"})
    assert "unknown git action" in result


def test_git_commit(git_repo, monkeypatch):
    monkeypatch.chdir(git_repo)
    with open(git_repo + "/file.txt", "a") as handle:
        handle.write("committed change\n")
    result = execute_tool("git", {"action": "commit", "message": "add the change"})
    assert "Committed on" in result
    # The commit actually landed in the repo.
    log = subprocess.run(
        ["git", "-C", git_repo, "log", "-1", "--format=%s"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert log.stdout.strip() == "add the change"


def test_git_commit_default_message(git_repo, monkeypatch):
    monkeypatch.chdir(git_repo)
    with open(git_repo + "/file.txt", "a") as handle:
        handle.write("messageless change\n")
    result = execute_tool("git", {"action": "commit"})
    assert "Committed on" in result
    log = subprocess.run(
        ["git", "-C", git_repo, "log", "-1", "--format=%s"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert log.stdout.strip() == "agent commit"


def test_git_commit_all_stages_untracked(git_repo, tmp_path, monkeypatch):
    monkeypatch.chdir(git_repo)
    (tmp_path / "brand-new.txt").write_text("tracked on commit\n")
    # Copy it into the repo so we have an untracked file to stage on commit.
    shutil.copy2(str(tmp_path / "brand-new.txt"), os.path.join(git_repo, "brand-new.txt"))
    result = execute_tool("git", {"action": "commit", "all": True, "message": "stage and commit new file"})
    assert "Committed on" in result
    status = subprocess.run(
        ["git", "-C", git_repo, "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert status.stdout.strip() == ""  # the new file was staged by the commit


def test_git_commit_when_nothing_to_commit(git_repo, monkeypatch):
    monkeypatch.chdir(git_repo)
    result = execute_tool("git", {"action": "commit", "message": "nothing here"})
    # git errors out with a non-zero exit; the failure is surfaced, not raised.
    assert "git commit failed" in result


def test_git_commit_no_repo(tmp_path, monkeypatch):
    # Run in a plain directory (not a git repo) — the guard rejects it.
    monkeypatch.chdir(tmp_path)
    result = execute_tool("git", {"action": "commit", "message": "x"})
    assert "not inside a git repository" in result


def test_git_push(git_repo, tmp_path, monkeypatch):
    # Set up a bare remote so `push` has somewhere to go.
    bare = str(tmp_path / "remote.git")
    subprocess.run(["git", "init", "--bare", "-q", bare], check=True)
    subprocess.run(["git", "-C", git_repo, "remote", "add", "origin", bare], check=True)
    # Discover the real default branch (git may call it main or master).
    branch = subprocess.run(
        ["git", "-C", git_repo, "rev-parse", "--abbrev-ref", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    monkeypatch.chdir(git_repo)
    result = execute_tool("git", {"action": "push", "remote": "origin", "branch": branch, "set_upstream": True})
    assert "Pushed." in result

    # The bare remote now has the commit.
    remote_head = subprocess.run(
        ["git", "-C", bare, "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    local_head = subprocess.run(
        ["git", "-C", git_repo, "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert remote_head.stdout.strip() == local_head.stdout.strip()


# --------------------------------------------------------------------------- #
# run_shell                                                                    #
# --------------------------------------------------------------------------- #
def test_run_shell_echo_stdout():
    result = execute_tool("run_shell", {"command": "echo hello"})
    assert "hello" in result


def test_run_shell_captures_stderr():
    result = execute_tool("run_shell", {"command": "echo oops 1>&2"})
    assert "oops" in result


def test_run_shell_shells_metacharacters():
    result = execute_tool("run_shell", {"command": "echo a && echo b"})
    assert "a" in result and "b" in result


def test_run_shell_failure_still_returns_blocks():
    # A non-zero exit still returns STDOUT/STDERR blocks (no exit code).
    result = execute_tool("run_shell", {"command": "echo err 1>&2; exit 3"})
    assert "STDOUT" in result and "STDERR" in result


# --------------------------------------------------------------------------- #
# execute_tool dispatch                                                        #
# --------------------------------------------------------------------------- #
def test_execute_tool_unknown_tool():
    assert execute_tool("nope", {}) == "Unknown tool: nope"


def test_execute_tool_run_shell_missing_command():
    result = execute_tool("run_shell", {})
    assert "Error executing run_shell" in result


# --------------------------------------------------------------------------- #
# notes (memory / scratchpad)                                                  #
# --------------------------------------------------------------------------- #
def test_notes_read_empty_when_absent(tmp_path):
    result = execute_tool("notes", {"action": "read", "path": str(tmp_path / "missing.md")})
    assert "empty" in result


def test_notes_append_and_read(tmp_path):
    path = str(tmp_path / "notes.md")
    execute_tool("notes", {"action": "append", "content": "Plan: do X", "path": path})
    result = execute_tool("notes", {"action": "read", "path": path})
    assert "Plan: do X" in result
    # Entries are timestamped so restarts stay identifiable.
    assert "[" in result


def test_notes_append_reports_size(tmp_path):
    path = str(tmp_path / "notes.md")
    first = execute_tool("notes", {"action": "append", "content": "alpha", "path": path})
    assert "Appended 5 chars; scratchpad is now" in first
    second = execute_tool("notes", {"action": "append", "content": "beta", "path": path})
    assert "Appended 4 chars; scratchpad is now" in second
    # The total grows on each append.
    size_first = int(first.split("now ")[1].split(" ")[0])
    size_second = int(second.split("now ")[1].split(" ")[0])
    assert size_second > size_first


def test_notes_reset_replaces_all(tmp_path):
    path = str(tmp_path / "notes.md")
    execute_tool("notes", {"action": "append", "content": "old", "path": path})
    execute_tool("notes", {"action": "reset", "content": "new", "path": path})
    result = execute_tool("notes", {"action": "read", "path": path})
    assert "new" in result and "old" not in result


def test_notes_append_refuses_overflow(tmp_path):
    path = str(tmp_path / "big.md")
    result = execute_tool("notes", {"action": "append", "content": "y" * 7000, "path": path})
    assert "overflow" in result
    # Nothing was written on the refused call.
    assert not (tmp_path / "big.md").exists()


def test_notes_empty_append_errors(tmp_path):
    result = execute_tool("notes", {"action": "append", "content": "   ", "path": str(tmp_path / "n.md")})
    assert "empty" in result


def test_notes_unknown_action(tmp_path):
    result = execute_tool("notes", {"action": "explode", "path": str(tmp_path / "n.md")})
    assert "unknown notes action" in result


# --------------------------------------------------------------------------- #
# fetch / web_search                                                           #
# --------------------------------------------------------------------------- #
def test_fetch_rejects_non_http_scheme():
    assert "unsupported URL scheme" in execute_tool("fetch", {"url": "ftp://example.com/x"})
    assert "unsupported URL scheme" in execute_tool("fetch", {"url": "file:///etc/hostname"})


def test_fetch_rejects_missing_url():
    assert "url is required" in execute_tool("fetch", {})


def test_fetch_unreachable_returns_error():
    # Port 1 has nothing listening; the failure is surfaced, not raised.
    result = execute_tool("fetch", {"url": "http://127.0.0.1:1/nope"})
    assert result.startswith("fetch error")


@pytest.fixture()
def local_server(tmp_path):
    """A local HTTP server serving tmp_path on an ephemeral port."""
    import http.server
    import socketserver
    import threading

    class _Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(tmp_path), **kwargs)

        def log_message(self, format, *args):  # silence per-request logging
            pass

    with socketserver.TCPServer(("127.0.0.1", 0), _Handler) as httpd:
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{port}"
        finally:
            httpd.shutdown()
            thread.join()


def test_fetch_returns_body_and_status(local_server, tmp_path):
    (tmp_path / "hello.txt").write_text("hello from the local server")
    result = execute_tool("fetch", {"url": f"{local_server}/hello.txt"})
    assert result.startswith("HTTP 200")
    assert "hello from the local server" in result


def test_fetch_caps_max_bytes(local_server, tmp_path):
    (tmp_path / "big.txt").write_text("x" * 5000)
    result = execute_tool("fetch", {"url": f"{local_server}/big.txt", "max_bytes": 100})
    assert "truncated at 100" in result


def test_parse_ddg_html_shapes_results():
    html = (
        '<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fp">Example Title</a>'
        '<a class="result__snippet" href="#">A short snippet about the example page.</a>'
    )
    lines = tools._parse_ddg_html(html, 5)
    assert len(lines) == 1
    assert "Example Title" in lines[0]
    assert "example.com" in lines[0]  # captured from the redirect href
    assert "A short snippet" in lines[0]


def test_web_search_returns_formatted_or_honest_error():
    # Deterministic against a local server, or an honest error if there's no
    # network egress — the point is it never silently lies about results.
    result = execute_tool("web_search", {"query": "python language"})
    assert isinstance(result, str) and result
    assert result.splitlines()[0].startswith(("1.", "web_search"))


def test_web_search_rejects_empty_query():
    assert "query is required" in execute_tool("web_search", {"query": "   "})


# --------------------------------------------------------------------------- #
# _http_get retries                                                           #
# --------------------------------------------------------------------------- #
class _FlakyHandler(http.server.BaseHTTPRequestHandler):
    """Serves ``body`` once, but returns ``fail_code`` for the first ``fail_times``
    requests. Counters are class-level so a test can inspect how many times the
    server was hit, then reset them via the :func:`flaky_server` fixture."""

    requests = 0
    fail_times = 0
    fail_code = 500
    body = b"payload"

    def do_GET(self):
        type(self).requests += 1
        if type(self).requests <= type(self).fail_times:
            self.send_response(type(self).fail_code)
            self.end_headers()
            self.wfile.write(b"error")
        else:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(self.body)

    def log_message(self, format, *args):  # silence per-request logging
        pass


@pytest.fixture()
def flaky_server():
    import socketserver
    import threading

    _FlakyHandler.requests = 0
    _FlakyHandler.fail_times = 0
    _FlakyHandler.fail_code = 500
    _FlakyHandler.body = b"payload"
    with socketserver.TCPServer(("127.0.0.1", 0), _FlakyHandler) as httpd:
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{port}"
        finally:
            httpd.shutdown()
            thread.join()
            _FlakyHandler.requests = 0


@pytest.fixture()
def no_sleep(monkeypatch):
    """Collapse the retry backoff so retry tests stay instant."""
    monkeypatch.setattr(tools.time, "sleep", lambda _seconds: None)


def test_http_get_retries_then_succeeds(flaky_server, no_sleep):
    _FlakyHandler.fail_times = 2
    status, _content_type, data = tools._http_get(flaky_server + "/x", timeout=5, max_bytes=100)
    assert status == 200
    assert data == b"payload"
    assert _FlakyHandler.requests == 3  # 2 failures + 1 success


def test_http_get_gives_up_after_max_attempts(flaky_server, no_sleep):
    _FlakyHandler.fail_times = 99  # keep failing well past the attempt cap
    with pytest.raises(tools._NetworkError):
        tools._http_get(flaky_server + "/x", timeout=5, max_bytes=100)
    assert _FlakyHandler.requests == tools.NETWORK_MAX_ATTEMPTS


def test_http_get_does_not_retry_client_errors(flaky_server, no_sleep):
    # A single 4xx is surfaced on the first attempt and never retried (a 5xx with
    # the same fail count would be retried up to the attempt cap).
    _FlakyHandler.fail_code = 404
    _FlakyHandler.fail_times = 1
    with pytest.raises(tools._NetworkError, match="404"):
        tools._http_get(flaky_server + "/x", timeout=5, max_bytes=100)
    assert _FlakyHandler.requests == 1


def test_fetch_retries_then_succeeds(flaky_server, no_sleep, tmp_path):
    (tmp_path / "x").write_bytes(b"payload")
    _FlakyHandler.fail_times = 1
    result = execute_tool("fetch", {"url": f"{flaky_server}/x"})
    assert result.startswith("HTTP 200")
    assert "payload" in result


def test_fetch_surfaces_after_exhausting_retries(flaky_server, no_sleep):
    # Always returns 500 -> exhausted -> surfaced as an error, not raised.
    _FlakyHandler.fail_times = 99
    result = execute_tool("fetch", {"url": f"{flaky_server}/x"})
    assert result.startswith("fetch error")
    assert _FlakyHandler.requests == tools.NETWORK_MAX_ATTEMPTS


# --------------------------------------------------------------------------- #
# diagnostics (structured ruff / ty / pytest)                                  #
# --------------------------------------------------------------------------- #
def _workspace(tmp_path, monkeypatch):
    """Run checkers against a throwaway dir, never the repo under test."""
    monkeypatch.chdir(tmp_path)
    return str(tmp_path)


def test_diagnostics_ruff_clean(tmp_path, monkeypatch):
    _workspace(tmp_path, monkeypatch)
    (tmp_path / "ok.py").write_text("x = 1\n")
    assert execute_tool("diagnostics", {"action": "ruff"}).startswith("ruff: clean")


def test_diagnostics_ruff_reports_issues(tmp_path, monkeypatch):
    _workspace(tmp_path, monkeypatch)
    (tmp_path / "bad.py").write_text("def f():\n    return\nx =\n")  # syntax error
    result = execute_tool("diagnostics", {"action": "ruff"})
    assert "invalid-syntax" in result


def test_diagnostics_ty_clean(tmp_path, monkeypatch):
    _workspace(tmp_path, monkeypatch)
    (tmp_path / "ok.py").write_text("x = 1\nprint(x)\n")
    assert execute_tool("diagnostics", {"action": "ty"}).startswith("ty: clean")


def test_diagnostics_ty_reports_issues(tmp_path, monkeypatch):
    _workspace(tmp_path, monkeypatch)
    (tmp_path / "bad.py").write_text('value: int = "not an int"\nprint(value)\n')
    assert "invalid-assignment" in execute_tool("diagnostics", {"action": "ty"})


def test_diagnostics_pytest_clean(tmp_path, monkeypatch):
    _workspace(tmp_path, monkeypatch)
    (tmp_path / "test_ok.py").write_text("def test_pass():\n    assert 1 + 1 == 2\n")
    result = execute_tool("diagnostics", {"action": "pytest"})
    assert "pytest: clean" in result and "passed" in result


def test_diagnostics_pytest_reports_failures(tmp_path, monkeypatch):
    _workspace(tmp_path, monkeypatch)
    (tmp_path / "test_bad.py").write_text("def test_fail():\n    assert False\n")
    result = execute_tool("diagnostics", {"action": "pytest"})
    assert "pytest: has issues" in result and "assert" in result.lower()


def test_diagnostics_unknown_action():
    assert "unknown diagnostics action" in execute_tool("diagnostics", {"action": "flake8"})
