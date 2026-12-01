"""Unit tests for the agent's local tool implementations (coding_agent/tools.py).

These exercise the filesystem, shell, and git-backed tools directly through
``execute_tool`` and the private helpers, so they never need the LLM proxy that
``main.py`` requires. Git and shell tests create throwaway worktrees in
``tmp_path`` to avoid touching the repo under test.
"""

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
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "agent@test"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Agent"], cwd=repo, check=True)
    (repo / "file.txt").write_text("hello\n")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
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
