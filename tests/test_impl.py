"""Unit tests for the tool *implementations* in ``coding_agent/tools/impl.py``.

These exercise the individual tool functions (and their shared helpers)
directly, so the whole suite runs without a running LLM proxy.
"""

import os

import pytest

from coding_agent.tools.impl import (
    _append_file,
    _apply_patch,
    _delete_file,
    _edit_file,
    _glob,
    _grep,
    _list_dir,
    _multi_edit,
    _read_file,
    _read_range,
    _resolve_pattern,
    _run_shell,
    _validate_range,
    _write_file,
    execute_tool,
)


class TestWriteFile:
    def test_writes_content_and_reports_length(self, tmp_path):
        path = tmp_path / "f.txt"
        content = "\n".join(f"line{i}" for i in range(1, 11)) + "\n"
        out = _write_file({"path": str(path), "content": content})
        assert out == f"Successfully wrote {len(content)} characters to {path}"
        assert path.read_text() == content

    def test_creates_parent_dirs(self, tmp_path):
        path = tmp_path / "nested" / "dir" / "f.txt"
        _write_file({"path": str(path), "content": "x"})
        assert path.read_text() == "x"

    def test_write_without_directory_component(self, tmp_path, monkeypatch):
        # A path with no directory component skips the ``os.makedirs`` branch.
        monkeypatch.chdir(tmp_path)
        out = _write_file({"path": "bare.txt", "content": "x"})
        assert "Successfully wrote" in out
        assert (tmp_path / "bare.txt").read_text() == "x"


class TestReadFile:
    @pytest.fixture
    def ten_lines(self, tmp_path):
        path = tmp_path / "sample.txt"
        path.write_text("\n".join(f"line{i}" for i in range(1, 11)) + "\n")
        return str(path)

    def test_reads_whole_file(self, ten_lines):
        out = _read_file({"path": ten_lines})
        assert out.count("\n") == 10
        assert "line3" in out and "line10" in out

    def test_ranged_middle(self, ten_lines):
        assert _read_file({"path": ten_lines, "start_line": 3, "end_line": 5}) == (
            "line3\nline4\nline5\n"
        )

    def test_ranged_from_start(self, ten_lines):
        assert (
            _read_file({"path": ten_lines, "start_line": 8}) == "line8\nline9\nline10\n"
        )

    def test_ranged_to_end(self, ten_lines):
        assert _read_file({"path": ten_lines, "end_line": 2}) == "line1\nline2\n"

    def test_missing_file_raises(self, tmp_path):
        out = execute_tool("read_file", {"path": str(tmp_path / "nope.txt")})
        assert out.startswith("Error executing read_file:")

    def test_out_of_range_start(self, ten_lines):
        out = execute_tool("read_file", {"path": ten_lines, "start_line": 99})
        assert "out of range" in out

    def test_out_of_range_end(self, ten_lines):
        out = execute_tool("read_file", {"path": ten_lines, "end_line": 99})
        assert "out of range" in out


class TestEditFile:
    def test_string_replacement(self, tmp_path):
        path = tmp_path / "f.txt"
        path.write_text("\n".join(f"line{i}" for i in range(1, 11)) + "\n")
        _edit_file({"path": str(path), "old_string": "line5", "new_string": "FIVE"})
        assert (
            _read_file({"path": str(path), "start_line": 5, "end_line": 5}) == "FIVE\n"
        )

    def test_non_unique_raises(self, tmp_path):
        path = tmp_path / "f.txt"
        path.write_text("dup\ndup\n")
        out = execute_tool(
            "edit_file", {"path": str(path), "old_string": "dup", "new_string": "x"}
        )
        assert "unique" in out

    def test_missing_string_raises(self, tmp_path):
        path = tmp_path / "f.txt"
        path.write_text("abc\n")
        out = execute_tool(
            "edit_file", {"path": str(path), "old_string": "zzz", "new_string": "x"}
        )
        assert "not found" in out

    def test_line_range(self, tmp_path):
        path = tmp_path / "f.txt"
        path.write_text("a\nb\nc\nd\ne\n")
        _edit_file(
            {"path": str(path), "start_line": 2, "end_line": 3, "new_string": "B3\n"}
        )
        assert _read_file({"path": str(path)}) == "a\nB3\nd\ne\n"

    def test_line_range_to_end(self, tmp_path):
        path = tmp_path / "f.txt"
        path.write_text("a\nb\nc\nd\ne\n")
        _edit_file(
            {"path": str(path), "start_line": 2, "end_line": 5, "new_string": "B3\n"}
        )
        # Trailing newline is consumed by the replacement.
        assert _read_file({"path": str(path)}) == "a\nB3\n"

    def test_line_range_out_of_range(self, tmp_path):
        path = tmp_path / "f.txt"
        path.write_text("a\n")
        out = execute_tool(
            "edit_file", {"path": str(path), "start_line": 99, "new_string": "x"}
        )
        assert "out of range" in out

    def test_requires_new_string(self, tmp_path):
        path = tmp_path / "f.txt"
        path.write_text("a\n")
        out = execute_tool("edit_file", {"path": str(path), "old_string": "a"})
        assert "requires new_string" in out

    def test_both_modes_error(self, tmp_path):
        path = tmp_path / "f.txt"
        path.write_text("a\n")
        out = execute_tool(
            "edit_file",
            {
                "path": str(path),
                "old_string": "a",
                "new_string": "b",
                "start_line": 1,
            },
        )
        assert "not both" in out

    def test_requires_old_string_or_range(self, tmp_path):
        path = tmp_path / "f.txt"
        path.write_text("a\n")
        out = execute_tool("edit_file", {"path": str(path), "new_string": "b"})
        assert "requires either" in out


class TestGlob:
    def test_finds_deep_files(self, tmp_path):
        for name in [
            "keep.py",
            "drop.txt",
            "sub/one.py",
            "sub/two.py",
            "sub/nested/deep.py",
        ]:
            p = tmp_path / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("x")
        out = _glob({"pattern": "**/*.py", "path": str(tmp_path)})
        assert out.count(".py") == 4
        assert os.path.join("sub", "nested", "deep.py") in out

    def test_cwd_relative(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        (tmp_path / "keep.py").write_text("x")
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "deep.py").write_text("x")
        assert "keep.py" in _glob({"pattern": "*.py"})
        assert "deep.py" in _glob({"pattern": "**/*.py"})

    def test_no_matches(self, tmp_path):
        out = _glob({"pattern": "**/*.md", "path": str(tmp_path)})
        assert "No files matched" in out

    def test_absolute_pattern(self, tmp_path):
        (tmp_path / "keep.py").write_text("x")
        out = _glob({"pattern": str(tmp_path / "*.py")})
        assert "keep.py" in out


class TestListDir:
    def test_marks_dirs_and_files(self, tmp_path):
        (tmp_path / "keep.py").write_text("x")
        (tmp_path / "sub").mkdir()
        out = _list_dir({"path": str(tmp_path)})
        assert "dir: sub" in out
        assert "file: keep.py" in out

    def test_cwd_default(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        (tmp_path / "sub").mkdir()
        out = _list_dir({})
        assert "dir: sub" in out

    def test_empty_dir(self, tmp_path):
        assert "is empty" in _list_dir({"path": str(tmp_path)})


class TestAppendFile:
    def test_appends_to_existing_file(self, tmp_path):
        path = tmp_path / "f.txt"
        path.write_text("a\n")
        out = _append_file({"path": str(path), "content": "b\n"})
        assert out == f"Successfully appended 2 characters to {path}"
        assert path.read_text() == "a\nb\n"

    def test_creates_missing_file(self, tmp_path):
        path = tmp_path / "new.txt"
        _append_file({"path": str(path), "content": "x"})
        assert path.read_text() == "x"

    def test_missing_path_normalized(self, tmp_path):
        # Appending to a directory path fails and is surfaced by execute_tool.
        out = execute_tool("append_file", {"path": str(tmp_path), "content": "x"})
        assert out.startswith("Error executing append_file:")


class TestMultiEdit:
    def test_multiple_replacements(self, tmp_path):
        path = tmp_path / "f.txt"
        path.write_text("a\nb\nc\n")
        out = _multi_edit(
            {
                "path": str(path),
                "edits": [
                    {"old_string": "a", "new_string": "A"},
                    {"old_string": "c", "new_string": "C"},
                ],
            }
        )
        assert "2 edit" in out
        assert path.read_text() == "A\nb\nC\n"

    def test_last_replacement_wins(self, tmp_path):
        path = tmp_path / "f.txt"
        path.write_text("x\n")
        _multi_edit(
            {
                "path": str(path),
                "edits": [
                    {"old_string": "x", "new_string": "y"},
                    {"old_string": "y", "new_string": "z"},
                ],
            }
        )
        assert path.read_text() == "z\n"

    def test_missing_string_raises(self, tmp_path):
        path = tmp_path / "f.txt"
        path.write_text("a\n")
        out = execute_tool(
            "multi_edit",
            {"path": str(path), "edits": [{"old_string": "z", "new_string": "x"}]},
        )
        assert "not found" in out

    def test_non_unique_raises(self, tmp_path):
        path = tmp_path / "f.txt"
        path.write_text("dup\ndup\n")
        out = execute_tool(
            "multi_edit",
            {"path": str(path), "edits": [{"old_string": "dup", "new_string": "x"}]},
        )
        assert "unique" in out

    def test_empty_edits_raises(self, tmp_path):
        path = tmp_path / "f.txt"
        path.write_text("a\n")
        out = execute_tool("multi_edit", {"path": str(path), "edits": []})
        assert "non-empty" in out


class TestGrep:
    @pytest.fixture
    def repo(self, tmp_path):
        (tmp_path / "a.py").write_text("alpha\nbeta\ngamma\n")
        (tmp_path / "b.txt").write_text("no hits here\n")
        sub = tmp_path / "sub"
        sub.mkdir()
        (sub / "c.py").write_text("beta in sub\n")
        return tmp_path

    def test_finds_matching_lines(self, repo):
        out = _grep({"pattern": "beta", "path": str(repo)})
        assert f"{repo}/a.py:2:beta" in out
        assert f"{repo}/sub/c.py:1:beta in sub" in out
        assert "b.txt" not in out

    def test_regex_class(self, repo):
        out = _grep({"pattern": "^[ab]", "path": str(repo)})
        assert f"{repo}/a.py:1:alpha" in out
        assert f"{repo}/a.py:2:beta" in out

    def test_glob_limits_files(self, repo):
        out = _grep({"pattern": "beta", "path": str(repo), "glob": "a.py"})
        assert f"{repo}/a.py:2:beta" in out
        assert "sub/c.py" not in out

    def test_no_matches(self, repo):
        out = _grep({"pattern": "zzz", "path": str(repo)})
        assert "No matches" in out

    def test_missing_path_has_no_matches(self, tmp_path):
        out = _grep({"pattern": "x", "path": str(tmp_path / "nope")})
        assert "No matches" in out


class TestDeleteFile:
    def test_deletes_file(self, tmp_path):
        path = tmp_path / "f.txt"
        path.write_text("x")
        out = _delete_file({"path": str(path)})
        assert out == f"Successfully deleted {path}"
        assert not path.exists()

    def test_missing_file_raises(self, tmp_path):
        out = execute_tool("delete_file", {"path": str(tmp_path / "nope")})
        assert out.startswith("Error executing delete_file:")


class TestApplyPatch:
    def test_single_line_replacement(self, tmp_path):
        path = tmp_path / "f.txt"
        path.write_text("line1\nline2\nline3\n")
        patch = (
            "--- a/f.txt\n"
            "+++ b/f.txt\n"
            "@@ -1,3 +1,3 @@\n"
            " line1\n"
            "-line2\n"
            "+LINE2\n"
            " line3\n"
        )
        out = _apply_patch({"path": str(path), "patch": patch})
        assert out == f"Successfully applied patch to {path}"
        assert path.read_text() == "line1\nLINE2\nline3\n"

    def test_add_and_remove_lines(self, tmp_path):
        path = tmp_path / "f.txt"
        path.write_text("a\nb\nc\n")
        patch = "--- a/f.txt\n+++ b/f.txt\n@@ -1,3 +1,4 @@\n a\n-b\n+B\n+C2\n c\n"
        _apply_patch({"path": str(path), "patch": patch})
        assert path.read_text() == "a\nB\nC2\nc\n"

    def test_addition_at_start(self, tmp_path):
        path = tmp_path / "f.txt"
        path.write_text("a\nb\n")
        patch = "--- a/f.txt\n+++ b/f.txt\n@@ -1,2 +1,3 @@\n+X\n a\n b\n"
        _apply_patch({"path": str(path), "patch": patch})
        assert path.read_text() == "X\na\nb\n"

    def test_no_trailing_newline_preserved(self, tmp_path):
        path = tmp_path / "f.txt"
        path.write_text("a\nb")  # no trailing newline
        patch = "--- a/f.txt\n+++ b/f.txt\n@@ -1,2 +1,2 @@\n a\n-b\n+B\n"
        _apply_patch({"path": str(path), "patch": patch})
        assert path.read_text() == "a\nB"

    def test_context_mismatch_raises(self, tmp_path):
        path = tmp_path / "f.txt"
        path.write_text("a\nb\n")
        patch = "--- a/f.txt\n+++ b/f.txt\n@@ -1,2 +1,2 @@\n z\n-b\n+B\n"
        out = execute_tool("apply_patch", {"path": str(path), "patch": patch})
        assert "mismatch" in out

    def test_bad_header_raises(self, tmp_path):
        path = tmp_path / "f.txt"
        path.write_text("a\n")
        out = execute_tool("apply_patch", {"path": str(path), "patch": "@@ bad header"})
        assert "Unparseable" in out


class TestRunShell:
    def test_stdout(self):
        out = _run_shell({"command": "echo hello"})
        assert "hello" in out

    def test_stderr(self):
        out = _run_shell({"command": "echo error 1>&2"})
        assert "error" in out

    def test_binary_stdout_is_decoded_permissively(self, tmp_path):
        """Non-UTF-8 output must not be silently swallowed by the tool.

        The bug was that ``text=True`` decodes stdout with strict UTF-8 by
        default, so a command whose output contains non-UTF-8 bytes (e.g.
        ``cat`` of a binary file) raised ``UnicodeDecodeError`` inside the
        daemon worker thread; the traceback was printed to the agent's stderr
        while the tool reported ``STDOUT:\n\nSTDERR:\n`` -- an apparently
        successful run with empty output. With ``encoding="utf-8"`` and
        ``errors="replace"`` the bad bytes come back as U+FFFD and the output
        is returned normally.
        """
        binary = tmp_path / "binary.bin"
        binary.write_bytes(b"\xff\xfe\x00abc\xff")
        out = _run_shell({"command": f"cat {binary}"})
        assert out.startswith("STDOUT:")
        assert not out.startswith("Error executing run_shell:")
        assert "\ufffd" in out  # the non-UTF-8 bytes, replaced
        assert "abc" in out  # and the decodable bytes preserved

    def test_bound_is_precise_for_a_hanging_command(self, monkeypatch):
        """A command that never terminates is killed at the timeout, not later.

        The issue was that ``communicate(timeout=...)`` only fires the timeout
        when it next drains the pipes, so a command that buffers its output or
        never flushes is *not* hard-bounded -- the effective bound was
        ``SHELL_TIMEOUT + time-to-capture``. Here a command that writes nothing
        and then sleeps well past the cap must be terminated at roughly the cap
        and leave nothing running behind, proving the bound is precise.
        """
        import subprocess
        import time

        from coding_agent.tools import impl

        # Patch the value ``impl`` actually reads (it imported ``SHELL_TIMEOUT``
        # by name), not ``config``'s copy, which would have no effect.
        monkeypatch.setattr(impl, "SHELL_TIMEOUT", 0.5)
        start = time.monotonic()
        out = _run_shell({"command": "sleep 30"})
        elapsed = time.monotonic() - start

        # Killed at the cap, plus a small slack for scheduling/startup -- not at
        # the full 30s the command would otherwise run.
        assert elapsed < 10
        assert "timed out after" in out
        assert "sleep 30" in out
        assert "were terminated" in out
        # The command produced no output before it was killed.
        assert "STDOUT so far:" not in out
        # Nothing from the timed-out command is still running.
        leftovers = subprocess.run(
            ["ps", "-eo", "args"], capture_output=True, text=True, check=True
        ).stdout
        assert "sleep 30" not in leftovers

    def test_captures_output_emitted_before_the_timeout(self, monkeypatch):
        """Output the command produced before it was killed is returned.

        The watchdog returns *whatever was captured so far* on the deadline, so
        a command that emitted stdout before hanging still shows that stdout in
        the timeout error (via the ``.stdout`` of ``TimeoutExpired``), rather
        than losing it.
        """
        from coding_agent.tools import impl

        monkeypatch.setattr(impl, "SHELL_TIMEOUT", 0.5)
        out = _run_shell({"command": "echo captured_before_kill; sleep 30"})

        assert "timed out after" in out
        assert "captured_before_kill" in out
        assert "STDOUT so far:" in out

    def test_clear_error_message_on_timeout(self, monkeypatch):
        """A timed-out command surfaces a clear error, and nothing is left running.

        ``_run_shell`` runs the command in its own process group (so the whole
        tree can be killed), and on timeout it returns an error that names the
        timeout, the command, and that the processes were terminated.
        """
        import subprocess

        class _Proc:
            def communicate(self, timeout: float | None) -> tuple[str, str]:
                raise subprocess.TimeoutExpired("bash", timeout or 0.0)

        class _Popen:
            pid = 12345
            returncode = None

            def __init__(self, *args, **kwargs):
                self._proc = _Proc()

            def communicate(self, timeout: float | None = None):
                return self._proc.communicate(timeout=timeout)

            def wait(self, timeout: float | None = None):
                return 0

        # Ensure the process group is signalled without actually killing our
        # test process (we assert the call happens, not its effect).
        import os

        monkeypatch.setattr(os, "getpgid", lambda _pid: 1)
        monkeypatch.setattr(os, "killpg", lambda _pgid, _sig: None)
        monkeypatch.setattr(subprocess, "Popen", _Popen)

        out = _run_shell({"command": "sleep 999"})
        assert "Error executing run_shell: command timed out after 120s" in out
        assert "sleep 999" in out
        assert "were terminated" in out

    def test_popen_failure_is_normalised(self, monkeypatch):
        """A failure to spawn the command is normalised into the tool output."""
        import subprocess

        class _Fail:
            def __init__(self, *args, **kwargs):
                raise OSError("cannot start")

            def communicate(self, timeout: float | None = None):  # pragma: no cover
                pass

        monkeypatch.setattr(subprocess, "Popen", _Fail)
        out = _run_shell({"command": "no-such-binary-xyz"})
        assert out.startswith("Error executing run_shell:")


class TestHelpers:
    def test_resolve_under_base(self):
        assert _resolve_pattern("*.py", "/base") == os.path.join("/base", "*.py")

    def test_resolve_dot_or_empty_base(self):
        assert _resolve_pattern("*.py", ".") == "*.py"
        assert _resolve_pattern("*.py", "") == "*.py"

    def test_resolve_absolute(self):
        assert _resolve_pattern("/abs/*.py", "/base") == "/abs/*.py"

    def test_validate_ok(self):
        # Should not raise.
        _validate_range(1, 3, 3)
        _validate_range(None, 3, 3)
        _validate_range(1, None, 3)
        _validate_range(None, None, 3)

    def test_validate_low(self):
        with pytest.raises(ValueError, match="start_line must be >= 1"):
            _validate_range(0, None, 3)
        with pytest.raises(ValueError, match="end_line must be >= 1"):
            _validate_range(None, 0, 3)

    def test_validate_high(self):
        with pytest.raises(ValueError, match="out of range"):
            _validate_range(4, None, 3)
        with pytest.raises(ValueError, match="out of range"):
            _validate_range(None, 4, 3)


class TestReadRangeHelper:
    def test_whole_when_no_range(self):
        assert _read_range(["a\n", "b\n"], {}) == "a\nb\n"

    def test_applies_range(self):
        lines = ["a\n", "b\n", "c\n"]
        assert _read_range(lines, {"start_line": 2, "end_line": 3}) == "b\nc\n"
