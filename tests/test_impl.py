"""Unit tests for the tool *implementations* in ``coding_agent/tools/impl.py``.

These exercise the individual tool functions (and their shared helpers)
directly, so the whole suite runs without a running LLM proxy.
"""

import os

import pytest

from coding_agent.tools.impl import (
    _edit_file,
    _glob,
    _list_dir,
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


class TestRunShell:
    def test_stdout(self):
        out = _run_shell({"command": "echo hello"})
        assert "hello" in out

    def test_stderr(self):
        out = _run_shell({"command": "echo error 1>&2"})
        assert "error" in out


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
