"""Dispatch-table and schema tests for the coding agent's tools.

These cover :func:`coding_agent.tools.impl.execute_tool` (the name->function
dispatch and its error normalisation) and the declarative tool ``schemas``. They
exercise the tool *code*, not the LLM loop, so they run without a proxy.

This is the pytest port of the repo's original hand-rolled ``test_tools.py``;
the implementation-level assertions live alongside the dispatch tests here, and
the deeper per-implementation cases live in ``test_impl.py``.
"""

import os

from coding_agent.tools import TOOL_FUNCTIONS, TOOLS, execute_tool

# The tools the agent exposes; kept in one place so the assertions below are
# the single source of truth for the expected tool set.
EXPECTED_TOOLS = {
    "apply_patch",
    "append_file",
    "delete_file",
    "edit_file",
    "glob",
    "grep",
    "list_dir",
    "multi_edit",
    "read_file",
    "run_shell",
    "write_file",
}


class TestExecuteToolDispatch:
    """``execute_tool`` name resolution and error normalisation."""

    def test_known_tool_succeeds(self, tmp_path):
        path = tmp_path / "hello.txt"
        out = execute_tool("write_file", {"path": str(path), "content": "hi"})
        assert "Successfully wrote" in out
        assert path.read_text() == "hi"

    def test_unknown_tool(self):
        assert (
            execute_tool("did_not_implement", {}) == "Unknown tool: did_not_implement"
        )

    def test_missing_file_is_normalized(self, tmp_path):
        out = execute_tool("read_file", {"path": tmp_path / "nope.txt"})
        assert out.startswith("Error executing read_file:")

    def test_edit_non_unique(self, tmp_path):
        path = tmp_path / "dup.txt"
        path.write_text("dup\ndup\n")
        out = execute_tool(
            "edit_file", {"path": str(path), "old_string": "dup", "new_string": "x"}
        )
        assert "unique" in out

    def test_edit_requires_new_string(self, tmp_path):
        path = tmp_path / "f.txt"
        path.write_text("a\n")
        out = execute_tool("edit_file", {"path": str(path), "old_string": "a"})
        assert "requires new_string" in out

    def test_glob_finds_files(self, tmp_path):
        (tmp_path / "keep.py").write_text("x")
        sub = tmp_path / "sub"
        sub.mkdir()
        (sub / "one.py").write_text("x")
        out = execute_tool("glob", {"pattern": "**/*.py", "path": str(tmp_path)})
        assert out.count(".py") == 2
        assert os.path.join("sub", "one.py") in out

    def test_list_dir_marks_kind(self, tmp_path):
        (tmp_path / "a_file.py").write_text("x")
        (tmp_path / "a_dir").mkdir()
        out = execute_tool("list_dir", {"path": str(tmp_path)})
        assert "file: a_file.py" in out
        assert "dir: a_dir" in out


def test_every_schema_has_required_shape():
    """Every schema is a function-calling ``ChatCompletionFunctionToolParam``."""
    assert TOOLS, "TOOLS must not be empty"
    for schema in TOOLS:
        assert schema["type"] == "function"
        fn = schema["function"]
        assert set(fn) >= {"name", "description", "parameters"}
        assert fn["name"] in EXPECTED_TOOLS
        params = fn["parameters"]
        assert params["type"] == "object"
        assert "properties" in params


def test_schema_names_match_dispatch_table():
    schema_names = {schema["function"]["name"] for schema in TOOLS}
    assert schema_names == set(TOOL_FUNCTIONS) == EXPECTED_TOOLS


def test_tool_names_in_schema_order():
    assert [schema["function"]["name"] for schema in TOOLS] == [
        "run_shell",
        "write_file",
        "read_file",
        "edit_file",
        "glob",
        "list_dir",
        "append_file",
        "multi_edit",
        "grep",
        "delete_file",
        "apply_patch",
    ]
