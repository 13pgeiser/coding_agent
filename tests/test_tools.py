"""Dispatch-table and schema tests for the coding agent's tools.

These cover :func:`coding_agent.tools.impl.execute_tool` (the name->function
dispatch and its error normalisation) and the declarative tool ``schemas``. They
exercise the tool *code*, not the LLM loop, so they run without a proxy.

This is the pytest port of the repo's original hand-rolled ``test_tools.py``;
the implementation-level assertions live alongside the dispatch tests here, and
the deeper per-implementation cases live in ``test_impl.py``.
"""

import os

from coding_agent.tokenizer import count_tokens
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


class TestOutputBudget:
    """``execute_tool`` bounds every result to ``OUTPUT_MARGIN`` tokens."""

    def test_output_over_budget_is_condensed(self, tmp_path, monkeypatch):
        """An over-budget result is condensed, not thrown away.

        Discarding it was the other half of the compaction bug: a conversation that
        had grown past the window could not be trimmed back into it (the protected
        recent turn alone was the overflow), so the run had to stop. Condensing
        keeps the conversation compactable *and* still tells the model what the
        output was and how to ask for more of it.
        """
        from coding_agent.tools import impl

        (tmp_path / "big.txt").write_text("word " * 2000)  # well over 100 tokens
        monkeypatch.setattr(impl, "OUTPUT_MARGIN", 100)
        out = execute_tool("read_file", {"path": str(tmp_path / "big.txt")})
        # The size is reported, and the output is bounded.
        assert "2,001 tokens" in out
        assert "condensed" in out
        assert count_tokens(out) <= 100
        # The model is told how to retry with a smaller, more targeted call.
        assert "smaller scope" in out

    def test_condensed_output_keeps_the_beginning_and_the_end(
        self, tmp_path, monkeypatch
    ):
        """The head (what ran) and the tail (what went wrong) both survive."""
        from coding_agent.tools import impl

        (tmp_path / "big.txt").write_text(
            "HEAD-MARKER\n" + "x" * 20_000 + "\nTAIL-MARKER"
        )
        monkeypatch.setattr(impl, "OUTPUT_MARGIN", 100)
        out = execute_tool("read_file", {"path": str(tmp_path / "big.txt")})
        assert "HEAD-MARKER" in out
        assert "TAIL-MARKER" in out

    def test_output_within_budget_passes_unchanged(self, tmp_path):
        (tmp_path / "small.txt").write_text("tiny")
        out = execute_tool("read_file", {"path": str(tmp_path / "small.txt")})
        assert out == "tiny"

    def test_error_result_is_never_discarded(self, tmp_path, monkeypatch):
        """Tool *errors* (not outputs) pass through even at a zero budget."""
        from coding_agent.tools import impl

        monkeypatch.setattr(impl, "OUTPUT_MARGIN", 0)
        out = execute_tool("read_file", {"path": str(tmp_path / "nope.txt")})
        assert out.startswith("Error executing read_file: [Errno 2]")

    def test_output_stays_bounded_when_counting_raises(self, tmp_path, monkeypatch):
        """A raising ``count_tokens`` degrades to a byte-budget slice, not a crash.

        The bound lives *inside* the step, so an exception from the tokenizer
        would take the whole run down; the fallback keeps the invariant that
        matters (the result is bounded) instead.
        """
        from coding_agent import compaction
        from coding_agent.tools import impl

        def boom(*_args, **_kwargs):
            raise ValueError(
                "Encountered text corresponding to disallowed special token"
            )

        monkeypatch.setattr(compaction, "count_tokens", boom)
        monkeypatch.setattr(impl, "OUTPUT_MARGIN", 100)
        (tmp_path / "big.txt").write_text("x" * 200_000)
        out = execute_tool("read_file", {"path": str(tmp_path / "big.txt")})
        # Bounded by the byte budget (100 tokens * ~4 bytes), with the note.
        assert len(out.encode("utf-8")) < 200_000
        assert "condensed" in out

    def test_output_starting_with_the_error_prefix_is_condensed(
        self, tmp_path, monkeypatch
    ):
        """An over-budget result that *starts with* the error prefix is bounded.

        The exemption from the bound is decided by provenance (did
        ``execute_tool`` build this failure string itself?), never by sniffing
        the result's prefix: a tool's output is untrusted text and may
        legitimately begin with ``"Error executing "`` -- e.g. a ``grep`` over
        the project's own source. Prefix-sniffing used to let one such line
        smuggle an arbitrarily large result past the bound.
        """
        from coding_agent.tools import impl

        (tmp_path / "big.txt").write_text(
            "Error executing run_shell: an ordinary output line\n" + "x" * 200_000
        )
        monkeypatch.setattr(impl, "OUTPUT_MARGIN", 100)
        out = execute_tool("read_file", {"path": str(tmp_path / "big.txt")})
        assert "condensed" in out
        assert count_tokens(out) <= 100

    def test_byte_budget_fallback_keeps_head_and_tail(self, monkeypatch):
        from coding_agent.compaction import condense_tool_output

        result = "HEAD-MARKER" + "x" * 200_000 + "TAIL-MARKER"

        def boom(*_args, **_kwargs):
            raise ValueError("counting is down")

        monkeypatch.setattr("coding_agent.compaction.count_tokens", boom)
        out = condense_tool_output("run_shell", result, 100)
        assert "HEAD-MARKER" in out
        assert "TAIL-MARKER" in out
        assert len(out.encode("utf-8")) <= 100 * 4 + 500  # budget + the note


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
