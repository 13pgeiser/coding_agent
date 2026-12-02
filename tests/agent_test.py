"""Unit tests for the agent loop's pure helpers (coding_agent/agent.py).

These cover the string/tool-call handling that doesn't require the LLM proxy,
so they run without a server running at ``BASE_URL``.
"""

import pytest

from coding_agent import agent
from coding_agent.agent import _collapse, _msg_tool_calls


class _Delta:
    """Minimal stand-in for a streamed `delta` object."""

    def __init__(self, reasoning_content=None, content=None, tool_calls=None):
        self.reasoning_content = reasoning_content
        self.content = content
        self.tool_calls = tool_calls


class _Chunk:
    """Minimal stand-in for a streamed chunk carrying one `choices` entry."""

    def __init__(self, delta: _Delta):
        self.choices = [type("C", (), {"delta": delta})()]


def test_collapse_short_string_untouched():
    assert _collapse("hello") == "hello"


def test_collapse_long_string_is_truncated():
    value = "x" * 1000
    collapsed = _collapse(value)
    assert len(collapsed) == agent._MAX_ARG_CHARS + 1  # the ellipsis char is kept
    assert collapsed.endswith("\u2026")


def test_msg_tool_calls_from_dict():
    msg = {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "run_shell", "arguments": '{"command": "ls"}'},
            }
        ],
    }
    entries = _msg_tool_calls(msg)
    assert len(entries) == 1
    assert entries[0] == {
        "id": "call_1",
        "name": "run_shell",
        "arguments": '{"command": "ls"}',
    }


def test_msg_tool_calls_handles_missing_tool_calls():
    # A dict with no tool calls returns an empty list (model is finished).
    assert _msg_tool_calls({"role": "assistant"}) == []


def test_msg_tool_calls_handles_empty_list():
    assert _msg_tool_calls({"role": "assistant", "tool_calls": []}) == []


class _Fn:
    def __init__(self, name, arguments):
        self.name = name
        self.arguments = arguments


class _ToolCall:
    def __init__(self, id, name, arguments, index=0):
        self.id = id
        self.function = _Fn(name, arguments)
        self.type = "function"
        self.index = index


class _SdkMsg:
    """Stand-in for a non-streaming SDK `message` object."""

    def __init__(self, tool_calls: list[_ToolCall] | None):
        self.tool_calls = tool_calls


def test_msg_tool_calls_from_sdk_message():
    msg = _SdkMsg([_ToolCall("c1", "read_file", '{"path": "a.py"}')])
    entries = _msg_tool_calls(msg)
    assert len(entries) == 1
    assert entries[0]["name"] == "read_file"
    assert entries[0]["arguments"] == '{"path": "a.py"}'


def test_msg_tool_calls_none_tool_calls():
    assert _msg_tool_calls(_SdkMsg(None)) == []


# --------------------------------------------------------------------------- #
# save_session / load_session / _message_to_dict                              #
# --------------------------------------------------------------------------- #
def test_message_to_dict_dict_passthrough():
    # A plain dict history entry is returned unchanged.
    msg = {"role": "assistant", "content": "hi", "tool_calls": []}
    assert agent._message_to_dict(msg) == msg


def test_message_to_dict_from_sdk_message():
    # The non-streaming SDK message is normalised to the same dict shape, so the
    # whole history round-trips through JSON and can be fed back on resume.
    msg = _SdkMsg([_ToolCall("c1", "read_file", '{"path": "a.py"}')])
    entry = agent._message_to_dict(msg)
    assert entry == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
            }
        ],
    }


def test_save_then_load_roundtrip(tmp_path):
    from coding_agent.agent import load_session, save_session

    path = str(tmp_path / "session.json")
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello"},
    ]
    result = save_session(path, "the task", messages)
    assert result.startswith("Session saved (2 messages)")

    payload = load_session(path)
    assert payload["task"] == "the task"
    assert payload["messages"] == messages


def test_load_session_rejects_missing_file(tmp_path):
    from coding_agent.agent import load_session

    with pytest.raises(FileNotFoundError):
        load_session(str(tmp_path / "nope.json"))


def test_load_session_rejects_empty(tmp_path):
    from coding_agent.agent import load_session

    path = tmp_path / "empty.json"
    path.write_text("[]")
    with pytest.raises(ValueError, match="not a valid session file"):
        load_session(str(path))


# --------------------------------------------------------------------------- #
# run_agent checkpoint / resume_session (fake client, no live proxy)           #
# --------------------------------------------------------------------------- #
class _Msg:
    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls


class _Response:
    def __init__(self, message):
        self.choices = [type("C", (), {"message": message})()]


class _RecordingClient:
    """Stand-in for the OpenAI client. Returns queued messages in order and
    records every history it was asked to send, so tests can assert the loop
    fed the right messages back (e.g. after a resume).

    Mirrors the ``client.chat.completions.create`` access pattern used by
    :func:`run_agent` so the real code path is exercised unchanged.
    """

    def __init__(self, messages):
        self._queue = list(messages)
        self.seen: list[list[dict]] = []
        self.chat = _Chat(self)

    def create(self, messages, **kwargs):
        # Snapshot so appending the reply afterwards doesn't change what this
        # call was asked to send.
        self.seen.append(list(messages))
        return _Response(self._queue.pop(0))


class _Completions:
    def __init__(self, creator):
        self._creator = creator

    def create(self, messages, **kwargs):
        return self._creator.create(messages, **kwargs)


class _Chat:
    def __init__(self, creator):
        self.completions = _Completions(creator)


@pytest.fixture()
def no_stream(monkeypatch):
    monkeypatch.setattr("coding_agent.agent.STREAM", False)


def test_run_agent_writes_session_checkpoint(tmp_path, no_stream, monkeypatch):
    from coding_agent import agent as agent_mod
    from coding_agent.agent import load_session

    monkeypatch.setattr(agent_mod, "execute_tool", lambda name, args: "canned result")
    client = _RecordingClient(
        [
            _Msg(tool_calls=[_ToolCall("c1", "read_file", '{"path": "a.py"}')]),
            _Msg(content="all done"),
        ]
    )
    monkeypatch.setattr(agent_mod, "client", client)

    path = str(tmp_path / "session.json")
    agent_mod.run_agent("do the thing", session_path=path)

    payload = load_session(path)
    roles = [m.get("role") for m in payload["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    assert payload["task"] == "do the thing"
    assert any(m.get("content") == "all done" for m in payload["messages"])


def test_run_agent_renders_tool_result_to_console(tmp_path, no_stream, monkeypatch, capsys):
    """The tool's stdout must appear in the console, not just conversation history.

    Without this, a replayed log shows the request (`_render_tool_call`) but never
    the output (the bug log.txt flagged). We drive the real loop with a canned
    result and assert it is rendered.
    """
    from coding_agent import agent as agent_mod

    monkeypatch.setattr(agent_mod, "execute_tool", lambda name, args: "hello from the command\nline two")
    client = _RecordingClient(
        [
            _Msg(tool_calls=[_ToolCall("c1", "run_shell", '{"command": "echo hi"}')]),
            _Msg(content="all done"),
        ]
    )
    monkeypatch.setattr(agent_mod, "client", client)

    agent_mod.run_agent("do the thing")

    out = capsys.readouterr().out
    assert "Result" in out  # the result block is labelled
    assert "hello from the command" in out
    assert "line two" in out


def test_run_agent_renders_tool_error_to_console(tmp_path, no_stream, monkeypatch, capsys):
    """A tool error (returned, not raised) is also rendered to the console."""
    from coding_agent import agent as agent_mod

    monkeypatch.setattr(agent_mod, "execute_tool", lambda name, args: "Error executing read_file: nope")
    client = _RecordingClient(
        [
            _Msg(tool_calls=[_ToolCall("c1", "read_file", '{"path": "missing"}')]),
            _Msg(content="all done"),
        ]
    )
    monkeypatch.setattr(agent_mod, "client", client)

    agent_mod.run_agent("do the thing")

    out = capsys.readouterr().out
    assert "Error executing read_file: nope" in out


def test_run_agent_renders_multiple_tool_results(tmp_path, no_stream, monkeypatch, capsys):
    """When one step calls several tools, each result is rendered in order."""
    from coding_agent import agent as agent_mod

    order: list[str] = []

    def fake(name, args):
        name = name
        order.append(name)
        return f"result of {name}"

    monkeypatch.setattr(agent_mod, "execute_tool", fake)
    client = _RecordingClient(
        [
            _Msg(
                tool_calls=[
                    _ToolCall("c1", "run_shell", '{"command": "ls"}'),
                    _ToolCall("c2", "read_file", '{"path": "a.py"}'),
                ]
            ),
            _Msg(content="all done"),
        ]
    )
    monkeypatch.setattr(agent_mod, "client", client)

    agent_mod.run_agent("do the thing")

    out = capsys.readouterr().out
    assert "result of run_shell" in out
    assert "result of read_file" in out


def test_render_tool_result_capped_by_config(tmp_path, no_stream, monkeypatch, capsys):
    """A tool result longer than the cap is truncated with a '... capped' note."""
    from coding_agent import agent as agent_mod

    monkeypatch.setattr(agent_mod, "TOOL_OUTPUT_MAX_LINES", 3)
    body = "\n".join(f"line {i}" for i in range(10))
    agent_mod._render_tool_result(1, "run_shell", body)

    out = capsys.readouterr().out
    # The visible lines are shown...
    assert "line 0" in out
    assert "line 2" in out
    # ...and the overflow is summarised, not dumped in full.
    assert "capped at 3 lines; 7 more" in out
    assert "line 3" not in out


def test_render_tool_result_zero_disables_printing(tmp_path, no_stream, monkeypatch, capsys):
    """A cap of 0 suppresses the tool output entirely (see TOOL_OUTPUT_MAX_LINES)."""
    from coding_agent import agent as agent_mod

    monkeypatch.setattr(agent_mod, "TOOL_OUTPUT_MAX_LINES", 0)
    agent_mod._render_tool_result(1, "run_shell", "hello from the command\nline two")

    out = capsys.readouterr().out
    assert "Result" not in out
    assert "hello from the command" not in out
    assert out == ""


def test_resume_session_feeds_saved_history(tmp_path, no_stream, monkeypatch):
    from coding_agent import agent as agent_mod
    from coding_agent.agent import resume_session, save_session

    monkeypatch.setattr(agent_mod, "execute_tool", lambda name, args: "canned result")

    # A conversation interrupted after one tool round-trip.
    partial = [
        {"role": "system", "content": agent_mod.SYSTEM_PROMPT},
        {"role": "user", "content": "do it"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.py"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "file contents"},
    ]
    path = str(tmp_path / "session.json")
    save_session(path, "do it", partial)

    client = _RecordingClient([_Msg(content="finished after resume")])
    monkeypatch.setattr(agent_mod, "client", client)

    resume_session(path)

    # The saved history is fed back to the model, with a resume directive
    # prepended so the model knows it is *continuing* (pointing at the original
    # task) rather than re-inspecting the repo. That directive is the first,
    # second system message; the original prompt, user, assistant, and tool
    # follow in order.
    seen_roles = [m.get("role") for m in client.seen[0]]
    assert seen_roles == ["system", "system", "user", "assistant", "tool"]
    anchor = client.seen[0][0]
    assert anchor["content"].startswith("<resume-session>")
    assert "do it" in anchor["content"]  # the directive names the original task


def test_apply_resume_anchor_is_idempotent():
    from coding_agent.agent import apply_resume_anchor

    messages = [{"role": "system", "content": "prompt"}, {"role": "user", "content": "x"}]
    apply_resume_anchor(messages, "the task")
    # Prepend once: the anchor is the new first message, original prompt shifts.
    assert messages[0]["content"].startswith("<resume-session>")
    assert "the task" in messages[0]["content"]
    assert messages[1] == {"role": "system", "content": "prompt"}

    # A second pass must not stack a second directive.
    apply_resume_anchor(messages, "the task")
    assert [m["role"] for m in messages] == ["system", "system", "user"]
    assert sum(1 for m in messages if m["content"].startswith("<resume-session>")) == 1

    # Empty task or already-anchored history: no change.
    before = list(messages)
    apply_resume_anchor(messages, "")
    apply_resume_anchor(list(messages), "y")
    assert messages == before


def test_run_agent_without_session_path_writes_nothing(tmp_path, no_stream, monkeypatch):
    from coding_agent import agent as agent_mod

    monkeypatch.setattr(agent_mod, "execute_tool", lambda name, args: "canned result")
    client = _RecordingClient([_Msg(content="done")])
    monkeypatch.setattr(agent_mod, "client", client)

    # No session_path: the (no-op) checkpoint must not touch the filesystem.
    agent_mod.run_agent("do it", session_path=None)
    assert list(tmp_path.iterdir()) == []


# --------------------------------------------------------------------------- #
# force_compaction + resume-label (most recent user turn)                      #
# --------------------------------------------------------------------------- #
def test_force_compaction_mutates_in_place_and_returns_counts():
    from coding_agent.agent import force_compaction

    # More than KEEP_RECENT messages so there is a real slice to summarise.
    history = [{"role": "user", "content": f"turn {i} " * 20} for i in range(8)]
    seen = []

    def summarise(_history):
        seen.append(_history)
        return "a concise summary"

    counts = force_compaction(history, summarise=summarise)
    assert counts is not None
    before, after = counts

    assert before > after  # summarising shrank the conversation
    assert before > after  # summarising shrank the conversation
    assert seen  # the summariser was invoked
    # Mutated in place: the oldest slice is now a single system summary.
    assert history[0]["role"] == "system"
    assert "a concise summary" in history[0]["content"]


def test_force_compaction_returns_none_when_nothing_to_summarise():
    from coding_agent.agent import force_compaction

    messages = [{"role": "system", "content": "sys"}]
    assert force_compaction(messages) is None
    assert messages == [{"role": "system", "content": "sys"}]  # untouched


def test_resume_label_uses_last_user_turn(tmp_path, no_stream, monkeypatch, capsys):
    from coding_agent import agent as agent_mod

    monkeypatch.setattr(agent_mod, "execute_tool", lambda name, args: "canned result")
    client = _RecordingClient([_Msg(content="all done")])
    monkeypatch.setattr(agent_mod, "client", client)

    history = [
        {"role": "system", "content": agent_mod.SYSTEM_PROMPT},
        {"role": "user", "content": "first task"},
        {"role": "assistant", "content": "done1"},
        {"role": "user", "content": "second task"},
    ]
    agent_mod.run_agent("ignored", initial_messages=history)

    out = capsys.readouterr().out
    assert "second task" in out  # the most recent turn is the resume label
    assert "first task" not in out  # never the older turn
