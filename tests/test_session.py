"""Tests for session resuming.

``coding_agent/session.py`` checkpoints the conversation state (task, current
step, full message history) to ``config.py:SESSION_FILE`` after every
assistant turn and tool result; if the file exists at startup the loop
*replays* the saved conversation (it becomes the message history handed to the
model) and restarts at the saved step. A finished run removes the file. These
tests stub the OpenAI client (as in ``test_agent.py``) and point the session
file at a per-test ``tmp_path`` file, so the suite still runs without a proxy
and never touches the repo's real ``session.json``.
"""

import json
import os
from unittest.mock import MagicMock, patch

import pytest
from openai.types.chat import ChatCompletionMessageParam

from coding_agent import agent, proxy, session
from coding_agent.agent import run_agent

# A plausible context window for the stubbed discovery in these tests.
_STUB_CONTEXT = 262144


@pytest.fixture(autouse=True)
def stub_discovery(monkeypatch):
    """Prevent the loop from talking to the proxy during session tests."""
    monkeypatch.setattr(proxy, "resolve_model", lambda model=None: "stub-model")
    monkeypatch.setattr(proxy, "resolve_max_context", lambda model=None: _STUB_CONTEXT)
    monkeypatch.setattr(proxy, "supports_reasoning", lambda model=None: False)


@pytest.fixture
def session_file(tmp_path, monkeypatch):
    """Point ``agent.SESSION_FILE`` at a per-test session file."""
    path = tmp_path / "session.json"
    monkeypatch.setattr(agent, "SESSION_FILE", str(path))
    return path


# --------------------------------------------------------------------------- #
# coding_agent/session.py
# --------------------------------------------------------------------------- #
def test_save_load_roundtrip(tmp_path):
    path = str(tmp_path / "s.json")
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
    ]
    session.save_session(path, task="task", step=3, messages=messages)
    assert session.load_session(path) == {
        "task": "task",
        "step": 3,
        "messages": messages,
    }
    assert not os.path.exists(path + ".tmp")  # written atomically, no leftover


def test_load_missing_returns_none(tmp_path):
    assert session.load_session(str(tmp_path / "nope.json")) is None


def test_load_corrupt_returns_none(tmp_path):
    path = tmp_path / "c.json"
    path.write_text("{not json")
    assert session.load_session(str(path)) is None
    path.write_text(json.dumps({"task": "t"}))  # valid JSON, not a session
    assert session.load_session(str(path)) is None


def test_clear_missing_is_noop(tmp_path):
    session.clear_session(str(tmp_path / "nope.json"))  # must not raise


# --------------------------------------------------------------------------- #
# Checkpointing / resuming in the agent loop
# --------------------------------------------------------------------------- #
def test_successful_run_removes_session_file(session_file, monkeypatch):
    """A run that reaches its answer removes the checkpoint file."""
    _install_completion(
        monkeypatch,
        [
            (_message(tool_calls=[_tool_call("c1", "run_shell")]), ""),
            (_message(tool_calls=[]), ""),
        ],
    )
    with patch.object(agent, "execute_tool", MagicMock(return_value="ok")):
        run_agent("task")
    assert not os.path.exists(session_file)


def test_crash_leaves_session_file(session_file, monkeypatch):
    """An interrupted run leaves the checkpoint behind for the next start."""
    calls = {"n": 0}

    def _fake(console, messages, reasoning_effort, model, step_no=None):
        calls["n"] += 1
        if calls["n"] == 1:
            return _message(tool_calls=[_tool_call("c1", "run_shell")]), "", None
        raise RuntimeError("simulated crash")

    monkeypatch.setattr(agent, "_run_completion", _fake)
    with (
        patch.object(agent, "execute_tool", MagicMock(return_value="ok")),
        pytest.raises(RuntimeError),
    ):
        run_agent("task")

    state = session.load_session(str(session_file))
    assert state is not None
    assert state["task"] == "task"
    # Step 1 completed (its last tool result was appended) before the crash,
    # so resume continues at the step after it.
    assert state["step"] == 1
    assert [m["role"] for m in state["messages"]] == [
        "system",
        "user",
        "assistant",
        "tool",
    ]
    assert state["messages"][-1]["content"] == "ok"


def test_crash_between_tool_calls_reverts_to_step_start(session_file, monkeypatch):
    """A crash mid-step (after some but not all of the step's tool results)
    leaves the checkpoint taken at the step's assistant turn: replay drops
    that incomplete turn and re-runs the step, so the saved state is always a
    conversation that is valid to send (no unanswered tool calls).
    """
    calls = {"n": 0}

    def _fake(console, messages, reasoning_effort, model, step_no=None):
        calls["n"] += 1
        if calls["n"] == 1:
            return (
                _message(
                    tool_calls=[
                        _tool_call("c1", "run_shell"),
                        _tool_call("c2", "run_shell"),
                    ]
                ),
                "",
                None,
            )
        raise RuntimeError("simulated crash")

    monkeypatch.setattr(agent, "_run_completion", _fake)
    exec_mock = MagicMock(side_effect=["ok", RuntimeError("crash during tool 2")])
    with (
        patch.object(agent, "execute_tool", exec_mock),
        pytest.raises(RuntimeError),
    ):
        run_agent("task")

    state = session.load_session(str(session_file))
    assert state is not None
    assert state["step"] == 0  # the step never completed; resume re-enters it
    assert [m["role"] for m in state["messages"]] == [
        "system",
        "user",
        "assistant",
    ]  # the partial tool result was not checkpointed

    # Resuming drops the incomplete assistant turn and re-runs the step.
    seen = {}

    def _fake2(console, messages, reasoning_effort, model, step_no=None):
        seen["n"] = len(messages)
        return _message(tool_calls=[]), "", None

    monkeypatch.setattr(agent, "_run_completion", _fake2)
    run_agent("task")
    assert seen["n"] == 2


def test_resume_replays_history_and_continues(session_file, capsys, monkeypatch):
    """At startup the saved session is replayed and the loop continues."""
    # Run 1: one tool step, then a crash before the run finished.
    calls = {"n": 0}

    def _fake1(console, messages, reasoning_effort, model, step_no=None):
        calls["n"] += 1
        if calls["n"] == 1:
            return _message(tool_calls=[_tool_call("c1", "run_shell")]), "", None
        raise RuntimeError("simulated crash")

    monkeypatch.setattr(agent, "_run_completion", _fake1)
    with (
        patch.object(agent, "execute_tool", MagicMock(return_value="ok")),
        pytest.raises(RuntimeError),
    ):
        run_agent("task")

    # Run 2: the saved conversation is replayed to the model and the loop
    # picks up at the step after the crash -- step 1 is not re-executed.
    seen = {}

    def _fake2(console, messages, reasoning_effort, model, step_no=None):
        seen["n"] = len(messages)
        return _message(tool_calls=[]), "", None

    monkeypatch.setattr(agent, "_run_completion", _fake2)
    exec_mock = MagicMock(return_value="ok")
    with patch.object(agent, "execute_tool", exec_mock):
        run_agent("task")

    out = capsys.readouterr().out
    assert "Resuming session" in out
    # The replayed history: system + user + assistant tool call + tool result.
    assert seen["n"] == 4
    exec_mock.assert_not_called()
    assert "Step 2" in out  # continues at step 2, not step 1
    assert not os.path.exists(session_file)  # finished run clears the file


def test_resume_drops_incomplete_tool_call_turn(session_file, monkeypatch):
    """A crash between an assistant tool-call turn and its result leaves a
    trailing assistant message with unanswered tool calls -- invalid to send.
    The replay drops it so the step is re-run cleanly."""
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "run_shell", "arguments": "{}"},
                }
            ],
        },
    ]
    session.save_session(str(session_file), task="task", step=0, messages=messages)

    seen = {}

    def _fake(console, messages, reasoning_effort, model, step_no=None):
        seen["n"] = len(messages)
        return _message(tool_calls=[]), "", None

    monkeypatch.setattr(agent, "_run_completion", _fake)
    run_agent("task")
    assert seen["n"] == 2  # only system + user; the incomplete turn was dropped


def test_corrupt_session_file_starts_fresh(session_file, capsys, monkeypatch):
    """A corrupt checkpoint is discarded and the run starts fresh."""
    session_file.write_text("not json at all")
    _install_completion(monkeypatch, [(_message(tool_calls=[]), "")])
    run_agent("task")
    out = capsys.readouterr().out
    assert "corrupt" in out
    assert not os.path.exists(session_file)


def test_task_mismatch_starts_fresh(session_file, capsys, monkeypatch):
    """A checkpoint from a different task is discarded, not replayed."""
    saved: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "a different task"},
    ]
    session.save_session(
        str(session_file), task="a different task", step=0, messages=saved
    )
    seen = {}

    def _fake(console, messages, reasoning_effort, model, step_no=None):
        seen["n"] = len(messages)
        return _message(tool_calls=[]), "", None

    monkeypatch.setattr(agent, "_run_completion", _fake)
    run_agent("task")
    out = capsys.readouterr().out
    assert "different task" in out
    assert seen["n"] == 2  # fresh history, not the saved one
    assert not os.path.exists(session_file)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _message(tool_calls=None, content="All done."):
    """A normalised assistant message (as ``_run_completion`` returns it)."""
    return {"role": "assistant", "content": content, "tool_calls": tool_calls or []}


def _tool_call(call_id, name, arguments="{}"):
    """A normalised function tool call (as ``_run_completion`` returns it)."""
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _install_completion(monkeypatch, completions):
    """Patch ``agent._run_completion`` with the given completion list.

    Each entry is ``(message, reasoning)`` or ``(message, reasoning, usage)``;
    two-tuples gain ``usage=None``. The fake pops one completion per call and,
    once exhausted, keeps returning the last one -- so a terminating
    (tool-call-free) completion ends the loop.
    """
    sequence = [c if len(c) == 3 else (*c, None) for c in completions]

    def _fake(console, messages, reasoning_effort, model, step_no=None):
        return sequence.pop(0) if sequence else sequence[-1]

    monkeypatch.setattr(agent, "_run_completion", _fake)
