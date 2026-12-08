"""Tests for session resuming.

``coding_agent/session.py`` checkpoints the conversation state (task, current
step, full message history) to ``config.py:SESSION_FILE`` after every assistant
turn and tool result. **A checkpoint that exists means the earlier run went
wrong**, so the next start *replays* it: :func:`session.resume_state` turns the
saved turns back into the message history the model is handed -- every assistant
turn, tool call and tool result -- and the loop re-enters the saved step, so the
previous steps really are sent again and the context is back where it was. The
resume does not depend on the prompt typed at startup (the prompt typed at this
start is delivered to the model as its own user turn, never silently dropped),
and an unusable checkpoint is quarantined rather than fatal. A finished run
removes the file.

These tests stub the OpenAI client (as in ``test_agent.py``) and point the
session file at a per-test ``tmp_path`` file, so the suite still runs without a
proxy and never touches the repo's real ``session.json``.
"""

import json
import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from openai.types.chat import ChatCompletionMessageParam

from coding_agent import agent, config, proxy, session
from coding_agent.agent import SYSTEM_PROMPT, run_agent

# A plausible context window for the stubbed discovery in these tests.
_STUB_CONTEXT = 262144


@pytest.fixture(autouse=True)
def stub_discovery(monkeypatch):
    """Prevent the loop from talking to the proxy during session tests."""
    monkeypatch.setattr(proxy, "resolve_model", lambda model=None: "stub-model")
    monkeypatch.setattr(proxy, "resolve_max_context", lambda model=None: _STUB_CONTEXT)
    monkeypatch.setattr(proxy, "supports_reasoning", lambda model=None: False)


@pytest.fixture(autouse=True)
def isolated_log(tmp_path, monkeypatch):
    """Send the log to a per-test file.

    A resume logs the conversation it replayed (the evidence that the previous
    steps went back to the model), so the tests that assert on ``log.txt`` must
    not read the repository's real one.
    """
    path = tmp_path / "log.txt"
    monkeypatch.setattr(config, "LOG_FILE", str(path))
    agent.logger.setup_logging(str(path))
    return path


@pytest.fixture(autouse=True)
def fresh_session_file(session_file):
    """Start every test with no checkpoint in the way.

    The suite runs in one process, so a checkpoint a test *deliberately* leaves
    behind (a crash, a Ctrl-C) would otherwise be the state the next test finds
    at startup -- and a resume is now the default.
    """
    session.clear_session(str(session_file))
    return session_file


@pytest.fixture(autouse=True)
def keep_quarantined_checkpoints(session_file, monkeypatch):
    """Keep a quarantined checkpoint inside ``tmp_path``.

    An unusable checkpoint is *moved aside* rather than deleted (it is the
    evidence of what the earlier run did), so the moved-aside file is part of what
    these tests assert on -- and it must never land in the working tree.
    """
    monkeypatch.setattr(session.time, "time_ns", lambda: 0)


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


def test_step_of_accepts_the_shapes_a_file_can_hold():
    """A step number is read tolerantly -- a string, a float, absent or false."""
    assert session._step_of(3) == 3
    assert session._step_of("3") == 3
    assert session._step_of(3.0) == 3
    assert session._step_of(None) == 0
    assert session._step_of("") == 0
    assert session._step_of(-4) == 0  # a step is never negative
    with pytest.raises(ValueError):
        session._step_of("soon")


def test_unusable_step_is_quarantined(session_file):
    """A checkpoint whose step is not a number cannot be resumed from."""
    session.save_session(
        str(session_file),
        task="task",
        step=0,
        messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "t"},
        ],
    )
    state = session.load_session(str(session_file))
    assert state is not None  # the checkpoint written above is readable
    state["step"] = "someday"
    session_file.write_text(json.dumps(state))
    with pytest.raises(session.NoSession) as excinfo:
        session.resume_state(str(session_file), "task")
    assert "unusable step" in str(excinfo.value)
    assert not session_file.exists()


def test_move_aside_falls_back_to_removal(tmp_path, monkeypatch):
    """A checkpoint that cannot be moved is removed, so the agent can start."""

    def _boom(*args, **kwargs):
        raise OSError("read-only directory")

    monkeypatch.setattr(session.os, "replace", _boom)
    path = tmp_path / "session.json"
    path.write_text("{}")
    assert "removed instead" in session._move_aside(str(path))
    assert not path.exists()

    def _boom_remove(*args, **kwargs):
        raise OSError("no")

    monkeypatch.setattr(session.os, "remove", _boom_remove)
    path.write_text("{}")
    assert "left in place" in session._move_aside(str(path))
    assert path.exists()


def test_tool_call_shapes_are_normalised():
    """A tool call is read back into the shape the SDK expects (or dropped)."""
    nested = {"id": "c1", "function": {"name": "run_shell", "arguments": "{}"}}
    assert session._tool_call_of(nested) == {
        "type": "function",
        "id": "c1",
        "function": {"name": "run_shell", "arguments": "{}"},
    }
    # A proxy that flattens the call still gets replayed.
    flat = {"name": "run_shell", "arguments": "{}"}
    normalised = session._tool_call_of(flat)
    assert normalised is not None  # a named call is never dropped
    assert normalised["function"]["name"] == "run_shell"
    # A call with no name and no arguments carries nothing, so it is dropped --
    # and so is a list that ends up empty.
    assert session._tool_call_of({"id": "c1"}) is None
    assert session._tool_calls_of([{"id": "c1"}]) is None
    assert session._tool_calls_of(None) is None


def test_a_checkpoint_that_is_not_a_list_of_messages_is_quarantined(session_file):
    """A state whose ``messages`` is not a list cannot be resumed from."""
    session_file.write_text(json.dumps({"task": "t", "step": 0, "messages": "oops"}))
    with pytest.raises(session.NoSession) as excinfo:
        session.resume_state(str(session_file), "task")
    assert "is not a usable checkpoint" in str(excinfo.value)
    assert not session_file.exists()
    quarantined = [p for p in os.listdir(session_file.parent) if ".corrupt-" in p]
    assert len(quarantined) == 1  # set aside, not deleted


def test_a_state_that_is_not_an_object_is_not_a_session(tmp_path):
    """``load_session`` only accepts a JSON *object* with a message list."""
    path = tmp_path / "s.json"
    path.write_text("[1, 2, 3]")
    assert session.load_session(str(path)) is None
    path.write_text('{"task": "t", "step": 1}')  # no messages at all
    assert session.load_session(str(path)) is None


def test_a_message_that_is_not_a_chat_message_is_rejected(tmp_path):
    """A list entry that is not a message object makes the whole file unusable."""
    with pytest.raises(ValueError):
        session.replay_messages(
            [{"role": "system", "content": "sys"}, "not a message"], task="t"
        )
    # A message without a role is not a chat message either.
    with pytest.raises(ValueError):
        session.replay_messages([{"content": "no role"}], task="t")


def test_task_changed_reports_a_different_prompt():
    assert session.task_changed("a prompt", "another prompt")
    assert not session.task_changed("a prompt", "a prompt")
    assert not session.task_changed("a prompt", None)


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

    # The checkpoint holds *only* that incomplete turn, so there is no
    # conversation to resume from: it is set aside and the run starts fresh --
    # and the step it was on is requested again either way.
    seen = {}

    def _fake2(console, messages, reasoning_effort, model, step_no=None):
        seen["n"] = len(messages)
        seen["sent"] = json.loads(json.dumps(messages, default=str))
        return _message(tool_calls=[]), "", None

    monkeypatch.setattr(agent, "_run_completion", _fake2)
    run_agent("task")
    assert seen["n"] == 2
    assert [m["role"] for m in seen["sent"]] == ["system", "user"]
    # Nothing in the replayed history is a turn awaiting tool results.
    assert all(
        not m.get("tool_calls") for m in seen["sent"] if m["role"] == "assistant"
    )


def test_resume_replays_history_and_continues(session_file, capsys, monkeypatch):
    """At startup the saved session is replayed and the loop continues.

    The replayed history is handed back to the model *as the conversation*: every
    assistant turn and every tool result of the interrupted run is in the payload
    the next request sends, so the context is back in the state it was in when the
    run stopped (this is what "the steps are really passed again to the model"
    means in practice).
    """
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
        # A deep copy: the loop mutates the history in place, so this is the
        # payload as it was actually sent.
        seen["sent"] = json.loads(json.dumps(messages, default=str))
        return _message(tool_calls=[]), "", None

    monkeypatch.setattr(agent, "_run_completion", _fake2)
    exec_mock = MagicMock(return_value="ok")
    with patch.object(agent, "execute_tool", exec_mock):
        run_agent("task")

    out = capsys.readouterr().out
    assert "Resuming" in out
    # The replayed history: the fresh head plus the saved conversation -- the
    # assistant tool call and its tool result, i.e. the steps the interrupted run
    # took are all back and handed to the model again. The checkpoint's *own*
    # head is not replayed after it (that would be a second system prompt and a
    # second task; see ``session.replay_messages``).
    assert seen["n"] == 4
    assert [m["role"] for m in seen["sent"]] == [
        "system",
        "user",
        "assistant",
        "tool",
    ]
    assert seen["sent"][2]["tool_calls"][0]["function"]["name"] == "run_shell"
    assert seen["sent"][3]["content"] == "ok"
    exec_mock.assert_not_called()
    assert "Step 2" in out  # continues at step 2, not step 1
    assert not os.path.exists(session_file)  # finished run clears the file


def test_resume_replays_the_saved_reasoning_and_arguments(session_file, monkeypatch):
    """Reasoning and tool-call arguments survive the JSON round trip.

    A resume is only a resume if what the model did *before* the interruption is
    in the history verbatim -- not just the tool results, but the turns that
    asked for them (their arguments) -- so that is asserted here too.
    """
    saved: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {
            "role": "assistant",
            "content": "let me look",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": '{"path": "coding_agent/agent.py"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "the file contents"},
    ]
    session.save_session(str(session_file), task="task", step=1, messages=saved)

    seen: dict = {}

    def _fake(console, messages, reasoning_effort, model, step_no=None):
        seen["sent"] = json.loads(json.dumps(messages, default=str))
        return _message(tool_calls=[]), "", None

    monkeypatch.setattr(agent, "_run_completion", _fake)
    run_agent("task")

    turn = seen["sent"][2]
    assert turn["content"] == "let me look"
    assert turn["tool_calls"] == [
        {
            "id": "c1",
            "type": "function",
            "function": {
                "name": "read_file",
                "arguments": '{"path": "coding_agent/agent.py"}',
            },
        }
    ]
    assert seen["sent"][3]["content"] == "the file contents"
    # The checkpoint's own head is not replayed behind the fresh one.
    assert sum(1 for m in seen["sent"] if m["role"] == "system") == 1


def test_resume_ignores_the_current_prompt(session_file, capsys, monkeypatch):
    """A checkpoint is resumed whatever the prompt typed at this start.

    The saved conversation is what the model has to see, so a *different* prompt
    no longer discards the history (that used to throw away a whole interrupted
    run). The new prompt is appended to the replayed conversation as a user turn,
    so it reaches the model too instead of being silently ignored.
    """
    saved: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "a different task"},
        {
            "role": "assistant",
            "content": "looking",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "run_shell", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
    ]
    session.save_session(
        str(session_file), task="a different task", step=1, messages=saved
    )

    seen: dict = {}

    def _fake(console, messages, reasoning_effort, model, step_no=None):
        seen["n"] = len(messages)
        seen["sent"] = json.loads(json.dumps(messages, default=str))
        return _message(tool_calls=[]), "", None

    monkeypatch.setattr(agent, "_run_completion", _fake)
    run_agent("task")

    out = capsys.readouterr().out
    # Resumed (not discarded), and it says that the saved conversation is about
    # a different prompt rather than doing it silently.
    assert "Resuming" in out
    assert "different prompt" in out
    assert "a different task" not in out
    # The saved step is back: the fresh head, then the conversation the
    # checkpoint describes (its replayed turn and its tool result), with the new
    # prompt appended as a user turn *before* the trailing assistant/tool block so
    # nothing is orphaned. The checkpoint's own head is *dropped* -- replaying it
    # behind the fresh one sent the model two system prompts and two tasks.
    assert seen["n"] == 4
    assert [m["role"] for m in seen["sent"]] == [
        "system",
        "user",
        "assistant",
        "tool",
    ]
    assert seen["sent"][0]["content"] == SYSTEM_PROMPT
    assert seen["sent"][1]["content"] == "task"
    assert seen["sent"][2]["content"] == "looking"
    assert seen["sent"][3]["content"] == "ok"
    assert sum(1 for m in seen["sent"] if m["role"] == "system") == 1
    assert not os.path.exists(session_file)


def test_resume_drops_incomplete_tool_call_turn(session_file, monkeypatch):
    """A crash between an assistant tool-call turn and its result leaves a
    trailing assistant message with unanswered tool calls -- invalid to send.

    The replay never sends it: when that was the whole conversation there is
    nothing to resume from (the checkpoint is set aside and the run starts
    fresh), and when the turn sits *behind* answered ones it is simply dropped
    and the step requested again -- see
    ``test_crash_between_tool_calls_reverts_to_step_start``."""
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
        seen["sent"] = json.loads(json.dumps(messages, default=str))
        return _message(tool_calls=[]), "", None

    monkeypatch.setattr(agent, "_run_completion", _fake)
    run_agent("task")
    # A fresh history: the head only. The unanswered assistant turn is gone and
    # nothing invalid was sent.
    assert [m["role"] for m in seen["sent"]] == ["system", "user"]
    assert seen["sent"][0]["content"] == SYSTEM_PROMPT


def test_corrupt_session_file_starts_fresh(session_file, capsys, monkeypatch):
    """A corrupt checkpoint is set aside and the run starts fresh.

    Nothing is lost by the quarantine: the checkpoint is the evidence of what the
    earlier run did, so it is *moved* out of the working tree instead of deleted.
    """
    session_file.write_text("not json at all")
    _install_completion(monkeypatch, [(_message(tool_calls=[]), "")])
    run_agent("task")
    out = capsys.readouterr().out
    assert "No session to resume from" in out
    assert "corrupt" in out
    assert not os.path.exists(session_file)  # the path is free for the next run
    # The corrupt file itself was quarantined, not thrown away.
    quarantined = [p for p in os.listdir(session_file.parent) if ".corrupt-" in p]
    assert len(quarantined) == 1
    assert (session_file.parent / quarantined[0]).read_text() == "not json at all"


def test_checkpoint_without_saved_turns_starts_fresh(session_file, capsys, monkeypatch):
    """A checkpoint whose messages hold nothing replayable is set aside.

    An assistant turn whose tool calls have no answers cannot be sent, so it is
    dropped on replay -- and when that was *all* the checkpoint held, there is no
    conversation to resume: the run starts fresh instead of sending a head with a
    saved step number attached to it.
    """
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
    session.save_session(str(session_file), task="task", step=7, messages=messages)
    seen = {}

    def _fake(console, messages, reasoning_effort, model, step_no=None):
        seen["n"] = len(messages)
        return _message(tool_calls=[]), "", None

    monkeypatch.setattr(agent, "_run_completion", _fake)
    run_agent("task")
    out = capsys.readouterr().out
    # The saved step (8) is not honoured: a head with a step number is not a
    # conversation, so the run starts fresh and the checkpoint is set aside.
    assert "No session to resume from" in out
    assert "no conversation to resume" in out
    assert seen["n"] == 2  # a fresh history, not the (empty) replay
    assert not os.path.exists(session_file)


def test_malformed_checkpoint_is_quarantined(session_file, monkeypatch):
    """A checkpoint that is not a session state cannot break the next start."""
    session_file.write_text(json.dumps({"task": "task", "step": 1}))
    seen = {}

    def _fake(console, messages, reasoning_effort, model, step_no=None):
        seen["n"] = len(messages)
        return _message(tool_calls=[]), "", None

    monkeypatch.setattr(agent, "_run_completion", _fake)
    run_agent("task")  # must not raise
    assert seen["n"] == 2
    assert not os.path.exists(session_file)


def test_orphaned_tool_result_is_dropped_on_replay(session_file, monkeypatch):
    """A ``tool`` result with no assistant call to answer is not replayed.

    Such a history is rejected by an OpenAI-compatible proxy, and a rejection
    after the checkpoint was loaded would put the file straight back -- the same
    failure on every start. The replay drops the turn instead, so the run
    continues on a history the proxy will accept.
    """
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {"role": "tool", "tool_call_id": "nobody-asked", "content": "orphaned"},
        {
            "role": "assistant",
            "content": "looking",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "run_shell", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
    ]
    session.save_session(str(session_file), task="task", step=1, messages=messages)
    seen: dict = {}

    def _fake(console, messages, reasoning_effort, model, step_no=None):
        seen["sent"] = json.loads(json.dumps(messages, default=str))
        return _message(tool_calls=[]), "", None

    monkeypatch.setattr(agent, "_run_completion", _fake)
    run_agent("task")

    # The fresh head plus the turn whose result was answered; the checkpoint's own
    # head is dropped (it would be a second system prompt + task) and the orphaned
    # result is not in the history at all.
    assert [m["role"] for m in seen["sent"]] == [
        "system",
        "user",
        "assistant",
        "tool",
    ]
    assert seen["sent"][-1]["content"] == "ok"


# --------------------------------------------------------------------------- #
# The steps really are handed to the model again (the log is the proof).
# --------------------------------------------------------------------------- #
def test_a_crashed_run_is_resumed_end_to_end(
    session_file, capsys, isolated_log, monkeypatch
):
    """A real interrupted run is resumed through the stubbed SDK client.

    Everything else in this file stubs ``agent._run_completion``; this one drives
    two runs through ``agent.client`` -- the OpenAI call the real loop makes -- so
    the checkpoint a crash leaves behind, the conversation that checkpoint
    produces when it is replayed, and the step the resumed run re-enters are all
    verified end to end (no stub of the loop's own logic in between).
    """
    monkeypatch.setattr(
        proxy,
        "resolve_reasoning_effort",
        lambda model=None, preferred=None: None,
    )
    # The replay of a *real* run must not land in the repository's ``log.txt``.
    agent.logger.setup_logging(str(isolated_log))

    # Run 1: two tool steps, then a crash while the third is in flight.
    with (
        patch.object(agent, "client", _streaming_client(steps=2)),
        patch.object(agent, "execute_tool", MagicMock(return_value="ok")),
        pytest.raises(RuntimeError, match="simulated crash"),
    ):
        run_agent("do the thing", session_file=str(session_file))

    # Both steps completed, so the checkpoint holds them and says the run
    # stopped after step 2; the crash left the file behind.
    state = session.load_session(str(session_file))
    assert state is not None
    assert state["task"] == "do the thing"
    assert state["step"] == 2
    assert [m["role"] for m in state["messages"]] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
    ]

    # Run 2: the checkpoint is replayed to the model as the conversation it
    # continues, and the resumed run picks up at step 3.
    sent: list = []

    def _create(**kwargs):
        # A deep copy: the loop mutates the history in place, so this is the
        # payload exactly as it was sent.
        sent.append(json.loads(json.dumps(kwargs, default=str)))
        return iter([_chunk(content="All done.", finish_reason="stop")])

    monkeypatch.setattr(
        agent,
        "client",
        SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=_create))
        ),
    )
    with patch.object(agent, "execute_tool", MagicMock(return_value="ok")):
        run_agent("a completely different prompt", session_file=str(session_file))

    out = capsys.readouterr().out
    assert "Resuming" in out
    assert "Step 3" in out  # the saved step is re-entered, not step 1
    # The replayed conversation *is* the payload the resumed run's first request
    # carries: this run's head (system prompt + the prompt typed at this start),
    # then the saved turns verbatim -- the two assistant tool calls with their
    # arguments, and the tool results the first run executed. The checkpoint's own
    # head is dropped rather than replayed behind this one (two system prompts and
    # two tasks in one request is what that used to produce).
    assert len(sent) == 1
    payload = sent[0]["messages"]
    assert [m["role"] for m in payload] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
    ]
    assert payload[0]["content"] == SYSTEM_PROMPT
    assert payload[1]["content"] == "a completely different prompt"
    assert sum(1 for m in payload if m["role"] == "system") == 1
    for index, number in ((2, "1"), (4, "2")):
        calls = payload[index]["tool_calls"]
        assert [call["function"]["name"] for call in calls] == ["run_shell"]
        assert json.loads(calls[0]["function"]["arguments"]) == {
            "command": f"echo {number}"
        }
        # The result that belongs to the call above it (the replayed history
        # stays valid to send: nothing orphaned).
        assert payload[index + 1]["tool_call_id"] == calls[0]["id"]
    # The log records the replay turn by turn -- the evidence that the steps went
    # back to the model is there for a real run too, not just a stubbed one.
    text = isolated_log.read_text(encoding="utf-8")
    assert "session replay [2] assistant tool call: run_shell args=" in text
    assert "session replay: handing 6 message(s) back to the model" in text
    # The finished run clears the checkpoint, so the next start is fresh again.
    assert not os.path.exists(session_file)


# --------------------------------------------------------------------------- #
# The steps really are handed to the model again (the log is the proof).
# --------------------------------------------------------------------------- #
def test_resume_sends_the_saved_steps_to_the_model(
    session_file, isolated_log, monkeypatch
):
    """A resumed run's request carries the previous steps, and says so in the log.

    This is the verification the resume is *for*: the history sent to the proxy is
    the replayed conversation (the assertion above shows the payload), and
    ``log.txt`` records -- uncapped, like every other turn -- every replayed
    message and tool call, the size of the payload handed back, and the request
    that follows it, so a resume can be checked after the fact instead of taken on
    trust.
    """
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {
            "role": "assistant",
            "content": "let me read the file",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": '{"path": "coding_agent/agent.py"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c1",
            "content": "the whole file, verbatim",
        },
    ]
    session.save_session(str(session_file), task="task", step=1, messages=messages)
    _install_completion(monkeypatch, [(_message(tool_calls=[]), "")])
    with patch.object(agent, "execute_tool", MagicMock(return_value="ok")):
        run_agent("task")

    text = isolated_log.read_text(encoding="utf-8")
    # Indices 2 and 3: the fresh head occupies 0 and 1, and the checkpoint's own
    # head is dropped rather than replayed behind it.
    assert "session replay [2] assistant:" in text
    assert "let me read the file" in text
    assert "session replay [2] assistant tool call: read_file args=" in text
    assert "read_file args=" in text
    assert "session replay [3] tool:" in text
    assert "the whole file, verbatim" in text
    assert "session replay: handing 4 message(s) back to the model" in text
    # ... and the step that follows the replay is the one the replay left the
    # loop on (step 2, i.e. the checkpoint's step 1 plus one).
    assert "step 2: requesting completion" in text


def test_resume_logs_every_replayed_turn(session_file, isolated_log, monkeypatch):
    """Every replayed message is written to the log, so the resume is auditable.

    ``log.txt`` is the record that the previous steps really went back to the
    model: one line per replayed message, the tool calls with their full
    arguments, and the size of the payload handed over -- uncapped, exactly like
    the live turns of a normal run.
    """
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "the task"},
        {
            "role": "assistant",
            "content": "looking",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "run_shell", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
    ]
    session.save_session(str(session_file), task="the task", step=1, messages=messages)
    task = messages[1]["content"]
    _install_completion(monkeypatch, [(_message(tool_calls=[]), "")])
    with patch.object(agent, "execute_tool", MagicMock(return_value="ok")):
        run_agent(task)

    text = isolated_log.read_text(encoding="utf-8")
    assert "session replay: handing" in text
    # The replayed turns are all there (indices 2 and 3 -- the fresh head takes 0
    # and 1, and the checkpoint's own head is dropped) -- and the prompt typed at
    # this start was not appended, because the conversation already carries it.
    assert "session replay [2] assistant:" in text
    assert "session replay [3] tool:" in text
    assert "appended to the resumed conversation" not in text


def test_resume_reports_a_stale_head_is_rebuilt(session_file, monkeypatch):
    """The system prompt and the task come from this run, not from the file."""
    saved: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": "an old system prompt"},
        {"role": "user", "content": "an old task"},
        {
            "role": "assistant",
            "content": "looking",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "run_shell", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
    ]
    session.save_session(str(session_file), task="an old task", step=1, messages=saved)
    seen: dict = {}

    def _fake(console, messages, reasoning_effort, model, step_no=None):
        seen["sent"] = json.loads(json.dumps(messages, default=str))
        return _message(tool_calls=[]), "", None

    monkeypatch.setattr(agent, "_run_completion", _fake)
    run_agent("task")

    # The request starts with this run's head -- the system prompt the loop is
    # running on and the prompt typed at this start -- and the saved turns,
    # verbatim, follow it.
    # The stale head is *dropped*, not replayed after the fresh one: the fresh
    # head above already is a system prompt + task, so keeping the saved pair sent
    # the model two system prompts and two tasks on every resume (and ~1k tokens
    # of duplicate payload). This run's head is the only one in the request.
    assert seen["sent"][0]["content"] == SYSTEM_PROMPT
    assert seen["sent"][1]["content"] == "task"
    assert [m["role"] for m in seen["sent"]] == [
        "system",
        "user",
        "assistant",
        "tool",
    ]
    assert seen["sent"][2]["content"] == "looking"
    assert seen["sent"][3]["content"] == "ok"
    assert sum(1 for m in seen["sent"] if m["role"] == "system") == 1


def test_resume_false_forces_a_fresh_start(session_file, capsys, monkeypatch):
    """``resume=False`` never reads the checkpoint: the run starts fresh.

    (A run that *ends* removes its session file whatever it did -- that cleanup is
    unconditional -- so what this asserts is the history it sent: the saved
    conversation is not in it.)
    """
    saved: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "an old answer"},
    ]
    session.save_session(str(session_file), task="task", step=4, messages=saved)
    seen: dict = {}

    def _fake(console, messages, reasoning_effort, model, step_no=None):
        seen["sent"] = json.loads(json.dumps(messages, default=str))
        return _message(tool_calls=[]), "", None

    monkeypatch.setattr(agent, "_run_completion", _fake)
    run_agent("task", resume=False)
    assert [m["content"] for m in seen["sent"]] == [SYSTEM_PROMPT, "task"]
    assert "Resuming" not in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _chunk(content=None, tool_calls=None, finish_reason=None, usage=None):
    """One streamed chunk, shaped like the one the SDK yields."""
    delta = SimpleNamespace(
        content=content, tool_calls=tool_calls, model_extra=None, reasoning=None
    )
    return SimpleNamespace(
        usage=usage,
        choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)],
    )


def _streaming_client(*, steps: int):
    """A stub OpenAI client that answers ``steps`` tool steps, then crashes.

    Each of the first ``steps`` calls returns one streamed tool call followed by
    the end of that stream (a step with a single tool call, so the history stays
    simple to assert on); every later call raises, which is what an interrupted
    run leaves behind in the checkpoint.
    """
    calls = {"n": 0}

    def _create(**kwargs):
        calls["n"] += 1
        if calls["n"] > steps:
            raise RuntimeError("simulated crash")
        return iter(
            [
                _chunk(
                    tool_calls=[
                        SimpleNamespace(
                            index=0,
                            id=f"c{calls['n']}",
                            type="function",
                            function=SimpleNamespace(
                                name="run_shell",
                                arguments=json.dumps({"command": f"echo {calls['n']}"}),
                            ),
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                _chunk(finish_reason="stop"),
            ]
        )

    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_create))
    )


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
