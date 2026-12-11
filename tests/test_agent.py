"""Unit tests for the tool-calling loop (``coding_agent/agent.py``).

The loop normally talks to a local LLM proxy; these tests stub the OpenAI
client so the loop can be exercised without a server running. ``proxy
.resolve_max_context`` / ``proxy.supports_reasoning`` are stubbed (autouse) so
the loop never lists the proxy's models during these tests, and
``_run_completion`` is stubbed (via ``monkeypatch``) so the loop never streams.
"""

import itertools
import json
import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx2 as httpx
import openai
import pytest
from rich.console import Console

from coding_agent import agent, compaction, config, proxy
from coding_agent.agent import SYSTEM_PROMPT, run_agent
from coding_agent.config import COMPACT_MARGIN as _COMPACT_MARGIN
from coding_agent.tokenizer import tokens_in_messages

# A plausible context window for the stubbed discovery in these tests.
_STUB_CONTEXT = 262144


@pytest.fixture(autouse=True)
def stub_discovery(monkeypatch):
    """Prevent the loop from listing the proxy's models during agent tests."""
    monkeypatch.setattr(proxy, "resolve_max_context", lambda model=None: _STUB_CONTEXT)
    monkeypatch.setattr(
        proxy, "resolve_reasoning_effort", lambda model=None, preferred=None: None
    )


@pytest.fixture(autouse=True)
def temp_session_file(monkeypatch, tmp_path):
    """Keep the run's checkpoint, log and handover out of the working tree.

    ``run_agent`` resumes from ``agent.SESSION_FILE`` when it exists, so a run
    that leaves one behind (a stubbed run that stops early) would otherwise be
    replayed by the *next* test -- and a stale checkpoint from an earlier run of
    the suite would change what these tests observe. The log goes to the same
    place because a resume now logs the conversation it replayed, and the
    handover (written next to the checkpoint when a run gets near its step cap)
    with it: every test here runs with the guard off (``STEP_WARN_FRACTION =
    None``) except the ones that turn it on, so nothing in this file depends on
    a handover existing.
    """
    session_path = str(tmp_path / "session.json")
    monkeypatch.setattr(agent, "SESSION_FILE", session_path)
    monkeypatch.setattr(config, "SESSION_FILE", session_path)
    log_path = str(tmp_path / "log.txt")
    monkeypatch.setattr(config, "LOG_FILE", log_path)
    agent.logger.setup_logging(log_path)
    # The guard is a *run-length* feature; these tests drive the loop itself.
    monkeypatch.setattr(agent, "STEP_WARN_FRACTION", None)


@pytest.fixture(autouse=True)
def reset_finish_reason(monkeypatch):
    """The loop reads ``agent.last_finish_reason`` after every completion; make
    sure stubbed completions (which never set it) start from a clean slate."""
    monkeypatch.setattr(agent, "last_finish_reason", None)


def test_system_prompt_nonempty():
    assert SYSTEM_PROMPT.strip()


@pytest.fixture
def session_path(monkeypatch, tmp_path):
    """The checkpoint path the autouse fixture points the run at."""
    return str(tmp_path / "session.json")


def test_finished_run_keeps_checkpoint_with_followups(session_path, monkeypatch):
    """A finished run with a ``followups`` slot keeps its checkpoint.

    The interactive follow-up loop replays the answered conversation, so the
    checkpoint must survive the run that produced the answer (see
    ``cli.py:_run_interactively``); the answer is still reported and the run
    still ends.
    """
    import os

    _install_completion(monkeypatch, [(_message(tool_calls=[]), "")])

    followups: list = []
    run_agent("task", followups=followups)
    assert followups == [""]
    assert os.path.exists(session_path)


def test_finished_run_removes_checkpoint_without_followups(session_path, monkeypatch):
    """A one-shot run (no ``followups``) still removes its checkpoint."""
    import os

    _install_completion(monkeypatch, [(_message(tool_calls=[]), "")])

    run_agent("task")
    assert not os.path.exists(session_path)


def _answered_conversation(path, *, task="original task", step=3):
    """Write a checkpoint of a *finished* conversation (answer + its turns).

    The shape a follow-up run finds: the conversation the previous run answered
    (system prompt, task, an assistant turn with a tool call and its result, and
    the final answer), checkpointed on the last step of that conversation.
    """
    from coding_agent import session

    messages: list = [
        {"role": "system", "content": "an old system prompt"},
        {"role": "user", "content": task},
        {
            "role": "assistant",
            "content": "working",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "run_shell", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        _message(tool_calls=[], content="All done."),
    ]
    session.save_session(path, task=task, step=step, messages=messages)


def test_followup_continues_the_answered_conversation(session_path, monkeypatch):
    """A follow-up run *continues* the kept conversation, it does not resume.

    The reported bug: after an answer the follow-up prompt reached the model as
    a *resume* of the answered conversation -- "Resuming ... the previous run
    did not finish ... continuing at step N" -- and the follow-up itself never
    reached the model as the task of that conversation (the request to commit
    did not happen). The continuation replays the answered turns, keeps the
    conversation's own prompt as its head, and appends the follow-up as the
    user turn the model is asked.
    """
    _answered_conversation(session_path)
    seen: dict = {}

    def _fake(console, messages, reasoning_effort, model, step_no=None):
        seen["sent"] = json.loads(json.dumps(messages, default=str))
        return _message(tool_calls=[], content="Committed."), "", None

    monkeypatch.setattr(agent, "_run_completion", _fake)
    followups: list = []
    run_agent("Please commit your changes!", followups=followups)

    assert followups == [""]
    sent = seen["sent"]
    # The conversation's own prompt is the head (not the follow-up, and not a
    # duplicate head from the checkpoint's saved turns).
    assert sent[1]["content"] == "original task"
    # The answered turns are replayed verbatim ...
    assert [m["role"] for m in sent] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "user",
    ]
    assert sent[2]["content"] == "working"
    assert sent[3]["content"] == "ok"
    # ... and the follow-up is the task appended *after* what the model did, so
    # it reaches the model as the thing to do now (the commit request).
    assert sent[-1]["role"] == "user"
    assert sent[-1]["content"] == "Please commit your changes!"


def test_followup_run_does_not_report_a_resume(session_path, capsys, monkeypatch):
    """A follow-up run says it is *continuing* -- never "Resuming".

    The resume wording belongs to a checkpoint left behind by a run that went
    wrong; a follow-up continues the conversation the previous run of this
    session answered, so the console must not tell the operator that the
    previous run did not finish.
    """
    _answered_conversation(session_path)
    _install_completion(monkeypatch, [(_message(tool_calls=[]), "")])

    run_agent("refine it", followups=[])
    out = capsys.readouterr().out
    assert "Resuming" not in out
    assert "did not finish" not in out
    assert "Continuing the conversation" in out


def test_followup_starts_fresh_without_a_checkpoint(session_path, capsys, monkeypatch):
    """A follow-up with no checkpoint to continue simply starts a fresh run.

    (The finished run keeps its checkpoint -- a follow-up slot is still open --
    so what this asserts is the *history*: the run starts from the bare head,
    with no saved turns replayed.)
    """
    _install_completion(monkeypatch, [(_message(tool_calls=[]), "")])

    seen: dict = {}

    def _fake(console, messages, reasoning_effort, model, step_no=None):
        seen["sent"] = json.loads(json.dumps(messages, default=str))
        return _message(tool_calls=[], content="Done."), "", None

    monkeypatch.setattr(agent, "_run_completion", _fake)
    run_agent("a fresh task", followups=[])
    out = capsys.readouterr().out
    assert "No answered conversation to continue" in out
    # A fresh head: the system prompt + this run's task, nothing replayed.
    assert [m["role"] for m in seen["sent"]] == ["system", "user"]
    assert seen["sent"][1]["content"] == "a fresh task"


def test_followup_continuation_starts_at_the_last_step(session_path, monkeypatch):
    """The continued run starts at the conversation's last step, not an
    interrupted-looking one: a run that resumes would re-enter step ``step``
    (the checkpoint's number) and re-run a step that already completed."""
    _answered_conversation(session_path, step=7)
    seen: dict = {}

    def _fake(console, messages, reasoning_effort, model, step_no=None):
        seen["step_no"] = step_no
        return _message(tool_calls=[], content="Done."), "", None

    monkeypatch.setattr(agent, "_run_completion", _fake)
    run_agent("follow-up", followups=[])
    # The loop re-enters the *saved* step (7) and the next step is 8: a resume
    # would say "continuing at step 8" after a "did not finish" story; a
    # continuation starts the conversation's own next step with no such story.
    assert seen["step_no"] == 8


def test_followup_does_not_deliver_a_handover(session_path, monkeypatch):
    """A follow-up never receives a handover: the notes belong to the run that
    lost its step, and a follow-up continues the answered conversation."""
    _answered_conversation(session_path)
    # A stale handover next to the checkpoint (left by a run that hit the cap).
    handover_path = os.path.join(os.path.dirname(session_path), "handover.md")
    with open(handover_path, "w", encoding="utf-8") as f:
        f.write("NOTES OF A LOST RUN")
    seen: dict = {}

    def _fake(console, messages, reasoning_effort, model, step_no=None):
        seen["sent"] = json.loads(json.dumps(messages, default=str))
        return _message(tool_calls=[], content="Done."), "", None

    monkeypatch.setattr(agent, "_run_completion", _fake)
    run_agent("follow-up", followups=[])
    assert "NOTES OF A LOST RUN" not in json.dumps(seen["sent"])


def test_reports_discovered_context_window(capsys, monkeypatch):
    """``run_agent`` reports the proxy's discovered context window once."""
    _install_completion(monkeypatch, [(_message(tool_calls=[]), "")])
    run_agent("task")
    out = capsys.readouterr().out
    assert "262144 tokens" in out


def test_reasoning_effort_when_supported(capsys, monkeypatch):
    """``reasoning_effort: <effort>`` is reported only when supported."""
    monkeypatch.setattr(
        proxy,
        "resolve_reasoning_effort",
        lambda model=None, preferred=None: "medium",
    )
    _install_completion(monkeypatch, [(_message(tool_calls=[]), "")])
    run_agent("task")
    out = capsys.readouterr().out
    assert "medium" in out


def test_empty_tool_call_list_returns_immediately(monkeypatch):
    exec_mock = MagicMock(return_value="ok")
    _install_completion(monkeypatch, [(_message(tool_calls=[]), "")])
    with patch.object(agent, "execute_tool", exec_mock):
        run_agent("task")
    exec_mock.assert_not_called()


def test_executes_every_requested_tool(monkeypatch):
    exec_mock = MagicMock(return_value="ok")
    message = _message(
        tool_calls=[
            _tool_call("c1", "run_shell"),
            _tool_call("c2", "write_file"),
        ]
    )
    _install_completion(monkeypatch, [(message, ""), (_message(tool_calls=[]), "")])
    with patch.object(agent, "execute_tool", exec_mock):
        run_agent("task")
    called = {c.args[0] for c in exec_mock.call_args_list}
    assert called == {"run_shell", "write_file"}


def test_ignores_non_function_tools(monkeypatch):
    exec_mock = MagicMock(return_value="ok")
    message = _message(tool_calls=[{"id": "call_custom", "type": "custom"}])
    _install_completion(monkeypatch, [(message, ""), (_message(tool_calls=[]), "")])
    with patch.object(agent, "execute_tool", exec_mock):
        run_agent("task")
    exec_mock.assert_not_called()


def test_runs_until_no_tool_call(monkeypatch):
    exec_mock = MagicMock(return_value="ok")
    messages = [
        _message(tool_calls=[_tool_call("c1", "run_shell")]),
        _message(tool_calls=[_tool_call("c2", "read_file")]),
        _message(tool_calls=[]),
    ]
    _install_completion(monkeypatch, [(m, "") for m in messages])
    with patch.object(agent, "execute_tool", exec_mock):
        run_agent("task")
    assert exec_mock.call_count == 2


def test_stops_after_max_steps(monkeypatch):
    exec_mock = MagicMock(return_value="ok")
    message = _message(tool_calls=[_tool_call("c1", "run_shell")])
    _install_completion(monkeypatch, [(message, "")] * 5)
    with patch.object(agent, "execute_tool", exec_mock):
        run_agent("task", max_steps=5)
    assert exec_mock.call_count == 5


def test_defaults_to_configured_max_steps(monkeypatch):
    """``run_agent`` caps at ``config.py:MAX_STEPS`` when none is given."""
    exec_mock = MagicMock(return_value="ok")
    message = _message(tool_calls=[_tool_call("c1", "run_shell")])
    _install_completion(monkeypatch, [(message, "")] * 10)
    with (
        patch.object(agent, "execute_tool", exec_mock),
        patch.object(agent, "MAX_STEPS", 3),
    ):
        run_agent("task")
    assert exec_mock.call_count == 3


def test_reasoning_is_displayed(capsys, monkeypatch):
    """``run_agent`` shows the model's reasoning live as it streams in.

    The real proxy surfaces reasoning fragments under
    ``delta.model_extra["reasoning_content"]`` (rather than the OpenAI
    ``delta.reasoning``), so this drives the streaming path directly and feeds
    a ``reasoning_content`` chunk.
    """

    def _chunk(delta, finish_reason=None):
        return SimpleNamespace(
            choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)]
        )

    chunks = [
        _chunk(SimpleNamespace(role="assistant", content=None)),
        _chunk(
            SimpleNamespace(
                content=None, model_extra={"reasoning_content": "let me think"}
            )
        ),
        _chunk(SimpleNamespace(content="All done."), finish_reason="stop"),
    ]
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kw: iter(chunks))
        )
    )
    monkeypatch.setattr(agent, "client", client)
    run_agent("task")
    out = capsys.readouterr().out
    assert "let me think" in out


def test_tool_output_capped_in_console(capsys, monkeypatch):
    """Only the first ``TOOL_OUTPUT_MAX_LINES`` of a tool result are printed."""
    long_result = "\n".join(f"line{i}" for i in range(1, 61))  # 60 lines
    message = _message(tool_calls=[_tool_call("c1", "run_shell")])
    _install_completion(monkeypatch, [(message, ""), (_message(tool_calls=[]), "")])
    with (
        patch.object(agent, "execute_tool", MagicMock(return_value=long_result)),
        patch.object(agent, "TOOL_OUTPUT_MAX_LINES", 50),
    ):
        run_agent("task")
    out = capsys.readouterr().out
    assert "... (10 more lines hidden)" in out


def test_truncate_lines_keeps_short_text():
    assert agent._truncate_lines("a\nb\nc", 10) == "a\nb\nc"


def test_truncate_lines_hides_remainder():
    text = "\n".join(f"line{i}" for i in range(1, 6))  # 5 lines
    out = agent._truncate_lines(text, 2)
    assert out == "line1\nline2\n... (3 more lines hidden)"


def test_empty_turn_retries_then_falls_back_to_reasoning(capsys, monkeypatch):
    """A turn with reasoning but no content is not a final answer.

    The loop retries an empty turn (reasoning with no content -- e.g. a proxy
    that streams reasoning then finishes with empty content, dropping the final
    content chunk). After ``MAX_EMPTY_TURNS`` it gives up and shows the
    reasoning it produced as the answer rather than printing an empty box.
    """
    _install_completion(
        monkeypatch,
        [
            (_message(content=None), "first reasoning"),
            (_message(content=None), "second reasoning"),
        ],
    )
    run_agent("task")
    out = capsys.readouterr().out
    # The fallback answer shows the reasoning it produced, not an empty box.
    assert "second reasoning" in out


def test_empty_turn_recovery_on_retry(capsys, monkeypatch):
    """An empty turn followed by a content turn recovers on the retry."""
    _install_completion(
        monkeypatch,
        [
            (_message(content=None), "reasoning"),
            (_message(content="Recovered answer"), ""),
        ],
    )
    run_agent("task")
    out = capsys.readouterr().out
    assert "Recovered answer" in out


# Graceful Ctrl-C (in-loop abort)
# --------------------------------------------------------------------------- #
def test_ctrl_c_aborts_gracefully_and_rewrites_checkpoint(
    tmp_path, monkeypatch, capsys
):
    """A Ctrl-C during a tool call is caught in the loop, logged, and checkpointed.

    The interrupt lands after the assistant turn was appended but before any
    tool result; the checkpoint is (re)written for exactly that state (the
    trailing assistant turn stays -- replay drops it and re-runs the step) and
    is left in place so the next start is a resume. The interrupt is re-raised,
    so the process still exits with ``KeyboardInterrupt``.
    """
    message = _message(tool_calls=[_tool_call("c1", "run_shell")])
    _install_completion(monkeypatch, [(message, "")])
    session_file = str(tmp_path / "session.json")
    with (
        patch.object(agent, "execute_tool", MagicMock(side_effect=KeyboardInterrupt())),
        pytest.raises(KeyboardInterrupt),
    ):
        run_agent("task", session_file=session_file)

    assert "Aborted" in capsys.readouterr().out
    assert os.path.exists(session_file)
    with open(session_file, encoding="utf-8") as f:
        state = json.load(f)
    assert state["task"] == "task"
    assert state["step"] == 0
    assert state["messages"][-1]["role"] == "assistant"
    assert state["messages"][-1]["tool_calls"]


def test_ctrl_c_between_tool_calls_trims_partial_step(tmp_path, monkeypatch):
    """A Ctrl-C between two tool calls trims the partial step from the checkpoint.

    The first of two tool calls was answered and its result appended when the
    interrupt landed; that state (an assistant turn with some calls answered
    and others not) is invalid to send, so the checkpoint drops the step
    entirely and the resume re-runs it from the assistant turn.
    """
    message = _message(
        tool_calls=[_tool_call("c1", "run_shell"), _tool_call("c2", "read_file")]
    )
    _install_completion(monkeypatch, [(message, "")])
    session_file = str(tmp_path / "session.json")
    with (
        patch.object(
            agent, "execute_tool", MagicMock(side_effect=["ok", KeyboardInterrupt()])
        ),
        pytest.raises(KeyboardInterrupt),
    ):
        run_agent("task", session_file=session_file)

    with open(session_file, encoding="utf-8") as f:
        state = json.load(f)
    assert state["step"] == 0
    # Trimmed back to just before the assistant turn: system + task only.
    assert [m["role"] for m in state["messages"]] == ["system", "user"]


def test_ctrl_c_after_completed_step_resumes_at_next_step(tmp_path, monkeypatch):
    """A Ctrl-C right after a step's last tool result checkpoints the next step.

    Step 0 completed (its last -- only -- tool result appended and checkpointed)
    before the interrupt landed during the next completion request; the
    checkpoint therefore resumes at step 1 with the step-complete conversation.
    """
    step0 = _message(tool_calls=[_tool_call("c1", "run_shell")])
    calls = {"n": 0}

    def _fake(_messages, reasoning_effort, console=None, model=None, step_no=None):
        calls["n"] += 1
        if calls["n"] == 1:
            return step0, "", None
        raise KeyboardInterrupt

    session_file = str(tmp_path / "session.json")
    with (
        patch.object(agent, "_run_completion", _fake),
        patch.object(agent, "execute_tool", MagicMock(return_value="ok")),
        pytest.raises(KeyboardInterrupt),
    ):
        run_agent("task", session_file=session_file)

    with open(session_file, encoding="utf-8") as f:
        state = json.load(f)
    assert state["step"] == 1
    assert [m["role"] for m in state["messages"]] == [
        "system",
        "user",
        "assistant",
        "tool",
    ]


def test_ctrl_c_at_discovery_checkpoints_start_step(tmp_path, monkeypatch):
    """A Ctrl-C before any step ran (e.g. during proxy discovery) still
    checkpoints, so the next run resumes at step 1."""
    calls = {"n": 0}

    def _fake(_messages, reasoning_effort, console=None, model=None, step_no=None):
        calls["n"] += 1
        raise KeyboardInterrupt

    session_file = str(tmp_path / "session.json")
    with (
        patch.object(agent, "_run_completion", _fake),
        pytest.raises(KeyboardInterrupt),
    ):
        run_agent("task", session_file=session_file)

    with open(session_file, encoding="utf-8") as f:
        state = json.load(f)
    assert state["step"] == 0
    assert [m["role"] for m in state["messages"]] == ["system", "user"]


# Per-step context display (panel footer)
# --------------------------------------------------------------------------- #
def test_context_line_uses_proxy_usage(capsys, monkeypatch):
    """The per-step context footer shows the proxy-reported usage (prompt tokens)."""
    exec_mock = MagicMock(return_value="ok")
    usage = SimpleNamespace(prompt_tokens=1234, completion_tokens=1, total_tokens=1235)
    message = _message(tool_calls=[_tool_call("c1", "run_shell")])
    _install_completion(
        monkeypatch, [(message, "", usage), (_message(tool_calls=[]), "", usage)]
    )
    # Make the local count deterministic: added-this-step = current - sent = 0,
    # so the displayed size is exactly usage.prompt_tokens.
    monkeypatch.setattr(
        agent, "tokens_in_messages", lambda messages, encoding_name=None: 0
    )
    with patch.object(agent, "execute_tool", exec_mock):
        run_agent("task")
    out = capsys.readouterr().out
    assert "1,234 / 262,144 tokens (0.5%)" in out


def test_context_line_falls_back_to_local_counting(capsys, monkeypatch):
    """With no proxy-reported usage, the per-step footer uses the local count."""
    exec_mock = MagicMock(return_value="ok")
    message = _message(tool_calls=[_tool_call("c1", "run_shell")])
    _install_completion(monkeypatch, [(message, ""), (_message(tool_calls=[]), "")])
    monkeypatch.setattr(
        agent, "tokens_in_messages", lambda messages, encoding_name=None: 500
    )
    with patch.object(agent, "execute_tool", exec_mock):
        run_agent("task")
    out = capsys.readouterr().out
    assert "500 / 262,144 tokens (0.2%)" in out


def test_context_line_printed_on_final_answer_step(capsys, monkeypatch):
    """The final (tool-call-free) answer step also reports the context size."""
    _install_completion(monkeypatch, [(_message(tool_calls=[]), "", None)])
    monkeypatch.setattr(
        agent, "tokens_in_messages", lambda messages, encoding_name=None: 777
    )
    run_agent("task")
    out = capsys.readouterr().out
    assert "777 / 262,144 tokens" in out


def test_context_line_is_panel_footer(capsys, monkeypatch):
    """The per-step context usage is shown inside the box, in the panel footer.

    The usage line sits on the panel's bottom border (the ``╰`` line, to the
    left), not on a separate line after the box.
    """
    exec_mock = MagicMock(return_value="ok")
    message = _message(tool_calls=[_tool_call("c1", "run_shell")])
    _install_completion(monkeypatch, [(message, ""), (_message(tool_calls=[]), "")])
    monkeypatch.setattr(
        agent, "tokens_in_messages", lambda messages, encoding_name=None: 500
    )
    with patch.object(agent, "execute_tool", exec_mock):
        run_agent("task")
    out = capsys.readouterr().out
    footer_lines = [line for line in out.splitlines() if line.startswith("\u2570")]
    assert footer_lines, "expected panel footer border lines"
    assert any("500 / 262,144 tokens (0.2%)" in line for line in footer_lines)
    assert all(
        "500 / 262,144 tokens (0.2%)" not in line
        for line in out.splitlines()
        if line.startswith("│")
    )


def test_run_completion_requests_stream_usage(monkeypatch):
    """``_run_completion`` asks the proxy to report usage via stream_options."""

    def _chunk(delta, finish_reason=None):
        return SimpleNamespace(
            choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)]
        )

    chunks = [_chunk(SimpleNamespace(content="All done."), finish_reason="stop")]
    captured: dict = {}

    def create(**kw):
        captured.update(kw)
        return iter(chunks)

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    monkeypatch.setattr(agent, "client", client)
    monkeypatch.setattr(agent, "_STREAM_USAGE_ENABLED", True)
    agent._run_completion(
        messages=[], reasoning_effort=None, console=Console(), model="m"
    )
    assert captured["stream_options"] == {"include_usage": True}


def test_run_completion_omits_stream_options_when_disabled(monkeypatch):
    """Once disabled, later requests never send stream_options again."""

    def _chunk(delta, finish_reason=None):
        return SimpleNamespace(
            choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)]
        )

    chunks = [_chunk(SimpleNamespace(content="All done."), finish_reason="stop")]
    captured: dict = {}

    def create(**kw):
        captured.update(kw)
        return iter(chunks)

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    monkeypatch.setattr(agent, "client", client)
    monkeypatch.setattr(agent, "_STREAM_USAGE_ENABLED", False)
    agent._run_completion(
        messages=[], reasoning_effort=None, console=Console(), model="m"
    )
    assert "stream_options" not in captured


def test_run_completion_falls_back_when_proxy_rejects_stream_options(
    monkeypatch, capsys
):
    """A proxy that rejects stream_options gets one retry without it.

    The request is retried once without the parameter, the fallback is noted
    on the console, and the flag is disabled so later steps count locally.
    """
    import httpx2
    from openai import APIError

    def _chunk(delta, finish_reason=None):
        return SimpleNamespace(
            choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)]
        )

    chunks = [_chunk(SimpleNamespace(content="ok"), finish_reason="stop")]
    calls = []

    def create(**kw):
        calls.append(kw)
        if len(calls) == 1:
            assert "stream_options" in kw
            raise APIError(
                message="Unknown parameter: stream_options",
                request=httpx2.Request("POST", "http://localhost:9931/v1"),
                body=None,
            )
        assert "stream_options" not in kw
        return iter(chunks)

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    monkeypatch.setattr(agent, "client", client)
    monkeypatch.setattr(agent, "_STREAM_USAGE_ENABLED", True)
    _message, _reasoning, usage = agent._run_completion(
        messages=[], reasoning_effort=None, console=Console(), model="m"
    )
    assert len(calls) == 2
    assert usage is None
    assert agent._STREAM_USAGE_ENABLED is False
    assert "falling back" in capsys.readouterr().out


def _fake_live_factory(monkeypatch):
    """Replace ``agent.Live`` with a recorder and return its instance list."""
    instances: list = []

    class _FakeLive:
        def __init__(self, renderable, console=None, **kwargs):
            self.renderable = renderable
            self.started = False
            self.stopped = False
            instances.append(self)

        def start(self):
            self.started = True

        def stop(self):
            self.stopped = True

        def update(self, renderable, refresh=False):
            self.renderable = renderable

    monkeypatch.setattr(agent, "Live", _FakeLive)
    return instances


def test_step_spinner_renders_label_and_elapsed_time():
    """``_StepSpinner`` shows its label and a live elapsed-time readout."""
    spinner = agent._StepSpinner("Step 3 · waiting for the model")
    rendered = str(spinner.__rich__())
    assert "Step 3" in rendered
    assert "waiting for the model" in rendered
    assert "s" in rendered  # the elapsed-time readout (e.g. "0.0s")


def test_run_completion_shows_spinner_while_waiting(monkeypatch):
    """``_run_completion`` shows a wait spinner on a terminal console until
    the stream ends (and skips it on a non-terminal console)."""

    def _chunk(delta, finish_reason=None):
        return SimpleNamespace(
            choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)]
        )

    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kw: iter([_chunk(SimpleNamespace(content="ok"))])
            )
        )
    )
    monkeypatch.setattr(agent, "client", client)

    # Terminal console: the spinner is started before the stream and stopped
    # when it ends.
    instances = _fake_live_factory(monkeypatch)
    agent._run_completion(
        console=Console(force_terminal=True),
        messages=[],
        reasoning_effort=None,
        model="m",
        step_no=2,
    )
    assert len(instances) == 1
    spinner = instances[0]
    assert spinner.started and spinner.stopped
    assert isinstance(spinner.renderable, agent._StepSpinner)
    assert "Step 2" in str(spinner.renderable.__rich__())

    # Non-terminal console: no spinner at all, so captured output is unchanged.
    instances.clear()
    agent._run_completion(
        console=Console(),
        messages=[],
        reasoning_effort=None,
        model="m",
        step_no=2,
    )
    assert instances == []


def test_run_completion_hands_spinner_over_to_thinking_panel(monkeypatch):
    """When reasoning starts streaming, the wait spinner is stopped and the
    live Thinking panel takes over."""

    def _chunk(delta, finish_reason=None):
        return SimpleNamespace(
            choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)]
        )

    chunks = [
        _chunk(SimpleNamespace(reasoning="let me ", content=None)),
        _chunk(SimpleNamespace(reasoning="think", content="ok"), finish_reason="stop"),
    ]
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kw: iter(chunks))
        )
    )
    monkeypatch.setattr(agent, "client", client)

    instances = _fake_live_factory(monkeypatch)
    _message, reasoning, _usage = agent._run_completion(
        console=Console(force_terminal=True),
        messages=[],
        reasoning_effort=None,
        model="m",
        step_no=1,
    )
    # Two displays: the wait spinner, then the live Thinking panel.
    assert len(instances) == 2
    spinner, thinking = instances
    assert isinstance(spinner.renderable, agent._StepSpinner)
    assert spinner.started and spinner.stopped
    assert thinking.started and thinking.stopped
    assert reasoning == "let me think"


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


def _status_error(status: int, message: str) -> openai.APIStatusError:
    """A real SDK status error carrying ``message`` (for rejection tests)."""
    request = httpx.Request("POST", "http://localhost:9931/v1/chat/completions")
    response = httpx.Response(
        status, request=request, headers={"x-should-retry": "false"}
    )
    return openai.APIStatusError(message, response=response, body=None)


def _install_completion(monkeypatch, completions, on_completion=None):
    """Patch ``agent._run_completion`` with the given completion list.

    Each entry is ``(message, reasoning)`` or ``(message, reasoning, usage)``;
    two-tuples gain ``usage=None`` (i.e. "the proxy reported no usage", so the
    loop counts tokens locally). The fake pops one completion per call and, once
    exhausted, keeps returning the last one -- so a terminating (tool-call-free)
    completion ends the loop. ``run_agent`` is driven by the caller.

    ``on_completion`` (optional) is called with the ``(messages,
    reasoning_effort)`` of every call, so a test can observe what the loop
    actually sends (and flip the drop flag a real ``_run_completion`` would set).
    """
    sequence = [c if len(c) == 3 else (*c, None) for c in completions]

    def _fake(*args, **kwargs):
        # ``run_agent`` calls ``_run_completion(console, messages, effort, ...)``
        # positionally while other callers use keywords, so pick the arguments
        # out by kind: the history is the only list, and the effort is the only
        # remaining positional (or keyword) string.
        messages = next(
            a for a in (*args, *kwargs.values()) if isinstance(a, list) and a
        )
        effort = kwargs.get("reasoning_effort")
        if effort is None:
            strings = [
                a
                for a in args
                if isinstance(a, (str, type(None))) and not isinstance(a, Console)
            ]
            effort = strings[0] if strings else None
        if on_completion is not None:
            on_completion(messages, effort)
        return sequence.pop(0) if sequence else sequence[-1]

    monkeypatch.setattr(agent, "_run_completion", _fake)


def test_run_completion_streams_and_accumulates(monkeypatch):
    """``_run_completion`` streams chunks and accumulates content/reasoning/tools."""

    def _chunk(delta, finish_reason=None):
        return SimpleNamespace(
            choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)]
        )

    def _tool(index, call_id=None, name=None, arguments=None):
        kwargs = {"index": index}
        if call_id is not None:
            kwargs["id"] = call_id
        if name is not None:
            kwargs["function"] = SimpleNamespace(name=name)
        elif arguments is not None:
            kwargs["function"] = SimpleNamespace(arguments=arguments)
        return SimpleNamespace(**kwargs)

    chunks = [
        _chunk(SimpleNamespace(reasoning="let me ", content=None)),
        _chunk(SimpleNamespace(reasoning="think", content=None)),
        _chunk(
            SimpleNamespace(
                content="running",
                tool_calls=[_tool(0, call_id="call_1", name="run_shel")],
            )
        ),
        _chunk(
            SimpleNamespace(
                content=" lsd",
                tool_calls=[_tool(0, arguments='{"command": "ls"}')],
            )
        ),
        _chunk(
            SimpleNamespace(content=None, tool_calls=None), finish_reason="tool_calls"
        ),
    ]

    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kw: iter(chunks))
        )
    )
    monkeypatch.setattr(agent, "client", client)
    monkeypatch.setattr(agent, "_STREAM_USAGE_ENABLED", True)

    message, reasoning, usage = agent._run_completion(
        messages=[], reasoning_effort=None, console=Console(), model="test-model"
    )

    assert usage is None
    assert reasoning == "let me think"
    assert message["role"] == "assistant"
    assert message["content"] == "running lsd"
    assert len(message["tool_calls"]) == 1
    call = message["tool_calls"][0]
    assert call["id"] == "call_1"
    assert call["function"]["name"] == "run_shel"
    assert call["function"]["arguments"] == '{"command": "ls"}'


def test_run_completion_finishes_without_tool_calls(monkeypatch):
    """A stream with only content produces a tool-call-free message."""

    def _chunk(delta, finish_reason=None):
        return SimpleNamespace(
            choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)]
        )

    chunks = [_chunk(SimpleNamespace(content="All done."), finish_reason="stop")]
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kw: iter(chunks))
        )
    )
    monkeypatch.setattr(agent, "client", client)
    monkeypatch.setattr(agent, "_STREAM_USAGE_ENABLED", True)

    message, reasoning, usage = agent._run_completion(
        messages=[], reasoning_effort=None, console=Console(), model="test-model"
    )
    assert usage is None
    assert message["tool_calls"] == []
    assert message["content"] == "All done."
    assert reasoning == ""


def test_run_completion_captures_stream_usage(monkeypatch):
    """The usage carried by the final (choice-less) stream chunk is returned."""

    def _chunk(delta, finish_reason=None):
        return SimpleNamespace(
            choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)]
        )

    usage = SimpleNamespace(prompt_tokens=123, completion_tokens=4, total_tokens=127)
    chunks = [
        _chunk(SimpleNamespace(content="All done."), finish_reason="stop"),
        SimpleNamespace(choices=[], usage=usage),
    ]
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kw: iter(chunks))
        )
    )
    monkeypatch.setattr(agent, "client", client)
    monkeypatch.setattr(agent, "_STREAM_USAGE_ENABLED", True)
    _message, _reasoning, got = agent._run_completion(
        messages=[], reasoning_effort=None, console=Console(), model="test-model"
    )
    assert got is usage


# Malformed / truncated tool-call arguments (must not crash the run)
# --------------------------------------------------------------------------- #
def test_malformed_tool_arguments_answered_with_error(monkeypatch, capsys):
    """Malformed arguments JSON is answered through the tool result channel.

    Models do emit malformed JSON arguments; the loop must not let a
    ``JSONDecodeError`` escape. Instead the call is answered with an
    ``Error executing {name}: arguments were not valid JSON: ...`` tool result,
    the tool is not executed, and the loop continues.
    """
    exec_mock = MagicMock(return_value="ok")
    bad = _tool_call("c1", "run_shell", arguments='{"command": "ls "')  # truncated
    _install_completion(
        monkeypatch,
        [(_message(tool_calls=[bad]), ""), (_message(tool_calls=[]), "")],
    )
    with patch.object(agent, "execute_tool", exec_mock):
        run_agent("task")
    exec_mock.assert_not_called()
    out = capsys.readouterr().out
    # The message is printed inside a (narrow) panel, so allow wrapping:
    # check the two halves rather than the full line.
    assert "Error executing run_shell: arguments were" in out
    assert "not valid JSON" in out
    assert "Retry the call" in out


def test_non_object_arguments_answered_with_error(monkeypatch, capsys):
    """Arguments that are valid JSON but not an object are answered, not run.

    Function arguments are always a JSON object; an array, a bare string,
    ``null`` or a number is a malformed call. The loop answers it through the
    tool result channel (the same channel a JSON-decode failure uses) instead
    of letting the tool's internals raise an opaque ``AttributeError`` about
    ``.get``/iteration on the wrong type.
    """
    exec_mock = MagicMock(return_value="ok")
    bad = _tool_call(
        "c1", "list_dir", arguments="[1, 2, 3]"
    )  # valid JSON, but not an object
    _install_completion(
        monkeypatch,
        [(_message(tool_calls=[bad]), ""), (_message(tool_calls=[]), "")],
    )
    with patch.object(agent, "execute_tool", exec_mock):
        run_agent("task")
    exec_mock.assert_not_called()
    out = capsys.readouterr().out
    assert "Error executing list_dir: arguments must be" in out
    assert "JSON object" in out


def test_truncated_response_tells_model_to_retry(monkeypatch, capsys):
    """A ``finish_reason == "length"`` turn with tool calls is answered with a
    clear "response was truncated" tool result instead of crashing."""
    exec_mock = MagicMock(return_value="ok")
    truncated = _message(
        tool_calls=[
            _tool_call(
                "c1", "write_file", arguments='{"path": "x", "content": "partial'
            )
        ],
        content=None,
    )

    def _fake(_messages, reasoning_effort, console=None, model=None, step_no=None):
        agent.last_finish_reason = "length"
        return truncated, "", None

    with (
        patch.object(agent, "_run_completion", _fake),
        patch.object(agent, "execute_tool", exec_mock),
    ):
        # The stub always truncates, so the loop answers the truncation and
        # re-requests until the step cap -- the point is that it never crashes.
        run_agent("task", max_steps=3)
    exec_mock.assert_not_called()
    out = capsys.readouterr().out
    assert "response was truncated" in out
    assert "finish_reason='length'" in out
    assert "Error executing write_file" in out


def test_truncated_turn_without_tool_calls_retries_as_empty_turn(monkeypatch, capsys):
    """A truncated turn with no tool calls is treated like an empty turn: after
    ``MAX_EMPTY_TURNS`` retries the loop shows what the model produced."""

    def _fake(_messages, reasoning_effort, console=None, model=None, step_no=None):
        agent.last_finish_reason = "length"
        return _message(content="Partial answer", tool_calls=[]), "thinking...", None

    with (
        patch.object(agent, "_run_completion", _fake),
        patch.object(agent, "execute_tool", MagicMock(return_value="ok")),
        patch.object(agent, "MAX_EMPTY_TURNS", 2),
    ):
        run_agent("task")
    out = capsys.readouterr().out
    assert "Partial answer" in out


def test_run_completion_records_finish_reason(monkeypatch):
    """``_run_completion`` records the proxy's finish reason for the loop."""

    def _chunk(delta, finish_reason=None):
        return SimpleNamespace(
            choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)]
        )

    chunks = [_chunk(SimpleNamespace(content="All done."), finish_reason="length")]
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kw: iter(chunks))
        )
    )
    monkeypatch.setattr(agent, "client", client)
    agent._run_completion(
        messages=[], reasoning_effort=None, console=Console(), model="m"
    )
    assert agent.last_finish_reason == "length"


# --------------------------------------------------------------------------- #
# Compaction: the loop, its budget, and the proxy failures it must survive.
#
# Compaction talks to the proxy (the ``summarize`` strategy) and rewrites the
# conversation in place, so these tests cover both the *decision* (does the loop
# compact at the right moment, and does the history stay valid to send) and the
# *failure paths* (a 5xx / connection reset from the summarisation call, a reply
# with no choices, a failing discovery probe, an exception of a type the fallback
# never expected). A compaction failure must degrade to a warning -- never to a
# dead run -- and the deterministic ``trim`` strategy (which needs no proxy) must
# still get its chance.
#
# The tests drive the loop with an explicit ``budget`` (patched onto
# ``_maybe_compact``) rather than by shrinking ``config.COMPACT_MARGIN``: the
# margin is a *module-level import* in ``agent.py`` (patching ``config`` does not
# reach it), and the real 32768-token margin needs a ~230k-token payload --
# megabytes of tiktoken encoding -- before a conversation can spend it.
# --------------------------------------------------------------------------- #
# Well under the stubbed 262144-token window, so every strategy can reach a
# conversation that fits it; a couple of tool results are enough to spend it.
_STUB_BUDGET = 2_000

# A tool result of ~1,500 tokens, with its assistant turn ~1,550: two of them
# put the conversation over the budget above, and (because the user task rides
# along in every compaction) a later conversation stays over it -- so trimming
# has an older turn to drop on *every* compacted step.
_BIG_TOOL_RESULT = "word " * 1_500


def _patch_budget(monkeypatch) -> None:
    """Force the loop's compaction budget to a testable size.

    ``supports_reasoning`` is stubbed ``True`` so ``summarize`` (score 90) is the
    chosen strategy -- i.e. the one that makes the live proxy call these tests
    break. The context window is stubbed too: the *model name* is resolved per
    compaction (to name the model the summary is asked of), and that resolution
    is a live proxy call these tests must not make.
    """
    monkeypatch.setattr(proxy, "resolve_model", lambda model=None: "stub-model")
    monkeypatch.setattr(proxy, "supports_reasoning", lambda model=None: True)
    monkeypatch.setattr(
        proxy, "resolve_reasoning_effort", lambda model=None, preferred=None: None
    )
    real_maybe_compact = agent._maybe_compact

    def _with_budget(console, messages, max_context, model, **kwargs):
        kwargs["budget"] = _STUB_BUDGET
        return real_maybe_compact(console, messages, max_context, model, **kwargs)

    monkeypatch.setattr(agent, "_maybe_compact", _with_budget)


def _failing_client(exc: Exception):
    """A stub client whose every completion call raises ``exc``."""

    def create(**kwargs):
        raise exc

    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )


def _no_choices_client():
    """A stub client whose summarisation reply carries no choices at all."""
    return SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kw: SimpleNamespace(choices=[]))
        )
    )


def _api_status_error() -> Exception:
    """A realistic SDK error: the proxy answered 500.

    ``x-should-retry: false`` keeps the SDK from retrying it, so the test does
    not sleep on the retry backoff.
    """
    request = httpx.Request("POST", "http://localhost:9931/v1/chat/completions")
    response = httpx.Response(500, request=request, headers={"x-should-retry": "false"})
    return openai.APIStatusError("proxy exploded", response=response, body=None)


def _connection_error() -> Exception:
    """The other realistic SDK error: the proxy reset the connection."""
    request = httpx.Request("POST", "http://localhost:9931/v1/chat/completions")
    return openai.APIConnectionError(request=request)


@pytest.fixture
def record_history(monkeypatch):
    """Drive the loop across steps, recording the conversation it sends.

    Every stubbed completion asks for a ``run_shell`` call and every tool result
    is large, so the conversation crosses the (stubbed) compaction budget after
    the first step and stays over it -- the loop then compacts before every later
    step until it reaches its (shrunk) step cap. The recorded history lets a test
    assert what compaction actually did: the conversation is compacted *in
    place*, so each recorded list is the live one.
    """
    _patch_budget(monkeypatch)
    seen: list[list] = []
    monkeypatch.setattr(agent, "MAX_STEPS", 4)

    def _fake(*args, **kwargs):
        # The loop calls ``_run_completion(console, messages, ...)`` positionally
        # and other tests call it with keywords, so pick the history out by value.
        messages = next(
            a for a in (*args, *kwargs.values()) if isinstance(a, list) and a
        )
        seen.append(list(messages))
        return _message(tool_calls=[_tool_call("c1", "run_shell")]), "", None

    monkeypatch.setattr(agent, "_run_completion", _fake)
    monkeypatch.setattr(agent, "execute_tool", lambda name, args: _BIG_TOOL_RESULT)
    return seen


def _replay_valid(messages) -> None:
    """Every ``tool`` message must answer a call on a preceding assistant turn.

    An OpenAI-compatible API rejects a ``tool`` message whose ``tool_call_id``
    matches no earlier ``tool_calls`` entry -- which is what a compaction that
    protected only ``messages[-1:]`` used to produce.
    """
    open_ids: set[str] = set()
    for m in messages:
        if m.get("role") == "assistant":
            open_ids.update(c["id"] for c in m.get("tool_calls") or [])
        elif m.get("role") == "tool":
            assert m["tool_call_id"] in open_ids, f"orphaned tool result: {m!r}"


def _shrank(seen: list[list]) -> bool:
    """True when the history the loop sent got shorter at some point.

    Compaction mutates the conversation *in place*, so a step that triggers it
    records the pre-compaction history and the next step records the shrunken
    one; comparing every consecutive pair also covers the case where a step
    compacts and the run then ends.
    """
    return any(len(a) < len(b) for a, b in itertools.pairwise(seen))


def _install_summary(monkeypatch, summary: str) -> None:
    """Stub the summarisation call so it returns ``summary``.

    Accepts (and ignores) any extra keyword arguments, so the strategy can pass
    the compaction budget along without the stub having to know about it.
    """
    monkeypatch.setattr(
        compaction, "_summarize_with_model", lambda old, prompt, **kwargs: summary
    )


def test_compacts_once_the_budget_is_spent(monkeypatch, capsys, record_history):
    """Over-budget history is compacted before the next step, not sent as-is."""
    _install_summary(monkeypatch, "The agent ran a shell command and read its output.")

    run_agent("task")

    out = capsys.readouterr().out
    assert "compacted (summarize)" in out
    # The summarisation replaced the older turn with the summary, the user task
    # survived verbatim, and the history the loop went on to send is shorter
    # than the one it was compacted from -- still valid to send.
    assert "The agent ran a shell command and read its output." in {
        m.get("content") for m in record_history[-1]
    }
    assert any(
        m.get("role") == "user" and m.get("content") == "task"
        for m in record_history[-1]
    )
    assert _shrank(record_history)
    _replay_valid(record_history[-1])


def test_forced_compaction_compacts_within_budget(monkeypatch, capsys, tmp_path):
    """``force_compact`` (the ``/compact`` command) compacts even when the
    conversation still fits the context budget.

    The loop runs with a tiny stubbed budget (``_STUB_BUDGET``) and a few steps
    whose tool results spend it: the budget-triggered compaction would only fire
    before a *later* step, but the *forced* flag makes the second step compact
    regardless of the budget -- so the third history the loop sends is already
    the compacted one (the summary replaced an older turn), and the console
    reports the compaction.
    """
    _patch_budget(monkeypatch)
    # Hermetic against any checkpoint left in the working directory by a real
    # (or another test's) run: this test drives a *fresh* conversation.
    monkeypatch.setattr(agent, "SESSION_FILE", str(tmp_path / "session.json"))
    seen: list[list] = []

    def _fake(*args, **kwargs):
        messages = next(
            a for a in (*args, *kwargs.values()) if isinstance(a, list) and a
        )
        seen.append(list(messages))
        return _message(tool_calls=[_tool_call("c1", "run_shell")]), "", None

    monkeypatch.setattr(agent, "MAX_STEPS", 4)
    monkeypatch.setattr(agent, "_run_completion", _fake)
    monkeypatch.setattr(agent, "execute_tool", lambda name, args: _BIG_TOOL_RESULT)
    _install_summary(monkeypatch, "The agent ran a shell command and read its output.")

    run_agent("task", force_compact=True)

    out = capsys.readouterr().out
    assert "compacted (summarize)" in out
    # The second request carried the compacted conversation: the summary
    # replaced an older turn, and the history shrank across the run.
    assert any(
        m.get("content") == "The agent ran a shell command and read its output."
        for m in seen[2]
    )
    assert _shrank(seen)
    _replay_valid(seen[2])


def test_no_forced_compaction_when_not_requested(monkeypatch):
    """Without ``force_compact`` a within-budget conversation is left alone."""
    _patch_budget(monkeypatch)
    _install_summary(monkeypatch, "should never be asked for")
    calls: list[int] = []

    def _fake(*args, **kwargs):
        messages = next(
            a for a in (*args, *kwargs.values()) if isinstance(a, list) and a
        )
        calls.append(len(messages))
        return _message(tool_calls=[]), "", None

    monkeypatch.setattr(agent, "_run_completion", _fake)

    run_agent("task")

    # One step, one small history, no compaction (the summary stub was never
    # consulted -- the run fits the stubbed budget only because the loop stops
    # before spending it; the point is that no compaction happened).
    assert len(calls) == 1


def test_summarize_proxy_failure_falls_back_to_trim(
    monkeypatch, capsys, record_history
):
    """A 5xx from the summarisation call is a strategy failure, not a crash.

    The exception used to escape ``_maybe_compact`` (only ``RuntimeError`` was
    caught) into ``run_agent``'s ``except Exception``, killing the run -- even
    though ``trim``, which needs no proxy, would have compacted the history.
    """
    monkeypatch.setattr(agent, "client", _failing_client(_api_status_error()))
    monkeypatch.setattr(compaction.config, "client", agent.client)

    run_agent("task")

    out = capsys.readouterr().out
    assert "compacted (trim)" in out
    assert _shrank(record_history)
    _replay_valid(record_history[-1])


def test_summarize_connection_reset_falls_back_to_trim(
    monkeypatch, capsys, record_history
):
    """A connection reset (the other transient proxy failure) behaves the same."""
    monkeypatch.setattr(agent, "client", _failing_client(_connection_error()))
    monkeypatch.setattr(compaction.config, "client", agent.client)

    run_agent("task")

    out = capsys.readouterr().out
    assert "compacted (trim)" in out
    assert _shrank(record_history)
    _replay_valid(record_history[-1])


def test_empty_choices_response_falls_back_to_trim(monkeypatch, capsys, record_history):
    """A reply with no choices must not raise ``IndexError`` out of the loop.

    ``response.choices[0]`` on an empty ``choices`` used to escape as an
    ``IndexError`` -- past the fallback -- and abort the run.
    """
    monkeypatch.setattr(agent, "client", _no_choices_client())
    monkeypatch.setattr(compaction.config, "client", agent.client)

    run_agent("task")

    out = capsys.readouterr().out
    assert "compacted (trim)" in out
    assert _shrank(record_history)
    _replay_valid(record_history[-1])


def test_unexpected_compaction_exception_is_not_fatal(
    monkeypatch, capsys, record_history
):
    """A compaction failure of *any* type is a warning, never an abort.

    ``compact_conversation`` is made to raise a plain ``KeyError`` -- a type the
    loop's fallback did not catch before -- so the loop must degrade to the
    documented "warn rather than abort" and keep running.
    """

    def _boom(*args, **kwargs):
        raise KeyError("a proxy replied with something unexpected")

    monkeypatch.setattr(agent, "compact_conversation", _boom)

    run_agent("task")

    out = capsys.readouterr().out
    assert "Compaction warning" in out
    assert "KeyError" in out


def test_reasoning_probe_failure_falls_back_to_trim(
    monkeypatch, capsys, record_history
):
    """A failing reasoning-support probe means ``trim``, not a dead run.

    The probe is a live proxy call made right before compaction; a proxy that
    answers it with an error must not take the session down with it.
    """

    def _boom(model=None):
        raise _connection_error()

    monkeypatch.setattr(proxy, "supports_reasoning", _boom)

    run_agent("task")

    out = capsys.readouterr().out
    assert "compacted (trim)" in out
    assert _shrank(record_history)
    _replay_valid(record_history[-1])


def test_recovers_when_the_recent_turn_alone_exceeds_budget(monkeypatch, capsys):
    """A tool result larger than the budget no longer stops the run.

    This was the reported failure: *"the protected recent turn(s) are too large to
    drop, so it cannot be compacted to fit"*. Compaction protects the replay-valid
    recent suffix, so when that suffix alone overflowed the budget there was
    nothing left to drop and the loop stopped -- throwing away a run that had a
    smaller, still-valid payload in hand. The oversized result is now *condensed*
    (head/tail, since the stubbed tools cannot reach a proxy for a summary), the
    loop says so, and it continues on the reduced payload instead of stopping.
    """
    from coding_agent.config import COMPACT_MARGIN

    _STUB_CONTEXT = 262144
    # A single tool result large enough, on its own, to exceed the compaction
    # budget (~229k tokens): no *turn* can be dropped to make room for it.
    huge_result = "word " * (COMPACT_MARGIN * 10)  # ~320k tokens, over budget

    message = _message(tool_calls=[_tool_call("c1", "run_shell")])
    sent: list[list] = []
    # Bound the run: the loop is capped so this test does not depend on how many
    # steps the (stubbed) model keeps requesting tools for.
    monkeypatch.setattr(agent, "MAX_STEPS", 3)

    def _fake(*args, **kwargs):
        messages = next(
            a for a in (*args, *kwargs.values()) if isinstance(a, list) and a
        )
        sent.append(list(messages))
        return message, "", None

    with (
        patch.object(agent, "_run_completion", _fake),
        patch.object(agent, "execute_tool", MagicMock(return_value=huge_result)),
    ):
        run_agent("task")

    out = capsys.readouterr().out
    # The oversized result was condensed rather than dropped or fatal, and the loop
    # went on with the payload that resulted instead of stopping with "the protected
    # recent turn(s) are too large to drop, so it cannot be compacted".
    assert "condensed" in out
    assert "cannot be compacted" not in out
    assert "Compaction warning" not in out
    assert len(sent) > 1, "the loop stopped instead of continuing"
    # Every request stays replay-valid, and no request is sent over the budget: the
    # conversation was actually compacted into it (the old behaviour was to send a
    # 320k-token request against a 163k window, every step, until the run died).
    _replay_valid(sent[-1])
    budget = _STUB_CONTEXT - COMPACT_MARGIN
    assert tokens_in_messages(sent[-1]) <= budget, tokens_in_messages(sent[-1])


# --------------------------------------------------------------------------- #
# Reasoning effort: the configured level is checked before it is ever sent
# --------------------------------------------------------------------------- #
class TestReasoningEffortNegotiation:
    def test_warns_and_continues_when_unsupported(self, capsys, monkeypatch):
        """An effort the model does not support warns; the run still proceeds."""
        monkeypatch.setattr(agent, "REASONING_EFFORT", "medium")
        monkeypatch.setattr(
            proxy, "resolve_reasoning_effort", lambda model=None, preferred=None: "high"
        )
        _install_completion(monkeypatch, [(_message(tool_calls=[]), "")])
        run_agent("task")
        out = capsys.readouterr().out
        assert "Warning" in out
        assert "not supported" in out
        assert "continuing with" in out

    def test_no_warning_when_configured_effort_is_used(self, capsys, monkeypatch):
        monkeypatch.setattr(agent, "REASONING_EFFORT", "high")
        monkeypatch.setattr(
            proxy, "resolve_reasoning_effort", lambda model=None, preferred=None: "high"
        )
        _install_completion(monkeypatch, [(_message(tool_calls=[]), "")])
        run_agent("task")
        assert "Warning" not in capsys.readouterr().out

    def test_warns_and_sends_nothing_when_no_effort_is_trusted(
        self, capsys, monkeypatch
    ):
        monkeypatch.setattr(agent, "REASONING_EFFORT", "medium")
        monkeypatch.setattr(
            proxy, "resolve_reasoning_effort", lambda model=None, preferred=None: None
        )
        _install_completion(monkeypatch, [(_message(tool_calls=[]), "")])
        run_agent("task")
        out = capsys.readouterr().out
        assert "Warning" in out
        assert "continuing with none" in out
        assert "reasoning effort: " not in out.replace("reasoning effort 'medium'", "")

    def test_run_continues_without_effort_when_proxy_rejects_it_itself(
        self, monkeypatch
    ):
        """A rejection mid-run drops the effort for every later step.

        The stubbed completion below plays the part of a real
        ``_run_completion`` whose request was refused: it sets
        ``last_reasoning_effort_dropped`` the way the retry path does.
        """
        monkeypatch.setattr(agent, "REASONING_EFFORT", "medium")
        monkeypatch.setattr(
            proxy,
            "resolve_reasoning_effort",
            lambda model=None, preferred=None: "medium",
        )
        sent: list[str | None] = []

        def _on_completion(_messages, effort):
            sent.append(effort)
            if effort:
                # What a real ``_run_completion`` does when the proxy refuses the
                # level: retry without it and tell the loop.
                agent.last_reasoning_effort_dropped = True

        # Two steps: the first completion is where the proxy refuses the level,
        # so the second one must not send an effort again.
        tool_call = _message(
            tool_calls=[_tool_call("c1", "run_shell")], content="let me look"
        )
        _install_completion(
            monkeypatch,
            [(tool_call, ""), (_message(content="All done.", tool_calls=[]), "")],
            on_completion=_on_completion,
        )
        with patch.object(agent, "execute_tool", MagicMock(return_value="ok")):
            run_agent("task")
        assert sent == ["medium", None]

    def test_completion_retries_without_rejected_effort(self, monkeypatch):
        """``_run_completion`` retries once when the effort is rejected."""

        def _chunk(delta, finish_reason=None):
            return SimpleNamespace(
                choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)]
            )

        chunks = [_chunk(SimpleNamespace(content="ok"), finish_reason="stop")]
        calls: list[dict] = []

        def create(**kw):
            calls.append(kw)
            if "reasoning_effort" in kw:
                raise _status_error(
                    500,
                    "Unexpected reasoning effort medium. "
                    "Supported efforts are xhigh, high, low and off.",
                )
            return iter(chunks)

        monkeypatch.setattr(
            agent,
            "client",
            SimpleNamespace(
                chat=SimpleNamespace(completions=SimpleNamespace(create=create))
            ),
        )
        message, _reasoning, _usage = agent._run_completion(
            messages=[], reasoning_effort="medium", console=Console(), model="m"
        )
        assert len(calls) == 2
        assert "reasoning_effort" in calls[0]
        assert "reasoning_effort" not in calls[1]
        assert agent.last_reasoning_effort_dropped is True
        assert message["content"] == "ok"

    def test_unrelated_error_is_not_swallowed(self, monkeypatch):
        """A failure unrelated to the effort still propagates."""

        def create(**kw):
            raise _status_error(500, "model overloaded")

        monkeypatch.setattr(
            agent,
            "client",
            SimpleNamespace(
                chat=SimpleNamespace(completions=SimpleNamespace(create=create))
            ),
        )
        with pytest.raises(openai.APIStatusError):
            agent._run_completion(
                messages=[], reasoning_effort="medium", console=Console(), model="m"
            )
        assert agent.last_reasoning_effort_dropped is False


def test_a_compacted_conversation_stays_within_budget(
    monkeypatch, capsys, record_history
):
    """The reported failure: the loop kept sending requests over the window.

    *"The conversation still exceeds the compaction budget after compaction
    (163,965 / 163,840 tokens); the protected recent turn(s) are too large to drop,
    so it cannot be compacted to fit"* -- every step over the budget, every step
    refused (or truncated) by the proxy, until the run died. Compaction now has rungs
    that can *condense* the protected suffix (and a trim that condenses it when there
    is no turn left to drop), so a conversation with an oversized tool result is
    actually brought under the budget and the loop carries on inside it.
    """
    _install_summary(monkeypatch, "The agent ran a shell command and read its output.")

    run_agent("task")

    out = capsys.readouterr().out
    budget = _STUB_CONTEXT - _COMPACT_MARGIN
    # Every request the loop made *after* the first compaction fits the budget: no
    # "still over the compaction budget" warning, and no dead run.
    assert "still over the compaction budget" not in out
    assert "Compaction warning" not in out
    assert "compacted (" in out
    for history in record_history[1:]:
        assert tokens_in_messages(history) <= budget
        _replay_valid(history)


def test_config_exposes_stream_timeout():
    """The total step bound is configurable and starts at 1800 s."""
    from coding_agent import config

    assert config.STREAM_TIMEOUT == 1800.0


def test_run_completion_aborts_a_stream_over_the_total_timeout(monkeypatch):
    """A stream that outlives ``STREAM_TIMEOUT`` in total is aborted.

    The SDK's per-phase timeout only fires *between* chunks, so a proxy that
    keeps trickling bytes (or never finishes) can hold the "waiting for the
    model" phase open forever. ``_run_completion`` checks the *total* bound on
    every chunk and raises ``StreamTimeoutError`` -- after closing the wedged
    stream -- so the loop can recover instead of hanging.
    """
    closed = []

    class _TrickleStream:
        """Yields one chunk per iteration, forever (a proxy that trickles)."""

        def __init__(self):
            self.i = 0

        def __iter__(self):
            while True:
                self.i += 1
                yield SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content=f"tok{self.i}"),
                            finish_reason=None,
                        )
                    ]
                )

        def close(self):
            closed.append(True)

    stream = _TrickleStream()
    monkeypatch.setattr(
        agent,
        "client",
        SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=lambda **kw: stream)
            )
        ),
    )
    monkeypatch.setattr(agent, "STREAM_TIMEOUT", 0.0)

    with pytest.raises(agent.StreamTimeoutError) as excinfo:
        agent._run_completion(
            console=Console(),
            messages=[],
            reasoning_effort=None,
            model="m",
            step_no=1,
        )
    assert "STREAM_TIMEOUT" in str(excinfo.value)
    assert closed == [True]  # the wedged stream was released


def test_run_completion_no_timeout_when_disabled(monkeypatch):
    """``STREAM_TIMEOUT = None`` disables the bound entirely."""
    monkeypatch.setattr(agent, "STREAM_TIMEOUT", None)
    monkeypatch.setattr(
        agent,
        "client",
        SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kw: iter(
                        [
                            SimpleNamespace(
                                choices=[
                                    SimpleNamespace(
                                        delta=SimpleNamespace(content="ok"),
                                        finish_reason="stop",
                                    )
                                ]
                            )
                        ]
                    )
                )
            )
        ),
    )
    message, _reasoning, _usage = agent._run_completion(
        console=Console(), messages=[], reasoning_effort=None, model="m"
    )
    assert message["content"] == "ok"


def test_stream_timeout_retries_the_step_and_recovers(monkeypatch, capsys):
    """A step that times out does not kill the run: the loop tells the model,
    keeps the checkpoint at the same step, and retries -- a later completion
    then finishes the task normally."""
    calls = []

    def _fake(*args, **kwargs):
        calls.append(True)
        if len(calls) == 1:
            raise agent.StreamTimeoutError("the model did not finish in 0s")
        return _message(tool_calls=[]), "", None

    monkeypatch.setattr(agent, "_run_completion", _fake)
    monkeypatch.setattr(proxy, "resolve_model", lambda model=None: "stub-model")
    run_agent("task")

    out = capsys.readouterr().out
    assert len(calls) == 2  # the timed-out step was retried, not abandoned
    assert "timed out" in out
    # The run finished normally after the retry.
    assert "Answer" in out


def _flaky_completion(monkeypatch, failures: list, result=None):
    """Stub ``_run_completion`` to raise the first len(failures) calls, then
    return ``result`` (a normal final answer) for every later call."""
    if result is None:
        result = (_message(tool_calls=[]), "", None)

    def _fake(*_args, **_kwargs):
        if failures:
            raise failures.pop(0)
        return result

    monkeypatch.setattr(agent, "_run_completion", _fake)


def test_single_proxy_failure_retries_the_step_and_recovers(monkeypatch, capsys):
    """A failed step does not kill the run: local proxies flap, so the loop
    reports the failure, keeps the checkpoint at the same step and retries --
    a later completion then finishes the task normally."""
    monkeypatch.setattr(proxy, "resolve_model", lambda model=None: "stub-model")
    _flaky_completion(monkeypatch, [_connection_error()])
    run_agent("task")

    out = capsys.readouterr().out
    assert "proxy request failed" in out
    # The console wraps long lines, so assert on fragments, not full sentences.
    assert "retrying" in out and "the step" in out
    assert "Answer" in out  # the run finished normally after the retry


def test_consecutive_proxy_failures_end_the_run_with_a_bounded_cost(
    monkeypatch, capsys, session_path
):
    """A persistently broken proxy costs a *bounded* number of steps.

    Before the bound every step failed and the loop retried forever; now
    ``config.MAX_API_ERRORS`` consecutive failures end the run with a clear
    message. A run that had completed at least one step keeps its checkpoint
    (a failed step appends nothing), so the next start resumes from there.
    """
    monkeypatch.setattr(proxy, "resolve_model", lambda model=None: "stub-model")
    # Step 1 completes (a tool call), then the proxy stays broken.
    calls: list = []
    fail = _connection_error()

    def _fake(*_args, **_kwargs):
        calls.append(1)
        if len(calls) == 1:
            return (
                _message(tool_calls=[_tool_call("c1", "run_shell")]),
                "",
                None,
            )
        raise fail

    monkeypatch.setattr(agent, "_run_completion", _fake)
    with patch.object(agent, "execute_tool", MagicMock(return_value="ok")):
        run_agent("task")

    out = capsys.readouterr().out
    assert "consecutive" in out and "MAX_API_ERRORS" in out
    # The bound was spent after MAX_API_ERRORS failures, each reported once
    # (the console wraps, so count the fragment that survives every wrap).
    assert out.count("request failed") == config.MAX_API_ERRORS
    # The checkpoint survived the first completed step: the run resumes from
    # there next start.
    assert os.path.exists(session_path)


def test_proxy_failures_that_are_not_consecutive_do_not_count_up(monkeypatch, capsys):
    """The counter is *consecutive*: a step that completes resets it, so a
    flapping proxy that recovers between failures never ends the run."""
    monkeypatch.setattr(proxy, "resolve_model", lambda model=None: "stub-model")
    calls: list = []
    # Fail once per step, alternating with a successful step. Every completed
    # step *asks for a tool* (a tool call keeps the loop going: content alone
    # is a final answer and would end the run after the first one), and the
    # last completion answers without tools.
    _call = _tool_call("c1", "run_shell", arguments='{"command": "true"}')
    sequence = [
        _connection_error(),
        (_message(tool_calls=[_call]), "", None),
        _connection_error(),
        (_message(tool_calls=[_call]), "", None),
        _connection_error(),
        (_message(tool_calls=[_call]), "", None),
        (_message(tool_calls=[], content="done"), "", None),
    ]

    def _fake(*_args, **_kwargs):
        calls.append(True)
        item = sequence.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(agent, "_run_completion", _fake)
    run_agent("task", max_steps=20)

    out = capsys.readouterr().out
    # Each failure was reported ... (the console wraps, so count the fragment
    # that survives every wrap: "request failed").
    assert out.count("request failed") == 3
    # ... but the run never announced hitting the consecutive bound ...
    assert "in a" not in out or "row" not in out
    # ... and it finished on the last completion (the loop kept going).
    assert len(calls) == 7
