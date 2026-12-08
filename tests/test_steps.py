"""Tests for the step budget: the warning, the handover, and the resume it feeds.

A run normally *finishes* -- the model stops asking for tools -- so the step cap
(``config.py:MAX_STEPS``) is only ever reached by a stuck or exceptionally long
task, and reaching it used to be the worst possible ending: the loop printed
"Reached maximum steps" and **deleted** the checkpoint, so the next start began
from scratch with nothing to go on. The run that motivated this spent 426 steps
(1h50m, ~49M tokens of history re-sent against 144k the model wrote) and ended
there, with its last thirty steps re-running checks it had already run.

``config.py:STEP_WARN_FRACTION`` turns that ending into a handover instead: the
loop warns how many steps are left, writes the run's work log to
``config.py:HANDOVER_FILE`` at the threshold (and at the cap), and -- when the
run does end there -- **keeps** the checkpoint so the next start resumes it. A
resumed run additionally receives those notes as a user turn, so the model
carries on with what its predecessor did instead of rediscovering the tree.

These tests drive the real loop (``_run_completion`` stubbed, tools stubbed), so
what they assert is what the loop actually does at the cap: the files it leaves,
the checkpoint it keeps, and the payload the next run sends.
"""

import json
from unittest.mock import MagicMock, patch

import pytest
from openai.types.chat import ChatCompletionMessageParam

from coding_agent import agent, config, proxy, session
from coding_agent.agent import StepBudget, run_agent

# A plausible context window for the stubbed discovery in these tests.
_STUB_CONTEXT = 262144


@pytest.fixture(autouse=True)
def stub_discovery(monkeypatch):
    """Prevent the loop from talking to the proxy during these tests."""
    monkeypatch.setattr(proxy, "resolve_model", lambda model=None: "stub-model")
    monkeypatch.setattr(proxy, "resolve_max_context", lambda model=None: _STUB_CONTEXT)
    monkeypatch.setattr(
        proxy, "resolve_reasoning_effort", lambda model=None, preferred=None: None
    )


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """A per-test working directory: checkpoint, log and handover all in it."""
    session_path = tmp_path / "session.json"
    handover_path = tmp_path / "handover.md"
    log_path = tmp_path / "log.txt"
    monkeypatch.setattr(agent, "SESSION_FILE", str(session_path))
    monkeypatch.setattr(config, "SESSION_FILE", str(session_path))
    monkeypatch.setattr(config, "LOG_FILE", str(log_path))
    agent.logger.setup_logging(str(log_path))

    class Workspace:
        directory = tmp_path
        session = session_path
        handover = handover_path
        log = log_path

    return Workspace()


def _run(workspace, monkeypatch, *, max_steps, steps_of_work=None, guard=0.75):
    """Run the loop under a cap of ``max_steps``, asking for tools every step.

    The model requests one ``run_shell`` call per step (so every step is a real
    tool execution the handover can record) until it is told to stop -- by
    ``steps_of_work``, or by reaching the cap, when it is ``None`` (the case the
    guard exists for: a run that never finishes). ``guard`` is the
    ``STEP_WARN_FRACTION`` in force.

    The run happens in ``workspace.directory`` -- the handover is written next to
    the checkpoint, i.e. in the checkpoint's own directory, so a run pointed at a
    throwaway checkpoint never writes into the tree it was started from.
    """
    # The knob the loop reads is ``config.STEP_WARN_FRACTION`` (read at run
    # time, so it can be turned off without a restart): patch *that*, plus the
    # module-level name ``StepBudget``'s own default is bound from.
    monkeypatch.setattr(config, "STEP_WARN_FRACTION", guard)
    monkeypatch.setattr(agent, "STEP_WARN_FRACTION", guard)
    monkeypatch.chdir(workspace.directory)

    counter = {"n": 0}

    def _message():
        counter["n"] += 1
        if steps_of_work is not None and counter["n"] > steps_of_work:
            return {"role": "assistant", "content": "All done.", "tool_calls": []}
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": f"c{counter['n']}",
                    "type": "function",
                    "function": {
                        "name": "run_shell",
                        "arguments": json.dumps({"command": f"echo {counter['n']}"}),
                    },
                }
            ],
        }

    def _fake(console, messages, reasoning_effort, model, step_no=None):
        return _message(), "", None

    monkeypatch.setattr(agent, "_run_completion", _fake)
    with patch.object(agent, "execute_tool", MagicMock(return_value="ok")):
        run_agent(
            "do the thing", max_steps=max_steps, session_file=str(workspace.session)
        )


# --------------------------------------------------------------------------- #
# StepBudget: the arithmetic.
# --------------------------------------------------------------------------- #
def test_threshold_is_the_fraction_of_the_cap(tmp_path):
    """The guard fires at ``max_steps * STEP_WARN_FRACTION``, never past the cap."""
    budget = StepBudget(
        500, task="t", handover_file=str(tmp_path / "handover.md"), warn_fraction=0.75
    )
    assert budget.warn_at == 375
    assert budget.handover_at == 375
    assert budget.left == 500
    assert not budget.due(374)
    assert budget.due(375)


def test_guard_disabled_runs_to_the_cap(tmp_path):
    """``STEP_WARN_FRACTION = None`` restores the old behaviour: no guard at all."""
    budget = StepBudget(
        500, task="t", handover_file=str(tmp_path / "handover.md"), warn_fraction=None
    )
    assert budget.warn_at is None
    assert budget.handover_at is None
    assert not budget.due(500)
    assert budget.render(step=500)  # the notes still render on demand


def test_work_log_is_bounded(tmp_path):
    """The log a handover carries cannot grow without bound."""
    budget = StepBudget(
        100, task="t", handover_file=str(tmp_path / "handover.md"), warn_fraction=0.5
    )
    for i in range(agent.HANDOVER_MAX_ENTRIES + 25):
        budget.record(f"- step {i}: run_shell -> ok")
    assert len(budget.entries) == agent.HANDOVER_MAX_ENTRIES
    # The oldest entries are the ones dropped: the *recent* work is what matters.
    assert budget.entries[0].startswith(f"- step {25}:")
    assert budget.entries[-1].startswith(f"- step {agent.HANDOVER_MAX_ENTRIES + 24}:")


def test_tool_output_is_clipped_in_the_log(tmp_path):
    """A huge tool result cannot blow up the notes (the log is bounded)."""
    budget = StepBudget(
        100, task="t", handover_file=str(tmp_path / "handover.md"), warn_fraction=0.5
    )
    budget.record(
        agent._work_log_entry(
            1,
            "grep",
            {"function": {"arguments": '{"pattern": "x" * 5000}'}},
            "x" * 20000,
        )
    )
    entry = budget.entries[0]
    assert "characters clipped" in entry
    assert len(entry) < 2000


# --------------------------------------------------------------------------- #
# The loop at the threshold and at the cap.
# --------------------------------------------------------------------------- #
def test_threshold_warns_and_writes_the_handover(workspace, monkeypatch, capsys):
    """Crossing the threshold warns the operator and leaves a handover behind."""
    _run(workspace, monkeypatch, max_steps=8, steps_of_work=None)
    out = capsys.readouterr().out
    # Step 6 of 8 is the threshold (0.75): the run says so, and writes the file.
    assert "Running low on steps" in out
    assert workspace.handover.exists()
    notes = workspace.handover.read_text(encoding="utf-8")
    assert "do the thing" in notes  # the task it was working on
    assert "run_shell" in notes  # and the work it had done
    text = workspace.log.read_text(encoding="utf-8")
    assert "handover written to" in text
    assert "steps left" in text


def test_reaching_the_cap_keeps_the_checkpoint_and_writes_a_handover(
    workspace, monkeypatch, capsys
):
    """The cap is no longer a dead end: the checkpoint survives, notes are written."""
    _run(workspace, monkeypatch, max_steps=4, steps_of_work=None)
    out = capsys.readouterr().out
    assert "reached the maximum of 4 steps" in out
    # The checkpoint is *kept* (it used to be deleted -- the whole run's state).
    assert workspace.session.exists()
    state = session.load_session(str(workspace.session))
    assert state is not None
    assert state["step"] == 4
    # And the handover holds the work log of those steps.
    notes = workspace.handover.read_text(encoding="utf-8")
    assert "echo 1" in notes
    assert "Steps left of that budget" in notes


def test_a_finished_run_leaves_no_handover(workspace, monkeypatch):
    """A run that *finishes* has nothing to hand over: no file, no notes."""
    _run(workspace, monkeypatch, max_steps=100, steps_of_work=3)
    assert not workspace.handover.exists()
    # The checkpoint is cleared by a finished run, as always.
    assert not workspace.session.exists()


def test_the_guard_can_be_turned_off(workspace, monkeypatch, capsys):
    """``STEP_WARN_FRACTION = None``: no warning, no handover, cap as before."""
    _run(workspace, monkeypatch, max_steps=4, steps_of_work=None, guard=None)
    out = capsys.readouterr().out
    assert "Running low on steps" not in out
    assert not workspace.handover.exists()
    text = workspace.log.read_text(encoding="utf-8")
    assert "handover written to" not in text
    # The cap still stops the run and says so.
    assert "reached the maximum of 4 steps" in out


def test_the_handover_is_written_once(workspace, monkeypatch, capsys):
    """The threshold warning is printed once, not on every remaining step."""
    _run(workspace, monkeypatch, max_steps=8, steps_of_work=None)
    out = capsys.readouterr().out
    assert out.count("Running low on steps") == 1


# --------------------------------------------------------------------------- #
# The handover reaches the next run's model.
# --------------------------------------------------------------------------- #
def test_the_next_run_receives_the_handover_as_a_user_turn(
    workspace, monkeypatch, capsys
):
    """End to end: a run that ends at the cap is resumed *with its notes*.

    This is the whole point of the guard. The first run ends at the cap (its
    checkpoint kept, its notes written); the second run resumes that checkpoint
    -- replaying the conversation -- and additionally sends the notes to the
    model as a user turn, so it carries on instead of starting over.
    """
    monkeypatch.setattr(config, "STEP_WARN_FRACTION", 0.75)
    monkeypatch.setattr(agent, "STEP_WARN_FRACTION", 0.75)
    monkeypatch.chdir(workspace.directory)

    # Run 1: four tool steps under a cap of four, so it ends at the cap.
    counter = {"n": 0}

    def _tool_step(console, messages, reasoning_effort, model, step_no=None):
        counter["n"] += 1
        return (
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"c{counter['n']}",
                        "type": "function",
                        "function": {
                            "name": "run_shell",
                            "arguments": json.dumps(
                                {"command": f"echo {counter['n']}"}
                            ),
                        },
                    }
                ],
            },
            "",
            None,
        )

    monkeypatch.setattr(agent, "_run_completion", _tool_step)
    with patch.object(agent, "execute_tool", MagicMock(return_value="ok")):
        run_agent("do the thing", max_steps=4, session_file=str(workspace.session))
    assert workspace.handover.exists()
    assert workspace.session.exists()

    # Run 2: resumes the kept checkpoint and finishes immediately.
    sent: list = []

    def _fake(console, messages, reasoning_effort, model, step_no=None):
        sent.append(json.loads(json.dumps(messages, default=str)))
        return (
            {"role": "assistant", "content": "Carrying on.", "tool_calls": []},
            "",
            None,
        )

    monkeypatch.setattr(agent, "_run_completion", _fake)
    capsys.readouterr()
    with patch.object(agent, "execute_tool", MagicMock(return_value="ok")):
        run_agent("do the thing", max_steps=100, session_file=str(workspace.session))

    out = capsys.readouterr().out
    assert "Resuming" in out
    assert "handover" in out.lower()
    assert len(sent) == 1
    payload = sent[0]
    # The notes are the *last* thing the model reads before it carries on ...
    assert payload[-1]["role"] == "user"
    notes = payload[-1]["content"]
    assert "handed its work over" in notes
    assert "echo 1" in notes  # the actual work log of the previous run
    # ... and they never orphan a tool result: every tool result still answers a
    # preceding assistant tool call (the invariant compaction and resume protect).
    from coding_agent.compaction import _replay_valid

    assert _replay_valid(payload)


def test_no_handover_means_no_extra_turn(workspace, monkeypatch):
    """A resume with nothing to hand over sends exactly what it always did."""
    monkeypatch.setattr(config, "STEP_WARN_FRACTION", 0.75)
    monkeypatch.setattr(agent, "STEP_WARN_FRACTION", 0.75)
    monkeypatch.chdir(workspace.directory)
    # A checkpoint with no handover file next to it.
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "do the thing"},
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
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
    ]
    session.save_session(
        str(workspace.session), task="do the thing", step=1, messages=messages
    )

    sent: list = []

    def _fake(console, msgs, reasoning_effort, model, step_no=None):
        sent.append(json.loads(json.dumps(msgs, default=str)))
        return {"role": "assistant", "content": "Done.", "tool_calls": []}, "", None

    monkeypatch.setattr(agent, "_run_completion", _fake)
    run_agent("do the thing", session_file=str(workspace.session))
    assert len(sent) == 1
    # This run's head, then the saved turns verbatim -- and *no* handover turn:
    # there was no handover to deliver. The checkpoint's own head is dropped
    # rather than replayed behind this one (see ``session.replay_messages``).
    assert [m["role"] for m in sent[0]] == [
        "system",
        "user",
        "assistant",
        "tool",
    ]


def test_session_handover_reader(workspace):
    """``session.handover`` reads a checkpoint's notes, tolerating their absence."""
    assert session.handover(str(workspace.session)) == ""
    session.save_session(
        str(workspace.session),
        task="t",
        step=0,
        messages=[{"role": "user", "content": "t"}],
    )
    assert session.handover(str(workspace.session)) == ""
    # A checkpoint that does carry notes (hand-written, or a future version).
    state = session.load_session(str(workspace.session))
    assert state is not None
    state["handover"] = "  the notes  "
    with open(workspace.session, "w", encoding="utf-8") as f:
        json.dump(state, f)
    assert session.handover(str(workspace.session)) == "the notes"


def test_every_call_of_a_step_is_recorded(workspace, monkeypatch, capsys):
    """A step with several tool calls records all of them in the handover."""
    monkeypatch.setattr(config, "STEP_WARN_FRACTION", 0.5)
    monkeypatch.setattr(agent, "STEP_WARN_FRACTION", 0.5)
    monkeypatch.chdir(workspace.directory)

    def _fake(console, messages, effort, model, step_no=None):
        return (
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"c{step_no}a",
                        "type": "function",
                        "function": {
                            "name": "list_dir",
                            "arguments": json.dumps({"path": "."}),
                        },
                    },
                    {
                        "id": f"c{step_no}b",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps({"path": "Makefile"}),
                        },
                    },
                ],
            },
            "",
            None,
        )

    monkeypatch.setattr(agent, "_run_completion", _fake)
    with patch.object(agent, "execute_tool", MagicMock(return_value="ok")):
        run_agent("t", max_steps=2, session_file=str(workspace.session))
    notes = workspace.handover.read_text(encoding="utf-8")
    # Both calls of the step are in the notes, each naming the step.
    assert notes.count("- step 1:") == 2
    assert "list_dir" in notes
    assert "read_file" in notes


def test_an_unwritable_handover_does_not_break_the_run(workspace, monkeypatch, capsys):
    """A handover that cannot be written is logged, never fatal."""
    monkeypatch.setattr(config, "STEP_WARN_FRACTION", 0.5)
    monkeypatch.setattr(agent, "STEP_WARN_FRACTION", 0.5)
    monkeypatch.chdir(workspace.directory)
    # Make the handover path unwritable: a *directory* where the file goes.
    workspace.handover.mkdir()

    counter = {"n": 0}

    def _fake(console, messages, effort, model, step_no=None):
        counter["n"] += 1
        if counter["n"] > 2:
            return {"role": "assistant", "content": "Done.", "tool_calls": []}, "", None
        return (
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"c{counter['n']}",
                        "type": "function",
                        "function": {
                            "name": "run_shell",
                            "arguments": json.dumps({"command": "echo hi"}),
                        },
                    }
                ],
            },
            "",
            None,
        )

    monkeypatch.setattr(agent, "_run_completion", _fake)
    with patch.object(agent, "execute_tool", MagicMock(return_value="ok")):
        run_agent("t", max_steps=4, session_file=str(workspace.session))
    # The run finished normally; the failure is in the log, not on the console.
    assert "Done." in capsys.readouterr().out
    text = workspace.log.read_text(encoding="utf-8")
    assert "handover file could not be written" in text


def test_an_empty_work_log_still_hands_over(workspace, monkeypatch):
    """A run with no recorded work says so, rather than writing nothing."""
    budget = StepBudget(
        100, task="t", handover_file=str(workspace.handover), warn_fraction=0.5
    )
    notes = budget.render(step=50)
    assert "(no tool calls were recorded)" in notes
    assert "Stopped after step" in notes


def test_read_handover_tolerates_anything(tmp_path):
    """A missing, empty or unreadable handover file is simply "no notes"."""
    from coding_agent.agent import read_handover

    assert read_handover(str(tmp_path / "nope.md")) == ""
    path = tmp_path / "handover.md"
    path.write_text("  notes  ", encoding="utf-8")
    assert read_handover(str(path)) == "notes"
    # A directory is not a readable notes file.
    assert read_handover(str(tmp_path)) == ""


def test_a_ctrl_c_after_the_threshold_hands_over(workspace, monkeypatch):
    """An interrupt is how a long run really ends: notes and checkpoint survive."""
    monkeypatch.setattr(config, "STEP_WARN_FRACTION", 0.5)
    monkeypatch.setattr(agent, "STEP_WARN_FRACTION", 0.5)
    monkeypatch.chdir(workspace.directory)

    counter = {"n": 0}

    def _fake(console, messages, effort, model, step_no=None):
        counter["n"] += 1
        if counter["n"] == 2:
            raise KeyboardInterrupt  # the operator gives up mid-run
        return (
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"c{counter['n']}",
                        "type": "function",
                        "function": {
                            "name": "run_shell",
                            "arguments": json.dumps(
                                {"command": f"echo {counter['n']}"}
                            ),
                        },
                    }
                ],
            },
            "",
            None,
        )

    monkeypatch.setattr(agent, "_run_completion", _fake)
    with (
        patch.object(agent, "execute_tool", MagicMock(return_value="ok")),
        pytest.raises(KeyboardInterrupt),
    ):
        run_agent("t", max_steps=4, session_file=str(workspace.session))

    # The checkpoint is there (the run was interrupted, not finished) ...
    assert workspace.session.exists()
    # ... and so are the notes, because the run was already past the threshold.
    notes = workspace.handover.read_text(encoding="utf-8")
    assert "echo 1" in notes


def test_a_handover_turn_goes_before_a_non_tool_tail(workspace, monkeypatch):
    """A replayed history that does not end on a tool result still gets the notes."""
    monkeypatch.setattr(config, "STEP_WARN_FRACTION", 0.75)
    monkeypatch.setattr(agent, "STEP_WARN_FRACTION", 0.75)
    monkeypatch.chdir(workspace.directory)
    # A checkpoint whose conversation ends on an assistant turn with *no* tool
    # calls (the shape a re-requested step leaves behind).
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "do the thing"},
        {"role": "assistant", "content": "an earlier thought", "tool_calls": []},
        {"role": "user", "content": "do the thing"},
        {"role": "assistant", "content": "thinking out loud", "tool_calls": []},
    ]
    session.save_session(
        str(workspace.session), task="do the thing", step=2, messages=messages
    )
    workspace.handover.write_text(
        "# notes\n\n- step 1: **run_shell** -> ok", encoding="utf-8"
    )

    sent: list = []

    def _fake(console, msgs, effort, model, step_no=None):
        sent.append(json.loads(json.dumps(msgs, default=str)))
        return {"role": "assistant", "content": "Done.", "tool_calls": []}, "", None

    monkeypatch.setattr(agent, "_run_completion", _fake)
    run_agent("do the thing", session_file=str(workspace.session))
    payload = sent[0]
    # The notes are in there exactly once (a resumed conversation ends on an
    # assistant turn here, so the turn is inserted before that block rather than
    # appended after it) ...
    notes_turns = [
        m for m in payload if "handed its work over" in str(m.get("content") or "")
    ]
    assert len(notes_turns) == 1
    assert notes_turns[0]["role"] == "user"
    # ... and the history is still one the proxy accepts: nothing orphaned.
    from coding_agent.compaction import _replay_valid

    assert _replay_valid(payload)


def test_a_handover_survives_a_checkpoint_that_could_not_be_resumed(
    workspace, monkeypatch
):
    """The notes outlive the checkpoint: they are the only record of lost work."""
    monkeypatch.setattr(config, "STEP_WARN_FRACTION", 0.75)
    monkeypatch.setattr(agent, "STEP_WARN_FRACTION", 0.75)
    monkeypatch.chdir(workspace.directory)
    # A checkpoint that is not a session state at all (it gets quarantined) ...
    workspace.session.write_text("{ not json", encoding="utf-8")
    # ... but the notes of the run that left it are there.
    workspace.handover.write_text(
        "# Handover\n\n- step 1: **run_shell** (echo hi) -> hi", encoding="utf-8"
    )

    sent: list = []

    def _fake(console, msgs, effort, model, step_no=None):
        sent.append(json.loads(json.dumps(msgs, default=str)))
        return {"role": "assistant", "content": "Done.", "tool_calls": []}, "", None

    monkeypatch.setattr(agent, "_run_completion", _fake)
    run_agent("do the thing", session_file=str(workspace.session))
    payload = sent[0]
    # The run starts fresh (no replayed conversation) yet still receives them.
    assert [m["role"] for m in payload] == ["system", "user", "user"]
    assert "run_shell" in payload[-1]["content"]


def test_a_resume_past_the_limit_does_not_run_or_overwrite(
    workspace, monkeypatch, capsys
):
    """A resumed run whose saved step is past its own limit says so, and changes nothing.

    A checkpoint taken by a run with a *larger* budget than this one starts at a
    step that is already at or past this run's cap. That is not "reached the
    maximum" -- no step was run -- and above all it must not overwrite the
    handover the earlier run left: the notes are the only thing the next start
    has to go on.
    """
    monkeypatch.setattr(config, "STEP_WARN_FRACTION", 0.75)
    monkeypatch.setattr(agent, "STEP_WARN_FRACTION", 0.75)
    monkeypatch.chdir(workspace.directory)
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "do the thing"},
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
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
    ]
    # The earlier run's checkpoint: it stopped at step 9 of a bigger budget.
    session.save_session(
        str(workspace.session), task="do the thing", step=9, messages=messages
    )
    workspace.handover.write_text(
        "# the notes of the run that stopped at 9", encoding="utf-8"
    )

    def _fake(console, msgs, effort, model, step_no=None):  # pragma: no cover
        raise AssertionError("no step may be run")

    monkeypatch.setattr(agent, "_run_completion", _fake)
    run_agent("do the thing", max_steps=5, session_file=str(workspace.session))

    out = capsys.readouterr().out
    assert "Nothing to do" in out
    assert "past this run's limit" in out
    # Nothing was run, and the earlier run's notes are untouched.
    assert workspace.handover.read_text(encoding="utf-8") == (
        "# the notes of the run that stopped at 9"
    )
    assert workspace.session.exists()
    text = workspace.log.read_text(encoding="utf-8")
    assert "already at or past this run's limit" in text
