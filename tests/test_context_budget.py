"""Regression tests for the context-window budget (``fail.txt``).

A run in this repo spent **500 steps** and reached ``config.MAX_STEPS`` with the
console printing ``step 500 context: 269,418 / 262,144 tokens (102.8%)`` -- past
the window it was supposed to protect -- and compaction **never fired once**.
The cause was not a broken strategy but a broken *trigger*: the loop decided
whether to compact on a ``cl100k_base`` count (228,715) while the proxy reported
``prompt_tokens=268,907`` for the very same payload. ``COMPACT_MARGIN`` (32,768)
was smaller than that 40,192-token discrepancy, so the margin was consumed by
the miscount and the budget check read "there is headroom" at every step.

These tests pin the four things that now prevent that ending:

* the compaction trigger measures the payload the way the proxy does
  (:class:`coding_agent.agent.PayloadSize`, ``config.TRUST_PROXY_TOKENS``);
* the margin *scales* with the payload, so a fixed constant cannot be outgrown
  (``config.COMPACT_MARGIN_FACTOR`` / ``config.compact_budget``);
* a step at or over the context window is *loud* -- a red subtitle and a
  ``WARNING`` in the log, not a dim grey percentage nobody reads;
* the step cap and a resume that starts past its own limit both name the exact
  remedy (``config.MAX_STEPS`` above N), instead of leaving the operator to
  discover by raising it that the resumed run then does nothing.
"""

import logging

import pytest
from openai.types import CompletionUsage
from openai.types.chat import ChatCompletionMessageParam
from rich.console import Console

from coding_agent import agent, config
from coding_agent.agent import PayloadSize, _context_subtitle
from coding_agent.compaction import CompactionResult


def _usage(prompt_tokens: int) -> CompletionUsage:
    """A real ``CompletionUsage``: the loop only reads ``prompt_tokens``."""
    return CompletionUsage(
        completion_tokens=0,
        prompt_tokens=prompt_tokens,
        total_tokens=prompt_tokens,
    )


def _conversation() -> list[ChatCompletionMessageParam]:
    """A short but replay-valid conversation (a head, a turn, its result)."""
    return [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {
            "role": "assistant",
            "content": "hi",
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


@pytest.fixture
def console():
    """A console that discards its output (these tests assert on numbers)."""
    import io

    return Console(file=io.StringIO(), width=200)


@pytest.fixture
def isolated_log(tmp_path, monkeypatch):
    """Send the log to a per-test file, never the repository's real one."""
    path = tmp_path / "log.txt"
    monkeypatch.setattr(config, "LOG_FILE", str(path))
    agent.logger.setup_logging(str(path))
    return path


# --------------------------------------------------------------------------- #
# PayloadSize: the single source of truth for "how big is this payload".
# --------------------------------------------------------------------------- #
def test_payload_size_uses_the_proxy_count_when_it_is_the_bigger_one():
    """The fail.txt numbers: 228,715 local against 268,907 from the proxy.

    The old code budgeted on the local count and saw 228,715 < 229,376 --
    "there is headroom" -- while the proxy was already 6,774 tokens past the
    262,144 window. The measurement the loop acts on has to be the proxy's.
    """
    size = PayloadSize(228715)
    size.observe(228715, _usage(268907))

    assert size.local == 228715
    assert size.proxy == 268907
    # Over the budget the run actually had (262,144 - 32,768 = 229,376).
    assert size.used > 229376
    assert size.used == 268907


def test_payload_size_adds_the_tokens_appended_after_the_proxy_measured():
    """Turns appended since the measurement count on top of the proxy's number."""
    size = PayloadSize(1000)
    size.observe(1000, _usage(2000))
    # The step appended 500 more tokens of tool results.
    assert size.sync(2500) == 2500
    assert size.used == 2500


def test_payload_size_never_reports_less_than_the_local_count():
    """A stale proxy number must not understate a payload that has grown.

    ``max(proxy + delta, local)``: if the local count alone is already larger
    than what the proxy reported, the local count is what the payload is.
    """
    size = PayloadSize(10)
    size.observe(10, _usage(100))
    # The conversation grows far past the proxy's last measurement.
    assert size.sync(5000) == 5000
    assert size.used == 5000


def test_payload_size_keeps_the_largest_report_the_proxy_made():
    """A smaller later report does not mean the window has room again.

    A re-rendered prompt can come back smaller; the *largest* count is the one
    that says how much of the window the conversation really occupies.
    """
    size = PayloadSize(100)
    size.observe(100, _usage(5000))
    size.observe(100, _usage(3000))
    assert size.proxy == 5000


def test_payload_size_falls_back_to_the_local_count_without_usage():
    """No usage reported (a proxy that omits it) means the local count decides."""
    size = PayloadSize(1000)
    size.observe(1000, None)
    assert size.proxy is None
    assert size.sync(1500) == 1500
    assert size.used == 1500


def test_payload_size_ignores_the_proxy_when_the_trust_is_turned_off(monkeypatch):
    """``TRUST_PROXY_TOKENS = False`` restores the pre-fix behaviour exactly."""
    monkeypatch.setattr(config, "TRUST_PROXY_TOKENS", False)
    size = PayloadSize(228715)
    size.observe(228715, _usage(268907))
    assert size.used == 228715


def test_payload_size_trusts_the_proxy_by_default():
    """The knob is on: the proxy's measurement is the one the loop acts on."""
    assert config.TRUST_PROXY_TOKENS is True
    size = PayloadSize(228715)
    size.observe(228715, _usage(268907))
    assert size.used == 268907


# --------------------------------------------------------------------------- #
# The budget and the margin.
# --------------------------------------------------------------------------- #
def test_compact_budget_is_the_window_minus_the_margin():
    """The one definition of "fits": ``max_context - compact_margin(...)``."""
    window = 262144
    budget = config.compact_budget(window, 1000)
    assert budget == window - config.compact_margin(1000)
    assert budget < window


def test_compact_margin_grows_with_the_payload():
    """A fixed 32,768 was smaller than the gap the loop had already measured."""
    small = config.compact_margin(1000)
    large = config.compact_margin(228715)
    assert large > small
    # The measured fail.txt gap was 40,192 tokens at 228,715; the scaling margin
    # has to cover more than the old flat constant at that size.
    assert config.COMPACT_MARGIN_FACTOR > 0
    assert large >= config.COMPACT_MARGIN
    assert large > config.COMPACT_MARGIN


def test_compact_budget_leaves_a_positive_budget_on_a_small_window():
    """The margin is capped at half the window, so a small window still works.

    A zero or negative budget makes every compaction report "nothing can be
    compacted to fit" and change nothing -- the very failure mode the guard
    exists to prevent, hit from the other side.
    """
    for window in (1024, 2048, 8192, 65536, 262144, 1048576):
        budget = config.compact_budget(window, 100000)
        assert budget > 0, f"window {window} left no budget at all"
        assert budget <= window


def test_compact_budget_is_never_negative():
    """Even a nonsensical window leaves a budget of zero, not a negative one."""
    assert config.compact_budget(0, 10**9) == 0
    assert config.compact_budget(1, 10**9) >= 0


# --------------------------------------------------------------------------- #
# The trigger takes the measurement from the caller.
# --------------------------------------------------------------------------- #
def test_maybe_compact_uses_the_provided_measurement(console, monkeypatch):
    """``used_tokens`` is what the trigger budgets against, not a local count.

    The payload is *under* the local budget here, so a trigger that counted it
    locally would do nothing; the caller's (proxy) number is over the budget, so
    compaction has to run.
    """
    messages = _conversation()
    called = []

    def _compact(*a, **k):
        called.append(1)
        return CompactionResult(
            strategy="trim",
            dropped_tokens=1,
            kept_count=len(messages),
            reason="stub",
            messages=messages,
        )

    monkeypatch.setattr(agent, "compact_conversation", _compact)
    # The local count fits a generous budget; the caller's (proxy) number is over
    # it. Only a trigger that reads ``used_tokens`` can see the difference.
    window = 262144
    generous = window - config.compact_margin(window)
    result = agent._maybe_compact(
        console,
        messages,
        window,
        model="stub",
        budget=generous,
        used_tokens=generous + 1,
        supported=False,
    )
    assert called, "the trigger ignored the caller's measurement"
    assert result is not None


def test_maybe_compact_does_nothing_while_within_budget(console, monkeypatch):
    """No compaction is attempted when the measurement fits the budget."""

    def _boom(*a, **k):
        raise AssertionError("compaction ran while the payload fit the budget")

    monkeypatch.setattr(agent, "compact_conversation", _boom)
    messages = _conversation()
    window = 262144
    assert (
        agent._maybe_compact(
            console,
            messages,
            window,
            model="stub",
            budget=window - config.compact_margin(window),
            used_tokens=10,
        )
        is None
    )


def test_maybe_compact_falls_back_to_counting_locally(console, monkeypatch):
    """No ``used_tokens`` (a forced compaction, a test) counts the payload itself."""
    messages = _conversation()
    seen = {}

    def _spy(*a, **k):
        seen["called"] = True
        return CompactionResult(
            strategy="trim",
            dropped_tokens=1,
            kept_count=len(messages),
            reason="stub",
            messages=messages,
        )

    monkeypatch.setattr(agent, "compact_conversation", _spy)
    # A budget below any local count is over, so it must compact.
    agent._maybe_compact(
        console,
        messages,
        262144,
        model="stub",
        budget=1,
        force=True,
        supported=False,
    )
    assert seen.get("called")


# --------------------------------------------------------------------------- #
# A step over the context window has to be loud.
# --------------------------------------------------------------------------- #
def test_the_context_subtitle_flags_a_step_over_the_window():
    """``102.8%`` in dim grey was printed for 125 steps and nobody acted on it."""
    markup = _context_subtitle(500, 269418, 262144)
    assert "OVER the window" in markup
    assert "red" in markup


def test_the_context_subtitle_flags_a_step_near_full():
    """90% of the window is worth a yellow warning before it overflows."""
    markup = _context_subtitle(1, 240000, 262144)
    assert "nearly full" in markup
    assert "yellow" in markup


def test_the_context_subtitle_is_quiet_while_there_is_room():
    """A normal step stays dim: the warning has to mean something."""
    markup = _context_subtitle(1, 6040, 262144)
    assert "OVER" not in markup
    assert "nearly full" not in markup
    assert "dim" in markup


def test_a_step_over_the_window_is_logged_as_a_warning(isolated_log):
    """The percentage the operator sees is logged at ``WARNING``, not ``INFO``."""
    agent._log_context(500, 269418, 262144)
    text = isolated_log.read_text(encoding="utf-8")
    assert "WARNING" in text
    assert "OVER the context window" in text
    assert "269,418" in text


def test_a_normal_step_is_logged_at_info(isolated_log):
    """A step with room does not cry wolf."""
    agent._log_context(1, 6040, 262144)
    text = isolated_log.read_text(encoding="utf-8")
    assert "WARNING" not in text
    assert "6,040" in text


def test_the_log_records_the_over_window_line_at_warning_level(isolated_log):
    """The level is a real ``logging`` level, not a word inside the message.

    ``caplog`` cannot see this logger (it sets ``propagate = False`` and writes
    to a file), so the record is captured with a handler of its own.
    """
    records = []

    class _Capture(logging.Handler):
        def emit(self, record):
            records.append(record)

    handler = _Capture()
    target = logging.getLogger("coding_agent")
    target.addHandler(handler)
    try:
        agent._log_context(500, 269418, 262144)
    finally:
        target.removeHandler(handler)

    assert [r.levelno for r in records] == [logging.WARNING]
    assert "OVER the context window" in records[0].getMessage()


# --------------------------------------------------------------------------- #
# The step cap names the remedy.
# --------------------------------------------------------------------------- #
def test_the_cap_message_names_the_exact_limit_to_raise(workspace, monkeypatch, capsys):
    """The cap used to say only "raise config.MAX_STEPS" -- with no number.

    The operator raised it by hand and discovered the resumed run then starts
    *past* its own limit and runs no step. The message has to give the number.
    """
    _run_to_cap(workspace, monkeypatch, max_steps=4)
    out = capsys.readouterr().out
    assert "reached the maximum of 4 steps" in out
    assert "config.MAX_STEPS" in out
    # A concrete number, not just "raise it".
    assert "above 4" in out or "at least 5" in out


def test_a_resume_past_its_own_limit_names_the_number(workspace, monkeypatch, capsys):
    """A checkpoint taken by a run with a larger budget: say what to set."""

    from coding_agent import session as session_mod

    session_mod.save_session(
        str(workspace.session),
        task="do the thing",
        step=9,
        messages=[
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
        ],
    )
    ran = []

    def _fake(console, messages, reasoning_effort, model, step_no=None):
        ran.append(step_no)
        return {"role": "assistant", "content": "done", "tool_calls": []}, "", None

    monkeypatch.setattr(agent, "_run_completion", _fake)
    from unittest.mock import MagicMock, patch

    with patch.object(agent, "execute_tool", MagicMock(return_value="ok")):
        agent.run_agent(
            "do the thing", max_steps=5, session_file=str(workspace.session)
        )

    out = capsys.readouterr().out
    assert "Nothing to do" in out
    assert "config.MAX_STEPS" in out
    # The exact step this checkpoint re-enters (saved step 9 -> step 10). Rich
    # wraps at 80 columns, so the words may straddle a newline.
    flat = " ".join(out.split())
    assert "at least 10" in flat
    # And no step was run.
    assert ran == []


# --------------------------------------------------------------------------- #
# Helpers.
# --------------------------------------------------------------------------- #
def _run_to_cap(workspace, monkeypatch, *, max_steps):
    """Run the loop to its cap, asking for a tool every step."""
    import json
    from unittest.mock import MagicMock, patch

    counter = {"n": 0}

    def _fake(console, messages, reasoning_effort, model, step_no=None):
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
                            "arguments": json.dumps({"command": "echo 1"}),
                        },
                    }
                ],
            },
            "",
            None,
        )

    monkeypatch.setattr(agent, "_run_completion", _fake)
    monkeypatch.chdir(workspace.directory)
    with patch.object(agent, "execute_tool", MagicMock(return_value="ok")):
        agent.run_agent(
            "do the thing", max_steps=max_steps, session_file=str(workspace.session)
        )


@pytest.fixture
def workspace(tmp_path):
    """A throwaway directory with a checkpoint path and a log path."""

    class _WS:
        def __init__(self, directory):
            self.directory = directory
            self.session = directory / "session.json"
            self.handover = directory / "handover.md"

    ws = _WS(tmp_path)
    return ws
