"""Unit tests for conversation compaction (``coding_agent/compaction.py``).

These never hit the proxy: strategy scoring is pure, the trim strategy is
deterministic, and the summarization strategy is exercised against a stubbed
OpenAI client.
"""

from types import SimpleNamespace

import pytest

from coding_agent import compaction
from coding_agent.compaction import (
    CompactionResult,
    _summarize_with_model,
    _trim_turns,
    choose_strategy,
    compact_conversation,
    score_strategy,
    summarize_old_turns,
)
from coding_agent.tokenizer import tokens_in_messages


def _sys(content="You are a helpful assistant."):
    return {"role": "system", "content": content}


def _user(content="Do the task."):
    return {"role": "user", "content": content}


def _assistant(content, tool_calls=None):
    return {"role": "assistant", "content": content, "tool_calls": tool_calls or []}


def _tool(content, call_id="call_1"):
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def _big(n=500):
    return "word " * n


def _tool_call(call_id, name="run_shell"):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": "{}"},
    }


def _conversation():
    """A realistic conversation at the start of a step.

    It starts with the system prompt + user task and *ends on the previous
    step's last tool result* -- exactly the shape ``_maybe_compact`` always
    sees, because compaction runs before the next completion request.
    """
    return [
        _sys(),
        _user("task"),
        _assistant("older turn", [_tool_call("c1")]),
        _tool(_big(), "c1"),
        _assistant("recent turn", [_tool_call("c2")]),
        _tool(_big(), "c2"),
    ]


def assert_replay_valid(messages):
    """Every ``tool`` message must answer a call on a preceding assistant turn.

    OpenAI-compatible APIs reject a ``tool`` message whose ``tool_call_id``
    does not match a ``tool_calls`` entry on an earlier assistant message; this
    is the invariant every compaction must preserve.
    """
    open_ids: set[str] = set()
    for m in messages:
        role = m.get("role")
        if role == "assistant":
            open_ids.update(c["id"] for c in m.get("tool_calls") or [])
        elif role == "tool":
            assert m["tool_call_id"] in open_ids, f"orphaned tool result: {m!r}"


class _StubClient:
    """A stand-in whose ``client.chat.completions.create`` returns ``content``."""

    def __init__(self, content: str):
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
                )
            )
        )


# --------------------------------------------------------------------------- #
# Strategy scoring
# --------------------------------------------------------------------------- #
class TestScoreStrategy:
    def test_summarize_scores_zero_when_unsupported(self):
        assert score_strategy("summarize", supported=False, max_context=1000) == 0.0

    def test_summarize_scores_high_when_supported(self):
        assert score_strategy("summarize", supported=True, max_context=1000) == 90.0

    def test_trim_scores_medium_when_unsupported(self):
        assert score_strategy("trim", supported=False, max_context=1000) == 60.0

    def test_trim_scores_high_when_recent_dominates(self):
        # When > 90% of the budget already sits in the kept turns, trimming
        # loses the least, so it becomes the better option.
        assert score_strategy("trim", supported=True, max_context=32768) == 100.0

    def test_trim_scores_medium_when_recent_does_not_dominate(self):
        assert score_strategy("trim", supported=True, max_context=262144) == 60.0


class TestChooseStrategy:
    def test_prefers_summarize_when_supported(self):
        assert choose_strategy([], budget=0, max_context=1000, supported=True) == (
            "summarize"
        )

    def test_falls_back_to_trim_when_unsupported(self):
        # summarize scores 0 when unsupported; trim scores 60, so trim wins.
        assert choose_strategy([], budget=0, max_context=1000, supported=False) == (
            "trim"
        )


# --------------------------------------------------------------------------- #
# Trim strategy
# --------------------------------------------------------------------------- #
class TestTrimTurns:
    def test_noop_when_within_budget(self):
        msgs = _conversation()
        assert _trim_turns(msgs, budget=10_000, max_context=10_000) == msgs

    def test_noop_with_single_message(self):
        assert _trim_turns([_user("only")], budget=1, max_context=1) == [_user("only")]

    def test_trims_oldest_turn_keeps_replay_valid_tail(self):
        # The conversation ends on a tool result (as it does at every step
        # start); trimming must keep that result AND its answering assistant
        # turn, or the tool result is orphaned and the proxy rejects it.
        msgs = _conversation()
        result = _trim_turns(msgs, budget=10, max_context=10_000)
        # The conversation got shorter, but stays valid to send.
        assert len(result) < len(msgs)
        assert result[0]["role"] == "system"
        assert result[1]["content"] == "task"
        # The recent tail: the last assistant turn and its tool result.
        assert result[-2]["role"] == "assistant"
        assert result[-1]["role"] == "tool"
        assert_replay_valid(result)

    def test_keeps_system_prompt_and_user_task(self):
        msgs = _conversation()
        result = _trim_turns(msgs, budget=1, max_context=10_000)
        # The system prompt and the user task are never dropped, even under an
        # aggressive budget that drops every trimmable middle turn.
        assert [m["role"] for m in result] == ["system", "user", "assistant", "tool"]
        assert result[1]["content"] == "task"
        assert_replay_valid(result)

    def test_uncompactable_when_protected_suffix_exceeds_budget(self):
        # When the protected suffix alone exceeds the budget there is nothing
        # left to drop: trim returns head + tail and drops no middle turn.
        msgs = _conversation()
        result = _trim_turns(msgs, budget=0, max_context=1)
        assert result[0]["role"] == "system"
        assert result[1]["content"] == "task"
        assert result[-2]["role"] == "assistant"
        assert result[-1]["role"] == "tool"
        assert_replay_valid(result)


# --------------------------------------------------------------------------- #
# Summarization strategy
# --------------------------------------------------------------------------- #
class TestSummarizeOldTurns:
    def test_raises_when_only_system_turns(self):
        with pytest.raises(RuntimeError, match="no non-system turns"):
            summarize_old_turns([_sys()], budget=1, max_context=1)

    def test_replaces_old_turns_with_summary(self, monkeypatch):
        monkeypatch.setattr(
            compaction, "_summarize_with_model", lambda old, prompt: "SUMMARY"
        )
        msgs = _conversation()
        result = summarize_old_turns(msgs, budget=10, max_context=10_000)

        assert result.summary == "SUMMARY"
        # The original user task is intact (index 1), and the summary was
        # inserted after it, before the replay-valid recent tail.
        assert [m["role"] for m in result.messages] == [
            "system",
            "user",
            "user",
            "assistant",
            "tool",
        ]
        assert result.messages[1]["content"] == "task"
        # The last assistant turn and its tool result survive together.
        assert result.messages[-2]["role"] == "assistant"
        assert result.messages[-1]["role"] == "tool"
        assert_replay_valid(result.messages)

    def test_does_not_summarize_task_or_recent_tail(self, monkeypatch):
        called = {}

        def fake_summarize(old, prompt):
            called["old"] = old
            return "SUMMARY"

        monkeypatch.setattr(compaction, "_summarize_with_model", fake_summarize)
        msgs = _conversation()
        summarize_old_turns(msgs, budget=10, max_context=10_000)
        # Only the older (first) assistant/tool pair is summarised: the user
        # task (index 1) and the replay-valid recent tail are never in `old`.
        assert [m["role"] for m in called["old"]] == ["assistant", "tool"]
        assert all(m["content"] != "task" for m in called["old"])


class TestSummarizeWithModel:
    def test_returns_summary_text(self, monkeypatch):
        monkeypatch.setattr(
            compaction.config,
            "client",
            _StubClient("A concise summary of the prior work."),
        )
        monkeypatch.setattr(compaction.config, "MODEL", "test-model")

        summary = _summarize_with_model([_user("do the task")], "Summarise this.")
        assert summary == "A concise summary of the prior work."

    def test_raises_on_empty_summary(self, monkeypatch):
        monkeypatch.setattr(compaction.config, "client", _StubClient(""))
        monkeypatch.setattr(compaction.config, "MODEL", "test-model")

        with pytest.raises(RuntimeError, match="empty"):
            _summarize_with_model([_user("x")], "prompt")


# --------------------------------------------------------------------------- #
# Regression: compaction must keep a replay-valid suffix (no orphaned tools)
# --------------------------------------------------------------------------- #
class TestNoOrphanedToolResults:
    """Compacting a conversation whose last message is a tool result (the state
    at every step start) must keep every ``tool`` message paired with the
    preceding assistant turn whose ``tool_calls`` it answers. Previously only
    ``messages[-1:]`` was protected, so the answering assistant turn was
    dropped and the next request after compaction was rejected by the proxy."""

    def test_trim_compaction_keeps_tool_results_answered(self):
        msgs = _conversation()
        result = compact_conversation(
            msgs, budget=10, max_context=10_000, supported=False
        )
        assert result.strategy == "trim"
        # The list is mutated in place; every tool result in it is answered by
        # a preceding assistant call.
        assert_replay_valid(msgs)

    def test_summarize_compaction_keeps_tool_results_answered(self, monkeypatch):
        monkeypatch.setattr(
            compaction, "_summarize_with_model", lambda old, prompt: "SUMMARY"
        )
        msgs = _conversation()
        result = compact_conversation(
            msgs, budget=100, max_context=10_000, supported=True
        )
        assert result.strategy == "summarize"
        assert_replay_valid(msgs)
        # The original user task survives verbatim, not only via the summary.
        assert any(m["role"] == "user" and m["content"] == "task" for m in msgs)


# --------------------------------------------------------------------------- #
# compact_conversation
# --------------------------------------------------------------------------- #
class TestCompactConversation:
    def test_returns_result(self, monkeypatch):
        monkeypatch.setattr(
            compaction, "_summarize_with_model", lambda old, prompt: "SUMMARY"
        )
        msgs = _conversation()
        result = compact_conversation(
            msgs, budget=100, max_context=10_000, supported=True
        )
        assert isinstance(result, CompactionResult)
        assert result.strategy == "summarize"
        assert result.summary == "SUMMARY"

    def test_mutation_is_in_place(self, monkeypatch):
        monkeypatch.setattr(compaction, "_trim_turns", lambda msgs, **kw: msgs[:1])
        msgs = [_sys(), _assistant("a"), _user("task")]
        result = compact_conversation(
            msgs, budget=1, max_context=10_000, supported=False
        )
        # The list was mutated in place: same object, now one message long.
        assert len(msgs) == 1
        assert result.kept_count == 1

    def test_raises_when_no_reduction(self):
        msgs = [_sys(), _user("task")]
        with pytest.raises(RuntimeError, match="did not reduce"):
            compact_conversation(msgs, budget=1, max_context=10_000, supported=False)

    def test_dropped_tokens_is_positive(self, monkeypatch):
        monkeypatch.setattr(
            compaction, "_summarize_with_model", lambda old, prompt: "SUMMARY"
        )
        msgs = _conversation()
        result = compact_conversation(
            msgs, budget=100, max_context=10_000, supported=True
        )
        assert result.dropped_tokens > 0

    def test_trim_reduces_token_count(self):
        msgs = [_sys(), _assistant(_big()), _tool(_big()), _user("task")]
        result = compact_conversation(
            msgs, budget=10, max_context=10_000, supported=False
        )
        assert result.strategy == "trim"
        assert result.dropped_tokens > 0
        assert tokens_in_messages(msgs) < tokens_in_messages(
            [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Do the task."},
                {"role": "assistant", "content": _big(), "tool_calls": []},
                {"role": "tool", "tool_call_id": "call_1", "content": _big()},
                {"role": "user", "content": "task"},
            ]
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
