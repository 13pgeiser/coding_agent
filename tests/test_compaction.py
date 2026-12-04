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
        msgs = [_sys(), _user("task")]
        result = _trim_turns(msgs, budget=10_000, max_context=10_000)
        assert result == msgs

    def test_noop_with_single_message(self):
        assert _trim_turns([_user("only")], budget=1, max_context=1) == [_user("only")]

    def test_trims_oldest_turn(self):
        # Two turns that together exceed the budget; the oldest (the assistant
        # turn) is dropped, keeping system prompt + last turn.
        msgs = [_sys(), _assistant(_big()), _tool(_big()), _user("task")]
        result = _trim_turns(msgs, budget=10, max_context=10_000)
        # Last message (the task) is always retained.
        assert result[-1]["content"] == "task"
        # The conversation got shorter.
        assert len(result) < len(msgs)

    def test_keeps_system_prompt(self):
        msgs = [_sys(), _assistant(_big()), _tool(_big()), _user("task")]
        result = _trim_turns(msgs, budget=10, max_context=10_000)
        # The system prompt is never dropped, even under an aggressive budget.
        assert result[0]["role"] == "system"
        assert result[-1]["content"] == "task"

    def test_keeps_recent_turns_when_many(self):
        msgs = [
            _sys(),
            _assistant(_big()),
            _tool(_big()),
            _assistant(_big()),
            _user("task"),
        ]
        result = _trim_turns(msgs, budget=10, max_context=10_000)
        assert result[0]["role"] == "system"
        assert result[-1]["content"] == "task"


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
        msgs = [_sys(), _assistant("old"), _tool("res"), _user("task")]
        result = summarize_old_turns(msgs, budget=10, max_context=10_000)

        assert result.summary == "SUMMARY"
        # The last turn is intact and the summary was inserted before it.
        assert result.messages[-1]["content"] == "task"
        # Old assistant/tool turns are gone; only system + last + summary remain.
        roles = [m["role"] for m in result.messages]
        assert "assistant" not in roles
        assert "tool" not in roles
        assert sum(1 for m in result.messages if m["role"] == "user") == 2

    def test_does_not_summarize_last_turn(self, monkeypatch):
        called = {}

        def fake_summarize(old, prompt):
            called["old"] = old
            return "SUMMARY"

        monkeypatch.setattr(compaction, "_summarize_with_model", fake_summarize)
        summarize_old_turns([_sys(), _user("task")], budget=1, max_context=1)
        # The last (task) turn is never part of what is summarised.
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
# compact_conversation
# --------------------------------------------------------------------------- #
class TestCompactConversation:
    def test_returns_result(self, monkeypatch):
        monkeypatch.setattr(
            compaction, "_summarize_with_model", lambda old, prompt: "SUMMARY"
        )
        msgs = [_sys(), _assistant("a"), _tool("b"), _user("task")]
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
        msgs = [_sys(), _assistant(_big()), _tool(_big()), _user("task")]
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
