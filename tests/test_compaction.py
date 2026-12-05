"""Unit tests for conversation compaction (``coding_agent/compaction.py``).

These never hit the proxy: strategy scoring is pure, the trim strategy is
deterministic, and the summarization strategy is exercised against a stubbed
OpenAI client.
"""

from types import SimpleNamespace

import pytest

from coding_agent import compaction
from coding_agent.compaction import (
    CompactionError,
    CompactionResult,
    _strategy_candidates,
    _summarize_with_model,
    _trim_turns,
    choose_strategy,
    compact_conversation,
    score_strategy,
    summarize_old_turns,
)
from coding_agent.tokenizer import count_tokens as _token_count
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
                create=lambda **kwargs: _Reply(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
                )
            )
        )


class _Reply(SimpleNamespace):
    """A minimal stand-in for the proxy's chat-completion reply."""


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
def _summarizer(summary: str, *, calls: dict | None = None):
    """A stand-in for ``_summarize_with_model`` returning ``summary``.

    Accepts (and ignores) any extra keyword arguments, so the strategy may pass
    the compaction budget along without changing what the stub has to provide.
    """

    def fake(old, prompt, **kwargs):
        if calls is not None:
            calls["old"] = old
            calls["prompt"] = prompt
        return summary

    return fake


class TestSummarizeOldTurns:
    def test_raises_when_only_system_turns(self):
        with pytest.raises(RuntimeError, match="no non-system turns"):
            summarize_old_turns([_sys()], budget=1, max_context=1)

    def test_replaces_old_turns_with_summary(self, monkeypatch):
        monkeypatch.setattr(compaction, "_summarize_with_model", _summarizer("SUMMARY"))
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

        def fake_summarize(old, prompt, **kwargs):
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
        monkeypatch.setattr(compaction, "_summarize_with_model", _summarizer("SUMMARY"))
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
        monkeypatch.setattr(compaction, "_summarize_with_model", _summarizer("SUMMARY"))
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
        monkeypatch.setattr(compaction, "_summarize_with_model", _summarizer("SUMMARY"))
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


# --------------------------------------------------------------------------- #
# Regression: a strategy that fails is a fallback, never a dead run
#
# Compaction runs against a *local* proxy whose behaviour the loop cannot trust,
# and the ``summarize`` strategy is the only one that talks to it. Every way that
# call can fail -- a 5xx, a connection reset, a timeout, a reply with no
# choices, an empty or truncated reply -- must be scored as "this strategy
# failed" so the deterministic ``trim`` strategy (which needs no proxy) gets its
# chance. Letting the SDK's own exception types, or a stray ``IndexError`` from
# ``response.choices[0]``, out of the summarize path used to escape the loop's
# fallback and abort the whole run.
# --------------------------------------------------------------------------- #
class _RaisingClient:
    """A stand-in whose every completion call raises ``exc``."""

    def __init__(self, exc: Exception):
        self.exc = exc

    def __getattr__(self, name):
        raise self.exc


class TestSummarizeProxyFailures:
    """``_summarize_with_model`` normalises *every* failure to ``CompactionError``."""

    @pytest.fixture(autouse=True)
    def _stub_model(self, monkeypatch):
        # The summarisation call resolves the model name first; stub it so no
        # proxy is needed.
        monkeypatch.setattr(compaction.proxy, "resolve_model", lambda model=None: "m")

    def test_sdk_status_error_is_normalised(self, monkeypatch):
        exc = RuntimeError("500 Internal Server Error from the proxy")
        monkeypatch.setattr(compaction.config, "client", _RaisingClient(exc))

        with pytest.raises(compaction.CompactionError, match="could not summarize"):
            _summarize_with_model([_user("do the task")], "Summarise this.")

    def test_sdk_connection_error_is_normalised(self, monkeypatch):
        monkeypatch.setattr(
            compaction.config,
            "client",
            _RaisingClient(ConnectionResetError("connection reset by peer")),
        )

        with pytest.raises(compaction.CompactionError, match="could not summarize"):
            _summarize_with_model([_user("do the task")], "Summarise this.")

    def test_original_failure_is_chained_for_the_log(self, monkeypatch):
        # The loop logs the failure; without the chain it would only see the
        # generic wrapper and never what the proxy actually did.
        exc = ConnectionResetError("connection reset by peer")
        monkeypatch.setattr(compaction.config, "client", _RaisingClient(exc))

        with pytest.raises(compaction.CompactionError) as caught:
            _summarize_with_model([_user("do the task")], "Summarise this.")
        assert caught.value.__cause__ is exc

    def test_empty_choices_is_not_an_index_error(self, monkeypatch):
        # ``response.choices[0]`` on an empty list used to raise ``IndexError``
        # straight out of the loop.
        monkeypatch.setattr(
            compaction.config,
            "client",
            SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(create=lambda **kw: _Reply(choices=[]))
                )
            ),
        )

        with pytest.raises(compaction.CompactionError, match="no summary text"):
            _summarize_with_model([_user("do the task")], "Summarise this.")

    def test_reply_without_text_is_rejected(self, monkeypatch):
        # A choice that carries no message / no content at all: unusable, but
        # never an ``AttributeError``.
        monkeypatch.setattr(
            compaction.config,
            "client",
            SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(
                        create=lambda **kw: _Reply(choices=[SimpleNamespace()])
                    )
                )
            ),
        )

        with pytest.raises(compaction.CompactionError, match="no summary text"):
            _summarize_with_model([_user("do the task")], "Summarise this.")

    def test_blank_summary_is_rejected(self, monkeypatch):
        monkeypatch.setattr(
            compaction.config,
            "client",
            SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(
                        create=lambda **kw: _Reply(
                            choices=[
                                SimpleNamespace(
                                    message=SimpleNamespace(content="   \n\t ")
                                )
                            ]
                        )
                    )
                )
            ),
        )

        with pytest.raises(compaction.CompactionError, match="empty summary"):
            _summarize_with_model([_user("do the task")], "Summarise this.")

    def test_truncated_summary_is_rejected(self, monkeypatch):
        # A reply far shorter than the messages it stands in for was truncated
        # by the proxy: keep the robust fallback instead of the fragment.
        monkeypatch.setattr(
            compaction.config,
            "client",
            _StubClient("Ok."),
        )

        with pytest.raises(compaction.CompactionError, match="truncated"):
            _summarize_with_model(
                [_assistant(_big())] * 4, "Summarise the following messages."
            )

    def test_over_budget_request_is_refused_before_it_is_sent(self, monkeypatch):
        # A summarisation request that overflows the context window is rejected
        # by the proxy, so it is never sent: the strategy fails up front and the
        # deterministic fallback runs instead.
        sent = []
        monkeypatch.setattr(
            compaction.config,
            "client",
            SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(
                        create=lambda **kw: (
                            sent.append(kw)
                            or _Reply(
                                choices=[
                                    SimpleNamespace(
                                        message=SimpleNamespace(
                                            content="A summary of the older turns."
                                        )
                                    )
                                ]
                            )
                        )
                    )
                )
            ),
        )

        with pytest.raises(compaction.CompactionError, match="do not fit"):
            _summarize_with_model([_assistant(_big())] * 2, "Summarise.", budget=10)
        assert sent == []


class TestStrategyFallback:
    """A failed (or unexpected) strategy must not cost the run."""

    def test_summarize_failure_falls_back_to_trim(self, monkeypatch):
        def boom(old, prompt, **kwargs):
            raise RuntimeError("the proxy could not summarize the older turns")

        monkeypatch.setattr(compaction, "_summarize_with_model", boom)
        msgs = _conversation()
        before = list(msgs)
        result = compact_conversation(
            msgs, budget=10, max_context=10_000, supported=True
        )

        assert result.strategy == "trim"
        assert result.dropped_tokens > 0
        assert len(msgs) < len(before)
        assert_replay_valid(msgs)
        # The fallback is reported, so the log / console can say why the best
        # strategy was not the one that ran.
        assert "summarize" in result.failures[0]

    def test_summarize_failure_of_any_type_still_compacts(self, monkeypatch):
        # ``compact_conversation`` must not depend on the failure being the type
        # this module raises: an ``AttributeError`` from a proxy that answered
        # something unexpected has to reach the same fallback.
        def boom(old, prompt, **kwargs):
            raise AttributeError("'ChatCompletion' object has no attribute 'choices'")

        monkeypatch.setattr(compaction, "_summarize_with_model", boom)
        msgs = _conversation()
        result = compact_conversation(
            msgs, budget=10, max_context=10_000, supported=True
        )

        assert result.strategy == "trim"
        assert_replay_valid(msgs)

    def test_summarize_is_not_called_with_nothing_to_summarize(self, monkeypatch):
        # The protected recent suffix already holds every turn after the task,
        # so there is nothing to summarize: the strategy must report that (a
        # ``CompactionError``, never a live call with an empty payload).
        def boom(old, prompt, **kwargs):
            raise AssertionError("summarize was called with nothing to summarize")

        monkeypatch.setattr(compaction, "_summarize_with_model", boom)
        msgs = [
            _sys(),
            _user("task"),
            _assistant("recent turn", [_tool_call("c1")]),
            _tool(_big(), "c1"),
        ]

        with pytest.raises(compaction.CompactionError, match="no summarisable turns"):
            summarize_old_turns(msgs, budget=10, max_context=10_000)

    def test_every_failure_raises_one_runtime_error(self, monkeypatch):
        # ``_trim_turns`` is the strategy boundary here: whatever it raises is
        # what the fallback loop has to survive. A ``KeyError`` is a type this
        # module never raises on purpose -- a proxy that answers something
        # unexpected can produce one -- so it must still be treated as "this
        # strategy failed" rather than escaping.
        def boom(msgs, **kwargs):
            raise KeyError("a proxy replied with something unexpected")

        monkeypatch.setattr(compaction, "_trim_turns", boom)
        monkeypatch.setattr(
            compaction,
            "_summarize_with_model",
            lambda old, prompt, **kwargs: "A summary of the older turns.",
        )
        # Both candidates fail: summarize because its summary does not shrink
        # the payload (see below), trim because of the ``KeyError``. Compaction
        # gives up and reports *both* failures.
        msgs = [
            _sys(),
            _assistant("older turn", [_tool_call("c1")]),
            _tool(_big(), "c1"),
            _assistant("recent turn", [_tool_call("c2")]),
            _tool(_big(), "c2"),
        ]
        before = list(msgs)
        # The budget lets the summary through (so the *strategy* is tried) but is
        # too small for the result to count as a reduction.
        with pytest.raises(RuntimeError) as caught:
            compact_conversation(
                msgs,
                budget=_token_count(msgs[:3]),
                max_context=10_000,
                supported=True,
            )

        assert isinstance(caught.value, compaction.CompactionError)
        # The conversation was left exactly as it was: a compaction that could
        # not run must not half-rewrite it, and the error names each failure.
        assert msgs == before
        message = str(caught.value)
        assert "KeyError" in message and "did not reduce" in message

    def test_orphaning_tool_results_is_never_committed(self, monkeypatch):
        # A strategy whose output would drop the assistant turn answering a tool
        # result hands the proxy a conversation it rejects, so the result is
        # treated as a failure -- and, with the fallback failing too, nothing at
        # all is committed.
        def boom(old, prompt, **kwargs):
            raise CompactionError("the proxy could not summarize the older turns")

        monkeypatch.setattr(compaction, "_summarize_with_model", boom)
        monkeypatch.setattr(
            compaction,
            "_trim_turns",
            lambda msgs, **kw: [
                msgs[0],
                msgs[1],
                {"role": "tool", "tool_call_id": "c1", "content": "orphaned"},
            ],
        )
        msgs = _conversation()
        before = list(msgs)

        with pytest.raises(compaction.CompactionError, match="orphaned"):
            compact_conversation(msgs, budget=10, max_context=10_000, supported=True)

        assert msgs == before


class TestStrategyScoring:
    def test_unknown_strategy_scores_zero(self):
        # A typo in a strategy name can never become a candidate.
        assert score_strategy("summarise", supported=True, max_context=10_000) == 0.0

    def test_candidates_are_ordered_best_first(self):
        names = [
            name
            for name, _ in _strategy_candidates(supported=True, max_context=262_144)
        ]
        assert names == ["summarize", "trim"]

    def test_unsupported_proxy_leaves_trim_as_the_only_candidate(self):
        assert choose_strategy([], budget=0, max_context=10_000, supported=False) == (
            "trim"
        )


class TestVerifyCompaction:
    """The output of a strategy is checked before it is committed.

    A strategy that "succeeded" without shrinking the payload is not a
    compaction, so it is reported like a failing strategy and the caller falls
    back to the next candidate instead of committing it.
    """

    def _summary_result(self, summary: str) -> CompactionResult:
        return CompactionResult(
            strategy="summarize",
            dropped_tokens=0,
            kept_count=3,
            summary=summary,
            messages=[_sys(), _user("task"), _user(summary)],
        )

    def test_growing_the_payload_is_rejected(self):
        # One big summary message instead of the four turns it replaced: fewer
        # messages, *more* tokens -- no proof of a reduction, so it is rejected.
        result = self._summary_result(_big())
        with pytest.raises(compaction.CompactionError, match="grew"):
            compaction._verify_compaction(
                result,
                original_count=4,
                original_tokens=compaction._token_count(result.messages) - 1,
            )

    def test_a_summary_of_the_same_size_is_not_a_compaction(self):
        # The boundary: exactly as large as before is still no reduction, so it
        # is one token short that decides it.
        result = self._summary_result(_big())
        with pytest.raises(compaction.CompactionError, match="grew"):
            compaction._verify_compaction(
                result,
                original_count=4,
                original_tokens=compaction._token_count(result.messages) - 1,
            )

        # One token smaller than the original payload is accepted.
        compaction._verify_compaction(
            result,
            original_count=4,
            original_tokens=compaction._token_count(result.messages) + 1,
        )

    def test_reducing_the_payload_is_accepted(self):
        result = self._summary_result("The agent ran a shell command.")
        compaction._verify_compaction(result, original_count=6, original_tokens=1_000)

    def test_inconsistent_counts_are_rejected(self):
        # A strategy reporting a kept count that does not match its messages is
        # broken, whatever else it produced. (The count has to stay below the
        # original one, or the "did not reduce" check fires first.)
        result = self._summary_result("The agent ran a shell command.")
        result.kept_count = 5
        with pytest.raises(compaction.CompactionError, match="inconsistent"):
            compaction._verify_compaction(
                result, original_count=6, original_tokens=1_000
            )

    def test_a_negative_summary_size_is_rejected(self):
        # A strategy reporting a summary size it cannot have produced.
        result = self._summary_result("The agent ran a shell command.")
        result.summary_tokens = -1
        with pytest.raises(compaction.CompactionError, match="negative summary"):
            compaction._verify_compaction(
                result, original_count=6, original_tokens=1_000
            )

    def test_orphaning_a_tool_result_is_rejected(self):
        # The invariant compaction must never break: a ``tool`` message that
        # answers no earlier assistant call is rejected by the proxy.
        result = CompactionResult(
            strategy="trim",
            dropped_tokens=100,
            kept_count=3,
            messages=[
                _sys(),
                _user("task"),
                _tool("orphaned", "c1"),
            ],
        )
        with pytest.raises(compaction.CompactionError, match="orphaned"):
            compaction._verify_compaction(
                result, original_count=6, original_tokens=1_000
            )


# --------------------------------------------------------------------------- #
# Regression: a malformed summarisation reply never escapes as its own error type
#
# The proxy hands the summary back through the SDK, so the reply is only as
# well-formed as the local server felt like being. Every shape it can take -- a
# ``bytes`` content, a raw-completion ``text`` field, a ``None`` content -- must
# come back as text or as a normalised ``CompactionError``, never as an
# ``AttributeError`` / ``IndexError`` that would bypass the ``trim`` fallback.
# --------------------------------------------------------------------------- #
class TestSummarizeReplyShapes:
    @pytest.fixture(autouse=True)
    def _stub_model(self, monkeypatch):
        monkeypatch.setattr(compaction.proxy, "resolve_model", lambda model=None: "m")

    def _stub_reply(self, monkeypatch, reply) -> None:
        monkeypatch.setattr(
            compaction.config,
            "client",
            SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(create=lambda **kw: reply)
                )
            ),
        )

    def test_bytes_content_is_decoded(self, monkeypatch):
        # A proxy that answers with raw bytes instead of ``str``.
        self._stub_reply(
            monkeypatch,
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content=b"A summary of the turns.")
                    )
                ]
            ),
        )

        assert (
            _summarize_with_model([_assistant("x")], "Summarise this.")
            == "A summary of the turns."
        )

    def test_raw_completion_choice_is_read(self, monkeypatch):
        # A proxy that answers in the raw-completion shape: the text sits on the
        # choice instead of on a chat ``message``.
        self._stub_reply(
            monkeypatch,
            SimpleNamespace(choices=[SimpleNamespace(text="A summary of the turns.")]),
        )

        assert (
            _summarize_with_model([_assistant("x")], "Summarise this.")
            == "A summary of the turns."
        )

    def test_null_content_is_rejected(self, monkeypatch):
        self._stub_reply(
            monkeypatch,
            SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=None))]
            ),
        )

        with pytest.raises(compaction.CompactionError, match="no summary text"):
            _summarize_with_model([_assistant(_big())], "Summarise this.")

    def test_non_text_content_is_rejected(self, monkeypatch):
        # A proxy that answers with something structural (e.g. a list of content
        # parts) has no plain text summary: unusable, but never a crash.
        self._stub_reply(
            monkeypatch,
            SimpleNamespace(
                choices=[
                    SimpleNamespace(message=SimpleNamespace(content=[{"text": "hi"}]))
                ]
            ),
        )

        with pytest.raises(compaction.CompactionError, match="no summary text"):
            _summarize_with_model([_assistant(_big())], "Summarise this.")


class TestSummarizeStrategyGuards:
    def test_empty_old_turns_are_refused(self):
        with pytest.raises(compaction.CompactionError, match="nothing to summarize"):
            _summarize_with_model([], "Summarise this.")

    def test_no_compaction_strategy_is_reported(self, monkeypatch):
        # Cannot happen with the built-in strategies (trim always scores above
        # zero), but a caller must never be handed "the first candidate" out of
        # an empty list, so the empty case is reported explicitly.
        monkeypatch.setattr(compaction, "_strategy_candidates", lambda **kw: [])
        with pytest.raises(compaction.CompactionError, match="no compaction strategy"):
            compact_conversation(
                _conversation(), budget=1, max_context=10_000, supported=False
            )


class TestSummarizePrompt:
    def test_the_summary_request_carries_the_instructions(self, monkeypatch):
        # The older turns are sent *with* the instructions (as a system message),
        # so the model knows what to write -- and the prompt is the one constant
        # the truncation check measures a reply against.
        sent = {}

        def create(**kwargs):
            sent.update(kwargs)
            return _Reply(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="The agent ran shell commands and read their output."
                        )
                    )
                ]
            )

        monkeypatch.setattr(compaction.proxy, "resolve_model", lambda model=None: "m")
        monkeypatch.setattr(
            compaction.config,
            "client",
            SimpleNamespace(
                chat=SimpleNamespace(completions=SimpleNamespace(create=create))
            ),
        )

        _summarize_with_model([_assistant("older turn")], compaction.SUMMARY_PROMPT)

        assert sent["model"] == "m"
        assert sent["messages"][0] == {
            "role": "system",
            "content": compaction.SUMMARY_PROMPT,
        }
        assert sent["messages"][1]["role"] == "assistant"


class TestReplyFieldReading:
    """``_field`` reads a reply's fields without ever raising."""

    def test_reads_an_attribute(self):
        assert compaction._field(SimpleNamespace(content="hi"), "content") == "hi"

    def test_reads_a_mapping_key(self):
        assert compaction._field({"content": "hi"}, "content") == "hi"

    def test_a_missing_field_is_none(self):
        assert compaction._field(SimpleNamespace(), "content") is None
        assert compaction._field({"role": "user"}, "content") is None

    def test_a_dict_shaped_choice_is_read(self):
        # A proxy (or a middleware in front of it) that answers with plain dicts.
        reply = {"choices": [{"message": {"content": "A summary of the turns."}}]}
        assert compaction._reply_text(reply) == "A summary of the turns."


class TestReplayValidGuard:
    """The invariant compaction must never break is checked, not assumed."""

    def test_answered_tool_results_are_valid(self):
        assert compaction._replay_valid(_conversation())

    def test_an_orphaned_tool_result_is_invalid(self):
        assert not compaction._replay_valid(
            [
                _sys(),
                _user("task"),
                _assistant("turn", [_tool_call("c1")]),
                _tool(_big(), "c1"),
                _tool(_big(), "c2"),
            ]
        )

    def test_an_assistant_turn_without_calls_is_not_paired(self):
        # An assistant turn with no ``tool_calls`` contributes no open call ids:
        # it is simply not part of the pairing.
        assert compaction._replay_valid(
            [_sys(), _user("task"), _assistant("plain answer"), _assistant("more")]
        )

    def test_ids_are_paired_as_strings(self):
        # Ids are compared as strings, so an id that only matches once both sides
        # are stringified still pairs with its result.
        messages = [*_conversation()]
        # An id that differs only by the int/str distinction still pairs.
        messages[-2]["tool_calls"][0]["id"] = 1
        messages[-1]["tool_call_id"] = "1"
        assert compaction._replay_valid(messages)
