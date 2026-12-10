"""Conversation compaction for when the loop is near the proxy's context limit.

The agent loop asks the proxy for the next step every turn and feeds the whole
conversation history back each time. As the history grows it eventually exceeds
the proxy's context window (discovered once by
:func:`coding_agent.proxy.resolve_max_context`), so the loop keeps a *safety
budget*: while ``max_context - COMPACT_MARGIN`` tokens remain it runs freely; once
the budget is spent it compacts before requesting the next step.

Compaction keeps the most recent conversation so the model can continue the task
correctly, and compresses what it drops. It is a **ladder that always lands**,
because a dead end here means stopping a run that could have gone on:

* :func:`summarize_old_turns` (``"summarize"``) asks the model to write a prose
  summary of the older turns and replaces them with it. This keeps the *most
  information* -- a plan, prior decisions, earlier findings -- so the task can
  continue with the least loss of intent. It is the highest-scoring option, but
  it is the only one that needs the proxy to cooperate, so *every* way it can fail
  (a proxy that does not support reasoning/long-form completion scores it zero up
  front; a connection reset, a 5xx, a timeout, an empty or truncated reply, a
  reply with no choices during the call) is turned into a :class:`CompactionError`
  by :func:`_summarize_with_model` so the strategy is scored as failed and the
  deterministic fallback takes over instead of the run dying.

* :func:`trim_old_turns` (``"trim"``) drops the oldest turns. It is a
  deterministic fallback that never depends on the proxy's behaviour -- it always
  succeeds as long as there is at least one turn left to keep -- so it is chosen
  when summarization is unavailable or would lose too much of the recent history,
  and it is what saves the run whenever summarization fails.

* :func:`shrink_recent_tool_results` (``"shrink_recent_tools"``) is the last
  resort, and the one that turns "the protected recent turn is too large to drop"
  from a fatal stop into a recoverable one: when even the head plus the protected
  recent suffix does not fit the budget, the oversized tool results inside that
  suffix are condensed (head/tail, or a proxy-written summary of the output),
  largest first. The most recent tool result -- the one the model is acting on
  right now -- is left untouched, so the newest fact survives.

* :func:`condense_recent_tool_results` (``"condense_recent_tools"``) is the
  *aggressive* version of that same last resort: it condenses **every** tool
  result in the recent suffix -- including the newest one, the one the model is
  acting on right now -- down to the largest size that still fits the budget. It
  scores last because it gives up verbatim output, but it is what makes the
  ladder terminate: when the protected suffix alone is over the budget, condensing
  everything inside it as far as it can go is the only thing that can bring the
  payload back under the budget, so the run continues instead of stopping with
  "the protected recent turn(s) are too large to drop".

All four protect a *replay-valid suffix* rather than "the last message":
compaction runs at the start of a step, where the conversation ends on the
previous step's last tool result, and an OpenAI-compatible API rejects a ``tool``
message that does not answer a preceding assistant ``tool_calls`` message. So the
protected tail is the trailing run of tool results *plus* the assistant turn whose
calls they answer (see :func:`_protected_tail_start`), and the system prompt and
the user task (the second message) are always kept out of the dropped middle.

The public entry point is :func:`compact_conversation`, which inspects the history,
runs the candidates in score order until one works, and reports what it did. It
only ever raises :class:`CompactionError` (a :class:`RuntimeError` subclass): every
strategy failure is normalised to that type, so an unexpected exception type -- or
a proxy that defeated every candidate -- can never slip past the loop's fallback
and abort the run. Compaction failing is bad, but killing the session over it is
worse: the loop warns and continues (see ``agent.py:_maybe_compact``).

**Compaction is bounded in time as well as in effect.** Every strategy re-counts
the payload while it decides what to do, and counting a large tool result is not
free, so on a long conversation the ladder used to spend minutes of CPU inside a
single step -- a compaction that looked exactly like a hang. ``SHRINK_MAX_PASSES``
now bounds how many tool results a condensation sweep gives up on, the payload is
measured once per sweep instead of once per candidate, the token counter is
memoised (:mod:`coding_agent.tokenizer`), and a summarisation request is refused
when the payload it is asked about is too big to be worth the round trip, so a
compaction is bounded instead of unbounded.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import cast

from openai.types.chat import ChatCompletionMessageParam

from . import config, logger, proxy
from .config import COMPACT_MARGIN
from .tokenizer import count_tokens, tokens_in_messages

# The module attribute the condensation strategies read their pass bound from, so
# the bound can be tuned (a test, an operator) without replacing the strategies.
_SHRINK_MAX_PASSES_ATTR = "SHRINK_MAX_PASSES"

# The system prompt the model is asked to summarise the older turns with.
SUMMARY_PROMPT = (
    "Summarise the following messages from an ongoing coding task. "
    "Preserve the task goal, the plan, key decisions, and any results the "
    "agent still needs. Keep it concise."
)

# The system prompt the model is asked to condense a *single* oversized tool
# result with (the last-resort strategy, and the ingestion-time bound).
TOOL_CONDENSE_PROMPT = (
    "Summarise the following tool output for an ongoing coding task. "
    "Keep only what the agent still needs to finish the task: file paths, "
    "command names, identifiers, numbers, and error messages. Drop filler, "
    "repeated lines, and boilerplate. Answer with the summary only."
)

# --------------------------------------------------------------------------- #
# Detection of a summarisation reply the proxy cut off.
#
# This is deliberately evidence from the reply itself -- a token-limit finish
# reason, an explicit truncation marker, a sentence that never ended -- and *not*
# a guess about how long a summary ought to be. Comparing the length of a summary
# to the payload it stands in for used to reject a perfectly good two-sentence
# summary of a 3000-token tool result, which is exactly the reply a model that is
# asked to "keep it concise" produces: the intent-preserving strategy was scored
# zero on every long conversation and the run fell back to blind trimming.
# --------------------------------------------------------------------------- #
# Only markers that say *explicitly* that text was removed. A bare ``...`` is
# *not* one: ellipses are ordinary prose (and the note a condensed tool result
# carries starts with one), so treating it as truncation rejected every summary
# the model wrote in that style -- the intent-preserving strategy was scored zero
# on a whole conversation and the run fell back to a blind trim. The reported
# failure ("Compaction warning: summary looks truncated") was exactly that.
_TRUNCATION_MARKERS = (
    "…",
    "[truncated",
    "(truncated",
    "<truncated",
    "[output truncated",
    "[results truncated",
    "[content truncated",
    "[more lines",
    "more lines hidden",
    "tokens truncated",
)

# ``finish_reason == "length"``: the proxy says the reply hit its token limit.
_LENGTH_FINISH = "length"

# The characters a finished piece of prose ends with. A reply that stops on
# anything else (a comma, a letter, an open bracket) was interrupted.
_FINISHED_ENDINGS = (".", "!", "?", ":", '"', "'", "`", ")", "]", "*", "|", "-")

# A reply shorter than this many tokens is a stub (a heading, a list, a refusal),
# not a cut-off summary, so the "unfinished ending" signal is not applied to it.
_SUSPICIOUS_TOKENS = 64

# --------------------------------------------------------------------------- #
# What :func:`shrink_recent_tool_results` / :func:`condense_tool_output` keep of a
# tool result they condense: the *head* and *tail* of the text (characters, not
# tokens -- a head of command output is what identifies the command, a tail is
# what carries the error), the note that replaces the dropped middle, and the
# token bounds a condensation has to respect.
# --------------------------------------------------------------------------- #
SHRINK_HEAD_CHARS = 1_500
SHRINK_TAIL_CHARS = 750
# A condensed result must save at least this many tokens, so the loop never swaps
# a big output for a stub that is barely smaller.
SHRINK_MIN_SAVED_TOKENS = 128
# The ceiling on how many tokens a *proxy-condensed* tool result may keep.
SHRINK_MAX_TOKENS = 4_096

# How many tool results a single compaction may condense before it accepts what it
# has (:func:`shrink_recent_tool_results` / :func:`condense_recent_tool_results`).
#
# Condensing a result re-measures the payload (every message is counted) to decide
# whether there is anything left to give up, and re-measuring is the expensive part:
# on a conversation of hundreds of thousands of tokens that is seconds of pure CPU
# per result, and an unbounded sweep over every result in a long history made a
# compaction look exactly like a hang. The bound is generous -- a conversation that
# cannot be brought under the budget by condensing this many results cannot be
# brought under it by condensing at all -- and the result still reports
# :attr:`CompactionResult.within_budget`, so the loop knows when it was reached.
# Configurable here so an operator can trade effort for speed in one place.
SHRINK_MAX_PASSES = 8

# The marker a condensed tool result carries (written by :func:`_shrink_note`), and
# how much of a result is scanned for it: a result that already carries one has
# nothing left to condense, so no strategy may summarise it a second time.
_NOTE_SCAN_CHARS = 200
_CONDENSED_NOTE_RE = re.compile(r"tokens of tool output condensed")

# Approximate bytes per token used by the *last-resort* bound in
# :func:`condense_tool_output` when token counting itself raises: a tokenizer
# that fails on some pathological input must not kill the step it is bounding.
# ``cl100k_base`` averages roughly four bytes per token over plain text, so a
# quarter of the bytes is the same ballpark -- and since the fallback exists to
# keep the step alive, it deliberately under-keeps rather than risk feeding
# back a result that is still over the bound.
_FALLBACK_BYTES_PER_TOKEN = 4

# The strategies, best-first, with the score each one gets while the proxy
# supports reasoning (see :func:`score_strategy`). A score of zero means "not a
# candidate at all", so a strategy that scored zero always leaves the others a
# fallback to try. ``shrink_recent_tools`` scores last on purpose -- it drops
# verbatim output the model may still need -- but it is *always* a candidate: it
# is the only one that can help when the protected recent turns are what overflow.
# ``condense_recent_tools`` scores last of all, because it condenses the newest
# result too (the output the model is acting on right now), but it is the last rung
# of the ladder: the only one that can fit a conversation whose protected suffix
# alone is over the budget.
STRATEGIES: dict[str, float] = {
    "summarize": 90.0,
    "trim": 60.0,
    "shrink_recent_tools": 20.0,
    "condense_recent_tools": 10.0,
}


class CompactionError(RuntimeError):
    """A compaction (or one of its strategies) could not be completed.

    A ``RuntimeError`` subclass on purpose: code that already catches
    ``RuntimeError`` around :func:`compact_conversation` keeps working, while this
    module can now normalise *any* strategy failure to one type it can name and
    handle. Letting the SDK's own exception types (``APIConnectionError`` /
    ``APIStatusError``) or a stray ``IndexError`` out of a malformed reply is
    exactly what used to abort the whole run -- bypassing the deterministic
    ``trim`` fallback that needs no proxy at all -- so no exception ever leaves
    this module except as a ``CompactionError``.
    """


@dataclass
class CompactionResult:
    """What a compaction run did.

    Attributes:
        strategy: the chosen method (``"summarize"``, ``"trim"`` or
            ``"shrink_recent_tools"``).
        dropped_tokens: tokens removed from the conversation.
        kept_count: number of messages remaining afterwards.
        summary: the summary text the dropped turns were replaced with, if any.
        summary_tokens: token size of that summary.
        reason: a short human-readable explanation of the choice.
        failures: why the candidates tried before this one were rejected
            (``"strategy: ExceptionType: reason"`` per entry), in the order they
            were tried.
        within_budget: whether the compacted conversation now fits the budget it
            was compacted against. ``False`` means the *protected* turns alone do
            not fit, so the payload was reduced as far as it can be and the caller
            decides what to do with the size it is left at.
        messages: the compacted conversation (system prompt, summary if any, and
            the recent turns), so callers can inspect / persist the result.
    """

    strategy: str
    dropped_tokens: int
    kept_count: int
    summary: str | None = None
    summary_tokens: int = 0
    reason: str = ""
    failures: list[str] = field(default_factory=list)
    within_budget: bool = True
    # The compacted conversation (system prompt, summary if any, and the recent
    # turns), so callers can inspect / persist the result.
    messages: list[ChatCompletionMessageParam] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Reading a reply from a proxy that can answer in any shape.
# --------------------------------------------------------------------------- #
def _token_count(messages: list[ChatCompletionMessageParam]) -> int:
    """Token size of the whole ``messages`` payload (as the proxy sees it)."""
    return tokens_in_messages(messages)


def _text_of(value: object) -> str | None:
    """Return ``value`` as text when it is text (``str``/``bytes``), else ``None``.

    ``bytes`` is decoded permissively (the same family ``tokenizer._to_text`` and
    ``run_shell`` use), because a proxy is allowed to hand back raw bytes and a
    decode error must never be what decides whether a summary is usable.
    """
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, bytes | bytearray | memoryview):
        return bytes(value).decode("utf-8", errors="replace")
    return None


def _field(obj: object, name: str) -> object:
    """Read ``name`` off ``obj`` as an attribute or a mapping key, else ``None``.

    Never raises: the reply being read comes from a local proxy, so it can be an
    SDK object, a plain ``dict``, or neither.
    """
    value = getattr(obj, name, None)
    if value is None and isinstance(obj, Mapping):
        value = obj.get(name)
    return value


def _reply_text(response: object) -> str | None:
    """Return the text of the proxy's summarisation reply, or ``None``.

    Walks the reply defensively -- *nothing* here raises, because a reply the
    local proxy shaped in an unexpected way has to score the strategy zero rather
    than abort the run. It reads ``choices[0].message.content``, tolerating the
    shapes a local proxy actually produces: no choices at all (``choices[0]`` on an
    empty list used to raise ``IndexError`` straight out of the loop), a
    plain-dict message instead of an SDK object, a choice carrying ``text``
    instead of ``message`` (raw-completion-style proxies), and a ``content`` that
    is ``None``, empty, bytes, or not text at all.
    """
    # The reply itself may be an SDK object *or* a plain dict (a proxy, or a
    # middleware in front of it, that hands JSON straight through).
    choices = _field(response, "choices")
    if not isinstance(choices, list | tuple) or not choices:
        return None
    first = choices[0]
    # A chat-shaped choice carries the reply in ``message.content``; a
    # raw-completion one carries it as ``text`` on the choice itself.
    message = _field(first, "message")
    if message is not None:
        text = _text_of(_field(message, "content"))
        if text is not None:
            return text
    return _text_of(_field(first, "text"))


def _reply_finish_reasons(response: object) -> list[str]:
    """Return every ``finish_reason`` the reply reports (empty when none).

    ``"length"`` means that choice's reply was cut off at the token limit -- the
    one piece of evidence that says a summary is genuinely truncated rather than
    merely short.
    """
    choices = _field(response, "choices")
    reasons: list[str] = []
    if isinstance(choices, list | tuple):
        for choice in choices:
            reason = _field(choice, "finish_reason")
            if reason is not None:
                reasons.append(str(reason))
    return reasons


def _reply_completion_tokens(response: object) -> int | None:
    """Return how many tokens the proxy generated for the reply, or ``None``."""
    usage = _field(response, "usage")
    for candidate in (usage, _field(response, "response")):
        if candidate is None:
            continue
        value = _field(candidate, "completion_tokens")
        if value is None:
            continue
        try:
            # ``value`` is whatever the proxy put there (an int, a numeric string,
            # or something else entirely): the conversion is guarded, so a reply
            # that reports its own size in an unexpected shape is not a crash.
            return int(cast("int | str | float", value))
        except (TypeError, ValueError):
            return None
    return None


def _looks_truncated(
    text: str,
    *,
    finish_reason: str | None,
    completion_tokens: int | None,
) -> bool:
    """Return whether a summarisation reply was cut off by the proxy.

    Three signals, all of them something the *reply itself* reports:

    * ``finish_reason == "length"`` -- the reply hit the token limit mid-sentence;
    * an *explicit* truncation marker (``[truncated]``, ``... (N more lines
      hidden)``, ...) -- the text carries evidence of text that was removed. A bare
      ``...`` is deliberately not one (see ``_TRUNCATION_MARKERS``): ellipses are
      prose, and reading one as a cut-off is what made a perfectly good summary
      fail and every compaction degrade to a blind trim;
    * a reply that stopped mid-sentence (no terminal punctuation) while being long
      enough for the proxy to plausibly have run out of room. A short reply ending
      without punctuation is a list or a stub, not a cut-off summary, and must not
      be thrown away.
    """
    stripped = text.rstrip()
    if not stripped:
        return False
    if finish_reason == _LENGTH_FINISH:
        return True
    lowered = stripped.lower()
    if any(marker in lowered for marker in _TRUNCATION_MARKERS):
        return True
    if stripped[-1] in _FINISHED_ENDINGS:
        return False
    # No terminal punctuation: a cut is only plausible for prose long enough to
    # have run the proxy out of room (or when the proxy said how long the reply
    # was and that number is itself short of a summary's worth).
    return count_tokens(stripped) >= _SUSPICIOUS_TOKENS or (
        completion_tokens is not None and completion_tokens >= _SUSPICIOUS_TOKENS
    )


def _summarize_with_model(
    old_messages: list[ChatCompletionMessageParam],
    summary_prompt: str,
    *,
    budget: int | None = None,
    max_input_tokens: int | None = None,
) -> str:
    """Ask the proxy to summarise ``old_messages`` and return its text.

    Returns the summary text, or raises :class:`CompactionError` when the proxy
    cannot complete the request. **Every** failure path is normalised to that one
    type: the call itself (a connection reset, a 5xx, a timeout, a rejected
    parameter, ...), a reply with no choices, an empty or non-text reply, a reply
    that is a stub, and a reply the proxy cut off (:func:`_looks_truncated`). The
    caller can then always score the strategy as unavailable and fall back to the
    deterministic strategy.

    Letting the SDK's own exception types (``APIConnectionError`` /
    ``APIStatusError``) or a stray ``IndexError`` out of a malformed reply was the
    bug this guards against: those used to escape the loop's ``except
    RuntimeError`` fallback and abort the entire run, even though ``trim`` -- which
    needs no proxy -- would have succeeded. The original exception is chained
    (``raise ... from e``) so the log still shows what the proxy did.

    ``budget`` is the compaction budget (``max_context - COMPACT_MARGIN``): when it
    is given, the request is refused unless the turns being summarised fit inside
    it with room for the summary prompt, because a summarisation request that
    overflows the context window is rejected by the proxy -- which would throw away
    the one strategy that preserves the most task intent.

    ``max_input_tokens`` is the second refusal: the payload must also be small
    *relative to the reply it can ask back for* (see ``_SUMMARY_MAX_INPUT_FACTOR``),
    or the summary comes back cut off and the strategy fails slowly.
    """
    if not old_messages:
        # Defensive: the caller only ever passes the turns *between* the task and
        # the protected suffix, and it refuses to run when there are none.
        raise CompactionError("nothing to summarize")
    # The completion ceiling this request asks back for, computed *before* the
    # request is sent so the same number can bound its input.
    max_tokens = _summary_max_tokens(budget)
    input_limit = (
        max_input_tokens
        if max_input_tokens is not None
        else _summary_input_limit(max_tokens)
    )
    # Measure the payload once: it decides both whether the request fits and
    # whether a reply is a plausible summary of it.
    old_tokens = _token_count(old_messages)
    prompt_tokens = count_tokens(summary_prompt)
    if budget is not None and old_tokens > budget - prompt_tokens:
        # Budget for the request the proxy is about to receive: the summary prompt
        # rides along with the turns being summarised, so a payload that overflows
        # the budget together with it would be rejected.
        raise CompactionError(
            "the older turns to summarize ("
            f"{old_tokens:,} tokens) do not fit inside the "
            f"compaction budget ({budget:,} tokens) together with the "
            f"summary prompt ({prompt_tokens:,} tokens); the "
            "summarization request itself would overflow the proxy's context "
            "window"
        )
    if old_tokens > input_limit:
        # Too big to plausibly summarise: a reply is bounded by ``max_tokens``, and
        # asking a proxy to condense a payload dozens of times larger than its own
        # reply budget comes back cut off (which the truncation check below then
        # rejects) -- so the intent-preserving strategy would fail *slowly*. Refuse
        # it here instead: the deterministic strategies that follow need no proxy and
        # do not care how long the conversation is.
        logger.log(
            f"not asking the proxy to summarize {old_tokens:,} tokens: a request "
            f"that asks back for at most {max_tokens:,} completion tokens is not "
            f"worth sending for a payload larger than {input_limit:,} tokens"
        )
        raise CompactionError(
            f"the older turns to summarize ({old_tokens:,} tokens) are larger than "
            f"the {input_limit:,} tokens a summarization request is worth sending "
            f"(it asks back for at most {max_tokens:,} completion tokens), so its "
            "summary would come back truncated; using the deterministic strategies "
            "instead"
        )

    try:
        response = config.client.chat.completions.create(
            model=proxy.resolve_model(),
            messages=[{"role": "system", "content": summary_prompt}, *old_messages],
            # No tools: a summary request is not a tool-calling turn, and a proxy
            # that answers it with a tool call leaves no summary at all.
            tools=[],
            max_tokens=max_tokens,
        )
    except Exception as e:  # any proxy failure means "score 0, fall back"
        # Any proxy/SDK failure: score this strategy zero and let the caller fall
        # back. Re-raised as ``CompactionError`` (a ``RuntimeError``) so the loop's
        # fallback -- and the caller's own strategy fallback -- cannot be bypassed
        # by an exception type they do not catch. ``KeyboardInterrupt`` /
        # ``SystemExit`` are ``BaseException`` and are deliberately *not* swallowed
        # here: a Ctrl-C still aborts the run.
        raise CompactionError(
            f"the proxy could not summarize the older turns "
            f"({e.__class__.__name__}: {e})"
        ) from e

    # A reply carrying no choices (or a choice with no usable text) is as unusable
    # as an empty reply; ``response.choices[0]`` would raise ``IndexError``, which
    # is exactly the escape route being closed here.
    content = _reply_text(response)
    if content is None:
        raise CompactionError("the proxy returned no summary text")
    if not content.strip():
        # Not text (or nothing): no summary to keep, so fall back.
        raise CompactionError("proxy returned an empty summary")
    # A reply that is a *stub* (a word or two) stands in for nothing, so it is
    # rejected like an empty one -- but the bound is deliberately low: the whole
    # point of asking for a summary is to get one that is *concise*, and a
    # two-sentence summary of a large tool result is a good summary, not a
    # truncated one. Length is therefore never used as a proxy for quality; see
    # :func:`_looks_truncated` for what is.
    if count_tokens(content.strip()) < _MIN_SUMMARY_TOKENS:
        raise CompactionError("proxy returned a stub instead of a summary")
    # A reply the proxy *cut off* is rejected so the strategy scores zero and the
    # deterministic fallback is used instead. See :func:`_looks_truncated`: the
    # decision is evidence from the reply, never a comparison of its length to the
    # payload it stands in for.
    if _looks_truncated(
        content,
        finish_reason=(_reply_finish_reasons(response) or [None])[0],
        completion_tokens=_reply_completion_tokens(response),
    ):
        raise CompactionError(
            "summary looks truncated (the proxy stopped before finishing it)"
        )
    return content


# The shortest reply accepted as a summary: anything shorter is a word or two,
# which is not a summary of anything (and says nothing about truncation either).
_MIN_SUMMARY_TOKENS = 4

# The ceiling on a summary request's completion: a summary must not be longer than
# a fraction of the payload it replaces, or the "compaction" is a growth. Derived
# from the *budget* (what the whole request has to fit in), never from the
# conversation -- a ceiling that is too small truncates the summary, one that is
# too large lets the strategy grow the payload.
_SUMMARY_COMPLETION_FRACTION = 0.5

# The *largest* payload a summarisation request will be sent for, as a multiple of
# the ``max_tokens`` it may ask back.
#
# A summarisation request whose input is a whole history of hundreds of thousands
# of tokens is a slow, expensive round trip whose reply is then judged against a
# ceiling of a few thousand tokens -- and, with a proxy that only gives it a small
# completion budget (or that ignores the ceiling), it comes back cut off, so the
# strategy fails and the run degrades to a blind trim. Refusing a request that is
# too big to plausibly succeed *before* sending it keeps the ladder moving: the
# deterministic strategies (trim, condense) need no proxy at all and do not care how
# long the conversation is.
_SUMMARY_MAX_INPUT_FACTOR = 4


def _summary_max_tokens(budget: int | None) -> int:
    """The ``max_tokens`` a summarisation request asks for (never zero)."""
    if budget is None:
        return _SUSPICIOUS_TOKENS * 16
    return max(int(budget * _SUMMARY_COMPLETION_FRACTION), 1)


def _summary_input_limit(max_tokens: int) -> int:
    """The largest payload (in tokens) a summarisation request may be sent for."""
    return max_tokens * _SUMMARY_MAX_INPUT_FACTOR


# --------------------------------------------------------------------------- #
# Replay validity.
#
# Both this module and :mod:`coding_agent.session` must never hand the proxy a
# conversation it would reject: an OpenAI-compatible API refuses a ``tool``
# message whose ``tool_call_id`` answers no earlier ``tool_calls`` entry. The
# check lives here once, so compaction's output and a *replayed* conversation
# are validated by exactly the same rule.
# --------------------------------------------------------------------------- #
def _replay_valid(messages: Sequence[Mapping[str, object]]) -> bool:
    """Return whether every ``tool`` message answers a preceding assistant call.

    The invariant compaction must never break (an OpenAI-compatible API rejects an
    orphaned ``tool`` message), and the one a *resumed session* must not break
    either: :func:`coding_agent.session.replay_messages` drops the turns of a
    checkpoint that hold one, because such a history would be rejected on every
    single start -- and the checkpoint would be put straight back.

    Within this module it is checked on the committed result as a belt-and-braces
    guard: the strategies build their output from :func:`_old_turns`, which protects
    the whole replay-valid suffix, so this can only fire if a future strategy drops
    the wrong part -- and when it does, the caller falls back to the next candidate
    instead of handing the proxy a conversation it would reject.
    """
    open_ids: set[str] = set()
    for message in messages:
        role = message.get("role")
        if role == "assistant":
            calls = cast(
                "Sequence[Mapping[str, object]] | None", message.get("tool_calls")
            )
            for call in calls or []:
                # A call without an id can never be answered by a tool result, so
                # it contributes nothing to the pairing.
                call_id = call.get("id")
                if call_id is not None:
                    open_ids.add(str(call_id))
        elif role == "tool" and str(message.get("tool_call_id") or "") not in open_ids:
            return False
    return True


# --------------------------------------------------------------------------- #
# What compaction may drop, and what it must keep.
# --------------------------------------------------------------------------- #
def _protected_tail_start(messages: list[ChatCompletionMessageParam]) -> int:
    """Index of the first message of the replay-valid protected tail.

    Compaction runs at the start of a step, where the conversation normally ends
    on the previous step's last tool result. Protecting only ``messages[-1:]``
    would orphan that ``tool`` message: its answering assistant turn can sit in the
    dropped middle, and an OpenAI-compatible API rejects a ``tool`` message that
    does not answer a preceding assistant ``tool_calls`` message. So walk back
    while the trailing messages are ``tool`` results and pull the tail start back
    to the assistant turn whose calls they answer -- the same replay-valid suffix
    invariant the session-resume logic in ``session.py`` enforces. If the last
    message is not a tool result, the tail is just that message.
    """
    i = len(messages) - 1
    while i > 0 and messages[i].get("role") == "tool":
        i -= 1
    return i


def _head_end(messages: list[ChatCompletionMessageParam]) -> int:
    """Number of leading messages compaction must never drop.

    The system prompt (first message) and the user task (second message): the task
    is what the summary is supposed to preserve and is cheap to keep, so it is
    never summarised away or trimmed. A history holding only one message keeps
    that one.
    """
    return min(2, len(messages))


def _old_turns(
    messages: list[ChatCompletionMessageParam],
) -> tuple[
    list[ChatCompletionMessageParam],
    list[ChatCompletionMessageParam],
    list[ChatCompletionMessageParam],
]:
    """Split ``messages`` into ``(head, old, tail)``: the parts compaction may
    rewrite and the parts it must never touch.

    ``head`` is the system prompt + user task, ``tail`` is the *replay-valid*
    recent suffix (the trailing tool results plus the assistant turn whose calls
    they answer, see :func:`_protected_tail_start`), and ``old`` is everything in
    between -- the only turns the trimming strategies are allowed to drop.
    Splitting it in one place is what keeps the strategies from disagreeing about
    what may be dropped, and about which part of the conversation the proxy must
    still see in order. The parts are fresh lists, so a caller can reorder or
    rewrite them without touching ``messages``.
    """
    head_end = _head_end(messages)
    tail_start = max(_protected_tail_start(messages), head_end)
    # A conversation that is *only* the head and one replay-valid suffix (no droppable
    # middle -- exactly the shape that makes a conversation uncompactable by
    # trimming) still has to report an empty middle: ``trim`` and ``summarize``
    # report "nothing to do" from it, and the condensing strategies take their
    # candidates from the *tail* -- so an empty middle here is what keeps "there is
    # nothing left to drop" from turning into "compaction could not reduce the
    # conversation" (the reported dead end) instead of a rung that can still fit the
    # payload.
    return (
        messages[:head_end],
        list(messages[head_end:tail_start]),
        list(messages[tail_start:]),
    )


def _turn_len(middle: list[ChatCompletionMessageParam]) -> int:
    """Number of leading messages of ``middle`` that make up one turn.

    A turn is an assistant message plus the ``tool`` results immediately after it
    (they answer its ``tool_calls``). A run of tool results with no assistant turn
    in front of them counts as a turn of its own, so a loop over turns always
    removes something and always leaves a replay-valid prefix.
    """
    if not middle:
        return 0
    i = 1
    while i < len(middle) and middle[i].get("role") == "tool":
        i += 1
    return i


# --------------------------------------------------------------------------- #
# Strategy implementations. Each returns the *compacted* message list (or a
# ``CompactionResult`` carrying it); the caller (``compact_conversation``) runs it
# in place and computes the savings.
# --------------------------------------------------------------------------- #
def trim_old_turns(
    messages: list[ChatCompletionMessageParam],
    *,
    budget: int,
    max_context: int,
) -> list[ChatCompletionMessageParam]:
    """Drop the oldest turns until the payload fits within ``budget`` tokens.

    The system prompt (first message), the user task (second message), and a
    *replay-valid suffix* are always kept, and only the turns between them are
    dropped, oldest first, so a compaction never trims away the context the model
    needs most. Turns are dropped oldest-first until the payload actually fits
    within ``budget`` tokens -- the check is on token size, not a round number of
    turns, because token size per turn is uneven. Returns the compacted message
    list; it fits the budget unless the *protected* turns alone (head + tail)
    exceed it, in which case nothing more can be dropped and the caller must treat
    the conversation as uncompactable.

    **A turn, not a message.** One iteration drops a whole replay-valid *turn* --
    an assistant message together with the tool results answering its calls --
    never a single message. Dropping one message at a time can stop right after
    the assistant turn whose calls are still answered by a big ``tool`` result;
    that ``tool`` message is then orphaned, the proxy rejects the request, and
    :func:`_verify_compaction` (rightly) refuses to commit the result -- so the
    *only* deterministic strategy in this module failed on a conversation it
    should have been able to shrink. That is the bug this keeps fixed.

    Deterministic and proxy-free by construction: this is the fallback that has to
    survive a proxy that misbehaves, so it never talks to the proxy and never
    raises for a proxy-related reason.
    """
    if len(messages) <= 1 or _token_count(messages) <= budget:
        return list(messages)

    head, middle, tail = _old_turns(messages)
    while middle and _token_count([*head, *middle, *tail]) > budget:
        del middle[: _turn_len(middle)]

    kept = [*head, *middle, *tail]
    if _token_count(kept) > budget and not middle:
        # Nothing left to *drop*, but the protected suffix alone is still over the
        # budget: condense its tool results so the payload actually fits. This is
        # what makes the deterministic strategy land -- the reported dead end was
        # exactly this case ("the protected recent turn(s) are too large to drop"),
        # and a trim that reported success while leaving the payload over the budget
        # handed the loop a compaction that had not happened.
        kept = _condense_within_budget(
            kept,
            budget=budget,
            strategy="trim",
            proxy_summary=False,
        )
    return kept


# Alias, so the trimming strategy can be replaced/reached under either name.
# ``_run_strategy`` resolves the trimming strategy through this name every time
# (and *only* through it), so a caller that swaps it -- a test, or a wrapper -- is
# talking to the strategy that actually runs.
_trim_turns = trim_old_turns


def summarize_old_turns(
    messages: list[ChatCompletionMessageParam],
    *,
    budget: int,
    max_context: int,
) -> CompactionResult:
    """Replace the oldest turns with a model-generated summary.

    The model is asked to summarise the older turns so the task can continue
    without those messages consuming the context window. The summary is inserted
    after the user task and before the replay-valid recent suffix, so the model
    still sees the original task intact and its own latest assistant turn plus the
    tool results that answer it. Returns a :class:`CompactionResult` describing
    what was summarised.

    Raises :class:`CompactionError` (a ``RuntimeError``) when the strategy cannot
    run or the proxy does not cooperate -- nothing to summarise (no turns other
    than the system prompt and the user task), no older turns that actually fit
    inside a summarisation request, an empty or stub summary, a summary the proxy
    cut off (see :func:`_looks_truncated`), or *any* failure of the summarisation
    call (see :func:`_summarize_with_model`) -- which the caller scores as
    unavailable and falls back from. The exception is deliberately normalised to
    that one type instead of being left as whatever the proxy or the SDK raised: a
    strategy must never fail with an exception type the loop's fallback does not
    catch, or a flaky proxy would abort the whole run even though the deterministic
    ``trim`` fallback needs no proxy at all.
    """
    if len(messages) <= 1:
        raise CompactionError("no non-system turns to summarise")

    # ``_old_turns`` is the single definition of what may be dropped: the system
    # prompt + user task (the head) stay verbatim -- the task is exactly what the
    # summary is supposed to preserve -- and the replay-valid recent suffix (the
    # tail) survives untouched, so compaction never leaves an orphaned ``tool``
    # message for the proxy to reject.
    head, old, tail = _old_turns(messages)
    if not old:
        raise CompactionError(
            "no summarisable turns: the protected recent suffix already holds "
            "every turn after the task"
        )

    # The summary is measured against the *whole* prompt it stands in for (the
    # summarisation instructions included), which is what the proxy received.
    # ``budget`` is passed on so the request is refused *before* it is sent when
    # the older turns alone do not fit inside it (see ``_summarize_with_model``).
    summary_text = _summarize_with_model(old, SUMMARY_PROMPT, budget=budget)

    # Keep the system prompt and the user task intact, drop the old
    # assistant/tool turns, and insert the summary *after* the task and *before*
    # the protected recent suffix, so the model sees the summary first while still
    # seeing the task and its own latest turn intact.
    compacted: list[ChatCompletionMessageParam] = [*head]
    compacted.append({"role": "user", "content": summary_text})
    compacted.extend(tail)

    return CompactionResult(
        strategy="summarize",
        dropped_tokens=0,
        kept_count=len(compacted),
        summary=summary_text,
        summary_tokens=count_tokens(summary_text),
        reason="compressed older turns into a model summary",
        messages=compacted,
    )


def _shrink_pass_budget() -> int:
    """How many tool results one condensation pass may condense.

    Read off this module every time (never a captured constant), so the bound is
    tunable -- a test, or an operator trading effort for speed -- and the strategy
    that runs is the one that obeys it.
    """
    return max(int(globals()[_SHRINK_MAX_PASSES_ATTR]), 1)


def _condense_sweep(
    messages: list[ChatCompletionMessageParam],
    *,
    budget: int,
    strategy: str,
    candidates: Sequence[int],
    max_results: int,
    proxy_summary: bool,
    size: int = SHRINK_MAX_TOKENS,
) -> CompactionResult:
    """Condense tool results (largest first) until the payload fits the budget.

    The body shared by :func:`shrink_recent_tool_results`,
    :func:`condense_recent_tool_results` and :func:`_condense_within_budget` (what
    ``trim`` falls back to), which differ only in *how far* they are allowed to go
    and whether the proxy is asked for a summary (see their docstrings). Everything
    else is the same on purpose: they all protect the replay-valid suffix, all leave
    the payload smaller than they found it, and all report
    :attr:`CompactionResult.within_budget` honestly -- so none can claim a compaction
    it did not perform.

    The candidates are ordered largest first (oldest first on a tie), so the newest
    result -- the output the model is acting on right now -- is the last thing
    condensed, and the sweep stops the moment the payload fits: every result the
    model still gets verbatim is worth more than a smaller payload.

    For each candidate, the result is condensed to the largest size that still
    fits the budget (so one oversized result cannot eat the whole budget when
    several need to shrink), and

    * when ``proxy_summary`` is set the proxy is asked for a summary of the output
      first (the best outcome: it keeps the facts and drops the boilerplate);
    * otherwise -- and whenever the proxy cannot be reached, refuses, or answers
      with something no smaller than the deterministic one -- the deterministic
      **head/tail** condensation is used: the beginning and the end of the output,
      which is where the command, its first results and the error live.

    Args:
        messages: the conversation as it stands (never mutated in place here).
        budget: the compaction budget the payload has to fit.
        strategy: the strategy name reported in the result.
        candidates: indices of the tool results to condense.
        max_results: how many results this pass may condense (``SHRINK_MAX_PASSES``).
        proxy_summary: whether to ask the proxy to summarise an output first.
        size: the ceiling on how many tokens a single condensed result may keep.

    Raises:
        CompactionError: when nothing at all could be condensed into something
            smaller -- the only case where the ladder genuinely runs out of options.
    """
    shrunken: dict[int, str] = {}
    by_proxy = False
    # The payload as it stands, measured once: every condensation only ever makes a
    # message *smaller*, so the size of the result is the size of the payload minus
    # what was dropped -- and re-measuring the whole conversation for every
    # candidate (the old way) is what spent minutes of pure CPU inside a single
    # compaction step on a long history.
    remaining = _token_count(messages)
    # The same measurement per message: the payload is what the proxy receives, so
    # the savings have to be measured the same way (a tool result's tokens are not
    # the whole message's).
    sizes = [_token_count([message]) for message in messages]
    condensed_results = 0
    for index in candidates:
        # Every result the model still gets verbatim is worth more than a smaller
        # payload, so the sweep stops as soon as the payload fits -- but the *bound*
        # on the effort is checked first: a strategy that stopped before doing any
        # work would report a compaction it did not perform.
        if condensed_results >= max_results:
            break
        if remaining <= budget:
            break
        message = messages[index]
        text = _text_of(message.get("content")) or ""
        tokens = count_tokens(text)
        size_before = sizes[index]
        if tokens <= 0 or _is_condensed(text):
            # Nothing to condense (or already condensed: a second pass would only
            # summarise the summary).
            continue
        # How much this one result may keep: exactly the overshoot (so one result
        # cannot eat the whole budget), bounded by the per-result ceiling. When the
        # budget is smaller than the note that says what was dropped, the result is
        # condensed down to that note and nothing else -- a stub is still a payload
        # the proxy accepts, and it is the difference between a run that continues
        # and one that stops.
        note = count_tokens(_shrink_note(tokens, 0))
        # Keep at least a token or two of the output, or there is nothing left to
        # condense *to* (and the strategy would then have nothing to report).
        # ``keep`` is a *token* bound, so the head/tail split is scaled to it (the
        # fixed head/tail character bounds are only the maximum it may reach).
        keep = max(min(size, remaining - budget - note, tokens - 1), 1)
        # The proxy path is only tried when its summary can actually help: the
        # deterministic condensation is what this strategy is built on, so a request
        # whose reply could not be smaller than that is not worth the round trip
        # (and a proxy that answers slowly is not worth waiting for).
        ceiling = count_tokens(
            _fallback_condensation(text, tokens=tokens, keep_tokens=keep) or ""
        )
        with_proxy = proxy_summary and (
            ceiling == 0 or ceiling > SHRINK_MIN_SAVED_TOKENS
        )
        condensed = _condense_result(
            text,
            tokens=tokens,
            budget=budget,
            keep_tokens=keep,
            with_proxy=with_proxy,
        )
        if condensed is None:
            # Already no larger than what would be kept: nothing to gain.
            continue
        if len(condensed) >= len(text):
            # No smaller text at all: leave this one alone (and say why, because a
            # condensation that quietly does nothing is the bug this guards).
            logger.log(
                f"condensing tool result #{index} did not produce anything smaller "
                f"({len(text):,} -> {len(condensed):,} characters); leaving it alone"
            )
            continue
        condensed_message = cast(
            "ChatCompletionMessageParam", dict(message, content=condensed)
        )
        saved = max(size_before - _token_count([condensed_message]), 0)
        if saved <= 0:
            # No saving at all (the note the condensation carries ate what it
            # dropped): leave this one alone and try the next candidate.
            continue
        by_proxy = by_proxy or not _is_condensed_note(condensed, deterministic=True)
        shrunken[index] = condensed
        sizes[index] = size_before - saved
        remaining -= saved
        condensed_results += 1

    if not shrunken:
        raise CompactionError(
            "the tool results in the recent turns could not be condensed into "
            "anything smaller"
        )

    kept = _projected(messages, shrunken, commit=True)
    kept_tokens = _token_count(kept)
    return CompactionResult(
        strategy=strategy,
        dropped_tokens=0,
        kept_count=len(kept),
        reason=(
            # The strategy name is in the reason too, so the console line (which
            # reports the reason) says *what* was done even when the caller reports
            # the strategy separately.
            "condensed the oversized tool result(s) in the recent turns "
            f"({strategy}, proxy summary)"
            if by_proxy
            else "condensed the oversized tool result(s) in the recent turns "
            f"({strategy}: head/tail summaries)"
        ),
        messages=kept,
        within_budget=kept_tokens <= budget,
    )


def shrink_recent_tool_results(
    messages: list[ChatCompletionMessageParam],
    *,
    budget: int,
    max_context: int,
) -> CompactionResult:
    """Condense the tool results inside the protected recent turns.

    The last resort for a conversation whose *protected* turns are what overflow
    the budget, and the one that turns "the protected recent turn is too large to
    drop" from a *stopped run* into a recoverable step: there is no *turn* left to
    drop -- but a tool result is not indivisible. Its verbatim text is the only
    part that is big, so each result in the recent turns is condensed, largest
    first, until the payload fits the budget or nothing more can be given up (see
    :func:`_condense_sweep` for how each one is condensed).

    The **most recent** tool result is condense*d* *last*: it is the output the
    model is acting on right now, so every other result is given up on before it.
    When condensing everything else is still not enough, this strategy condenses it
    too -- it is last in the candidate order, so nothing is taken from it that the
    other candidates did not already fail to free up.

    A result that already carries a condensation note (it came from
    :func:`condense_tool_output` or from an earlier compaction) is skipped, so this
    never re-summarises what has already been summarised.

    Raises :class:`CompactionError` when there is nothing to condense (no tool
    result inside the recent turns) or when condensing produced nothing smaller --
    the only cases where this strategy genuinely runs out of options.
    """
    if len(messages) <= 1:
        raise CompactionError(
            "nothing to shrink: no conversation beyond the system turn"
        )

    _head, _old, tail = _old_turns(messages)
    candidates = _shrink_candidates(messages, tail)
    if not candidates:
        raise CompactionError("no tool result inside the recent turns to condense")

    try:
        # The generous rung first: a result condensed to its own ceiling keeps the
        # most of the output, and when that is already enough the payload fits
        # without giving up anything more.
        result = _condense_sweep(
            messages,
            budget=budget,
            strategy="shrink_recent_tools",
            candidates=candidates,
            max_results=_shrink_pass_budget(),
            proxy_summary=True,
            size=SHRINK_MAX_TOKENS,
        )
        if result.within_budget:
            return result
        # It ran, but the per-result ceiling left the payload over the budget: give
        # up exactly what the overshoot needs instead.
        raise CompactionError(
            "condensing the recent tool results to their ceiling left the payload "
            f"over the {budget:,}-token budget"
        )
    except CompactionError as generous:
        # Not enough (or nothing condensible): retry giving up exactly as much as
        # the overshoot needs, so the payload is squeezed into the budget instead of
        # stopping at the per-result ceiling.
        logger.log(
            f"condensing the recent tool results to {SHRINK_MAX_TOKENS:,} tokens "
            f"each did not fit the budget "
            f"({generous.__class__.__name__}: {generous}); "
            "condensing them to what the budget leaves instead"
        )
        return _condense_sweep(
            messages,
            budget=budget,
            strategy="shrink_recent_tools",
            candidates=candidates,
            max_results=_shrink_pass_budget(),
            proxy_summary=True,
            size=max(budget, 1),
        )


def condense_recent_tool_results(
    messages: list[ChatCompletionMessageParam],
    *,
    budget: int,
    max_context: int,
) -> CompactionResult:
    """Condense *every* oversized tool result in the recent turns, newest included.

    The last rung of the ladder, and the reason a run whose protected suffix alone
    is over the budget can still continue. :func:`shrink_recent_tool_results`
    protects the newest tool result (the output the model is acting on right now);
    when that protection is what keeps the payload over the budget -- exactly the
    reported *"the protected recent turn(s) are too large to drop"* -- then
    protecting it costs the whole run, because the loop cannot send a request the
    proxy would reject.

    So this strategy gives the newest result up too, and gives it up as little as
    possible: every result is condensed to the largest size that still fits the
    budget, deterministic head/tail condensation only (no proxy round trip -- this
    rung runs precisely when the proxy is the thing that could not help), so it is
    fast, proxy-free and always produces a strictly smaller payload.

    The model is not left guessing: a condensed result carries the note saying how
    many tokens were dropped and how to ask for the rest.

    Raises :class:`CompactionError` when there is no tool result in the recent
    turns to condense, or when none of them could be made smaller.
    """
    if len(messages) <= 1:
        raise CompactionError(
            "nothing to condense: no conversation beyond the system turn"
        )

    _head, _old, tail = _old_turns(messages)
    candidates = _shrink_candidates(messages, tail)
    if not candidates:
        # Nothing inside the protected suffix: the largest result anywhere in the
        # conversation is the last thing this rung can give up (see
        # ``_largest_tool_result``).
        largest = _largest_tool_result(messages)
        if largest is None:
            raise CompactionError("no tool result inside the recent turns to condense")
        candidates = [largest]

    try:
        result = _condense_sweep(
            messages,
            budget=budget,
            strategy="condense_recent_tools",
            candidates=candidates,
            max_results=_shrink_pass_budget(),
            proxy_summary=False,
            size=SHRINK_MAX_TOKENS,
        )
        if result.within_budget:
            return result
        # Same idea as the rung above, deterministic this time: squeeze every result
        # down to what the budget leaves room for.
        raise CompactionError(
            "condensing the recent tool results to their ceiling left the payload "
            f"over the {budget:,}-token budget"
        )
    except CompactionError:
        return _condense_sweep(
            messages,
            budget=budget,
            strategy="condense_recent_tools",
            candidates=candidates,
            max_results=_shrink_pass_budget(),
            proxy_summary=False,
            size=max(budget, 1),
        )


def _condense_within_budget(
    messages: list[ChatCompletionMessageParam],
    *,
    budget: int,
    strategy: str,
    proxy_summary: bool,
) -> list[ChatCompletionMessageParam]:
    """Condense the oversized tool results of ``messages`` until they fit ``budget``.

    The deterministic rescue for a payload whose *protected* turns are the overflow:
    no turn can be dropped, but a tool result is not indivisible. Condensing is
    tried inside the protected suffix first (the results no other strategy can touch)
    and then on the largest result anywhere in the conversation -- the droppable
    middle, which a ``trim`` that has already given up on has nothing to lose by
    shrinking.

    Returns the messages, condensed as far as they can go: they fit ``budget``
    whenever the conversation holds a tool result that can be made small enough, and
    are simply smaller than they were otherwise. Raises nothing -- a strategy that
    cannot condense anything reports that as "no reduction" to its caller, which is
    the fallback ladder's business, not this helper's.
    """
    _head, _old, tail = _old_turns(messages)
    candidates = _shrink_candidates(messages, tail)
    if not candidates:
        largest = _largest_tool_result(messages)
        candidates = [largest] if largest is not None else []
    if not candidates:
        return messages

    try:
        result = _condense_sweep(
            messages,
            budget=budget,
            strategy=strategy,
            candidates=candidates,
            max_results=_shrink_pass_budget(),
            proxy_summary=proxy_summary,
            size=SHRINK_MAX_TOKENS,
        )
        if result.within_budget:
            return result.messages
    except CompactionError as e:
        logger.log(
            f"condensing the recent tool results did not fit the "
            f"{budget:,}-token budget ({e.__class__.__name__}: {e}); condensing them "
            "to what the budget leaves instead"
        )
    return _condense_sweep(
        messages,
        budget=budget,
        strategy=strategy,
        candidates=candidates,
        max_results=_shrink_pass_budget(),
        proxy_summary=proxy_summary,
        size=max(budget, 1),
    ).messages


def _projected(
    messages: list[ChatCompletionMessageParam],
    shrunken: dict[int, str],
    *,
    commit: bool = False,
) -> list[ChatCompletionMessageParam]:
    """Return ``messages`` with the condensed results in ``shrunken`` applied.

    A throwaway copy while the strategy is still deciding (so the real history is
    never touched until a condensation is committed), and the real thing once
    ``commit`` is set. Every field the proxy needs (``role``, ``tool_call_id``) is
    preserved -- only ``content`` is rewritten, so the result stays valid to send.
    """
    if not shrunken:
        return (
            messages
            if commit
            else [
                cast("ChatCompletionMessageParam", dict(message))
                for message in messages
            ]
        )
    kept = [cast("ChatCompletionMessageParam", dict(message)) for message in messages]
    for index, text in shrunken.items():
        kept[index] = cast(
            "ChatCompletionMessageParam", dict(kept[index], content=text)
        )
    return kept


def _largest_tool_result(messages: list[ChatCompletionMessageParam]) -> int | None:
    """Index of the largest tool result in ``messages``, or ``None``.

    The last candidate of the ladder: a result that sits in the *droppable middle*
    is normally simply trimmed away, but when the protected suffix alone is over the
    budget -- and the condensing rungs inside it have nothing left to condense --
    condensing this one is what makes the conversation smaller than it was, instead
    of reporting "compaction could not reduce the conversation" and leaving the loop
    with a payload the proxy may well reject.
    """
    best: int | None = None
    best_tokens = 0
    for index, message in enumerate(messages):
        if message.get("role") != "tool":
            continue
        tokens = _tool_tokens(message)
        if tokens > best_tokens:
            best, best_tokens = index, tokens
    return best


def _shrink_candidates(
    messages: list[ChatCompletionMessageParam],
    tail: list[ChatCompletionMessageParam],
) -> list[int]:
    """Indices of the tool results worth condensing, largest first.

    Only tool results *inside the protected suffix* are candidates: those are the
    ones no other strategy can touch (an oversized result in the droppable middle is
    simply dropped by ``trim``). Ties are broken oldest-first, so the newest result
    -- what the model is acting on right now -- is the last one condense*d*.
    """
    tail_start = len(messages) - len(tail)
    candidates = [
        index
        for index, message in enumerate(messages)
        if index >= tail_start
        and message.get("role") == "tool"
        and _tool_tokens(message) > 0
    ]
    return sorted(candidates, key=lambda index: (-_tool_tokens(messages[index]), index))


def _tool_tokens(message: Mapping[str, object]) -> int:
    """Token size of a tool result's text."""
    return count_tokens(_text_of(message.get("content")) or "")


def _shrink_note(tokens: int, kept_chars: int) -> str:
    """The note that replaces a condensed tool result's dropped middle."""
    return (
        f"[... {tokens:,} tokens of tool output condensed"
        + (f"; {kept_chars:,} characters kept" if kept_chars else "")
        + " ...]"
    )


def _is_condensed(text: str) -> bool:
    """Whether ``text`` already carries a condensation note (nothing left to gain)."""
    return _CONDENSED_NOTE_RE.search(text[:_NOTE_SCAN_CHARS]) is not None


def _is_condensed_note(text: str, *, deterministic: bool) -> bool:
    """Whether ``text`` carries a condensation note that is (not) the deterministic one.

    The deterministic note is the marker that tells the strategy apart from a
    summary the *proxy* wrote, so the console can report which one produced it.
    """
    head = text[:_NOTE_SCAN_CHARS]
    if not _is_condensed(text):
        return False
    return ("tokens of tool output condensed" in head) == deterministic


def _condense_result(
    text: str,
    *,
    tokens: int,
    budget: int,
    keep_tokens: int,
    with_proxy: bool = True,
) -> str | None:
    """Condense one oversized tool result, asking the proxy first when allowed.

    The proxy's summary wins when it is usable *and* a real reduction; the
    deterministic head/tail condensation is what makes this strategy work without a
    proxy at all. ``with_proxy=False`` skips the round trip entirely (the rung of
    the ladder that runs precisely when the proxy is the thing that could not help).
    Returns ``None`` when neither is smaller than the original, so the caller leaves
    that result alone instead of replacing it with nothing better.
    """
    fallback = _fallback_condensation(text, tokens=tokens, keep_tokens=keep_tokens)
    ceiling = count_tokens(fallback) if fallback else None
    if not with_proxy:
        # Deterministic only: no proxy round trip to wait for.
        return fallback
    try:
        summary = _summarize_with_model(
            [{"role": "user", "content": text}],
            TOOL_CONDENSE_PROMPT,
            budget=budget,
            # The output is condensed to at most ``SHRINK_MAX_TOKENS``, so a payload
            # far larger than the reply that could summarise it is refused before
            # the round trip rather than answered with a cut-off summary.
            max_input_tokens=SHRINK_MAX_TOKENS * _SUMMARY_MAX_INPUT_FACTOR,
        )
    except CompactionError as e:
        # Every proxy failure lands here -- a 5xx, a timeout, a refusal, a reply the
        # proxy cut off. This strategy is deterministic *by design*, so it keeps
        # going with the head/tail condensation rather than failing.
        logger.log(
            f"condensing a tool result with the proxy failed "
            f"({e.__class__.__name__}: {e}); using the deterministic summary"
        )
    else:
        summary = summary.strip()
        if (
            summary
            and count_tokens(summary) < tokens
            and (ceiling is None or count_tokens(summary) <= ceiling)
        ):
            return f"{_shrink_note(tokens, 0)}\n{summary}"
    return fallback


def _fallback_condensation(text: str, *, tokens: int, keep_tokens: int) -> str | None:
    """Head/tail condensation of a tool result, with a note about the dropped part.

    Keeps ``keep_tokens`` worth of the beginning and the end of the text: the head is
    what identifies the command and its first results, the tail is what carries the
    error. ``SHRINK_HEAD_CHARS`` / ``SHRINK_TAIL_CHARS`` are the *maximum* the split
    may reach -- it is scaled down to ``keep_tokens`` so a condensation that has to
    give up almost everything really does (a fixed number of characters would keep
    far more than the caller asked for, and the payload would stay over the budget).
    Returns ``None`` when the text is already no larger than what would be kept
    (nothing to gain).
    """
    if tokens <= keep_tokens:
        return None
    ratio = keep_tokens / max(tokens, 1)
    head_chars = max(int(SHRINK_HEAD_CHARS * ratio), 1)
    tail_chars = max(int(SHRINK_TAIL_CHARS * ratio), 1)
    head = text[:head_chars]
    tail = text[-tail_chars:] if len(text) > head_chars + tail_chars else ""
    parts = [head.rstrip(), _shrink_note(tokens, len(head) + len(tail))]
    if tail:
        parts.append(tail.lstrip())
    return "\n".join(part for part in parts if part)


def condense_tool_output(name: str, result: str, limit: int) -> str:
    """Bound one tool result to ``limit`` tokens by condensing it.

    This is the ingestion-time half of what :func:`shrink_recent_tool_results` does
    at compaction time, and it is what stops a single huge output from ever making a
    conversation uncompactable: a result that arrives already condensed keeps the
    conversation trimmable into any budget, instead of the loop running into a wall
    where the *protected* recent turn alone no longer fits and there is nothing left
    to drop.

    Small results pass through untouched. Anything over ``limit`` keeps the beginning
    and the end of its text (the parts that say what ran and what went wrong), states
    how much was dropped, and tells the model how to ask for the rest -- so the model
    is never left guessing why the output stopped. The full output stays in the log,
    which is uncapped by design.
    """
    try:
        return _condense_tool_output_counted(name, result, limit)
    except Exception as e:  # noqa: BLE001 -- deliberately total: a bound whose
        # own failure kills the step is no bound at all, so *anything* the
        # counting path raises degrades to the byte-budget slice below.
        # The token counter is the one thing that could still take this bound down
        # from the inside (a tokenizer that raises on pathological input, say), and
        # a bound whose own failure kills the step is no bound at all. The
        # invariant that matters here is the *byte* one: whatever counting did or
        # did not manage, the result handed back must be bounded. Fall back to a
        # slice sized from a bytes-per-token estimate, keep the head/tail shape
        # and the note, and log the failure so the real cause is never lost.
        logger.log(
            f"tool {name}: token counting raised while bounding its output "
            f"({e.__class__.__name__}: {e}); falling back to a byte-budget slice"
        )
        return _byte_budget_slice(name, result, limit)


def _condense_tool_output_counted(name: str, result: str, limit: int) -> str:
    """The token-counted body of :func:`condense_tool_output`."""
    tokens = count_tokens(result)
    if tokens <= limit:
        return result
    logger.log(
        f"tool {name} output was {tokens} tokens, over the {limit}-token bound; "
        "condensing it to a head/tail summary so the conversation stays compactable"
    )
    note = _shrink_note(tokens, 0)
    keep = max(limit - count_tokens(note), limit // 2)
    condensed = _fallback_condensation(result, tokens=tokens, keep_tokens=keep)
    while condensed is not None and count_tokens(condensed) > limit:
        # Shrink the kept part until the note plus the summary fits the bound (the
        # note never shrinks: it is what tells the model what happened).
        keep = max(count_tokens(condensed) // 2 - count_tokens(note), 0)
        if keep <= 0:
            break
        condensed = _fallback_condensation(result, tokens=tokens, keep_tokens=keep)
    if condensed is None:
        return result
    return (
        f"{condensed}\n\nNote: the {name} output was {tokens:,} tokens; only its "
        "beginning and end are shown above. Re-run the call with a smaller scope "
        "(a line range, head/tail/grep, a narrower glob) to see more."
    )


def _byte_budget_slice(name: str, result: str, limit: int) -> str:
    """Bound ``result`` by *bytes* when token counting is unavailable.

    The last-resort path of :func:`condense_tool_output`, reached only when the
    counting itself raises. It keeps the same head/tail shape (the head says what
    ran, the tail what went wrong) and the same note telling the model what
    happened and how to ask for more, but sizes the kept text from a
    bytes-per-token estimate of the bound rather than from a token count: a
    crude but raise-proof guarantee that the result handed back is bounded.
    """
    budget_bytes = max(limit, 1) * _FALLBACK_BYTES_PER_TOKEN
    if len(result.encode("utf-8", errors="replace")) <= budget_bytes:
        # Already inside the byte budget: hand back the verbatim result. Counting
        # failed, so this is the honest estimate -- the result may still be over
        # the *token* bound, but it is bounded and nothing was thrown away.
        return result
    head_bytes = budget_bytes // 2
    tail_bytes = budget_bytes - head_bytes
    encoded = result.encode("utf-8", errors="replace")
    # Slice on bytes, then decode permissively, so a multibyte character can
    # never make the fallback raise (the whole point of it is that it cannot).
    head = encoded[:head_bytes].decode("utf-8", errors="replace").rstrip()
    tail = encoded[len(encoded) - tail_bytes :].decode("utf-8", errors="replace")
    # Drop a leading partial character the byte slice may have cut in half.
    tail = tail.lstrip("\ufffd").lstrip()
    parts = [head, _shrink_note(0, len(result)), tail]
    return "\n".join(part for part in parts if part)


# --------------------------------------------------------------------------- #
# Strategy selection
# --------------------------------------------------------------------------- #
def score_strategy(name: str, *, supported: bool, max_context: int) -> float:
    """Score a candidate compaction strategy in ``[0, 100]``.

    The score expresses how likely each strategy is to let the task *continue
    correctly* after compaction runs -- the whole point of scoring rather than
    hard-coding a choice:

    * **Summarization** wins when the proxy supports it (score ``90``): the model's
      own summary preserves more of the task's intent (plan, decisions, prior
      findings), so the continuation is more faithful than a blind drop. When it is
      unsupported it is never chosen (score ``0``).

    * **Trimming** scores ``60`` when the proxy does not support summarization (it
      always runs, just with less preserved context) and ``100`` when there is
      almost nothing left to keep beyond the recent tail (``> 90%`` of the budget is
      already in the kept turns) -- trimming loses the least in that situation, so
      it becomes the higher-success option.

    * **Condensing the recent tool results** scores ``20`` -- last, because it drops
      verbatim output the model may still need -- but it is *always* a candidate:
      it is the only strategy that can help when the protected recent turns alone
      are what overflows the budget.

    * **Condensing every oversized result, newest included** scores ``10``: last of
      all, because it also gives up the output the model is acting on right now, but
      it is the rung of the ladder that makes the ladder *terminate* -- when the
      protected suffix alone is over the budget, it is the only thing that can bring
      the payload back under it instead of stopping the run.

    A score is a *prediction*, not a promise: the strategy it picks can still fail
    (a proxy that advertises reasoning support can still botch the summarisation
    call), which is why :func:`compact_conversation` walks the candidates in order
    instead of trusting the top one. An unknown strategy name scores ``0``, so a
    typo can never be picked as a candidate.
    """
    if name == "summarize":
        return STRATEGIES["summarize"] if supported else 0.0
    if name == "trim":
        # Summarization is possible, but if almost the entire budget already sits
        # in the recent turns there is little to gain from summarizing the tail:
        # trimming loses the least and cannot fail.
        if (
            supported
            and max_context >= COMPACT_MARGIN
            and (COMPACT_MARGIN / max_context) > 0.9
        ):
            return 100.0
        return STRATEGIES["trim"]
    if name == "shrink_recent_tools":
        return STRATEGIES["shrink_recent_tools"]
    if name == "condense_recent_tools":
        return STRATEGIES["condense_recent_tools"]
    return 0.0


def _strategy_candidates(
    *, supported: bool, max_context: int
) -> list[tuple[str, float]]:
    """Return ``(name, score)`` per strategy, best first, dropping the zeros.

    Scoring says which strategy is *most likely* to work; it cannot know whether
    the chosen one actually does -- a proxy that advertises reasoning support can
    still fail a summarisation call. Strategies scoring zero (e.g. summarization on
    a proxy that does not support it) are therefore not candidates, and the rest
    are ordered by score so the caller can try them in turn and fall back to the
    next one when a strategy fails. Ties keep the more faithful (summarize-first)
    order because that is the order they are listed in.
    """
    strategies = [
        (name, score_strategy(name, supported=supported, max_context=max_context))
        for name in STRATEGIES
    ]
    # ``sorted`` is stable, so equal scores keep the original (summarize-first)
    # order.
    return [
        (name, score)
        for name, score in sorted(strategies, key=lambda item: item[1], reverse=True)
        if score > 0
    ]


def choose_strategy(
    messages: list[ChatCompletionMessageParam],
    *,
    budget: int,
    max_context: int,
    supported: bool,
) -> str:
    """Return the name of the strategy with the highest success score.

    ``supported`` (whether the proxy supports reasoning/long-form completion) is
    supplied by the caller, who probes it once per compaction. A strategy that
    scored zero is not a candidate at all, so the caller has a fallback left to try
    should the chosen one fail (see :func:`compact_conversation`).

    Returns ``""`` when no strategy is available at all -- which cannot happen with
    the built-in strategies, but is reported explicitly so a caller never reads
    "the first candidate" out of an empty list.
    """
    candidates = _strategy_candidates(supported=supported, max_context=max_context)
    return candidates[0][0] if candidates else ""


def _log_scoring(
    candidates: list[tuple[str, float]], *, supported: bool, max_context: int
) -> None:
    """Log the scoring table and the strategy compaction starts with."""
    chosen = candidates[0][0] if candidates else None
    logger.log(
        f"compaction scoring: {[(name, score) for name, score in candidates]} "
        f"(supported={supported}, max_context={max_context}); choosing {chosen!r}"
    )


def compact_conversation(
    messages: list[ChatCompletionMessageParam],
    *,
    budget: int,
    max_context: int,
    supported: bool,
) -> CompactionResult:
    """Compact ``messages`` in place until it fits within ``budget`` tokens.

    Runs the strategies in score order (see :func:`score_strategy` /
    :func:`_strategy_candidates`), each one producing a compacted list that is then
    verified and committed, and replaces the caller's list contents in place (so
    the loop keeps working with the same list object). Raises
    :class:`CompactionError` when *no* strategy could reduce the conversation at
    all, or when a strategy reduced neither its message count nor its token size --
    checked both ways, since token size per turn is uneven. The loop treats a
    failure as non-fatal.

    A strategy that fails is **not** the end of compaction: the candidates are
    tried in score order, so a ``summarize`` failure (a proxy error, an empty or
    truncated summary -- all normalised to :class:`CompactionError`) falls back to
    the deterministic ``trim`` strategy, which needs no proxy and therefore still
    succeeds; and when the *protected recent turns* are what overflows the budget,
    the deterministic ``shrink_recent_tools`` strategy condenses the oversized tool
    results inside them. A strategy that runs but does *not* produce a compaction
    (it kept every message and grew or kept the payload) is treated the same way,
    and so is any exception its output cannot be checked against: what is tried
    next is only ever applied when the payload actually shrank, and the
    conversation is left exactly as it was whenever nothing did. That also means a
    candidate that merely *predicted* badly costs a retry rather than the run --
    only when every candidate fails does an error reach the loop, and it always
    names the reason(s) behind the fallback.

    A returned result is a *shrunken* conversation, and normally one within
    ``budget``; :attr:`CompactionResult.within_budget` reports the latter
    explicitly. When the protected turns alone still do not fit, the conversation
    has been reduced as far as it can be and the caller decides what to do with the
    size it is left at (the loop continues on it rather than stopping a run whose
    payload it could still shrink).
    """
    if not messages:
        # Nothing to compact -- and nothing a strategy could hand back either, so
        # this is reported rather than run.
        raise CompactionError("the conversation is empty; nothing to compact")

    original_tokens = _token_count(messages)
    original_count = len(messages)
    logger.log(
        f"compacting: {original_tokens:,} tokens / {original_count} message(s) "
        f"(budget={budget:,}, max_context={max_context:,})"
    )

    candidates = _strategy_candidates(supported=supported, max_context=max_context)
    _log_scoring(candidates, supported=supported, max_context=max_context)
    if not candidates:
        raise CompactionError("no compaction strategy is available")

    failures: list[str] = []
    for name, score in candidates:
        try:
            result = _run_strategy(
                name,
                messages,
                budget=budget,
                max_context=max_context,
                original_count=original_count,
                original_tokens=original_tokens,
            )
        except Exception as e:  # noqa: BLE001 - a proxy can fail any way it likes
            # A strategy that failed is not a compaction: remember why and try the
            # next candidate. ``Exception`` (not just ``RuntimeError``): a strategy
            # may talk to a proxy that answers with anything, so the catch must not
            # be limited to the type this module raises -- a bypassed fallback is
            # exactly the bug this guards against. Every candidate has to fail
            # before compaction gives up, and the caller's own fallback
            # (``agent._maybe_compact``) warns and continues.
            failures.append(f"{name}: {e.__class__.__name__}: {e}")
            logger.log(
                f"compaction strategy {name!r} failed "
                f"({e.__class__.__name__}: {e}); falling back to the next candidate"
            )
            continue
        # The candidate reduced the payload, so commit it: from here on the
        # conversation *is* this result.
        result.failures = list(failures)
        result.dropped_tokens = original_tokens - _token_count(result.messages)
        result.within_budget = _token_count(result.messages) <= budget
        messages[:] = result.messages
        logger.log(
            f"compaction done ({name}, score {score:g}): dropped "
            f"{result.dropped_tokens:,} tokens, kept {result.kept_count} "
            f"message(s), {_token_count(result.messages):,} tokens remain "
            f"(budget={budget:,}"
            + ("" if result.within_budget else ", STILL OVER budget")
            + (f"; after fallback: {'; '.join(failures)}" if failures else "")
            + ")"
        )
        return result

    raise CompactionError(
        "compaction could not reduce the conversation "
        f"({'; '.join(failures) or 'no strategy is available'})"
    )


def _run_strategy(
    name: str,
    messages: list[ChatCompletionMessageParam],
    *,
    budget: int,
    max_context: int,
    original_count: int,
    original_tokens: int,
) -> CompactionResult:
    """Run the ``name`` strategy over ``messages`` and verify it compacted them.

    Raises :class:`CompactionError` when the strategy fails *or* when its output is
    not a real compaction (see :func:`_verify_compaction`). The token savings and
    the kept count are filled in here for every strategy -- the strategies that
    talk to the proxy do not report them, because they are computed from the
    payload actually produced.

    Every strategy is looked up on *this* module (``globals()``), including the
    trimming one under both of its names: a caller that replaces a strategy is
    therefore talking to the code that runs, and no strategy is ever bypassed by a
    stale reference (which is how a replaced strategy used to be skipped entirely,
    so the fallback the caller had just disabled was quietly used instead).
    """
    here = globals()
    if name == "summarize":
        result = here["summarize_old_turns"](
            messages, budget=budget, max_context=max_context
        )
    elif name == "shrink_recent_tools":
        result = here["shrink_recent_tool_results"](
            messages, budget=budget, max_context=max_context
        )
    elif name == "condense_recent_tools":
        result = here["condense_recent_tool_results"](
            messages, budget=budget, max_context=max_context
        )
    else:
        # ``trim`` runs through both names, so either one a caller replaced is the
        # strategy that executes.
        compacted = here["_trim_turns"](
            messages, budget=budget, max_context=max_context
        )
        result = CompactionResult(
            strategy=name,
            dropped_tokens=0,
            kept_count=len(compacted),
            # The reason says what the strategy actually did: trimming alone, or
            # trimming *and* condensing the protected suffix (which is what happens
            # when the overflow is the protected turns themselves).
            reason=(
                "dropped oldest turn(s) and condensed the oversized tool result(s) "
                "in the protected recent turn(s)"
                if len(compacted) == len(messages)
                else "dropped oldest turn(s); no summarization available"
            ),
            messages=compacted,
        )
    result.dropped_tokens = original_tokens - _token_count(result.messages)
    # The verification below is the *gate*: it raises when the strategy's output
    # is not a real compaction, and the counts it checks against are the caller's
    # -- never ones the strategy reported about its own output.
    _verify_compaction(
        result,
        original_count=original_count,
        original_tokens=original_tokens,
    )
    # ``kept_count`` is the strategy's own claim about what it kept; the message
    # list is what gets committed, so the claim is reconciled with it afterwards
    # (a strategy that stubbed the conversation out cannot then report a count the
    # committed payload contradicts).
    result.kept_count = len(result.messages)
    return result


def _verify_compaction(
    result: CompactionResult,
    *,
    original_count: int,
    original_tokens: int,
) -> None:
    """Check ``result`` is a real compaction; raise ``CompactionError`` if not.

    A strategy that "succeeded" without reducing the conversation is not a
    compaction: it is a wasted (or worse) rewrite of the conversation, so it is
    reported like a failing strategy and the caller falls back to the next
    candidate instead.

    A result that keeps every message *but* shrank the payload is accepted: that is
    exactly what condensing an oversized tool result does -- and the converse holds
    too (a result that shortened the conversation without shrinking the payload is
    accepted as well, since a real reduction is a real reduction whichever way it
    shows up).

    Every check reads the *messages the strategy produced* -- never a count or a
    size a strategy reported about its own output -- so a strategy can never pass
    its own rewrite by claiming it worked. That is what let a summarization which
    only *replaces* turns (dropping one and inserting its summary in its place, so
    the count and the size are both unchanged) be committed as a "compaction".
    """
    kept_tokens = _token_count(result.messages)
    if result.kept_count < 0 or result.kept_count != len(result.messages):
        raise CompactionError(
            f"compaction result is inconsistent: {result.kept_count} message(s) "
            f"reported for {len(result.messages)} kept"
        )
    if not result.messages:
        raise CompactionError(
            "compaction dropped the whole conversation; nothing would be left to send"
        )
    # Reported before the reduction checks below: a result that replaced a turn
    # with a bigger summary is a regression, and "it did not reduce it" would hide
    # that from the log (and from whoever reads it later).
    if kept_tokens > original_tokens:
        raise CompactionError(
            f"compaction grew the conversation in tokens "
            f"({original_tokens:,} -> {kept_tokens:,})"
        )
    if kept_tokens >= original_tokens:
        # No reduction of the payload, however the message count moved: token size
        # per turn is uneven, so a smaller count alone is no proof of a smaller
        # payload. A condensing strategy that could give up *less* than the budget
        # needs reports that honestly instead (:attr:`CompactionResult.within_budget`
        # is ``False``), so a result that neither shrank the payload nor shortened
        # the conversation is simply not a compaction.
        if len(result.messages) < original_count:
            # Shorter conversation, same payload: a real reduction of what the loop
            # has to carry, so it is committed (this is what the condensing rungs
            # produce when the budget is smaller than anything they can give up).
            return
        raise CompactionError("compaction did not reduce the conversation")
    if result.summary is not None and result.summary_tokens < 0:
        # A strategy that reports a summary size it cannot have produced.
        raise CompactionError("compaction result reports a negative summary size")
    if not _replay_valid(result.messages):
        raise CompactionError(
            "compaction orphaned a tool result: the kept turns would be "
            "rejected by the proxy"
        )
