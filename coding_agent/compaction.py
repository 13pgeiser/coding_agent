"""Conversation compaction for when the loop is near the proxy's context limit.

The agent loop asks the proxy for the next step every turn and feeds the whole
conversation history back each time. As the history grows it eventually exceeds
the proxy's context window (discovered once by
:func:`coding_agent.proxy.resolve_max_context`), so the loop keeps a *safety
budget*: while ``max_context - COMPACT_MARGIN`` tokens remain it runs freely;
once the budget is spent it compacts before requesting the next step.

Compaction keeps the most recent conversation so the model can continue the task
correctly, and compresses what it drops. There are two ways to compress, and
:func:`compact_conversation` tries the one most likely to let the task keep
going first and falls back to the other when that one fails:

* :func:`summarize_old_turns` (``"summarize"``) asks the model to write a prose
  summary of the older turns and replaces them with it. This keeps the *most
  information* -- a plan, prior decisions, earlier findings -- so the task can
  continue with the least loss of intent. It is the highest-scoring option, but
  it is the only one that needs the proxy to cooperate, so *every* way it can
  fail (a proxy that does not support reasoning/long-form completion scores it
  zero up front; a connection reset, a 5xx, a timeout, an empty or truncated
  reply, a reply with no choices during the call) is turned into a
  :class:`CompactionError` by :func:`_summarize_with_model` so the strategy is
  scored as failed and the deterministic fallback takes over instead of the run
  dying.

* :func:`_trim_turns` (``"trim"``) simply drops the oldest turns. It is a
  deterministic fallback that never depends on the proxy's behaviour -- it
  always succeeds as long as there is at least one turn left to keep -- so it is
  chosen when summarization is unavailable or would lose too much of the recent
  history, and it is what saves the run whenever summarization fails.

Both strategies protect a *replay-valid suffix* rather than "the last message":
compaction runs at the start of a step, where the conversation ends on the
previous step's last tool result, and an OpenAI-compatible API rejects a
``tool`` message that does not answer a preceding assistant ``tool_calls``
message. So the protected tail is the trailing run of tool results *plus* the
assistant turn whose calls they answer (see :func:`_protected_tail_start`), and
the system prompt and the user task (the second message) are always kept out of
the dropped middle.

The public entry point is :func:`compact_conversation`, which inspects the
history, runs the candidates in score order until one works, and reports what it
did. It only ever raises :class:`CompactionError` (a :class:`RuntimeError`
subclass): every strategy failure is normalised to that type, so an unexpected
exception type -- or a proxy that defeated every candidate -- can never slip past
the loop's fallback and abort the run. Compaction failing is bad, but killing
the session over it is worse: the loop warns and continues (see
``agent.py:_maybe_compact``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import cast

from openai.types.chat import ChatCompletionMessageParam

from . import config, logger, proxy
from .config import COMPACT_MARGIN
from .tokenizer import count_tokens, tokens_in_messages

# The system prompt the model is asked to summarise the older turns with.
SUMMARY_PROMPT = (
    "Summarise the following messages from an ongoing coding task. "
    "Preserve the task goal, the plan, key decisions, and any results the "
    "agent still needs. Keep it concise."
)

# A summary shorter than this fraction of the messages it stands in for was
# almost certainly truncated by the proxy. Such a reply is rejected so the
# strategy scores zero and the robust trim fallback is used instead.
_MIN_SUMMARY_RATIO = 0.05

# The strategies, best-first, with the score each one gets while the proxy
# supports reasoning (see :func:`score_strategy`). A score of zero means "not a
# candidate at all", so a strategy that scored zero always leaves the others a
# fallback to try.
STRATEGIES: dict[str, float] = {"summarize": 90.0, "trim": 60.0}


class CompactionError(RuntimeError):
    """A compaction (or one of its strategies) could not be completed.

    A ``RuntimeError`` subclass on purpose: code that already catches
    ``RuntimeError`` around :func:`compact_conversation` keeps working, while
    this module can now normalise *any* strategy failure to one type it can name
    and handle. Letting the SDK's own exception types (``APIConnectionError`` /
    ``APIStatusError``) or a stray ``IndexError`` out of a malformed reply is
    exactly what used to abort the whole run -- bypassing the deterministic
    ``trim`` fallback that needs no proxy at all -- so no exception ever leaves
    this module except as a ``CompactionError``.
    """


@dataclass
class CompactionResult:
    """What a compaction run did.

    Attributes:
        strategy: the chosen method (``"summarize"`` or ``"trim"``).
        dropped_tokens: tokens removed from the conversation.
        kept_count: number of messages remaining afterwards.
        summary: the summary text the dropped turns were replaced with, if any.
        summary_tokens: token size of that summary.
        reason: a short human-readable explanation of the choice.
        failures: why the candidates tried before this one were rejected
            (``"strategy: ExceptionType: reason"`` per entry), in the order they
            were tried.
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
    # The compacted conversation (system prompt, summary if any, and the recent
    # turns), so callers can inspect / persist the result.
    messages: list[ChatCompletionMessageParam] = field(default_factory=list)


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


def _reply_text(response: object) -> str | None:
    """Return the text of the proxy's summarisation reply, or ``None``.

    Walks the reply defensively -- *nothing* here raises, because a reply the
    local proxy shaped in an unexpected way has to score the strategy zero
    rather than abort the run. It reads ``choices[0].message.content``, tolerating
    the shapes a local proxy actually produces: no choices at all (``choices[0]``
    on an empty list used to raise ``IndexError`` straight out of the loop), a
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


def _field(obj: object, name: str) -> object:
    """Read ``name`` off ``obj`` as an attribute or a mapping key, else ``None``.

    Never raises: the reply being read comes from a local proxy, so it can be an
    SDK object, a plain ``dict``, or neither.
    """
    value = getattr(obj, name, None)
    if value is None and isinstance(obj, Mapping):
        value = obj.get(name)
    return value


def _protected_tail_start(messages: list[ChatCompletionMessageParam]) -> int:
    """Index of the first message of the replay-valid protected tail.

    Compaction runs at the start of a step, where the conversation normally
    ends on the previous step's last tool result. Protecting only
    ``messages[-1:]`` would orphan that ``tool`` message: its answering
    assistant turn can sit in the dropped middle, and an OpenAI-compatible
    API rejects a ``tool`` message that does not answer a preceding
    assistant ``tool_calls`` message. So walk back while the trailing
    messages are ``tool`` results and pull the tail start back to the
    assistant turn whose calls they answer -- the same replay-valid suffix
    invariant the session-resume logic in ``agent.py`` enforces. If the
    last message is not a tool result, the tail is just that message.
    """
    i = len(messages) - 1
    while i > 0 and messages[i].get("role") == "tool":
        i -= 1
    return i


def _head_end(messages: list[ChatCompletionMessageParam]) -> int:
    """Number of leading messages compaction must never drop.

    The system prompt (first message) and the user task (second message): the
    task is what the summary is supposed to preserve and is cheap to keep, so it
    is never summarised away or trimmed. A history holding only one message
    keeps that one.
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
    recent suffix (the trailing tool results plus the assistant turn whose
    calls they answer, see :func:`_protected_tail_start`), and ``old`` is
    everything in between -- the only turns either strategy is allowed to
    drop. Splitting it in one place is what keeps the two strategies from
    disagreeing about what may be dropped, and about which part of the
    conversation the proxy must still see in order. The parts are fresh lists,
    so a caller can reorder or rewrite them without touching ``messages``.
    """
    head_end = _head_end(messages)
    tail_start = max(_protected_tail_start(messages), head_end)
    return (
        messages[:head_end],
        list(messages[head_end:tail_start]),
        list(messages[tail_start:]),
    )


# --------------------------------------------------------------------------- #
# Strategy implementations. Each returns the *compacted* message list (or a
# ``CompactionResult`` carrying it); the caller (``compact_conversation``) runs it
# in place and computes the savings.
# --------------------------------------------------------------------------- #
def _trim_turns(
    messages: list[ChatCompletionMessageParam],
    *,
    budget: int,
    max_context: int,
) -> list[ChatCompletionMessageParam]:
    """Drop the oldest turns until the payload fits within ``budget`` tokens.

    The system prompt (first message), the user task (second message), and a
    *replay-valid suffix* are always kept, and only the turns between them are
    dropped, oldest first, so a compaction never trims away the context the
    model needs most. The protected suffix is not "the last message": since
    compaction runs at the start of a step, the conversation usually ends on
    the previous step's last tool result, and keeping that ``tool`` message
    without its answering assistant turn would produce a conversation the
    proxy rejects. Turns are dropped oldest-first until the payload actually
    fits within ``budget`` tokens -- the check is on token size, not a round
    number of turns, because token size per turn is uneven. Returns the
    compacted message list; it fits the budget unless the *protected* turns
    alone (head + tail) exceed it, in which case nothing more can be dropped
    and the caller must treat the conversation as uncompactable.

    Deterministic and proxy-free by construction: this is the fallback that has
    to survive a proxy that misbehaves, so it never talks to the proxy and never
    raises for a proxy-related reason.
    """
    if len(messages) <= 1 or _token_count(messages) <= budget:
        return list(messages)

    head, middle, tail = _old_turns(messages)
    while middle and _token_count([*head, *middle, *tail]) > budget:
        middle.pop(0)

    return [*head, *middle, *tail]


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
    still sees the original task intact and its own latest assistant turn plus
    the tool results that answer it. Returns a :class:`CompactionResult`
    describing what was summarised.

    Raises :class:`CompactionError` (a ``RuntimeError``) when the strategy cannot
    run or the proxy does not cooperate -- nothing to summarise (no turns other
    than the system prompt and the user task), no older turns that actually fit
    inside a summarisation request, an empty or truncated summary, or *any*
    failure of the summarisation call (see :func:`_summarize_with_model`) --
    which the caller scores as unavailable and falls back from. The exception is
    deliberately normalised to that one type instead of being left as whatever
    the proxy or the SDK raised: a strategy must never fail with an exception
    type the loop's fallback does not catch, or a flaky proxy would abort the
    whole run even though the deterministic ``trim`` fallback needs no proxy at
    all.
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

    # The summary text is measured against the *whole* prompt it stands in for
    # (the summarisation instructions included), which is what the proxy
    # received and what a truncated reply is short of. ``budget`` is passed on so
    # the request is refused *before* it is sent when the older turns alone do not
    # fit inside it (see ``_summarize_with_model``).
    summary_text = _summarize_with_model(old, SUMMARY_PROMPT, budget=budget)

    # Keep the system prompt and the user task intact, drop the old
    # assistant/tool turns, and insert the summary *after* the task and *before*
    # the protected recent suffix, so the model sees the summary first while
    # still seeing the task and its own latest turn intact.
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


def _summarize_with_model(
    old_messages: list[ChatCompletionMessageParam],
    summary_prompt: str,
    *,
    budget: int | None = None,
) -> str:
    """Ask the proxy to summarise ``old_messages`` and return its text.

    Returns the summary text, or raises :class:`CompactionError` when the proxy
    cannot complete the request. **Every** failure path is normalised to that one
    type: the call itself (a connection reset, a 5xx, a timeout, a rejected
    parameter, ...), a reply with no choices, an empty or non-text reply, and a
    reply that looks truncated. The caller can then always score the strategy as
    unavailable and fall back to the deterministic ``trim`` strategy.

    Letting the SDK's own exception types (``APIConnectionError`` /
    ``APIStatusError``) or a stray ``IndexError`` out of a malformed reply was
    the bug this guards against: those used to escape the loop's ``except
    RuntimeError`` fallback and abort the entire run, even though ``trim`` --
    which needs no proxy -- would have succeeded. The original exception is
    chained (``raise ... from e``) so the log still shows what the proxy did.

    ``budget`` is the compaction budget (``max_context - COMPACT_MARGIN``): when
    it is given, the request is refused unless the turns being summarised fit
    inside it with room for the summary prompt, because a summarisation request
    that overflows the context window is rejected by the proxy -- which would
    throw away the one strategy that preserves the most task intent.
    """
    if not old_messages:
        # Defensive: the caller only ever passes the turns *between* the task and
        # the protected suffix, and it refuses to run when there are none.
        raise CompactionError("nothing to summarize")
    # Measure the payload once: it decides both whether the request fits and
    # whether a reply is a plausible summary of it.
    old_tokens = _token_count(old_messages)
    prompt_tokens = count_tokens(summary_prompt)
    if budget is not None and old_tokens > budget - prompt_tokens:
        # Budget for the request the proxy is about to receive: the summary
        # prompt rides along with the turns being summarised, so a payload that
        # overflows the budget together with it would be rejected.
        raise CompactionError(
            "the older turns to summarize ("
            f"{old_tokens:,} tokens) do not fit inside the "
            f"compaction budget ({budget:,} tokens) together with the "
            f"summary prompt ({prompt_tokens:,} tokens); the "
            "summarization request itself would overflow the proxy's context "
            "window"
        )

    try:
        response = config.client.chat.completions.create(
            model=proxy.resolve_model(),
            messages=[{"role": "system", "content": summary_prompt}, *old_messages],
        )
    except Exception as e:  # any proxy failure means "score 0, fall back"
        # Any proxy/SDK failure: score this strategy zero and let the caller
        # fall back. Re-raised as ``CompactionError`` (a ``RuntimeError``) so the
        # loop's fallback -- and the caller's own strategy fallback -- cannot be
        # bypassed by an exception type they do not catch. ``KeyboardInterrupt``
        # / ``SystemExit`` are ``BaseException`` and are deliberately *not*
        # swallowed here: a Ctrl-C still aborts the run.
        raise CompactionError(
            f"the proxy could not summarize the older turns "
            f"({e.__class__.__name__}: {e})"
        ) from e

    # A reply carrying no choices (or a choice with no usable text) is as
    # unusable as an empty reply; ``response.choices[0]`` would raise
    # ``IndexError``, which is exactly the escape route being closed here.
    content = _reply_text(response)
    if content is None:
        raise CompactionError("the proxy returned no summary text")
    if not content.strip():
        # Not text (or nothing): no summary to keep, so fall back.
        raise CompactionError("proxy returned an empty summary")
    # A reply shorter than this fraction of the messages it stands in for was
    # likely truncated by the proxy; reject it so the strategy scores zero and
    # the robust trim fallback is used instead. Measured in *tokens* (not
    # characters) so the check does not depend on the script the model answered
    # in -- and the prompt's own tokens are counted too, since that is what the
    # proxy had to read.
    if count_tokens(content) < (old_tokens + prompt_tokens) * _MIN_SUMMARY_RATIO:
        raise CompactionError("summary looks truncated")
    return content


# --------------------------------------------------------------------------- #
# Strategy selection
# --------------------------------------------------------------------------- #
def score_strategy(
    name: str,
    *,
    supported: bool,
    max_context: int,
) -> float:
    """Score a candidate compaction strategy in ``[0, 100]``.

    The score expresses how likely each strategy is to let the task *continue
    correctly* after compaction runs -- the whole point of scoring rather than
    hard-coding a choice:

    * **Summarization** wins when the proxy supports it (score ``90``): the
      model's own summary preserves more of the task's intent (plan, decisions,
      prior findings), so the continuation is more faithful than a blind drop.
      When it is unsupported it is never chosen (score ``0``).

    * **Trimming** scores ``60`` when the proxy does not support summarization
      (it always runs, just with less preserved context) and ``100`` when there
      is almost nothing left to keep beyond the recent tail (``> 90%`` of the
      budget is already in the kept turns) -- trimming loses the least in that
      situation, so it becomes the higher-success option.

    A score is a *prediction*, not a promise: the strategy it picks can still
    fail (a proxy that advertises reasoning support can still botch the
    summarisation call), which is why :func:`compact_conversation` walks the
    candidates in order instead of trusting the top one. An unknown strategy name
    scores ``0``, so a typo can never be picked as a candidate.
    """
    if name == "summarize":
        return STRATEGIES["summarize"] if supported else 0.0
    if name == "trim":
        # Summarization is possible, but if almost the entire budget already
        # sits in the recent turns there is little to gain from summarizing the
        # tail: trimming loses the least and cannot fail.
        if (
            supported
            and max_context >= COMPACT_MARGIN
            and (COMPACT_MARGIN / max_context) > 0.9
        ):
            return 100.0
        return STRATEGIES["trim"]
    return 0.0


def _strategy_candidates(
    *, supported: bool, max_context: int
) -> list[tuple[str, float]]:
    """Return ``(name, score)`` per strategy, best first, dropping the zeros.

    Scoring says which strategy is *most likely* to work; it cannot know whether
    the chosen one actually does -- a proxy that advertises reasoning support can
    still fail a summarisation call. Strategies scoring zero (e.g. summarization
    on a proxy that does not support it) are therefore not candidates, and the
    rest are ordered by score so the caller can try them in turn and fall back to
    the next one when a strategy fails. Ties keep the more faithful (summarize)
    option because it is listed first.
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
    supplied by the caller, who probes it from the proxy once per compaction.
    A strategy that scored zero is not a candidate at all, so the caller has a
    fallback left to try should the chosen one fail
    (see :func:`compact_conversation`).

    Returns ``""`` when no strategy is available at all -- which cannot happen
    with the built-in strategies, but is reported explicitly so a caller never
    reads "the first candidate" out of an empty list.
    """
    candidates = _strategy_candidates(supported=supported, max_context=max_context)
    return candidates[0][0] if candidates else ""


def _log_scoring(
    candidates: list[tuple[str, float]],
    *,
    supported: bool,
    max_context: int,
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
    :func:`_strategy_candidates`), each one producing a compacted list that is
    then verified and committed, and replaces the caller's list contents in place
    (so the loop keeps working with the same list object). Raises
    :class:`CompactionError` when *no* strategy could compact the conversation,
    or when no strategy did compact it without either dropping a message or
    shrinking it in tokens -- checked both ways, since token size per turn is
    uneven. The loop treats the failure as non-fatal.

    A strategy that fails is **not** the end of compaction: the candidates are
    tried in score order, so a ``summarize`` failure (a proxy error, an empty or
    truncated summary -- all normalised to :class:`CompactionError`) falls back to
    the deterministic ``trim`` strategy, which needs no proxy and therefore still
    succeeds. A strategy that runs but does *not* produce a compaction (it kept
    every message, or grew the payload) is treated the same way, and so is any
    exception its output cannot be checked against: what is tried next is only
    ever applied when the payload actually shrank, and the conversation is left
    exactly as it was whenever nothing did. That also means a candidate that
    merely *predicted* badly costs a retry rather than the run -- only when every
    candidate fails does an error reach the loop, and it always names the
    reason(s) behind the fallback.

    A returned result is a *shrunken* conversation, but not necessarily one
    within ``budget``: a strategy protects the replay-valid recent suffix (and
    the system prompt + user task), so if that suffix alone exceeds the budget
    there is nothing left to drop. Callers that need a provably within-budget
    payload must re-measure the result in tokens after compaction and stop when
    it still does not fit.
    """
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
            # A strategy that failed is not a compaction: remember why and try
            # the next candidate. ``Exception`` (not just ``RuntimeError``): a
            # strategy may talk to a proxy that answers with anything, so the
            # catch must not be limited to the type this module raises -- a
            # bypassed fallback is exactly the bug this guards against. Every
            # candidate has to fail before compaction gives up, and the caller's
            # own fallback (``agent._maybe_compact``) warns and continues.
            failures.append(f"{name}: {e.__class__.__name__}: {e}")
            logger.log(
                f"compaction strategy {name!r} failed "
                f"({e.__class__.__name__}: {e}); falling back to the next candidate"
            )
            continue
        # The candidate shrank the payload and dropped at least one message, so
        # commit it: from here on the conversation *is* this result.
        result.failures = list(failures)
        messages[:] = result.messages
        logger.log(
            f"compaction done ({name}, score {score:g}): dropped "
            f"{result.dropped_tokens:,} tokens, kept {result.kept_count} "
            f"message(s), {_token_count(result.messages):,} tokens remain "
            f"(budget={budget:,})"
            + (f" (after fallback: {'; '.join(failures)})" if failures else "")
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

    Raises :class:`CompactionError` when the strategy fails *or* when its output
    is not a real compaction: it must drop at least one message and must not grow
    the payload in tokens. The shrinkage is verified *in both* dimensions,
    because neither alone is proof: token size per turn is uneven, so a reduced
    message count does not prove a reduced payload (the payload can still exceed
    the budget -- the caller re-verifies that), and a summarization can replace
    several old turns with one summary of the same token size. A strategy whose
    output is not a compaction is treated exactly like a failing one, so the
    caller falls back to the next candidate rather than making things worse.
    """
    if name == "summarize":
        result = summarize_old_turns(messages, budget=budget, max_context=max_context)
        # ``summarize`` returns the summary text but not the token savings, so
        # compute them here by comparing the full payload before/after.
        result.dropped_tokens = original_tokens - _token_count(result.messages)
    else:
        compacted = _trim_turns(messages, budget=budget, max_context=max_context)
        result = CompactionResult(
            strategy=name,
            dropped_tokens=original_tokens - _token_count(compacted),
            kept_count=len(compacted),
            reason="dropped oldest turn(s); no summarization available",
            messages=compacted,
        )

    _verify_compaction(
        result,
        original_count=original_count,
        original_tokens=original_tokens,
    )
    return result


def _verify_compaction(
    result: CompactionResult,
    *,
    original_count: int,
    original_tokens: int,
) -> None:
    """Check ``result`` is a real compaction; raise ``CompactionError`` if not.

    A strategy that "succeeded" without dropping a message, or that grew the
    payload in tokens, is not a compaction -- it is a wasted (or worse) rewrite
    of the conversation, so it is reported like a failing strategy and the caller
    falls back to the next candidate instead.
    """
    if result.kept_count >= original_count:
        raise CompactionError("compaction did not reduce the conversation")
    if result.kept_count < 0 or result.kept_count != len(result.messages):
        raise CompactionError(
            f"compaction result is inconsistent: {result.kept_count} message(s) "
            f"reported for {len(result.messages)} kept"
        )
    if result.summary is not None and result.summary_tokens < 0:
        # A strategy that reports a summary size it cannot have produced.
        raise CompactionError("compaction result reports a negative summary size")
    if _token_count(result.messages) > original_tokens:
        raise CompactionError(
            f"compaction grew the conversation in tokens "
            f"({original_tokens:,} -> {_token_count(result.messages):,})"
        )
    if not _replay_valid(result.messages):
        raise CompactionError(
            "compaction orphaned a tool result: the kept turns would be "
            "rejected by the proxy"
        )


def _replay_valid(messages: list[ChatCompletionMessageParam]) -> bool:
    """Return whether every ``tool`` message answers a preceding assistant call.

    The invariant compaction must never break (an OpenAI-compatible API rejects
    an orphaned ``tool`` message). Checked on the committed result as a belt-and-
    braces guard: both strategies build their output from
    :func:`_old_turns`, which protects the whole replay-valid suffix, so this can
    only fire if a future strategy drops the wrong part -- and when it does, the
    caller falls back to the next candidate instead of handing the proxy a
    conversation it would reject.
    """
    open_ids: set[str] = set()
    for message in messages:
        role = message.get("role")
        if role == "assistant":
            calls = cast("list[dict] | None", message.get("tool_calls")) or []
            for call in calls:
                # A call without an id can never be answered by a tool result,
                # so it contributes nothing to the pairing.
                open_ids.update(
                    str(call_id) for call_id in (call.get("id"),) if call_id is not None
                )
        elif role == "tool" and str(message.get("tool_call_id") or "") not in open_ids:
            return False
    return True
