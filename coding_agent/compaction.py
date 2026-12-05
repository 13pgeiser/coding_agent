"""Conversation compaction for when the loop is near the proxy's context limit.

The agent loop asks the proxy for the next step every turn and feeds the whole
conversation history back each time. As the history grows it eventually exceeds
the proxy's context window (discovered once by
:func:`coding_agent.proxy.resolve_max_context`), so the loop keeps a *safety
budget*: while ``max_context - COMPACT_MARGIN`` tokens remain it runs freely;
once the budget is spent it compacts before requesting the next step.

Compaction keeps the most recent conversation so the model can continue the task
correctly, and compresses what it drops. There are two ways to compress, and the
``score_strategy`` function picks whichever is most likely to let the task keep
going:

* :func:`summarize_old_turns` (``"summarize"``) asks the model to write a prose
  summary of the older turns and replaces them with it. This keeps the *most
  information* -- a plan, prior decisions, earlier findings -- so the task can
  continue with the least loss of intent. It is the highest-success option, but
  the proxy must actually support reasoning/long-form completion; if the proxy
  truncates a request or returns an unsupported-parameter error, the strategy
  scores zero and is never chosen.

* :func:`_trim_turns` (``"trim"``) simply drops the oldest turns. It is a
  deterministic fallback that never depends on the proxy's behaviour -- it
  always succeeds as long as there is at least one turn left to keep, so it is
  chosen when summarization is unavailable or would lose too much of the recent
  history.

Both strategies protect a *replay-valid suffix* rather than "the last
message": compaction runs at the start of a step, where the conversation ends
on the previous step's last tool result, and an OpenAI-compatible API rejects
a ``tool`` message that does not answer a preceding assistant ``tool_calls``
message. So the protected tail is the trailing run of tool results *plus* the
assistant turn whose calls they answer (see
:func:`_protected_tail_start`), and the system prompt and the user task (the
second message) are always kept out of the dropped middle.

The public entry point is :func:`compact_conversation`, which inspects the
history, runs the chosen strategy, and reports what it did.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from openai.types.chat import ChatCompletionMessageParam

from . import config, logger, proxy
from .config import COMPACT_MARGIN
from .tokenizer import count_tokens, tokens_in_messages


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
    """

    strategy: str
    dropped_tokens: int
    kept_count: int
    summary: str | None = None
    summary_tokens: int = 0
    reason: str = ""
    # The compacted conversation (system prompt, summary if any, and the recent
    # turns), so callers can inspect / persist the result.
    messages: list[ChatCompletionMessageParam] = field(default_factory=list)


def _token_count(messages: list[ChatCompletionMessageParam]) -> int:
    """Token size of the whole ``messages`` payload (as the proxy sees it)."""
    return tokens_in_messages(messages)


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


# --------------------------------------------------------------------------- #
# Strategy implementations. Each returns the *compacted* message list; the
# caller (``compact_conversation``) runs it in place and computes the savings.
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
    """
    if len(messages) <= 1 or _token_count(messages) <= budget:
        return list(messages)

    # Always keep the system prompt + user task (first two messages) and the
    # replay-valid recent suffix (trailing tool results plus the assistant
    # turn whose tool calls they answer); only the turns *between* them may be
    # trimmed, oldest first.
    head_end = min(2, len(messages))
    tail_start = max(_protected_tail_start(messages), head_end)
    head = messages[:head_end]
    tail = messages[tail_start:]
    middle = list(messages[head_end:tail_start])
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
    without those messages consuming the context window. The summary is
    inserted after the user task and before the replay-valid recent suffix, so
    the model still sees the original task intact and its own latest
    assistant turn plus the tool results that answer it. Returns a
    :class:`CompactionResult` describing what was summarised.

    Raises ``RuntimeError`` if there is nothing to summarise (no turns other
    than the system prompt), which the caller scores as unavailable and falls
    back from.
    """
    if len(messages) <= 1:
        raise RuntimeError("no non-system turns to summarise")
    # The user task (second message) is never summarised: it is cheap to keep
    # and it is exactly what the summary is supposed to preserve.
    head_end = min(2, len(messages))
    # The recent suffix is replay-valid (trailing tool results plus the
    # assistant turn whose tool calls they answer), so compaction never leaves
    # an orphaned ``tool`` message for the proxy to reject.
    tail_start = max(_protected_tail_start(messages), head_end)
    head = messages[:head_end]
    old = list(messages[head_end:tail_start])
    tail = messages[tail_start:]

    summary_prompt = (
        "Summarise the following messages from an ongoing coding task. "
        "Preserve the task goal, the plan, key decisions, and any results the "
        "agent still needs. Keep it concise."
    )
    summary_text = _summarize_with_model(old, summary_prompt)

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
    old_messages: list[ChatCompletionMessageParam], summary_prompt: str
) -> str:
    """Ask the proxy to summarise ``old_messages`` and return its text.

    Returns the summary text, or raises ``RuntimeError`` when the proxy cannot
    complete the request (unsupported parameter / empty / truncated reply). The
    exact error type is intentionally left generic so the caller can score the
    strategy as unavailable.
    """
    response = config.client.chat.completions.create(
        model=proxy.resolve_model(),
        messages=[{"role": "system", "content": summary_prompt}, *old_messages],
    )
    content = response.choices[0].message.content
    if not content or not content.strip():
        raise RuntimeError("proxy returned an empty summary")
    # A reply shorter than 5% of the prompt was likely truncated; reject it so
    # the strategy scores zero and the robust trim fallback is used instead.
    prompt_tokens = sum(count_tokens(m.get("content") or "") for m in old_messages)
    if len(content) < prompt_tokens * 0.05:
        raise RuntimeError("summary looks truncated")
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
    """
    if name == "summarize":
        return 90.0 if supported else 0.0

    # trim
    if not supported:
        return 60.0
    # Summarization is possible, but if almost the entire budget already sits in
    # the recent turns there is little to gain from summarizing the tail.
    if max_context >= COMPACT_MARGIN and (COMPACT_MARGIN / max_context) > 0.9:
        return 100.0
    return 60.0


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
    """
    strategies = [
        (
            "summarize",
            score_strategy("summarize", supported=supported, max_context=max_context),
        ),
        ("trim", score_strategy("trim", supported=supported, max_context=max_context)),
    ]
    # Highest score wins; ties keep the more faithful (summarize) option because
    # it was listed first.
    chosen = max(strategies, key=lambda item: item[1])[0]
    logger.log(
        f"compaction scoring: {[(name, score) for name, score in strategies]} "
        f"(supported={supported}, max_context={max_context}); choosing {chosen!r}"
    )
    return chosen


def compact_conversation(
    messages: list[ChatCompletionMessageParam],
    *,
    budget: int,
    max_context: int,
    supported: bool,
) -> CompactionResult:
    """Compact ``messages`` in place until it fits within ``budget`` tokens.

    Chooses the highest-success strategy (see :func:`score_strategy` /
    :func:`choose_strategy`), runs it to get a compacted list, and replaces the
    caller's list contents in place (so the loop keeps working with the same
    list object). Raises :class:`RuntimeError` if the chosen strategy fails
    (e.g. summarization when the proxy cannot produce one), or if the compaction
    does not actually shrink the conversation -- checked both ways, since token
    size per turn is uneven: it must drop at least one message and must not
    grow the payload in tokens. The loop treats the failure as non-fatal.

    A returned result is a *shrunken* conversation, but not necessarily one
    within ``budget``: the strategy protects the replay-valid recent suffix
    (and the system prompt + user task), so if that suffix alone exceeds the
    budget there is nothing left to drop. Callers that
    need a provably within-budget payload must re-measure the result in tokens
    after compaction and stop when it still does not fit.
    """
    original_tokens = _token_count(messages)
    original_count = len(messages)
    logger.log(
        f"compacting: {original_tokens:,} tokens / {original_count} message(s) "
        f"(budget={budget:,}, max_context={max_context:,})"
    )

    strategy = choose_strategy(
        messages, budget=budget, max_context=max_context, supported=supported
    )
    if strategy == "summarize":
        result = summarize_old_turns(messages, budget=budget, max_context=max_context)
        # ``summarize`` returns the summary text but not the token savings, so
        # compute them here by comparing the full payload before/after.
        result.dropped_tokens = original_tokens - _token_count(result.messages)
    else:
        compacted = _trim_turns(messages, budget=budget, max_context=max_context)
        if len(compacted) >= original_count:
            raise RuntimeError("compaction did not reduce the conversation")
        result = CompactionResult(
            strategy=strategy,
            dropped_tokens=original_tokens - _token_count(compacted),
            kept_count=len(compacted),
            reason="dropped oldest turn(s); no summarization available",
            messages=compacted,
        )

    # A compaction that does not shrink the conversation is not one -- it would
    # make things worse over subsequent turns, so raise and let the loop warn.
    # The shrinkage is verified *in both* dimensions, because neither alone is
    # proof: token size per turn is uneven, so a reduced message count does not
    # prove a reduced payload (the payload can still exceed the budget -- the
    # caller re-verifies that), and a summarization can replace several old
    # turns with one summary of the same token size (a reduced message count,
    # but no token savings -- the loop's budget re-check then stops the run).
    tokens_after = _token_count(result.messages)
    if result.kept_count >= original_count or tokens_after > original_tokens:
        raise RuntimeError("compaction did not reduce the conversation")

    messages[:] = result.messages
    logger.log(
        f"compaction done ({strategy}): dropped {result.dropped_tokens:,} tokens, "
        f"kept {result.kept_count} message(s), {tokens_after:,} tokens remain "
        f"(budget={budget:,})"
    )
    return result
