"""Token counting and context-window helpers.

Pure helpers with no LLM/IO of their own so they unit-test in isolation. Token
counting is best-effort: when ``tiktoken`` is unavailable (or the encoding
can't be loaded) it falls back to a rough byte/whitespace estimate so the agent
still runs.
"""

from typing import Any, Iterable

try:  # tiktoken is an optional dependency; the agent degrades gracefully without it.
    import tiktoken
except ImportError:  # pragma: no cover - exercised only when tiktoken is absent
    tiktoken = None

# Fixed per-field overhead the heuristic adds around each message's content
# tokens. Mirrors the OpenAI ``_num_tokens_from_messages`` bonus and is good
# enough to drive a compaction trigger; it is only ever an approximation.
_TOKENS_PER_MESSAGE = 3


def get_encoding(name: str = "cl100k_base") -> Any:
    """Load a tiktoken ``Encoding`` for ``name`` (``None`` if unavailable)."""
    if tiktoken is None:
        return None
    try:
        return tiktoken.get_encoding(name)
    except Exception:
        return None


def token_count(text: str, encoding) -> int:
    """Count tokens in ``text`` with ``encoding``; fall back to a rough estimate.

    The estimate (``len(text) // 4``, min 1 for non-empty text) keeps the agent
    runnable when tiktoken is missing or the encoding can't be loaded.
    """
    if not text:
        return 0
    if encoding is not None:
        try:
            return len(encoding.encode(text))
        except Exception:
            pass
    return max(1, len(text) // 4)


def count_message_tokens(message: dict, encoding) -> int:
    """Approximate the token cost of one conversation entry.

    Mirrors OpenAI's ``_num_tokens_from_messages`` heuristic: the content's
    tokens plus a fixed per-field overhead, with a little extra for the name and
    arguments of any tool calls the entry carries.
    """
    total = _TOKENS_PER_MESSAGE
    content = message.get("content")
    if content:
        total += token_count(content, encoding)
    for tool_call in message.get("tool_calls") or []:
        total += _TOKENS_PER_MESSAGE
        fn = tool_call.get("function") or {}
        total += token_count(fn.get("name", ""), encoding)
        total += token_count(fn.get("arguments", ""), encoding)
    return total


def count_context_tokens(messages: Iterable[dict], encoding) -> int:
    """Sum ``count_message_tokens`` over a whole conversation."""
    return sum(count_message_tokens(message, encoding) for message in messages)


def resolve_max_context(requested: int | None, client) -> tuple[int | None, bool]:
    """Return ``(max_context, fetched_from_model)``.

    A concrete ``requested`` value (the configured ``MAX_CONTEXT``) is the
    authoritative cap and is returned as-is with ``fetched_from_model`` False.
    When ``requested`` is ``None``, the agent best-effort asks the model
    registry via ``client.models.list()`` for the window (first model matching
    ``config.MODEL`` by ``id``, read off its ``context_length``), returning
    ``(ctx, True)`` when it reports one and ``(None, False)`` on any failure or
    absence -- the fetch never being fatal.
    """
    from coding_agent.config import MODEL

    if requested is not None:
        return requested, False
    try:
        for model in client.models.list():
            if getattr(model, "id", None) == MODEL:
                ctx = getattr(model, "context_length", None)
                if ctx:
                    return ctx, True
    except Exception:
        pass
    return None, False


def format_context_line(used: int, max_ctx: int | None, margin: int, model: str | None = None) -> str:
    """Render the per-step context line, e.g.

    ``context: 41,904 / 200,000 tokens (margin 32,000)  [model: local]``.
    """
    cap = f" / {max_ctx:,} tokens" if max_ctx else " / ∞"
    model_tag = f"  [model: {model}]" if model else ""
    return f"context: {used:,}{cap} (margin {margin:,}){model_tag}"


def compaction_note(max_ctx: int | None, used: int, margin: int, model: str | None = None) -> str | None:
    """One-line status block for ``compaction.md``, or ``None`` when uncapped.

    Mirrors the per-step context line (see :func:`format_context_line`); returns
    ``None`` when there is no cap so the agent can say so.
    """
    if not max_ctx:
        return None
    return format_context_line(used, max_ctx, margin, model)


def estimate_usage_from_last(last_response) -> tuple[int, int | None, str | None]:
    """Extract a usage snapshot from a non-streaming response.

    Returns ``(used, prompt_tokens, model_id)`` where ``used`` is the running
    total (`prompt_tokens + completion_tokens`, i.e. the response's
    ``total_tokens``), ``prompt_tokens`` is the prompt sent (the whole history
    at that call; it seeds the streaming fallback), and ``model_id`` is read off
    the completion's ``.model`` -- the id lives on the completion, not on
    ``choices[0].message``, which has no `model` field in this SDK. Returns
    ``(0, None, None)`` when the response exposes no usage.
    """
    usage = getattr(last_response, "usage", None)
    if usage is None:
        return (0, None, None)
    prompt = getattr(usage, "prompt_tokens", None)
    completion = getattr(usage, "completion_tokens", None)
    total = getattr(usage, "total_tokens", None)
    if total is not None:
        used = total
    elif completion is not None:
        used = (prompt or 0) + completion
    elif prompt is not None:
        used = prompt
    else:
        used = 0
    return (used, prompt, getattr(last_response, "model", None))
