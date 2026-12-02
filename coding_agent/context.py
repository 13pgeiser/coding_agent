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


def _message_content(message: Any) -> str | None:
    """A message's ``content`` as a history dict or SDK message object."""
    if isinstance(message, dict):
        return message.get("content")
    return getattr(message, "content", None)


def _message_tool_calls(message: Any) -> list[Any] | None:
    """A message's ``tool_calls`` as a history dict or SDK message object."""
    if isinstance(message, dict):
        return message.get("tool_calls")
    return getattr(message, "tool_calls", None)


def _tool_call_function(tool_call: Any) -> Any:
    """The ``function`` of a tool call (dict or SDK ``ToolCall`` object)."""
    if isinstance(tool_call, dict):
        return tool_call.get("function") or {}
    return getattr(tool_call, "function", None) or {}


def _field(function: Any, name: str, default: str) -> str:
    """A ``name`` field of a function (dict keys or SDK attributes)."""
    if isinstance(function, dict):
        return function.get(name, default)
    return getattr(function, name, None) or default


def count_message_tokens(message: Any, encoding) -> int:
    """Approximate the token cost of one conversation entry.

    Mirrors OpenAI's ``_num_tokens_from_messages`` heuristic: the content's
    tokens plus a fixed per-field overhead, with a little extra for the name and
    arguments of any tool calls the entry carries. Accepts either a history
    dict or an SDK message object (the non-streaming path leaves
    ``choices[0].message`` as an object rather than a dict), so the running
    count works in both modes.
    """
    total = _TOKENS_PER_MESSAGE
    content = _message_content(message)
    if content:
        total += token_count(content, encoding)
    for tool_call in _message_tool_calls(message) or []:
        total += _TOKENS_PER_MESSAGE
        fn = _tool_call_function(tool_call)
        total += token_count(_field(fn, "name", ""), encoding)
        total += token_count(_field(fn, "arguments", ""), encoding)
    return total


def count_context_tokens(messages: Iterable[Any], encoding) -> int:
    """Sum ``count_message_tokens`` over a whole conversation."""
    return sum(count_message_tokens(message, encoding) for message in messages)


def resolve_max_context(requested: int | None, client) -> tuple[int, bool]:
    """Return ``(max_context, fetched_from_model)``.

    A concrete ``requested`` value (an explicit cap, or a configured
    ``MAX_CONTEXT`` that is concrete) is authoritative and returned as-is with
    ``fetched_from_model`` False. When ``requested`` is ``None``, the agent
    best-effort asks the model registry via ``client.models.list()`` for the
    window:

    1. the OpenAI-standard ``context_window`` field, then
    2. llama.cpp's ``meta.n_ctx`` (this repo's proxy reports that, but standard
       providers may not),

    read off the first model matching ``config.MODEL`` by ``id`` -- or the first
    exposed model, since a proxy often aliases the configured name to a concrete
    model id (e.g. "local" -> "/models/x.gguf"). Returns ``(ctx, True)`` when a
    window is reported, otherwise ``(DEFAULT_MAX_TOKENS, False)`` -- a concrete
    fallback so the agent always has a ceiling. The fetch is never fatal.
    """
    from coding_agent.config import DEFAULT_MAX_TOKENS, MODEL

    if requested is not None:
        return requested, False
    try:
        models = list(client.models.list())
    except Exception:
        return DEFAULT_MAX_TOKENS, False
    candidate = next((m for m in models if getattr(m, "id", None) == MODEL), models[0]) if models else None
    if candidate is None:
        return DEFAULT_MAX_TOKENS, False
    window = getattr(candidate, "context_window", None)
    if not window:
        meta = getattr(candidate, "meta", None)
        if isinstance(meta, dict):
            window = meta.get("n_ctx") or meta.get("context_length")
    if window:
        return int(window), True
    return DEFAULT_MAX_TOKENS, False


def format_context_line(used: int, max_ctx: int, margin: int, model: str | None = None) -> str:
    """Render the per-step context line, e.g.

    ``context: 41,904 / 262,144 tokens (margin 32,000)  [model: local]``.
    """
    model_tag = f"  [model: {model}]" if model else ""
    return f"context: {used:,} / {max_ctx:,} tokens (margin {margin:,}){model_tag}"


def compaction_note(max_ctx: int, used: int, margin: int, model: str | None = None) -> str:
    """One-line status block for ``compaction.md`` (mirrors
    :func:`format_context_line`).
    """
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
