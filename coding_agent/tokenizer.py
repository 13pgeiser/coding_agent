"""Precise token counting for conversation history.

Token counting is what the agent loop uses to decide when the conversation is
close to exhausting the proxy's context window (see
:meth:`coding_agent.compaction.compact_conversation` and ``config.py:COMPACT_MARGIN``).

We count tokens with ``tiktoken`` -- OpenAI's byte-level BPE tokenizer -- rather
than guessing from character counts. ``tiktoken`` is already a transitive
dependency (pulled in by the OpenAI SDK) and exposes the ``cl100k_base``
encoding, the BPE that backs the chat models the agent talks to, so counts are
as close as practical to what the proxy itself measures.

Counting is tolerant of data that is not valid UTF-8 (binary tool output,
globs of files, etc.): the permissive decode maps every possible byte value to a
visible code point and ``encode`` coerces ``bytes`` to text first, so no input
raises. Counting is equally tolerant of text that *looks* like a special token
(``<|endoftext|>``, or a shell trace that happens to contain ``'</'``): see
``count_tokens`` for why the special-token check is switched off.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import cast

import tiktoken

# The byte-level BPE encoding shared by the chat models the agent uses.
_ENCODING_NAME = "cl100k_base"

# Memoised encoders keyed by encoding name, so repeated calls do not rebuild
# the (comparatively expensive) encoder every time.
_ENCODERS: dict[str, tiktoken.Encoding] = {}

# Memoised token counts, keyed by ``(encoding_name, text)``.
#
# Counting is not free: a single ``cl100k_base`` encode of a large tool result
# takes tens of milliseconds, and compaction re-counts the *whole* payload after
# every candidate strategy, per message, per turn -- which on a conversation that
# has grown to hundreds of thousands of tokens meant minutes of pure CPU inside a
# single step (a compacting loop that looked wedged). Tool results repeat
# heavily (a file read twice, a test run re-run, a head of the same log), so a
# bounded LRU turns almost all of those repeats into a dict lookup.
#
# The cache is deliberately small and bounded: it must never grow without limit
# in a long run, and a bounded dict already removes the repeated encodes that
# dominate. ``count_tokens`` is a pure function of its arguments, so caching it
# cannot change a result -- only how long it takes.
_COUNT_CACHE_MAX_ENTRIES = 2048
_COUNT_CACHE: OrderedDict[tuple[str, str], int] = OrderedDict()


def new_tokenizer(encoding_name: str = _ENCODING_NAME):
    """Return a ``tiktoken`` encoder for ``encoding_name`` (memoised)."""
    enc = _ENCODERS.get(encoding_name)
    if enc is None:
        enc = tiktoken.get_encoding(encoding_name)
        _ENCODERS[encoding_name] = enc
    return enc


def _to_text(text: object) -> str:
    """Normalise ``text`` (``str``, ``bytes`` or any object) to ``str``.

    ``str`` values pass through unchanged; ``bytes`` (and anything else) are
    decoded permissively so that binary or non-UTF-8 tool output can be counted
    without raising. The permissive decode maps invalid bytes to the
    replacement character (U+FFFD), which is what OpenAI's own encoders do when
    handed bytes they cannot fully decode -- this keeps counting from raising
    on arbitrary tool output rather than under-counting silently.
    """
    if isinstance(text, str):
        return text
    if isinstance(text, (bytes, bytearray, memoryview)):
        return bytes(text).decode("utf-8", errors="replace")
    return str(text).encode("utf-8", errors="replace").decode("utf-8", errors="replace")


def count_tokens(text: object, encoding_name: str = _ENCODING_NAME) -> int:
    """Return the number of tokens ``text`` maps to under ``encoding_name``.

    Accepts ``str``, ``bytes`` (or any other object, which is ``str``-cast);
    the latter is normalised so that binary or non-UTF-8 tool output can be
    counted without raising. An empty value counts as zero tokens.

    The special-token check is disabled (``disallowed_special=()``). By default
    ``tiktoken`` raises ``ValueError`` on text that matches one of the encoding's
    special tokens -- which is a real hazard here, because everything counted is
    *model or tool output*, not curated prompt text: a traceback quoting an
    unterminated ``'</'``, a test fixture containing ``<|file_sep|>`` (the
    tokenizer itself raises ``Encountered text corresponding to disallowed
    special token``) would otherwise kill the run from inside compaction. With the
    check off such text is encoded as ordinary text, which is also the only sane
    thing to count: the API side rejects or escapes special tokens itself, so
    counting them as literal characters matches what the model actually sees.

    The result is memoised (see ``_COUNT_CACHE``): compaction counts the same
    payload over and over while it tries candidate strategies, and re-encoding a
    large tool result on every one of those passes is what made a compaction
    step take minutes. Only strings are cached -- the cache key must not depend
    on a per-object ``__eq__`` a foreign object might give it.
    """
    if not text:
        return 0
    cacheable = isinstance(text, str)
    key = (encoding_name, text) if cacheable else None
    if key is not None:
        cached = _COUNT_CACHE.get(key)
        if cached is not None:
            _COUNT_CACHE.move_to_end(key)
            return cached
    tokens = len(
        new_tokenizer(encoding_name).encode(_to_text(text), disallowed_special=())
    )
    if key is not None:
        _COUNT_CACHE[key] = tokens
        if len(_COUNT_CACHE) > _COUNT_CACHE_MAX_ENTRIES:
            _COUNT_CACHE.popitem(last=False)
    return tokens


def tokens_in_messages(
    messages: Sequence[Mapping[str, object]],
    encoding_name: str = _ENCODING_NAME,
) -> int:
    """Return the token count of a whole list of chat ``messages``.

    Counts the system prompt, the user turn, every assistant message, and every
    tool result -- i.e. everything the proxy would receive -- so the loop's
    budget accounts for the full payload, not just the latest turn.
    """
    total = 0
    for message in messages:
        content = message.get("content")
        if content:
            total += count_tokens(content, encoding_name)
        # Tool calls also carry tokens (ids, names, argument strings); count
        # them so compaction does not under-estimate the payload size.
        raw_calls = cast(
            "Sequence[Mapping[str, object]] | None",
            message.get("tool_calls"),
        )
        if raw_calls:
            for call in raw_calls:
                function = cast("Mapping[str, object] | None", call.get("function"))
                function = function or {}
                total += count_tokens(
                    f"{function.get('name', '')} {function.get('arguments', '')}",
                    encoding_name,
                )
    return total
