"""Unit tests for token counting / compaction helpers (coding_agent/context.py),
the compaction slice logic and config defaults (coding_agent/agent.py +
coding_agent/config.py), and a loop-level check that a context line is printed
and compaction fires when the running count breaches the margin.

None of these need the LLM proxy that ``main.py`` requires.
"""

import re

import pytest

from coding_agent import config, context


# --------------------------------------------------------------------------- #
# Fake encodings / clients                                                     #
# --------------------------------------------------------------------------- #
class _FakeEncoding:
    """A tiktoken stand-in: ``encode`` returns ``count`` dummy tokens per text.

    Texts not in the map fall back to one token per character, mirroring a real
    tokenizer's rough ``len // 4`` behaviour closely enough for assertions.
    """

    def __init__(self, counts: dict[str, int]):
        self._counts = counts

    def encode(self, text: str):
        return [0] * self._counts.get(text, len(text))


class _Usage:
    def __init__(self, prompt_tokens, completion_tokens, total_tokens):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = total_tokens


class _Resp:
    def __init__(self, usage=None, model="local"):
        self.usage = usage
        self.model = model


class _FakeModel:
    """A model entry whose ``context_window`` (OpenAI standard) and ``meta``
    (llama.cpp's ``n_ctx`` / ``context_length``) can be set independently.
    """

    def __init__(self, model_id, context_window=None, meta=None, context_length=None):
        self.id = model_id
        self.context_window = context_window
        self.meta = meta
        self.context_length = context_length


class _ModelsList:
    def __init__(self, client):
        self._client = client

    def list(self):
        self._client.called = True
        if self._client._raises:
            raise RuntimeError("proxy down")
        return self._client._models


class _FakeClient:
    """A client whose ``models.list()`` returns a fixed list (or raises)."""

    def __init__(self, models=None, raises=False):
        self._models = models or []
        self._raises = raises
        self.called = False
        self.models = _ModelsList(self)


# --------------------------------------------------------------------------- #
# token_count                                                                  #
# --------------------------------------------------------------------------- #
def test_token_count_exact_with_fake_encoding():
    enc = _FakeEncoding({"hello": 3, "world!!": 5})
    assert context.token_count("hello", enc) == 3
    assert context.token_count("world!!", enc) == 5


def test_token_count_empty_is_zero():
    assert context.token_count("", _FakeEncoding({})) == 0


def test_token_count_falls_back_without_encoding():
    # len(text) // 4, with a floor of 1 for non-empty text.
    assert context.token_count("abcd", None) == 1
    assert context.token_count("abcdabcd", None) == 2


# --------------------------------------------------------------------------- #
# count_message_tokens / count_context_tokens                                  #
# --------------------------------------------------------------------------- #
def test_count_message_tokens_content_and_overhead():
    enc = _FakeEncoding({"hi": 2})
    n = context.count_message_tokens({"role": "user", "content": "hi"}, enc)
    assert n == 2 + context._TOKENS_PER_MESSAGE


def test_count_message_tokens_accounts_for_tool_calls():
    enc = _FakeEncoding({})
    base = context.count_message_tokens({"role": "user", "content": "hi"}, enc)
    with_tc = context.count_message_tokens(
        {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "ls", "arguments": '{"a": 1}'}}]},
        enc,
    )
    assert with_tc > base  # per-message + name + arguments overhead


def test_count_context_tokens_sums_all():
    enc = _FakeEncoding({})
    contents = ["sys", "hello", "hi"]
    msgs = [{"role": role, "content": text} for role, text in zip(["system", "user", "assistant"], contents)]
    expected = sum(context._TOKENS_PER_MESSAGE + len(text) for text in contents)
    assert context.count_context_tokens(msgs, enc) == expected


# --------------------------------------------------------------------------- #
# resolve_max_context                                                          #
# --------------------------------------------------------------------------- #
def test_resolve_max_context_returns_concrete_value_without_fetching():
    client = _FakeClient()
    resolved, fetched = context.resolve_max_context(200_000, client)
    assert resolved == 200_000
    assert fetched is False
    assert client.called is False  # a concrete cap needs no registry call


def test_resolve_max_context_prefers_standard_context_window():
    client = _FakeClient(models=[_FakeModel("local", context_window=1_048_576)])
    resolved, fetched = context.resolve_max_context(None, client)
    assert resolved == 1_048_576
    assert fetched is True


def test_resolve_max_context_falls_back_to_meta_n_ctx():
    # llama.cpp reports meta.n_ctx, not context_window. The configured name
    # ("local") doesn't match the proxy's real id, so the first exposed model
    # is used and its n_ctx is read.
    client = _FakeClient(models=[_FakeModel("/models/x.gguf", meta={"n_ctx": 262_144})])
    resolved, fetched = context.resolve_max_context(None, client)
    assert resolved == 262_144
    assert fetched is True


def test_resolve_max_context_no_match_uses_first_model():
    # No field matches; the first exposed model is used instead of giving up.
    client = _FakeClient(models=[_FakeModel("/models/x.gguf", context_window=524_288)])
    resolved, fetched = context.resolve_max_context(None, client)
    assert resolved == 524_288
    assert fetched is True


def test_resolve_max_context_no_window_uses_default():
    client = _FakeClient(models=[_FakeModel("local")])  # no context_window, no meta
    resolved, fetched = context.resolve_max_context(None, client)
    assert resolved == config.DEFAULT_MAX_TOKENS
    assert fetched is False


def test_resolve_max_context_raises_falls_back():
    client = _FakeClient(raises=True)
    resolved, fetched = context.resolve_max_context(None, client)
    assert resolved == config.DEFAULT_MAX_TOKENS
    assert fetched is False
    assert client.called is True


# --------------------------------------------------------------------------- #
# format_context_line / compaction_note                                        #
# --------------------------------------------------------------------------- #
def test_format_context_line_with_cap_and_model():
    line = context.format_context_line(41_904, 262_144, 32_000, "local")
    assert line == "context: 41,904 / 262,144 tokens (margin 32,000)  [model: local]"


def test_format_context_line_without_model():
    line = context.format_context_line(41_904, 65_536, 32_000)
    assert line == "context: 41,904 / 65,536 tokens (margin 32,000)"


def test_compaction_note_returns_line():
    note = context.compaction_note(65_536, 168_000, 32_000, "local")
    assert note == "context: 168,000 / 65,536 tokens (margin 32,000)  [model: local]"
    assert note == context.format_context_line(168_000, 65_536, 32_000, "local")


# --------------------------------------------------------------------------- #
# estimate_usage_from_last                                                     #
# --------------------------------------------------------------------------- #
def test_estimate_usage_from_last_total():
    used, prompt, model = context.estimate_usage_from_last(_Resp(_Usage(100, 20, 120)))
    assert used == 120  # total_tokens wins
    assert prompt == 100
    assert model == "local"


def test_estimate_usage_from_last_without_total():
    used, prompt, _ = context.estimate_usage_from_last(_Resp(_Usage(100, 20, None)))
    assert used == 120  # prompt + completion
    assert prompt == 100


def test_estimate_usage_from_last_prompt_only():
    used, prompt, _ = context.estimate_usage_from_last(_Resp(_Usage(100, None, None)))
    assert used == 100
    assert prompt == 100


def test_estimate_usage_from_last_no_usage():
    assert context.estimate_usage_from_last(_Resp(usage=None)) == (0, None, None)


# --------------------------------------------------------------------------- #
# compaction slice selection (agent._compact_messages)                         #
# --------------------------------------------------------------------------- #
def _summariser_returns(text):
    def _summarise(history):
        return text

    return _summarise


def test_compact_messages_keeps_recent_and_summaries_oldest():
    from coding_agent.agent import _compact_messages

    msgs = [{"role": "user", "content": f"m{i}"} for i in range(8)]
    new = _compact_messages(msgs, _summariser_returns("SUMMARY"))
    assert new[0] == {"role": "system", "content": "SUMMARY"}
    assert new[1:] == msgs[2:]  # the most recent COMPACTION_KEEP_RECENT kept verbatim
    assert len(new) == 1 + 6


def test_compact_messages_empty_summary_returns_unchanged():
    from coding_agent.agent import _compact_messages

    msgs = [{"role": "user", "content": f"m{i}"} for i in range(8)]
    new = _compact_messages(msgs, _summariser_returns(""))
    assert new is msgs  # unchanged, not even a copy


def test_compact_messages_nothing_to_summarise():
    from coding_agent.agent import _compact_messages

    msgs = [{"role": "user", "content": "m0"}]
    new = _compact_messages(msgs, _summariser_returns("SUMMARY"))
    assert new is msgs  # fewer than KEEP_RECENT messages -> nothing to summarise


# --------------------------------------------------------------------------- #
# config defaults / trigger math                                               #
# --------------------------------------------------------------------------- #
def test_config_compaction_defaults():
    from coding_agent import config

    assert config.COMPACTION_MARGIN == 32_000
    assert config.COMPACTION_KEEP_RECENT == 6
    # Discovery by default; a concrete fallback cap if the proxy can't report.
    assert config.MAX_CONTEXT is None
    assert config.DEFAULT_MAX_TOKENS == 65_536
    # The single margin trigger: compaction fires below the ceiling by the margin.
    assert config.DEFAULT_MAX_TOKENS - config.COMPACTION_MARGIN == 33_536


# --------------------------------------------------------------------------- #
# Loop-level: context line printed and compaction fires when over threshold     #
# --------------------------------------------------------------------------- #
class _ChatMessage:
    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls


class _UsageResponse:
    """A non-streaming response carrying a ``usage`` snapshot the loop reads."""

    def __init__(self, message, prompt_tokens=90_000, completion_tokens=1_000):
        self.choices = [type("C", (), {"message": message})()]
        self.model = "local"
        self.usage = type(
            "U",
            (),
            {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        )()


class _UsageCreate:
    def __init__(self, client):
        self._client = client

    def create(self, messages, **kwargs):
        return _UsageResponse(self._client._queue.pop(0))


class _UsageClient:
    """Returns queued responses in order (like the agent_test fixture, but with
    a ``usage`` snapshot so the loop can compute a real running total)."""

    def __init__(self, messages):
        self._queue = list(messages)
        self.chat = _UsageChat(self)


class _UsageChat:
    def __init__(self, creator):
        self.completions = _UsageCreate(creator)


class _ToolCall:
    def __init__(self, id, name, arguments, index=0):
        self.id = id
        self.function = type("Fn", (), {"name": name, "arguments": arguments})()
        self.type = "function"
        self.index = index


@pytest.fixture()
def no_stream(monkeypatch):
    monkeypatch.setattr("coding_agent.agent.STREAM", False)


def test_run_agent_displays_context_and_compacts(tmp_path, no_stream, monkeypatch, capsys):
    from coding_agent import agent as agent_mod
    from coding_agent.agent import load_session

    monkeypatch.setattr(agent_mod, "execute_tool", lambda name, args: "canned result")
    # A fake summariser keeps compaction from hitting the client a second time.
    monkeypatch.setattr(agent_mod, "_summarise", lambda history: "a concise summary of the old turns")
    # Fewer than KEEP_RECENT messages, so a zero keep forces a real compaction.
    monkeypatch.setattr(agent_mod, "COMPACTION_KEEP_RECENT", 0)

    client = _UsageClient(
        [
            _ChatMessage(tool_calls=[_ToolCall("c1", "read_file", '{"path": "a.py"}')]),
            _ChatMessage(content="all done"),
        ]
    )
    monkeypatch.setattr(agent_mod, "client", client)

    path = str(tmp_path / "session.json")
    agent_mod.run_agent("do the thing", session_path=path, max_context=100_000)

    out = capsys.readouterr().out
    assert "context:" in out  # the per-step context line was printed
    assert "compacted:" in out  # the run breached the margin and compacted

    # The saved session reflects the compaction: the opening turn is now the
    # summary, so the summary text is part of the persisted conversation.
    payload = load_session(path)
    assert payload["messages"][0]["role"] == "system"
    assert "concise summary" in payload["messages"][0]["content"]


def test_run_agent_prints_context_line_even_without_usage(tmp_path, no_stream, monkeypatch, capsys):
    # A client that reports no usage at all: the loop still prints a count via
    # the count_context_tokens fallback (never raises).
    from coding_agent import agent as agent_mod

    monkeypatch.setattr(agent_mod, "execute_tool", lambda name, args: "canned result")

    class _NoUsageResponse:
        def __init__(self, message):
            self.choices = [type("C", (), {"message": message})()]

    class _NoUsageCreate:
        def __init__(self, client):
            self._client = client

        def create(self, messages, **kwargs):
            return _NoUsageResponse(self._client._queue.pop(0))

    class _NoUsageClient:
        def __init__(self, messages):
            self._queue = list(messages)
            self.chat = _NoUsageChat(self)

    class _NoUsageChat:
        def __init__(self, creator):
            self.completions = _NoUsageCreate(creator)

    monkeypatch.setattr(agent_mod, "client", _NoUsageClient([_ChatMessage(content="done")]))

    agent_mod.run_agent("do it")
    assert "context:" in capsys.readouterr().out


def test_context_count_grows_without_usage(tmp_path, no_stream, monkeypatch, capsys):
    # A proxy that never streams usage must still show a count that grows as
    # history accumulates (regression: it previously froze at the first step
    # because the first fallback value was carried forward forever).
    from coding_agent import agent as agent_mod

    monkeypatch.setattr(agent_mod, "execute_tool", lambda name, args: "canned result")
    monkeypatch.setattr(agent_mod, "_summarise", lambda history: "a concise summary")
    monkeypatch.setattr(agent_mod, "COMPACTION_KEEP_RECENT", 0)

    class _NoUsageResponse:
        def __init__(self, message):
            self.choices = [type("C", (), {"message": message})()]

    class _NoUsageCreate:
        def __init__(self, client):
            self._client = client

        def create(self, messages, **kwargs):
            return _NoUsageResponse(self._client._queue.pop(0))

    class _NoUsageClient:
        def __init__(self, messages):
            self._queue = list(messages)
            self.chat = _NoUsageChat(self)

    class _NoUsageChat:
        def __init__(self, creator):
            self.completions = _NoUsageCreate(creator)

    client = _NoUsageClient(
        [
            _ChatMessage(tool_calls=[_ToolCall("c1", "read_file", '{"path": "a.py"}')]),
            _ChatMessage(tool_calls=[_ToolCall("c2", "read_file", '{"path": "b.py"}')]),
            _ChatMessage(content="all done"),
        ]
    )
    monkeypatch.setattr(agent_mod, "client", client)

    agent_mod.run_agent("do the thing")

    counts = [int(m.replace(",", "")) for m in re.findall(r"context:\s*([\d,]+)", capsys.readouterr().out)]
    assert len(counts) >= 3  # three steps printed a context line
    assert counts[0] < counts[-1]  # the count rose as the conversation grew
