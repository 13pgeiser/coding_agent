"""Tests for proxy discovery (``coding_agent/proxy.py``).

These never touch the network: ``proxy.client`` is replaced with a stub that
mimics ``client.models.list()`` and the tool implementations are exercised
directly, so the whole suite runs without a running LLM proxy.
"""

from types import SimpleNamespace

import pytest

from coding_agent import proxy


def _model(model_id: str, **extra) -> SimpleNamespace:
    """A stand-in for an SDK ``Model`` carrying ``id`` and any extra fields."""
    return SimpleNamespace(id=model_id, **extra)


def _client(models, monkeypatch) -> None:
    """Patch ``proxy.client`` with a stub exposing ``models.list().data``."""
    page = SimpleNamespace(data=list(models))
    listing = SimpleNamespace(list=lambda: page)
    monkeypatch.setattr(proxy, "client", SimpleNamespace(models=listing))


def test_prefers_openai_context_window_field(monkeypatch):
    # The model carries both the OpenAI-standard field and llama.cpp's meta,
    # and the OpenAI field must win.
    monkeypatch.setattr(proxy, "MODEL", "configured")
    _model_ = _model("configured", context_window=128000, meta={"n_ctx": 999})
    _client([_model_], monkeypatch)
    assert proxy.resolve_max_context() == 128000


def test_falls_back_to_llamacpp_meta_n_ctx(monkeypatch):
    # No ``context_window`` -> fall back to ``meta.n_ctx``.
    monkeypatch.setattr(proxy, "MODEL", "configured")
    _model_ = _model("configured", meta={"n_ctx": 262144})
    _client([_model_], monkeypatch)
    assert proxy.resolve_max_context() == 262144


def test_reads_off_configured_model(monkeypatch):
    # The configured model is one of several exposed; its window is returned.
    monkeypatch.setattr(proxy, "MODEL", "the-configured-one")
    others = [_model("first", meta={"n_ctx": 111})]
    configured = _model("the-configured-one", meta={"n_ctx": 222})
    _client([*others, configured], monkeypatch)
    assert proxy.resolve_max_context() == 222


def test_falls_back_to_first_when_configured_absent(monkeypatch):
    # The configured name matches none of the exposed models (as with the
    # running proxy, where ``MODEL`` is a nickname), so the first exposed model
    # is used.
    monkeypatch.setattr(proxy, "MODEL", "ornith-1.5:35b-a3b")
    exposed = [
        _model("/models/gguf/Ornith-1.5-35B-Q4_K_M.gguf", meta={"n_ctx": 262144})
    ]
    _client(exposed, monkeypatch)
    assert proxy.resolve_max_context() == 262144


def test_case_insensitive_match(monkeypatch):
    # A case/whitespace mismatch on the configured model still resolves exactly.
    monkeypatch.setattr(proxy, "MODEL", "  Ornith-1.5 ")
    exact = _model("Ornith-1.5", meta={"n_ctx": 4096})
    wrong = _model("other", meta={"n_ctx": 1})
    _client([wrong, exact], monkeypatch)
    assert proxy.resolve_max_context() == 4096


def test_no_models_raises(monkeypatch):
    _client([], monkeypatch)
    with pytest.raises(RuntimeError, match="no models"):
        proxy.resolve_max_context()


def test_missing_all_fields_raises(monkeypatch):
    # A model with no window metadata at all is a hard error.
    monkeypatch.setattr(proxy, "MODEL", "configured")
    _client([_model("configured")], monkeypatch)
    with pytest.raises(RuntimeError, match="neither"):
        proxy.resolve_max_context()


def test_prefers_max_model_len_over_meta_n_ctx(monkeypatch):
    # No ``context_window`` -> fall back to ``max_model_len`` (the field
    # vLLM-style proxies expose) ahead of llama.cpp's ``meta.n_ctx``.
    monkeypatch.setattr(proxy, "MODEL", "configured")
    _model_ = _model("configured", max_model_len=196608, meta={"n_ctx": 999})
    _client([_model_], monkeypatch)
    assert proxy.resolve_max_context() == 196608


def test_max_model_len_cast_to_int(monkeypatch):
    # A string-valued ``max_model_len`` is coerced to int.
    monkeypatch.setattr(proxy, "MODEL", "configured")
    _client([_model("configured", max_model_len="8192")], monkeypatch)
    assert proxy.resolve_max_context() == 8192


def test_context_window_cast_to_int(monkeypatch):
    # A string-valued window (some proxies send it as text) is coerced to int.
    monkeypatch.setattr(proxy, "MODEL", "configured")
    _client([_model("configured", context_window="8192")], monkeypatch)
    assert proxy.resolve_max_context() == 8192


def test_supports_reasoning_true_from_attribute(monkeypatch):
    # A top-level ``supports_reasoning`` boolean advertises support.
    monkeypatch.setattr(proxy, "MODEL", "configured")
    _client([_model("configured", supports_reasoning=True)], monkeypatch)
    assert proxy.supports_reasoning() is True


def test_supports_reasoning_false_by_default(monkeypatch):
    # No indicator -> defer to False so we never send an unsupported parameter.
    monkeypatch.setattr(proxy, "MODEL", "configured")
    _client([_model("configured", meta={"n_ctx": 4096})], monkeypatch)
    assert proxy.supports_reasoning() is False


def test_supports_reasoning_from_meta_dict(monkeypatch):
    # Reasoning support advertised under ``meta`` is honoured too.
    monkeypatch.setattr(proxy, "MODEL", "configured")
    _client([_model("configured", meta={"supports_reasoning": True})], monkeypatch)
    assert proxy.supports_reasoning() is True


def test_supports_reasoning_reads_named_model(monkeypatch):
    # The named model's flag is used even when a non-supporting one is first.
    monkeypatch.setattr(proxy, "MODEL", "the-configured-one")
    others = [_model("first", meta={"supports_reasoning": False})]
    configured = _model("the-configured-one", supports_reasoning=True)
    _client([*others, configured], monkeypatch)
    assert proxy.supports_reasoning() is True


# --------------------------------------------------------------------------- #
# Auto-discovery (``MODEL`` unset / ``None``)
# --------------------------------------------------------------------------- #
class TestAutoDiscovery:
    def test_resolve_model_first_when_configured_none(self, monkeypatch):
        # ``config.py:MODEL`` is unset -> auto-discovery -> first exposed model.
        monkeypatch.setattr(proxy, "MODEL", None)
        first = _model("/models/first.gguf", meta={"n_ctx": 1024})
        second = _model("/models/second.gguf", meta={"n_ctx": 2048})
        _client([first, second], monkeypatch)
        assert proxy.resolve_model() == "/models/first.gguf"

    def test_resolve_model_named(self, monkeypatch):
        # The configured model is one of several exposed; its id is returned.
        monkeypatch.setattr(proxy, "MODEL", "the-configured-one")
        others = [_model("first", meta={"n_ctx": 111})]
        configured = _model("the-configured-one", meta={"n_ctx": 222})
        _client([*others, configured], monkeypatch)
        assert proxy.resolve_model() == "the-configured-one"

    def test_resolve_model_falls_back_to_first_when_configured_absent(
        self, monkeypatch
    ):
        # The configured name matches none of the exposed models, so the first
        # exposed model is used (the running-proxy nickname case).
        monkeypatch.setattr(proxy, "MODEL", "ornith-1.5:35b-a3b")
        exposed = [
            _model("/models/gguf/Ornith-1.5-35B-Q4_K_M.gguf", meta={"n_ctx": 262144})
        ]
        _client(exposed, monkeypatch)
        assert proxy.resolve_model() == "/models/gguf/Ornith-1.5-35B-Q4_K_M.gguf"

    def test_resolve_max_context_none_uses_first_model(self, monkeypatch):
        # ``resolve_max_context`` with ``model=None`` reads the first exposed
        # model -- the auto-discovery path the loop now takes.
        monkeypatch.setattr(proxy, "MODEL", None)
        first = _model("/models/first.gguf", meta={"n_ctx": 1024})
        second = _model("/models/second.gguf", meta={"n_ctx": 2048})
        _client([first, second], monkeypatch)
        assert proxy.resolve_max_context(None) == 1024

    def test_supports_reasoning_none_uses_first_model(self, monkeypatch):
        # ``supports_reasoning`` with ``model=None`` reads the first exposed
        # model -- the auto-discovery path the loop now takes.
        monkeypatch.setattr(proxy, "MODEL", None)
        first = _model("/models/first.gguf", meta={"supports_reasoning": True})
        second = _model("/models/second.gguf", meta={"n_ctx": 2048})
        _client([first, second], monkeypatch)
        assert proxy.supports_reasoning(None) is True

    def test_resolve_model_no_models_raises(self, monkeypatch):
        monkeypatch.setattr(proxy, "MODEL", None)
        _client([], monkeypatch)
        with pytest.raises(RuntimeError, match="no models"):
            proxy.resolve_model()


# --------------------------------------------------------------------------- #
# Reasoning effort (``proxy.resolve_reasoning_effort``)
# --------------------------------------------------------------------------- #
def test_reasoning_effort_none_when_unsupported(monkeypatch):
    # The model does not advertise reasoning support -> no effort is sent.
    monkeypatch.setattr(proxy, "MODEL", "configured")
    _client([_model("configured", meta={"n_ctx": 4096})], monkeypatch)
    assert proxy.resolve_reasoning_effort(preferred="medium") is None


def test_reasoning_effort_preference_when_advertised(monkeypatch):
    # The configured preference is among the advertised efforts -> used as-is.
    monkeypatch.setattr(proxy, "MODEL", "configured")
    _model_ = _model(
        "configured",
        supports_reasoning=True,
        model_extra={
            "capabilities": {
                "reasoning": True,
                "reasoning_efforts": ["low", "medium", "high"],
            }
        },
    )
    _client([_model_], monkeypatch)
    assert proxy.resolve_reasoning_effort(preferred="medium") == "medium"


def test_reasoning_effort_falls_back_to_strongest(monkeypatch):
    # The preference is not advertised (the chat template would reject it) ->
    # fall back to the strongest effort the proxy lists (the last entry).
    monkeypatch.setattr(proxy, "MODEL", "configured")
    _model_ = _model(
        "configured",
        supports_reasoning=True,
        model_extra={
            "capabilities": {
                "reasoning": True,
                "reasoning_efforts": ["none", "minimal", "low", "high", "xhigh"],
            }
        },
    )
    _client([_model_], monkeypatch)
    assert proxy.resolve_reasoning_effort(preferred="medium") == "xhigh"


def test_reasoning_effort_fallback_skips_none(monkeypatch):
    # A list ending in ``none`` never selects ``none`` as the fallback.
    monkeypatch.setattr(proxy, "MODEL", "configured")
    _model_ = _model(
        "configured",
        supports_reasoning=True,
        model_extra={
            "capabilities": {
                "reasoning": True,
                "reasoning_efforts": ["low", "high", "none"],
            }
        },
    )
    _client([_model_], monkeypatch)
    assert proxy.resolve_reasoning_effort(preferred="medium") == "high"


def test_reasoning_effort_passthrough_without_advertised_list(monkeypatch):
    # Reasoning is supported but no effort list is advertised -> the
    # preference passes through unchanged (nothing to check it against).
    monkeypatch.setattr(proxy, "MODEL", "configured")
    _client([_model("configured", supports_reasoning=True)], monkeypatch)
    assert proxy.resolve_reasoning_effort(preferred="medium") == "medium"


def test_reasoning_effort_reads_named_model(monkeypatch):
    # The named model's advertised list drives the resolution.
    monkeypatch.setattr(proxy, "MODEL", "the-configured-one")
    others = [_model("first", supports_reasoning=True)]
    configured = _model(
        "the-configured-one",
        supports_reasoning=True,
        model_extra={
            "capabilities": {"reasoning": True, "reasoning_efforts": ["low", "high"]}
        },
    )
    _client([*others, configured], monkeypatch)
    assert proxy.resolve_reasoning_effort(configured.id, preferred="medium") == "high"


def test_reasoning_effort_case_insensitive_match(monkeypatch):
    # The preference matches an advertised effort ignoring case/whitespace.
    monkeypatch.setattr(proxy, "MODEL", "configured")
    _model_ = _model(
        "configured",
        supports_reasoning=True,
        model_extra={
            "capabilities": {"reasoning": True, "reasoning_efforts": ["Low", "HIGH"]}
        },
    )
    _client([_model_], monkeypatch)
    assert proxy.resolve_reasoning_effort(preferred=" HIGH ") == "HIGH"


def test_reasoning_effort_from_meta_dict(monkeypatch):
    # An advertised list under ``meta`` is honoured too.
    monkeypatch.setattr(proxy, "MODEL", "configured")
    _model_ = _model(
        "configured",
        supports_reasoning=True,
        meta={"reasoning_efforts": ["low", "high"]},
    )
    _client([_model_], monkeypatch)
    assert proxy.resolve_reasoning_effort(preferred="medium") == "high"
