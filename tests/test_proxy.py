"""Tests for proxy discovery (``coding_agent/proxy.py``).

These never touch the network: ``proxy.client`` is replaced with a stub that
mimics ``client.models.list()`` and the tool implementations are exercised
directly, so the whole suite runs without a running LLM proxy.
"""

from types import SimpleNamespace

import httpx2 as httpx
import openai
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


def test_reasoning_effort_probed_without_advertised_list(monkeypatch):
    # Reasoning is supported but no effort list is advertised: the preference is
    # *verified* rather than sent blind (a proxy that advertised nothing is the
    # one that would reject it and fail every step), and the probe accepts it.
    monkeypatch.setattr(proxy, "MODEL", "configured")
    _client([_model("configured", supports_reasoning=True)], monkeypatch)
    monkeypatch.setattr(
        proxy, "probe_reasoning_efforts", lambda *a, **k: ("medium", None)
    )
    assert proxy.resolve_reasoning_effort(preferred="medium") == "medium"


def test_reasoning_effort_unverifiable_sends_nothing(monkeypatch):
    # Nothing could be verified (the probe was rejected / inconclusive): no
    # effort is sent, so the model runs with its own default reasoning instead of
    # failing every completion.
    monkeypatch.setattr(proxy, "MODEL", "configured")
    _client([_model("configured", supports_reasoning=True)], monkeypatch)
    monkeypatch.setattr(proxy, "probe_reasoning_efforts", lambda *a, **k: (None, None))
    assert proxy.resolve_reasoning_effort(preferred="medium") is None


def test_reasoning_effort_unverifiable_falls_back_to_reported_levels(monkeypatch):
    # The probe was rejected but the proxy told us which levels it accepts: the
    # strongest usable one is used.
    monkeypatch.setattr(proxy, "MODEL", "configured")
    _client([_model("configured", supports_reasoning=True)], monkeypatch)
    monkeypatch.setattr(
        proxy, "probe_reasoning_efforts", lambda *a, **k: (None, ["low", "high"])
    )
    assert proxy.resolve_reasoning_effort(preferred="medium") == "high"


def test_reasoning_effort_probe_prefers_configured_then_weaker(monkeypatch):
    # The configured level is probed first, then progressively weaker ones.
    monkeypatch.setattr(proxy, "MODEL", "configured")
    _client([_model("configured", supports_reasoning=True)], monkeypatch)
    seen: list[list[str]] = []

    def _fake_probe(model, candidates, max_probes=4):
        seen.append(list(candidates[:max_probes]))
        return None, None

    monkeypatch.setattr(proxy, "probe_reasoning_efforts", _fake_probe)
    proxy.resolve_reasoning_effort(preferred="medium")
    assert seen[0][0] == "medium"
    assert "none" not in seen[0]  # ``none`` disables reasoning, it is not a level


def test_reasoning_effort_off_is_sent_without_probing(monkeypatch):
    # ``none`` / ``off`` disable reasoning rather than ask for a level, so they
    # are sent as configured -- no probe needed.
    monkeypatch.setattr(proxy, "MODEL", "configured")
    _client([_model("configured", supports_reasoning=True)], monkeypatch)

    def _boom(*a, **k):
        raise AssertionError("must not probe")

    monkeypatch.setattr(proxy, "probe_reasoning_efforts", _boom)
    assert proxy.resolve_reasoning_effort(preferred="off") == "off"
    assert proxy.resolve_reasoning_effort(preferred="none") == "none"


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


# --------------------------------------------------------------------------- #
# Probing the proxy for the efforts it accepts (no advertised list)
# --------------------------------------------------------------------------- #
def _http_error(status: int, message: str):
    """Build a real SDK status error carrying ``message``."""
    request = httpx.Request("POST", "http://proxy.example/v1/chat/completions")
    response = httpx.Response(
        status, request=request, json={"error": {"message": message}}
    )
    return openai.APIStatusError(message, response=response, body={})


def _completion_client(monkeypatch, create) -> None:
    """Patch ``proxy.client`` so probes go through ``create(**kwargs)``."""
    monkeypatch.setattr(
        proxy,
        "client",
        SimpleNamespace(
            models=SimpleNamespace(list=lambda: SimpleNamespace(data=[])),
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        ),
    )


class TestProbeReasoningEfforts:
    def test_first_accepted_candidate_wins(self, monkeypatch):
        # The first candidate the proxy accepts is the effort to send; no further
        # probes are made.
        monkeypatch.setattr(proxy, "MODEL", "configured")
        calls: list[str] = []

        def _create(**kwargs):
            calls.append(kwargs["reasoning_effort"])
            return SimpleNamespace()

        _completion_client(monkeypatch, _create)
        effort, supported = proxy.probe_reasoning_efforts(
            "configured", ["medium", "high"]
        )
        assert effort == "medium"
        assert supported is None
        assert calls == ["medium"]

    def test_rejection_falls_through_to_next_candidate(self, monkeypatch):
        # A rejected level is tried against the next candidate.
        monkeypatch.setattr(proxy, "MODEL", "configured")
        calls: list[str] = []

        def _create(**kwargs):
            calls.append(kwargs["reasoning_effort"])
            if kwargs["reasoning_effort"] == "medium":
                raise _http_error(400, 'reasoning_effort "medium" is not supported')
            return SimpleNamespace()

        _completion_client(monkeypatch, _create)
        effort, _supported = proxy.probe_reasoning_efforts(
            "configured", ["medium", "low"]
        )
        assert effort == "low"
        assert calls == ["medium", "low"]

    def test_llamacpp_500_reports_supported_levels(self, monkeypatch):
        # llama.cpp reports a template refusal as a 500 whose message lists the
        # levels it accepts; those levels are returned so the caller can fall
        # back to one of them, and no effort is reported accepted.
        monkeypatch.setattr(proxy, "MODEL", "configured")

        def _create(**kwargs):
            raise _http_error(
                500,
                "Error: Jinja Exception: Unexpected reasoning effort medium. "
                "Supported efforts are xhigh, high, low and off.",
            )

        _completion_client(monkeypatch, _create)
        effort, supported = proxy.probe_reasoning_efforts("configured", ["medium"])
        assert effort is None
        assert supported == ["xhigh", "high", "low", "off"]

    def test_unrelated_failure_stops_probing(self, monkeypatch):
        # A failure that says nothing about the effort (an unrelated 5xx) is not
        # evidence about the level: probing stops and nothing is trusted.
        monkeypatch.setattr(proxy, "MODEL", "configured")
        calls: list[str] = []

        def _create(**kwargs):
            calls.append(kwargs["reasoning_effort"])
            raise _http_error(500, "internal server error")

        _completion_client(monkeypatch, _create)
        effort, supported = proxy.probe_reasoning_efforts(
            "configured", ["medium", "low"]
        )
        assert effort is None
        assert supported is None
        assert calls == ["medium"]

    def test_max_probes_bounds_the_requests(self, monkeypatch):
        # A model that rejects everything costs at most ``max_probes`` requests.
        monkeypatch.setattr(proxy, "MODEL", "configured")
        calls: list[str] = []

        def _create(**kwargs):
            calls.append(kwargs["reasoning_effort"])
            raise _http_error(
                400, "reasoning_effort not supported by the chat template"
            )

        _completion_client(monkeypatch, _create)
        effort, _supported = proxy.probe_reasoning_efforts(
            "configured", ["a", "b", "c", "d", "e"], max_probes=2
        )
        assert effort is None
        assert calls == ["a", "b"]


class TestUnsupportedEffortDetection:
    def test_detects_sdk_4xx_rejection(self):
        exc = _http_error(400, 'reasoning_effort "medium" is not supported')
        assert proxy.is_unsupported_effort(exc) is True

    def test_detects_llamacpp_template_failure(self):
        exc = _http_error(
            500, "Unexpected reasoning effort medium. Supported efforts are high, low"
        )
        assert proxy.is_unsupported_effort(exc) is True

    def test_ignores_unrelated_status_error(self):
        assert (
            proxy.is_unsupported_effort(_http_error(500, "model overloaded")) is False
        )

    def test_ignores_non_status_exception(self):
        assert proxy.is_unsupported_effort(RuntimeError("boom")) is False

    def test_supported_levels_parsed(self):
        assert proxy._supported_levels("supported levels: low, high, xhigh") == [
            "low",
            "high",
            "xhigh",
        ]
        assert proxy._supported_levels(
            "Supported efforts are xhigh, high, low and off."
        ) == ["xhigh", "high", "low", "off"]
        assert proxy._supported_levels("nothing here") is None


class TestMaxContextFallback:
    def test_falls_back_to_n_ctx_train(self, monkeypatch):
        # A model that reports only the trained window is still discovered.
        monkeypatch.setattr(proxy, "MODEL", "configured")
        _client([_model("configured", meta={"n_ctx_train": 1048576})], monkeypatch)
        assert proxy.resolve_max_context() == 1048576

    def test_n_ctx_wins_over_n_ctx_train(self, monkeypatch):
        # The loaded window is the budget the server honours, so it wins.
        monkeypatch.setattr(proxy, "MODEL", "configured")
        _client(
            [_model("configured", meta={"n_ctx": 262144, "n_ctx_train": 1048576})],
            monkeypatch,
        )
        assert proxy.resolve_max_context() == 262144


class TestFastFlowLMDiscovery:
    """The proxies that report neither of the two names the discovery knew.

    FastFlowLM's ``/v1/models`` entry is the case that broke a run at startup::

        {"id": "qwen4:35b-a3b", "object": "model", "owned_by": "FastFlowLM",
         "backend": "flm", "context_length": 131072,
         "capabilities": ["completion", "tools", "vision", "thinking"],
         "supported_parameters": ["tools", "tool_choice", "reasoning"]}

    No ``context_window``, no ``max_model_len``, no ``meta`` -- so
    ``resolve_max_context`` raised ``RuntimeError`` before a single completion
    was sent, and the reasoning side of it was blind too: ``supports_reasoning``
    only knew the vLLM-shaped ``capabilities: {"reasoning_efforts": [...]}``
    dict, not FastFlowLM's *list* of capability names.
    """

    def _fastflowlm(self, monkeypatch):
        monkeypatch.setattr(proxy, "MODEL", None)
        _client(
            [
                _model(
                    "qwen4:35b-a3b",
                    owned_by="FastFlowLM",
                    model_extra={
                        "backend": "flm",
                        "device": "npu",
                        "context_length": 131072,
                        "capabilities": ["completion", "tools", "vision", "thinking"],
                        "supported_parameters": ["tools", "tool_choice", "reasoning"],
                    },
                )
            ],
            monkeypatch,
        )

    def test_context_length_is_discovered(self, monkeypatch):
        # ``context_length`` (the field FastFlowLM reports) is now a rung of the
        # ladder instead of a hard startup error.
        self._fastflowlm(monkeypatch)
        assert proxy.resolve_max_context() == 131072

    def test_context_length_read_from_the_attributes_too(self, monkeypatch):
        # A field arriving as a plain attribute (a stub, or a server whose name
        # the SDK *does* know) is read exactly the same way as one in the extras.
        monkeypatch.setattr(proxy, "MODEL", None)
        _client([_model("flm-model", context_length=8192)], monkeypatch)
        assert proxy.resolve_max_context() == 8192

    def test_explicit_fields_still_win(self, monkeypatch):
        # ``context_length`` is the least specific name, so a proxy that reports
        # one of the more specific fields is still read through that one.
        monkeypatch.setattr(proxy, "MODEL", "configured")
        _client(
            [
                _model(
                    "configured",
                    max_model_len=196608,
                    model_extra={"context_length": 131072},
                )
            ],
            monkeypatch,
        )
        assert proxy.resolve_max_context() == 196608

    def test_supports_reasoning_from_capability_list(self, monkeypatch):
        # ``capabilities: [... "thinking" ...]`` is the advertisement.
        self._fastflowlm(monkeypatch)
        assert proxy.supports_reasoning() is True

    def test_supports_reasoning_from_supported_parameters(self, monkeypatch):
        # ``supported_parameters: [... "reasoning" ...]`` is one too, on its own.
        monkeypatch.setattr(proxy, "MODEL", "configured")
        _client(
            [
                _model(
                    "configured",
                    model_extra={
                        "capabilities": ["completion", "tools"],
                        "supported_parameters": ["tools", "tool_choice", "reasoning"],
                    },
                )
            ],
            monkeypatch,
        )
        assert proxy.supports_reasoning() is True

    def test_no_reasoning_capability_stays_false(self, monkeypatch):
        # A capability list without a reasoning name is *not* an advertisement.
        monkeypatch.setattr(proxy, "MODEL", "configured")
        _client(
            [
                _model(
                    "configured",
                    model_extra={
                        "capabilities": ["completion", "tools", "vision"],
                        "supported_parameters": ["tools", "tool_choice"],
                    },
                )
            ],
            monkeypatch,
        )
        assert proxy.supports_reasoning() is False

    def test_missing_every_window_field_still_raises(self, monkeypatch):
        # A model that reports no window under *any* of the five names remains a
        # hard error: the budget must be the proxy's real one, never a guess.
        monkeypatch.setattr(proxy, "MODEL", "configured")
        _client([_model("configured", model_extra={"backend": "flm"})], monkeypatch)
        with pytest.raises(RuntimeError, match="neither"):
            proxy.resolve_max_context()
