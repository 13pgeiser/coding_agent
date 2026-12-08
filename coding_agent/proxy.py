"""Discovery helpers for the running LLM proxy.

The agent loop talks to a *local* OpenAI-compatible proxy (see
:mod:`coding_agent.config`). Different proxies report model metadata in
different ways, so :func:`resolve_max_context` discovers the model's context
window (in tokens) in a proxy-agnostic way:

* it prefers the OpenAI-standard ``context_window`` field,
* falls back to the common ``max_model_len`` field,
* then to ``context_length`` (the name FastFlowLM, LM Studio and Ollama-style
  servers use),
* then to llama.cpp's ``meta.n_ctx`` (e.g. ``n_ctx=262144``),
* and finally to ``meta.n_ctx_train``, the model's *trained* window (which
  llama.cpp reports for models loaded with a smaller ``n_ctx``).

The value is read off the configured model (:data:`coding_agent.config.MODEL`,
or ``model`` when given) when the proxy exposes it, otherwise off the first
exposed model -- so the context window can be discovered without having to set
``config.py:MODEL`` exactly.

The model name itself can be discovered too: :func:`resolve_model` returns the
configured model when the proxy exposes it, or the first exposed model when
``config.py:MODEL`` is ``None`` (auto-discovery).

Reasoning support is discovered too -- and, more importantly, the *effort the
loop sends*: :func:`resolve_reasoning_effort` returns ``None`` (nothing is
sent) whenever the configured effort cannot be verified as supported, because
an effort the model's chat template rejects fails *every* completion of the
run. llama.cpp, for one, does not advertise the levels its template accepts and
its template raises on an unknown level -- even on an absent one -- so an
unadvertised preference is negotiated with :func:`probe_reasoning_efforts` (a
throw-away completion per candidate) instead of being sent blind.
"""

import re
from typing import cast

from openai import APIStatusError
from openai.types import ReasoningEffort

from . import logger
from .config import MODEL, client

__all__ = [
    "is_unsupported_effort",
    "probe_reasoning_efforts",
    "resolve_max_context",
    "resolve_model",
    "resolve_reasoning_effort",
    "supports_reasoning",
]


def _list_models() -> list:
    """Return the models the proxy currently exposes."""
    models = list(client.models.list().data)
    logger.log(f"proxy exposed models: {[m.id for m in models]}")
    return models


def _select_model(models: list, target: str | None):
    """Pick the model to configure against from ``models`` and ``target``.

    Matching follows the same rules as the context-window / reasoning discovery
    (via ``resolve_max_context`` / ``supports_reasoning``) -- exact, then
    case/whitespace-insensitive, then substring -- except that when ``target``
    is ``None`` (``config.py:MODEL`` is unset, i.e. auto-discovery) the *first*
    exposed model is used regardless.
    """
    if not models:
        raise RuntimeError("the proxy exposed no models; cannot resolve context window")
    logger.log(f"selecting model (target={target!r})")

    if target is None:
        return models[0]

    for model in models:
        if model.id == target:
            return model

    normalized = target.strip().lower()
    for model in models:
        if model.id.strip().lower() == normalized:
            return model

    lowered = [model.id.strip().lower() for model in models]
    for model, key in zip(models, lowered, strict=False):
        if key and (target in key or key in target.lower()):
            return model

    return models[0]


def _model_extra(model) -> dict:
    """Return the proxy's own model fields the SDK declared no schema for.

    The SDK's ``Model`` schema is only ``id`` / ``created`` / ``object`` /
    ``owned_by`` / ``shutdown_date``, so every proxy-specific field a server
    reports lands in pydantic's ``model_extra`` -- and reading that dict is what
    makes the discovery work for a field the SDK does not know. Returns an empty
    dict when the object carries none (the stubs the tests hand in, and any
    proxy that reports nothing extra).
    """
    extra = getattr(model, "model_extra", None)
    return extra if isinstance(extra, dict) else {}


def _context_window_field(model, name: str):
    """Return one context-window field of ``model``, wherever the proxy put it.

    The field is read as an attribute first (how the SDK exposes a field that is
    part of its own schema) and then in ``model_extra`` (how a field no schema
    declares arrives -- see :func:`_model_extra`). ``None`` means the proxy does
    not report that field at all.
    """
    value = getattr(model, name, None)
    if value is None:
        value = _model_extra(model).get(name)
    return value


def _context_window_for(model) -> int:
    """Return the context window (in tokens) reported for a single model."""
    # OpenAI-standard field (some proxies / newer API versions expose it).
    context_window = _context_window_field(model, "context_window")
    if context_window is not None:
        return int(context_window)

    # ``max_model_len`` is the field vLLM-style proxies use for the same thing.
    max_model_len = _context_window_field(model, "max_model_len")
    if max_model_len is not None:
        return int(max_model_len)

    # ``context_length`` is the name FastFlowLM (and the LM Studio /
    # Ollama-style servers it resembles) uses: FastFlowLM reports
    # ``"context_length": 131072`` for every installed model and nothing else
    # that names a window, so without this rung the startup aborts with a hard
    # error instead of discovering the budget. It is checked *after* the two
    # fields above because it is the least specific name: a model that also
    # reports one of them is read through those.
    context_length = _context_window_field(model, "context_length")
    if context_length is not None:
        return int(context_length)

    # llama.cpp proxies surface the window under ``meta.n_ctx``. ``meta`` is a
    # plain dict when parsed from JSON, but guard for object-like access too.
    meta = getattr(model, "meta", None)
    if meta is not None:

        def _meta(name: str):
            return (
                meta.get(name) if isinstance(meta, dict) else getattr(meta, name, None)
            )

        n_ctx = _meta("n_ctx")
        if n_ctx is not None:
            return int(n_ctx)

        # ``n_ctx_train`` is the model's *trained* context window, reported by
        # llama.cpp alongside the ``n_ctx`` the model is currently loaded with
        # (the two differ when the server was started with ``--ctx-size``).
        # ``n_ctx`` wins when present -- that is the budget this server will
        # actually honour -- so this is only the last resort for a model that
        # reports just one of the two.
        n_ctx_train = _meta("n_ctx_train")
        if n_ctx_train is not None:
            return int(n_ctx_train)

    raise RuntimeError(
        f"proxy model {model.id!r} exposes neither 'context_window', "
        f"'max_model_len', 'context_length', 'meta.n_ctx' nor 'meta.n_ctx_train'"
    )


def resolve_max_context(model: str | None = None) -> int:
    """Discover the model's context window (in tokens) from the proxy.

    Prefers the OpenAI-standard ``context_window`` field, then ``max_model_len``,
    then ``context_length`` (FastFlowLM / LM Studio / Ollama-style), then falls
    back to llama.cpp's ``meta.n_ctx``. Reads the value off the configured model
    (:data:`coding_agent.config.MODEL`, or ``model`` when given) if the proxy
    exposes it, otherwise off the first exposed model -- so it does not have to
    be set in ``config.py:MODEL``.
    """
    target = model if model is not None else MODEL
    window = _context_window_for(_select_model(_list_models(), target))
    logger.log(f"resolved context window: {window} tokens")
    return window


def resolve_model(model: str | None = None) -> str:
    """Return the model name the loop should request from the proxy.

    Reads the configured model (:data:`coding_agent.config.MODEL`, or ``model``
    when given) from the proxy's model list, honouring the same matching rules
    as :func:`_select_model` -- so the reported id matches how the proxy
    actually exposed it. When the target is ``None`` (``config.py:MODEL`` is
    unset, i.e. auto-discovery) the first exposed model is used, and when it is
    unset but unmatched the first exposed model is used as a last resort.

    Raises ``RuntimeError`` when the proxy exposes no models.
    """
    name = _select_model(_list_models(), model if model is not None else MODEL).id
    logger.log(f"resolved model name: {name!r}")
    return name


def _reasoning_advertised(model, name: str) -> bool:
    """Return whether ``model``'s ``name`` list advertises a reasoning feature.

    The list is read as an attribute first and then out of ``model_extra`` (the
    same two places every other proxy-specific field is read from -- see
    :func:`_model_extra`). A name that is not there, or is not a list, answers
    ``False``: absence is not a denial, and :func:`_reasoning_supported` has a
    probe to fall back on.
    """
    values = getattr(model, name, None)
    if values is None:
        values = _model_extra(model).get(name)
    if not isinstance(values, (list, tuple)):
        return False
    reported = {str(value).strip().lower() for value in values}
    return bool(reported & _REASONING_CAPABILITIES)


def _reasoning_supported(model) -> bool:
    """Return whether ``model`` exposes reasoning support.

    Proxies vary in how they advertise reasoning-capable models, so this is
    deliberately loose: it accepts a top-level ``supports_reasoning`` boolean
    (as an attribute, or a ``meta`` dict key), an advertised effort list (see
    :func:`_advertised_efforts` -- the list *is* the advertisement, so a model
    that enumerates its accepted levels supports reasoning even when the proxy
    does not set an explicit boolean), a capability / parameter *list* naming a
    reasoning feature (FastFlowLM reports ``capabilities: ["completion", "tools",
    "vision", "thinking"]`` and ``supported_parameters: ["tools", "tool_choice",
    "reasoning"]``, and neither spelling is an effort list -- see
    :data:`_REASONING_CAPABILITIES`), and otherwise defers to ``False`` --
    sending ``reasoning_effort`` to a model that does not support it is
    unsupported, so silence is the safe default.
    """
    flag = getattr(model, "supports_reasoning", None)
    if flag is not None:
        return bool(flag)

    if _advertised_efforts(model):
        return True

    meta = getattr(model, "meta", None)
    if isinstance(meta, dict):
        return bool(meta.get("supports_reasoning"))

    # No boolean, no effort list: the remaining advertisement a proxy reports is
    # the *lists* of what the model can do and which request parameters it
    # accepts. ``thinking`` (FastFlowLM's ``capabilities``) and ``reasoning``
    # (its ``supported_parameters``) are that advertisement in disguise.
    return any(
        _reasoning_advertised(model, name)
        for name in ("capabilities", "supported_parameters")
    )


def supports_reasoning(model: str | None = None) -> bool:
    """Return whether the configured (or named) model supports reasoning.

    Detected from proxy-reported model metadata; see
    :func:`_reasoning_supported`. Reads the configured model
    (:data:`coding_agent.config.MODEL`, or ``model`` when given) from the
    proxy's model list.
    """
    target = model if model is not None else MODEL
    supported = _reasoning_supported(_select_model(_list_models(), target))
    logger.log(f"reasoning supported: {supported}")
    return supported


def _advertised_efforts(model) -> list | None:
    """Return the reasoning efforts ``model`` advertises, or ``None``.

    Proxies that support reasoning effort usually enumerate exactly which
    levels they accept (e.g. vLLM-style
    ``capabilities.reasoning_efforts``); the field lands in the SDK model's
    ``model_extra`` when it is not part of the SDK's own schema (see
    :func:`_model_extra`). Returns the list of accepted effort names as reported,
    else ``None``.
    """
    extra = _model_extra(model)
    caps = extra.get("capabilities")
    efforts = caps.get("reasoning_efforts") if isinstance(caps, dict) else None
    if efforts is None:
        meta = getattr(model, "meta", None)
        if isinstance(meta, dict):
            efforts = meta.get("reasoning_efforts")
            if efforts is None:
                efforts = meta.get("supported_reasoning_efforts")
    if not isinstance(efforts, (list, tuple)):
        return None
    return [str(e).strip() for e in efforts if str(e).strip()]


# The effort names llama.cpp-style chat templates accept, weakest -> strongest,
# ``none`` last (it disables reasoning rather than being a level of it). Used
# only as the probe order when the proxy advertises no list of its own.
_KNOWN_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh")

# The level used to check whether a model that advertises *nothing* about
# reasoning still needs one: a level so mild that it is a sane default whenever
# the template turns out to require an effort (llama.cpp's chat templates raise
# on an absent one, which fails every completion).
_KNOBBED_EFFORT = "low"

# The capability / parameter names a proxy uses to advertise that a model
# reasons: FastFlowLM reports ``"thinking"`` in ``capabilities`` and
# ``"reasoning"`` in ``supported_parameters``, other servers spell the same
# thing ``reasoning`` / ``reasoning_effort`` / ``chain_of_thought``. Compared
# case-insensitively, and only ever against a proxy-reported *list*: an absent
# list is not a denial, so a model that reports no lists still falls through to
# the single probe instead of being assumed to have no reasoning switch.
_REASONING_CAPABILITIES = frozenset(
    ("reasoning", "thinking", "think", "reasoning_effort", "chain_of_thought")
)

# How a proxy tells us a ``reasoning_effort`` was rejected. Two shapes are known:
# the SDK's own 4xx rejection (``reasoning_effort "medium" is not supported by
# the chat template, supported levels: low, high, xhigh``) and llama.cpp's chat
# template failure, reported as a 500 whose message quotes the template
# (``... Unexpected reasoning effort medium. Supported efforts are xhigh, high,
# low and off.``). Matching the message keeps the detection working for proxies
# that do not use a 4xx status for it.
_REJECTED_EFFORT = re.compile(
    r"reasoning[_ ]effort|unexpected reasoning|not supported by the chat template",
    re.IGNORECASE,
)
_SUPPORTED_LEVELS = re.compile(
    r"supported (?:levels|efforts|effort levels)\s*(?:are|:)\s*([^\n]+)",
    re.IGNORECASE,
)


class ReasoningEffortUnsupported(Exception):
    """The proxy rejected a completion because of the ``reasoning_effort`` sent.

    Carries the proxy's own error message and the effort levels it reported as
    supported (parsed out of it when it listed them, else ``None``), so the
    caller can fall back to a level the template does accept instead of failing
    every step. Deliberately *not* an ``APIStatusError``: the run continues from
    this point with a different effort, and nothing downstream should mistake it
    for a proxy failure that has to be surfaced.
    """

    def __init__(self, message: str, supported: list[str] | None = None):
        super().__init__(message)
        self.message = message
        self.supported = supported


def _supported_levels(message: str) -> list[str] | None:
    """Return the effort levels a proxy's error message lists as supported.

    Understands both listings seen in the wild -- a plain one (``supported levels:
    low, high, xhigh``) and an English one (``Supported efforts are xhigh, high,
    low and off``) -- and normalises the names (lower-cased, de-duplicated).
    Returns ``None`` when the message lists nothing usable.
    """
    match = _SUPPORTED_LEVELS.search(message or "")
    if not match:
        return None
    listed = match.group(1).lower().replace(" and ", ", ")
    levels = [part.strip(" .;\t") for part in listed.split(",")]
    levels = [level for level in levels if re.fullmatch(r"[a-z]+", level)]
    return list(dict.fromkeys(levels)) or None


def is_unsupported_effort(exc: BaseException) -> bool:
    """Return whether ``exc`` is a proxy complaint about a ``reasoning_effort``.

    Recognises both the SDK's own 4xx rejection and the 500 a llama.cpp chat
    template failure arrives as (its message quotes the template, e.g.
    ``Unexpected reasoning effort medium``). Any other failure -- a 5xx that says
    nothing about the effort, a connection reset, a timeout -- is *not* evidence
    about the level and returns ``False``.
    """
    message = str(getattr(exc, "message", "") or "")
    return isinstance(exc, APIStatusError) and bool(_REJECTED_EFFORT.search(message))


def _classify_effort_error(exc: BaseException) -> ReasoningEffortUnsupported | None:
    """Normalise a completion error about ``reasoning_effort``, else ``None``.

    ``None`` means the failure says nothing about the effort (see
    :func:`is_unsupported_effort`), so it is *not* evidence that the level is
    unsupported.
    """
    message = str(getattr(exc, "message", "") or "")
    if is_unsupported_effort(exc):
        return ReasoningEffortUnsupported(message, _supported_levels(message))
    return None


def probe_reasoning_efforts(
    model: str, candidates: list[str], max_probes: int = 4
) -> tuple[str | None, list[str] | None]:
    """Discover which reasoning efforts ``model`` accepts, by probing it.

    Some proxies (llama.cpp among them) neither advertise the levels their chat
    template accepts nor answer with a useful status code, so the only way to
    know whether a given effort is supported is to try: each candidate is sent as
    a tiny throw-away completion and the first one the proxy does *not* reject is
    accepted.

    Returns ``(effort, supported)``:

    * ``effort`` -- the first accepted candidate, or ``None`` when none was
      accepted (including when every probe was rejected: then *no* effort may be
      sent, since the model's template rejects them all);
    * ``supported`` -- the levels the proxy reported as supported when its
      rejection message listed them (e.g. ``Supported efforts are xhigh, high,
      low and off``), else ``None``.

    At most ``max_probes`` candidates are tried, so a model that rejects them all
    costs a handful of tiny requests at startup rather than one per level. Any
    *other* proxy failure stops the probing and leaves the caller with nothing it
    can trust -- the caller then treats that as "send no effort".
    """
    supported: list[str] | None = None
    for candidate in candidates[:max_probes]:
        try:
            client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": "Reply with the word: ok"}],
                max_tokens=1,
                # The candidate is a *proxy-specific* level: the SDK types the
                # parameter as its own closed literal set, but the whole point of
                # probing is to try levels outside it (or that the proxy rejects
                # even though the SDK accepts them), so it is cast here.
                reasoning_effort=cast(ReasoningEffort, candidate),
            )
        except Exception as exc:  # noqa: BLE001 - the proxy is not ours to trust
            classified = _classify_effort_error(exc)
            if classified is not None:
                logger.log(
                    f"reasoning effort probe: {candidate!r} rejected "
                    f"({classified.message.strip()[:200]!r})"
                )
                if classified.supported:
                    supported = classified.supported
                continue
            logger.log(
                f"reasoning effort probe: {candidate!r} could not be probed "
                f"({exc.__class__.__name__}: {exc}); stopping the probe"
            )
            return None, supported
        logger.log(f"reasoning effort probe: {candidate!r} accepted by the proxy")
        return candidate, supported
    return None, supported


def resolve_reasoning_effort(
    model: str | None = None, preferred: str | None = None
) -> str | None:
    """Return the reasoning effort to send, or ``None`` when none can be trusted.

    The whole point of this function is that an effort the model does not
    accept must never be sent: such a request fails *every* completion, i.e. the
    entire run. So the configured ``preferred`` effort
    (:data:`coding_agent.config.REASONING_EFFORT`) is only sent when it can be
    verified as supported:

    * the model does not support reasoning at all (see
      :func:`supports_reasoning`) -> ``None``;
    * the proxy advertises the efforts it accepts (e.g. ``reasoning_efforts`` /
      ``supported_reasoning_efforts``) -> the preference is used when it is one
      of them, otherwise the model's *strongest* advertised effort (the last
      entry the proxy lists, skipping the ``none`` sentinel);
    * the model supports reasoning but advertises *no* list -> the preference is
      verified with :func:`probe_reasoning_efforts` (a throw-away completion per
      candidate level), falling back to the levels the proxy reports as
      supported in its rejection message. This is the llama.cpp case: its chat
      template raises on an unknown effort -- and reports that as a 500 -- so
      sending the preference blind is what makes every step fail.

    ``None`` is returned whenever nothing could be verified: the run then
    continues with the model's own default reasoning instead of aborting.
    """
    target = model if model is not None else MODEL
    resolved_model = _select_model(_list_models(), target)

    if not _reasoning_supported(resolved_model):
        # The model advertises nothing about reasoning. That is usually "this
        # model has no reasoning switch" (send nothing) -- but a proxy that
        # simply does not report metadata may still have a template that refuses
        # an *absent* effort (llama.cpp does), so a single probe decides whether
        # the model runs without an effort at all. (An *unreachable* probe raises
        # here, exactly like the discovery calls above it: the loop turns that
        # into its "proxy not reachable" message.)
        effort, _supported = probe_reasoning_efforts(
            resolved_model.id, [_KNOBBED_EFFORT], max_probes=1
        )
        if effort is None:
            logger.log(
                "reasoning effort: none (the model does not advertise reasoning "
                "and refuses an explicit level; using its own default)"
            )
            return None
        logger.log(
            "reasoning effort: the model does not advertise reasoning, but its "
            f"chat template needs a level; using {effort!r}"
        )
        return effort

    preferred_level = (preferred or "").strip().lower()
    efforts = _advertised_efforts(resolved_model)
    if not efforts:
        return _resolve_unadvertised_effort(resolved_model.id, preferred)

    normalized = {e.strip().lower(): e.strip() for e in efforts}
    if preferred_level in normalized:
        logger.log(f"reasoning effort: {normalized[preferred_level]!r} (advertised)")
        return normalized[preferred_level]

    # The preference is not accepted. Fall back to the model's strongest
    # advertised effort (the last one the proxy lists), skipping the ``none``
    # sentinel so the fallback always enables reasoning.
    for effort in reversed(efforts):
        key = effort.strip().lower()
        if key == "none":
            continue
        logger.log(
            f"reasoning effort: configured {preferred!r} not advertised "
            f"({efforts}); falling back to {normalized[key]!r} (the strongest "
            "advertised effort)"
        )
        return normalized[key]

    logger.log("reasoning effort: none (nothing usable advertised)")
    return None


def _resolve_unadvertised_effort(model_id: str, preferred: str | None) -> str | None:
    """Resolve the effort when the proxy advertises no list to check against.

    The configured preference is *verified* by probing the model instead of sent
    blind (see :func:`probe_reasoning_efforts`): a proxy that never told us what
    it accepts is exactly the proxy that would reject it and fail every
    completion. ``none`` / ``off`` are sent as-is -- they disable reasoning
    rather than ask for a level -- and when nothing could be verified no effort
    is sent at all, so the model runs with its own default reasoning.
    """
    preferred_level = (preferred or "").strip().lower()
    if not preferred_level:
        logger.log("reasoning effort: none (nothing configured)")
        return None
    if preferred_level in ("none", "off"):
        logger.log(f"reasoning effort: {preferred!r} (disables reasoning, no probe)")
        return (preferred or "").strip()

    # Weakest -> strongest, so the configured preference is verified first and
    # the fallback prefers a level close to what the operator asked for.
    candidates = [preferred_level] + [
        known
        for known in _KNOWN_EFFORTS
        if known not in ("none", preferred_level) and known != preferred_level
    ]
    effort, supported = probe_reasoning_efforts(model_id, candidates)
    if effort is not None:
        if effort != (preferred or "").strip():
            logger.log(
                f"reasoning effort: configured {preferred!r} is not supported by "
                f"this model; using {effort!r} (a level the proxy accepted)"
            )
        return effort

    if supported:
        # The proxy rejected the candidates but told us which levels it accepts;
        # prefer the strongest usable one it named.
        for level in reversed(supported):
            if level in ("none", "off"):
                continue
            logger.log(
                f"reasoning effort: none of the probed efforts were accepted; "
                f"using {level!r} (the strongest level the proxy reports)"
            )
            return level

    logger.log(
        f"reasoning effort: none -- {preferred!r} could not be verified as "
        "supported, so no effort is sent and the model's own default is used"
    )
    return None
