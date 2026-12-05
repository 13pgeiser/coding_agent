"""Discovery helpers for the running LLM proxy.

The agent loop talks to a *local* OpenAI-compatible proxy (see
:mod:`coding_agent.config`). Different proxies report model metadata in
different ways, so :func:`resolve_max_context` discovers the model's context
window (in tokens) in a proxy-agnostic way:

* it prefers the OpenAI-standard ``context_window`` field,
* falls back to the common ``max_model_len`` field,
* then falls back to llama.cpp's ``meta.n_ctx`` (e.g. ``n_ctx=262144``).

The value is read off the configured model (:data:`coding_agent.config.MODEL`,
or ``model`` when given) when the proxy exposes it, otherwise off the first
exposed model -- so the context window can be discovered without having to set
``config.py:MODEL`` exactly.

The model name itself can be discovered too: :func:`resolve_model` returns the
configured model when the proxy exposes it, or the first exposed model when
``config.py:MODEL`` is ``None`` (auto-discovery).
"""

from . import logger
from .config import MODEL, client

__all__ = [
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


def _context_window_for(model) -> int:
    """Return the context window (in tokens) reported for a single model."""
    # OpenAI-standard field (some proxies / newer API versions expose it).
    context_window = getattr(model, "context_window", None)
    if context_window is not None:
        return int(context_window)

    # ``max_model_len`` is the field vLLM-style proxies use for the same thing.
    max_model_len = getattr(model, "max_model_len", None)
    if max_model_len is not None:
        return int(max_model_len)

    # llama.cpp proxies surface the window under ``meta.n_ctx``. ``meta`` is a
    # plain dict when parsed from JSON, but guard for object-like access too.
    meta = getattr(model, "meta", None)
    if meta is not None:
        n_ctx = (
            meta.get("n_ctx")
            if isinstance(meta, dict)
            else getattr(meta, "n_ctx", None)
        )
        if n_ctx is not None:
            return int(n_ctx)

    raise RuntimeError(
        f"proxy model {model.id!r} exposes neither 'context_window', "
        f"'max_model_len' nor 'meta.n_ctx'"
    )


def resolve_max_context(model: str | None = None) -> int:
    """Discover the model's context window (in tokens) from the proxy.

    Prefers the OpenAI-standard ``context_window`` field, then ``max_model_len``,
    then falls back to llama.cpp's ``meta.n_ctx``. Reads the value off the configured model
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


def _reasoning_supported(model) -> bool:
    """Return whether ``model`` exposes reasoning support.

    Proxies vary in how they advertise reasoning-capable models, so this is
    deliberately loose: it accepts a top-level ``supports_reasoning`` boolean
    (as an attribute, or a ``meta`` dict key), an advertised effort list (see
    :func:`_advertised_efforts` -- the list *is* the advertisement, so a model
    that enumerates its accepted levels supports reasoning even when the proxy
    does not set an explicit boolean), and otherwise defers to ``False`` --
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

    return False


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
    ``model_extra`` when it is not part of the SDK's own schema. Returns the
    list of accepted effort names as reported, else ``None``.
    """
    extra = getattr(model, "model_extra", None) or {}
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


def resolve_reasoning_effort(
    model: str | None = None, preferred: str | None = None
) -> str | None:
    """Return the reasoning effort to send, or ``None`` when none should be sent.

    Returns ``None`` when the model does not support reasoning at all (see
    :func:`supports_reasoning`). Otherwise the configured ``preferred`` effort
    (``config.py:REASONING_EFFORT``) is used -- and, when the proxy enumerates
    the efforts it accepts (e.g. ``capabilities.reasoning_efforts``), it must
    be one of them: a model whose template rejects a level (e.g. one that only
    accepts ``xhigh/high/low/off``) would fail every completion, so a
    non-accepted preference falls back to the model's *strongest* advertised
    effort (the last entry the proxy lists, skipping the ``none`` sentinel).
    When the proxy advertises no list at all, the preference is passed through
    unchanged -- there is nothing to check it against.
    """
    target = model if model is not None else MODEL
    resolved_model = _select_model(_list_models(), target)

    if not _reasoning_supported(resolved_model):
        logger.log("reasoning effort: none (model does not support reasoning)")
        return None

    efforts = _advertised_efforts(resolved_model)
    if not efforts:
        logger.log(f"reasoning effort: {preferred!r} (no advertised list to check)")
        return preferred

    normalized = {e.strip().lower(): e.strip() for e in efforts}
    candidate = (preferred or "").strip().lower()
    if candidate in normalized:
        logger.log(f"reasoning effort: {normalized[candidate]!r} (advertised)")
        return normalized[candidate]

    # The preference is not accepted. Fall back to the model's strongest
    # advertised effort (the last one the proxy lists), skipping the ``none``
    # sentinel so the fallback always enables reasoning.
    for effort in reversed(efforts):
        key = effort.strip().lower()
        if key == "none":
            continue
        logger.log(
            f"reasoning effort: configured {preferred!r} not advertised "
            f"({efforts}); falling back to {normalized[key]!r}"
        )
        return normalized[key]

    logger.log("reasoning effort: none (nothing usable advertised)")
    return None
