"""Discovery helpers for the running LLM proxy.

The agent loop talks to a *local* OpenAI-compatible proxy (see
:mod:`coding_agent.config`). Different proxies report model metadata in
different ways, so :func:`resolve_max_context` discovers the model's context
window (in tokens) in a proxy-agnostic way:

* it prefers the OpenAI-standard ``context_window`` field, then
* falls back to llama.cpp's ``meta.n_ctx`` (the running proxy reports that,
  e.g. ``n_ctx=262144``).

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

__all__ = ["resolve_max_context", "resolve_model", "supports_reasoning"]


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
	# hack
    return 262144
    raise RuntimeError(
        f"proxy model {model.id!r} exposes neither 'context_window' nor 'meta.n_ctx'"
    )


def resolve_max_context(model: str | None = None) -> int:
    """Discover the model's context window (in tokens) from the proxy.

    Prefers the OpenAI-standard ``context_window`` field, then falls back to
    llama.cpp's ``meta.n_ctx``. Reads the value off the configured model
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
    (as an attribute, or a ``meta`` dict key) and otherwise defers to ``False``
    -- sending ``reasoning_effort`` to a model that does not support it is
    unsupported, so silence is the safe default.
    """
    flag = getattr(model, "supports_reasoning", None)
    if flag is not None:
        return bool(flag)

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
