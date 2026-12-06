"""coding_agent: a small, hand-rolled OpenAI tool-calling coding agent.

Public API::

    from coding_agent import run_agent, TOOLS, execute_tool
"""

# Order matters: ``.agent`` defines ``run_agent`` in the package namespace before
# ``.cli`` (which imports it) is loaded.
from .agent import SYSTEM_PROMPT, StepBudget, StreamTimeoutError, run_agent
from .cli import DEFAULT_PROMPT, main
from .config import (
    BASE_URL,
    COMPACT_MARGIN,
    HANDOVER_FILE,
    MAX_CONTEXT,
    MAX_RETRIES,
    MAX_STEPS,
    MODEL,
    OUTPUT_MARGIN,
    REASONING_EFFORT,
    SESSION_FILE,
    SHELL_TIMEOUT,
    STEP_WARN_FRACTION,
    STREAM_TIMEOUT,
    TIMEOUT,
    TOOL_OUTPUT_MAX_LINES,
    client,
)
from .proxy import (
    is_unsupported_effort,
    probe_reasoning_efforts,
    resolve_max_context,
    resolve_model,
    resolve_reasoning_effort,
    supports_reasoning,
)
from .session import (
    NoSession,
    ResumeState,
    clear_session,
    load_session,
    replay_messages,
    resume_state,
    save_session,
)
from .tokenizer import count_tokens, tokens_in_messages
from .tools import TOOL_FUNCTIONS, TOOLS, execute_tool

__all__ = [
    "BASE_URL",
    "COMPACT_MARGIN",
    "DEFAULT_PROMPT",
    "HANDOVER_FILE",
    "MAX_CONTEXT",
    "MAX_RETRIES",
    "MAX_STEPS",
    "MODEL",
    "OUTPUT_MARGIN",
    "REASONING_EFFORT",
    "SESSION_FILE",
    "SHELL_TIMEOUT",
    "STEP_WARN_FRACTION",
    "STREAM_TIMEOUT",
    "SYSTEM_PROMPT",
    "TIMEOUT",
    "TOOLS",
    "TOOL_FUNCTIONS",
    "TOOL_OUTPUT_MAX_LINES",
    "NoSession",
    "ResumeState",
    "StepBudget",
    "StreamTimeoutError",
    "clear_session",
    "client",
    "count_tokens",
    "execute_tool",
    "is_unsupported_effort",
    "load_session",
    "main",
    "probe_reasoning_efforts",
    "replay_messages",
    "resolve_max_context",
    "resolve_model",
    "resolve_reasoning_effort",
    "resume_state",
    "run_agent",
    "save_session",
    "supports_reasoning",
    "tokens_in_messages",
]

__version__ = "0.1.0"
