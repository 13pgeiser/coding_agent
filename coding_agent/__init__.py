"""coding_agent: a small, hand-rolled OpenAI tool-calling coding agent.

Public API::

    from coding_agent import run_agent, TOOLS, execute_tool
"""

# Order matters: ``.agent`` defines ``run_agent`` in the package namespace before
# ``.cli`` (which imports it) is loaded.
from .agent import SYSTEM_PROMPT, run_agent
from .cli import DEFAULT_PROMPT, main
from .config import MODEL, client
from .proxy import resolve_max_context
from .tools import TOOL_FUNCTIONS, TOOLS, execute_tool

__all__ = [
    "DEFAULT_PROMPT",
    "MODEL",
    "SYSTEM_PROMPT",
    "TOOLS",
    "TOOL_FUNCTIONS",
    "client",
    "execute_tool",
    "main",
    "resolve_max_context",
    "run_agent",
]

__version__ = "0.1.0"
