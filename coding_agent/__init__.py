"""coding_agent: a small, hand-rolled OpenAI tool-calling coding agent.

Public API::

    from coding_agent import run_agent, TOOLS, execute_tool
"""

# Order matters: ``.agent`` defines ``run_agent`` in the package namespace before
# ``.cli`` (which imports it) is loaded.
from .agent import SYSTEM_PROMPT, run_agent
from .cli import DEFAULT_PROMPT, main
from .config import MODEL, client
from .tools import TOOL_FUNCTIONS, execute_tool, TOOLS

__all__ = [
    "run_agent",
    "SYSTEM_PROMPT",
    "main",
    "DEFAULT_PROMPT",
    "TOOLS",
    "TOOL_FUNCTIONS",
    "execute_tool",
    "MODEL",
    "client",
]

__version__ = "0.1.0"
