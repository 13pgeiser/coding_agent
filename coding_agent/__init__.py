"""A tiny, local LLM-driven coding agent.

A hand-rolled OpenAI tool-calling loop that talks to a local model server.
"""

from coding_agent.agent import run_agent

__all__ = ["run_agent"]
