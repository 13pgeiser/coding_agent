"""Repo entry point for the local LLM-driven coding agent.

All the logic lives in the ``coding_agent`` package; this module is a thin shim
that runs the agent on the default task.
"""

from coding_agent.cli import main

if __name__ == "__main__":
    main()
