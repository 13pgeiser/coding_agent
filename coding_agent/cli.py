"""Command-line entry point for the agent.

Holds the (hardcoded) default task so that the package console script,
``python -m coding_agent``, and the repo's ``main.py`` all share one definition.
"""
import os
from . import run_agent

# The task is hardcoded here (there is no CLI argument). Edit this variable to
# change what the agent does.
DEFAULT_PROMPT = (
	"""Integrate ruff (I've added a pyproject.toml config).
	Put ruff depeendencies in a separate requirement file
	(like requirements-dev.txt) to make it clear it's not
	required to run the tool.
	Fix all warnings and commit when you're done."""
)


def main() -> None:
    prompt = DEFAULT_PROMPT + "\nThe working directory is %s\n" % os.getcwd()
    run_agent(prompt)


if __name__ == "__main__":
    main()
