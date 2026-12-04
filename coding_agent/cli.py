"""Command-line entry point for the agent.

Holds the (hardcoded) default task so that the package console script,
``python -m coding_agent``, and the repo's ``main.py`` all share one definition.
"""

import os

from . import run_agent

# The task is hardcoded here (there is no CLI argument). Edit this variable to
# change what the agent does.
DEFAULT_PROMPT = """Integrate TY code check checker.
Put in requirements-dev.txt.
Fix all the warnings.
Improve the makefile so that it installs all the requirements only
when the venv does not exists.
commit when you're done."""


def main() -> None:
    prompt = DEFAULT_PROMPT + f"\nThe working directory is {os.getcwd()}\n"
    run_agent(prompt)


if __name__ == "__main__":
    main()
