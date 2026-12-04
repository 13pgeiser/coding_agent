"""Command-line entry point for the agent.

Holds the (hardcoded) default task so that the package console script,
``python -m coding_agent``, and the repo's ``main.py`` all share one definition.
"""

import os

from . import run_agent

# The task is hardcoded here (there is no CLI argument). Edit this variable to
# change what the agent does.
DEFAULT_PROMPT = """
Integrate Rich library to have a cleaner and more colorful output.
Separate the steps, make the command output and the reasoning output
obvious in the console.
Update AGENTS.md and commit you're changes when you're done.
"""


def main() -> None:
    prompt = DEFAULT_PROMPT + f"\nThe working directory is {os.getcwd()}\n"
    prompt += "\nRead AGENTS.md if it exists."
    run_agent(prompt)


if __name__ == "__main__":
    main()
