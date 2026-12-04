"""Command-line entry point for the agent.

Holds the (hardcoded) default task so that the package console script,
``python -m coding_agent``, and the repo's ``main.py`` all share one definition.
"""

import os

from . import run_agent

# The task is hardcoded here (there is no CLI argument). Edit this variable to
# change what the agent does.
DEFAULT_PROMPT = """
Implement precise token counting (you may use a dependency if needed).
And add support for compaction with a token margin (32768, configurable).
Evaluate the possibilities available for compaction and select the one
that will have the highest success continuing the task correctly after
the compaction process did take place.
Update AGENTS.md and commit you're changes when you're done.

Important, the process is currently running in coding_agent. Do not kill
yourself.
"""


def main() -> None:
    prompt = DEFAULT_PROMPT + f"\nThe working directory is {os.getcwd()}\n"
    prompt += "\nRead AGENTS.md if it exists."
    run_agent(prompt)


if __name__ == "__main__":
    main()
