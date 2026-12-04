"""Command-line entry point for the agent.

Holds the (hardcoded) default task so that the package console script,
``python -m coding_agent``, and the repo's ``main.py`` all share one definition.
"""

import os

from . import run_agent

# The task is hardcoded here (there is no CLI argument). Edit this variable to
# change what the agent does.
DEFAULT_PROMPT = """
Set reasoning to medium for the models supporting it.
Display reasoning live in the console when the model is thinking.
Display the output of the tool calls (you can cap the maximum number of
lines to display, in the config.py, with a starting value of 50.
Increase the maximum number of steps to 500.
Update AGENTS.md.
When you're done, please commit you're changes.
"""


def main() -> None:
    prompt = DEFAULT_PROMPT + f"\nThe working directory is {os.getcwd()}\n"
    prompt += "\nRead AGENTS.md if it exists."
    run_agent(prompt)


if __name__ == "__main__":
    main()
