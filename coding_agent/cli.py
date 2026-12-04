"""Command-line entry point for the agent.

Holds the (hardcoded) default task so that the package console script,
``python -m coding_agent``, and the repo's ``main.py`` all share one definition.
"""

import os

from . import run_agent

# The task is hardcoded here (there is no CLI argument). Edit this variable to
# change what the agent does.
DEFAULT_PROMPT = """
Robustness: can you verify that the output of the tools (all of them)
will fit in the COMPACT_MARGIN? If not, a clear error message is
certainly the best thing to do. Maybe it's better to have an
OUTPUT_MARGIN separately for that (instead of re-using COMPACT_MARGIN).
I let you decice what's best.
Moreover, please add precise display of the current conext size vs
max context size for each step. If it's possible, retrieve it from
the API, it will be more precise than counting ourselves.
Update AGENTS.md and commit you're changes when you're done.
"""


def main() -> None:
    prompt = DEFAULT_PROMPT + f"\nThe working directory is {os.getcwd()}\n"
    prompt += "\nRead AGENTS.md if it exists."
    run_agent(prompt)


if __name__ == "__main__":
    main()
