"""Command-line entry point for the agent.

Holds the (hardcoded) default task so that the package console script,
``python -m coding_agent``, and the repo's ``main.py`` all share one definition.
"""

from . import run_agent

# The task is hardcoded here (there is no CLI argument). Edit this variable to
# change what the agent does.
DEFAULT_PROMPT = (
    "Move the python code in a package (coding_agent) and reorganize the code to "
    "make it more maintainable. Commit when you've finished."
)


def main() -> None:
    run_agent(DEFAULT_PROMPT)


if __name__ == "__main__":
    main()
