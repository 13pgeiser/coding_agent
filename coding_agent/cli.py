"""Command-line entry point for the agent.

Holds the (hardcoded) default task so that the package console script,
``python -m coding_agent``, and the repo's ``main.py`` all share one definition.
"""

import os

from . import run_agent

# The task is hardcoded here (there is no CLI argument). Edit this variable to
# change what the agent does.
DEFAULT_PROMPT = """Increase the test coverage.
If you need a dependency (like pytest) put it in requirements-dev.txt.
Verify if test_tool.py can be integrated in the whole test suite too.
Find a good location for the test code (test folder inside coding_agent
package?).
Update AGENTS.md and commit when you're done.
"""


def main() -> None:
    prompt = DEFAULT_PROMPT + f"\nThe working directory is {os.getcwd()}\n"
    prompt += "\nRead AGENTS.md if it exists."
    run_agent(prompt)


if __name__ == "__main__":
    main()
