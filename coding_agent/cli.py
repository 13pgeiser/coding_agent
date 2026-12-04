"""Command-line entry point for the agent.

Holds the (hardcoded) default task so that the package console script,
``python -m coding_agent``, and the repo's ``main.py`` all share one definition.
"""

import os

from . import run_agent

# The task is hardcoded here (there is no CLI argument). Edit this variable to
# change what the agent does.
DEFAULT_PROMPT = """
Could you put the context information within the box? Like this for example

╭─ Step 1 · list_dir output ──────────────────────────────────────────╮
│ dir: .git                                                           │
│ file: .gitignore                                                    │
│ dir: .pytest_cache                                                  │
│ dir: .ruff_cache                                                    │
│ file: AGENTS.md                                                     │
│ file: Makefile                                                      │
│ dir: __pycache__                                                    │
│ dir: coding_agent                                                   │
│ file: main.py                                                       │
│ file: pyproject.toml                                                │
│ file: requirements-dev.txt                                          │
│ file: requirements.txt                                              │
│ dir: tests                                                          │
│ dir: venv                                                           │
╰─ Step 1 Context: 6,040 / 262,144 tokens (2.3%)──────────────────────╯


Commit your changes when you're done.
"""


def main() -> None:
    prompt = DEFAULT_PROMPT + f"\nThe working directory is {os.getcwd()}\n"
    prompt += "\nRead AGENTS.md if it exists."
    run_agent(prompt)


if __name__ == "__main__":
    main()
