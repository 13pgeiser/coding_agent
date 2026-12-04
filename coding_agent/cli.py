"""Command-line entry point for the agent.

Holds the (hardcoded) default task so that the package console script,
``python -m coding_agent``, and the repo's ``main.py`` all share one definition.
"""

import os

from . import run_agent

# The task is hardcoded here (there is no CLI argument). Edit this variable to
# change what the agent does.
DEFAULT_PROMPT = """
Discover context window size from the proxy.
resolve_max_context prefers the OpenAI-standard context_window field,
then falls back to llama.cpp's meta.n_ctx
(the running proxy reports that, e.g. n_ctx=262144),
read off the configured model or the first exposed model to avoid
having to set it in config.py:MODEL.
When you're done. Commit you're changes.
"""


def main() -> None:
    prompt = DEFAULT_PROMPT + f"\nThe working directory is {os.getcwd()}\n"
    prompt += "\nRead AGENTS.md if it exists."
    run_agent(prompt)


if __name__ == "__main__":
    main()
