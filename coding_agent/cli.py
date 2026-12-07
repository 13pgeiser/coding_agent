"""Command-line entry point for the agent.

Holds the (optional) default task so that the package console script,
``python -m coding_agent``, and the repo's ``main.py`` all share one
definition. When ``DEFAULT_PROMPT`` is ``None``, the prompt is read
interactively from the terminal at startup.
"""

import os
import sys

from . import logger, run_agent
from .prompts import PROMPT_HEADER

# ``None`` (the default) means the prompt is read interactively at startup (see
# ``resolve_prompt``); a non-empty string is used verbatim as the hardcoded task.
DEFAULT_PROMPT = None


def read_interactive_prompt() -> str:
    """Read a prompt interactively from stdin.

    Lines are entered one per line (``input()``) until the user presses
    Enter on an empty line, or stdin reaches EOF (Ctrl-D / piped input
    running out). The non-empty lines are joined with newlines, so a
    multi-line prompt is just several lines typed in a row. This needs no
    new dependency: plain line-oriented stdin cannot distinguish Ctrl-J or
    Shift-Enter from Enter anyway, so a terminal-aware readline library
    (e.g. prompt_toolkit) buys nothing here.
    """
    print(PROMPT_HEADER)
    lines: list[str] = []
    while True:
        try:
            line = input("> " if lines else "Prompt> ")
        except EOFError:
            break
        if not line.strip():
            break
        lines.append(line)
    prompt = "\n".join(lines).strip()
    if not prompt:
        print("No prompt provided; exiting.", file=sys.stderr)
        raise SystemExit(1)
    return prompt


def resolve_prompt() -> str:
    """Return the full task prompt for this run.

    The prompt itself is either the interactive input (the ``DEFAULT_PROMPT
    is None`` case) or the hardcoded default; the run context (the working
    directory and the AGENTS.md pointer) is then appended in *both* cases,
    so the model sees the same framing however the prompt was entered.
    """
    prompt = read_interactive_prompt() if DEFAULT_PROMPT is None else DEFAULT_PROMPT
    prompt += f"\nThe working directory is {os.getcwd()}\n"
    prompt += "\nRead AGENTS.md if it exists."
    return prompt


def is_binary() -> bool:
    """Whether this is running from the compiled binary (``make release``).

    Nuitka compiles the entry point (``main.py``) into a standalone executable and
    runs that compiled module for every invocation -- including ``-c`` and script
    arguments, which the binary then has to interpret itself rather than hand back
    to the agent (see ``main.py``).

    The flag has to be one that is *true* in the compiled entry point and false
    everywhere else. ``__name__ == "__main__"`` is not: this module is imported
    under its own name, so the entry point is ``__main__`` and never this module,
    and the check was false in the binary too -- which made ``main.py`` hand every
    ``coding-agent -c ...`` / ``coding-agent script.py`` back to the agent instead
    of interpreting it. What does work is ``sys.argv[0]``: Nuitka passes the
    executable's own path there, so the compiled binary sees ``.../coding-agent``
    while ``python main.py``, ``python -m coding_agent`` and the console script
    see something else entirely (``main.py``, the ``coding_agent`` package, the
    ``coding-agent`` script of the venv's ``bin``). ``main.py``'s interpreter shim
    only reads this flag, so a false positive here would merely mean the agent ran
    instead of a snippet -- it cannot be a security question (the code run is what
    the operator typed or passed as a file, exactly as ``python -c`` does).
    """
    return os.path.basename(sys.argv[0] or "") == _BIN_NAME


# The name the release build gives the executable (``Makefile:BIN_NAME``).
_BIN_NAME = "coding-agent"


def main() -> None:
    # Make sure any exception that escapes the whole run (a crash the loop
    # cannot catch) is appended to the log with its full traceback before the
    # interpreter exits.
    logger.install_excepthook()
    logger.setup_logging()
    logger.log(f"session starting (cwd={os.getcwd()})")

    prompt = resolve_prompt()
    logger.log(f"Prompt:\n{prompt}")

    try:
        run_agent(prompt)
    except KeyboardInterrupt:
        logger.log("session aborted by the user (KeyboardInterrupt)")
        raise
    logger.log("session finished")


if __name__ == "__main__":
    main()
