"""Command-line entry point for the agent.

Holds the (optional) default task so that the package console script,
``python -m coding_agent``, and the repo's ``main.py`` all share one
definition. When ``DEFAULT_PROMPT`` is ``None``, the prompt is read
interactively from the terminal at startup.
"""

import os
import sys

from . import logger, run_agent

# ``None`` (the default) means the prompt is read interactively at startup (see
# ``resolve_prompt``); a non-empty string is used verbatim as the hardcoded task.
DEFAULT_PROMPT = """
In the previous step, you've integrate nuitka to compile a single binary.
Well done!

Could you have a look to this specific warning during the make release:

Nuitka: Starting Python compilation with:
Nuitka:   Version '4.4.1' on Python 3.13 (flavor 'Debian Python') commercial grade 'not installed'.
Nuitka-Plugins:WARNING: anti-bloat: Undesirable import of 'pytest' in 'sniffio._tests.test_sniffio' (at
Nuitka-Plugins:WARNING: '~/pgeiser/ai/coding_agent/venv/lib/python3.13/site-packages/sniffio/_tests/test_sniffio.py:4') encountered. It may slow down compilation.
Nuitka-Plugins:WARNING:     Complex topic! More information can be found at https://nuitka.net/info/unwanted-module.html

Please fix. You may have to put DEFAULT_PROMPT back to None to make
all the tests pass. Update AGENTS.md if needed and commit when you're
done.
"""

_PROMPT_HEADER = (
    "Type the prompt (one or more lines); press Enter on an empty line "
    "to submit it, or press Ctrl-D at an empty prompt."
)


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
    print(_PROMPT_HEADER)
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
    """Return the task prompt: the hardcoded default, or interactive input."""
    if DEFAULT_PROMPT is None:
        return read_interactive_prompt()
    return DEFAULT_PROMPT


def is_binary() -> bool:
    """Whether this is running from the compiled binary (``make release``).

    Nuitka compiles the entry point (``main.py``) into a standalone executable and
    runs that compiled module for every invocation -- including ``-c`` and script
    arguments, which the binary then has to interpret itself rather than hand back
    to the agent (see ``main.py``). ``cli.is_binary()`` is the flag for that: it is
    false here, because ``coding_agent.cli`` is only ever *imported*, and the entry
    module of a Nuitka build is not this one. Everything else -- the loop, the
    tools, the logging, the session resume -- is the same code either way.
    """
    return __name__ == "__main__"


def main() -> None:
    # Make sure any exception that escapes the whole run (a crash the loop
    # cannot catch) is appended to the log with its full traceback before the
    # interpreter exits.
    logger.install_excepthook()
    logger.setup_logging()
    logger.log(f"session starting (cwd={os.getcwd()})")

    prompt = resolve_prompt()
    prompt += f"\nThe working directory is {os.getcwd()}\n"
    prompt += "\nRead AGENTS.md if it exists."
    logger.log(f"Prompt:\n{prompt}")

    try:
        run_agent(prompt)
    except KeyboardInterrupt:
        logger.log("session aborted by the user (KeyboardInterrupt)")
        raise
    logger.log("session finished")


if __name__ == "__main__":
    main()
