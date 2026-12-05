"""Command-line entry point for the agent.

Holds the (optional) default task so that the package console script,
``python -m coding_agent``, and the repo's ``main.py`` all share one
definition. When ``DEFAULT_PROMPT`` is ``None``, the prompt is read
interactively from the terminal at startup.
"""

import os
import sys

from . import logger, run_agent

# ``None`` (the default) means the user types the prompt interactively at
# startup; a non-None string is used verbatim as the hardcoded task.
DEFAULT_PROMPT = """
Malformed or truncated tool-call JSON crashes the whole run

`agent.py:394` — `func_args = json.loads(tool_call["function"]["arguments"] or "{}")`
sits outside any per-call guard. Models do emit malformed JSON, and
`finish_reason == "length"` (truncation mid-arguments) is captured at
`agent.py:838` but never inspected. Either way `JSONDecodeError` escapes the
tool loop and is caught only by the top-level `except Exception` in
`run_agent` — aborting a run that could have recovered by simply telling the
model "your arguments were not valid JSON; try again" through the normal tool
result channel.

*Fix.* Wrap the parse in `try/except json.JSONDecodeError`, return
`Error executing {name}: arguments were not valid JSON: ...` as that call's
tool result, and log it. Also special-case `finish_reason == "length"` with a
clear "response was truncated" message.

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
