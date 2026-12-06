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
Compaction does not work at all... 2 examples:

╰─ Step 285 Context: 181,714 / 196,608 tokens (92.4%) ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
Compaction warning: summary looks truncated
 Stopped: The conversation still exceeds the compaction budget after compaction (164,031 / 163,840 tokens); the protected recent turn(s) are too large to drop, so it cannot be compacted 
                                                                        to fit within the proxy's context window.       
                                                                        
                                                                        
                                                                        │ STDERR:                                                                                                                                                                               │
╰─ Step 341 Context: 185,604 / 196,608 tokens (94.4%) ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
Compaction warning: CompactionError: compaction could not reduce the conversation (summarize: CompactionError: summary looks truncated; trim: CompactionError: compaction orphaned a tool
result: the kept turns would be rejected by the proxy)
Stopped: The conversation still exceeds the compaction budget after compaction (163,965 / 163,840 tokens); the protected recent turn(s) are too large to drop, so it cannot be compacted 
                                                                        to fit within the proxy's context window.          

---

Please fix. Maybe analyse deeply what are the solutions and improve
the current compaction algorithm which does not work at all.

You may have to put DEFAULT_PROMPT back to None to make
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
