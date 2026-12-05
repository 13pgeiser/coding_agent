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
Compaction produces an orphaned `tool` message →
	next request is rejected; deterministic crash loop

`compaction.py` — `_trim_turns` (lines 101–105) and `summarize_old_turns`
(lines 129–141) both protect `tail = messages[-1:]`. But compaction runs at
the **start of a step** (`agent.py:_maybe_compact`), and at that point the
conversation *always ends on the previous step's last tool result*. So the
protected "tail" is a `tool` message whose answering assistant turn is among
the dropped messages:

```
$ _trim_turns([system, task, a1(tc), t1, a2(tc), t2], budget=10)
-> roles: ['system', 'tool']          # orphaned tool result
$ summarize shape:
-> roles: ['system', 'user', 'tool']  # summary + orphaned tool result
```

OpenAI-compatible APIs reject a `tool` message that does not respond to a
preceding assistant `tool_calls` message, so the step after compaction raises
`APIError`, `run_agent` re-raises, and the run dies. Worse, it is a
**deterministic crash loop**: compaction mutates `messages` in place *after*
the last checkpoint write, so `session.json` still holds the pre-compaction
state; the exception path never clears it; every future resume replays the
same state, re-compacts, and hits the same rejection — forever, once the
budget is exceeded.

Additionally, `summarize_old_turns` silently **drops the original user task**
(turn index 1 is in `old`, `head` is only the system prompt), so the task
text survives only via the model-written summary.

*Fix.* Compaction must protect a **replay-valid suffix**, not "the last
message": walk back from the end while messages are `tool` results and include
their answering assistant turn in the protected tail (the same invariant the
session-resume logic in `agent.py` already enforces). Also always keep the
user task message (index 1) out of `old`/the trimmable middle — it is cheap
and it is the thing the summary is supposed to preserve. Add a regression test
that compacts a conversation whose last message is a tool result and asserts
every `tool` message in the result has a matching preceding assistant call.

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
