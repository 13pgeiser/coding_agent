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
Compaction has suffered of multiple flaws. Please fix the issue describe
below and make sure review the state of the compaction mechanism deeply,
especially on the robustness side, after having done the changes.

---

 A proxy failure *during compaction* aborts the whole run — the trim fallback is bypassed

`agent.py:_maybe_compact` wraps `compact_conversation` in `try/except RuntimeError`
(`agent.py:780`) and documents that "a failed compaction is non-fatal: warn the
model rather than abort". But only `RuntimeError` is caught, and the
**`summarize`** strategy makes a live proxy call that raises anything else:

- `compaction.py:_summarize_with_model` calls `config.client.chat.completions.create`
  — a transient `APIConnectionError` / `APIStatusError` (proxy 500, connection
  reset) propagates straight out of `_maybe_compact` into `run_agent`'s
  `except Exception` and **kills the run**, even though the deterministic `trim`
  strategy (which needs no proxy) would have succeeded.
- `compaction.py:218` does `response.choices[0]` — an empty-`choices` response
  raises `IndexError`, which likewise escapes.

Verified: with `supports_reasoning=True` (so `summarize` scores 90 and is
chosen) and the summarization call failing with an `APIStatusError`, the
exception escapes `_maybe_compact`; with an empty-`choices` response an
`IndexError` escapes. In both cases `trim` is never attempted and the session
ends in a crash — exactly the scenario the fallback exists for ("compaction
never fails just because the proxy ... misbehaves").

**Fix:** treat *any* exception from the summarize path as "strategy failed,
score 0" (catch `Exception` inside `summarize_old_turns` /
`_summarize_with_model` and re-raise as `RuntimeError`), and have
`_maybe_compact` catch `Exception` when falling back from summarize to trim.

---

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
