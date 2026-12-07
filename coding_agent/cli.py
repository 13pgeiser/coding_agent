"""Command-line entry point for the agent.

Holds the (optional) default task so that the package console script,
``python -m coding_agent``, and the repo's ``main.py`` all share one
definition. When ``DEFAULT_PROMPT`` is ``None``, the prompt is read
interactively from the terminal at startup -- and the interactive prompt
understands the commands ``/exit`` (quit), ``/compact`` (force compaction
of the resumed conversation) and ``/resume`` (play ``session.json``), see
:func:`parse_command` and :func:`read_interactive_command`.
"""

import os
import sys

from . import config, logger, run_agent, session
from .prompts import COMMAND_HELP, PROMPT_HEADER

# ``None`` (the default) means the prompt is read interactively at startup (see
# ``resolve_prompt``); a non-empty string is used verbatim as the hardcoded task.
DEFAULT_PROMPT = """
Typing just one line in the interactive prompt leads to:
> No prompt provided; exiting.

The bug has been introduced in your last changes. Please fix.
You will have to put DEFAULT_PROMPT back to None to pass the tests.

Here is an run to illustrate the problem:
phoenix@ai350:~/pgeiser/ai/coding_agent$ make run
./venv/bin/python main.py
Type the prompt (one or more lines); press Enter on an empty line to submit it, or press Ctrl-D at an empty prompt.
Commands: /exit quits, /compact forces compaction, /resume replays session.json.
Prompt> test
Prompt> 
No prompt provided; exiting.
make: *** [Makefile:37: run] Error 1
phoenix@ai350:~/pgeiser/ai/coding_agent$

"""


def parse_command(line: str) -> str | None:
    """Return the command ``line`` types, or ``None`` when it is prompt text.

    Only a line whose first word is ``/exit``, ``/compact`` or ``/resume`` is a
    command (the word may carry arguments, which are ignored -- none of the three
    takes any); anything else is prompt text and is handled by the caller. The
    commands are typed *instead of* a prompt, before the first line (see
    :func:`read_interactive_command`):

    * ``/exit`` -- quit without running anything (exit code 0);
    * ``/compact`` -- run the agent on the resumed conversation with a *forced*
      compaction of its first step (``run_agent(..., force_compact=True)``), so
      the older turns are compressed even while the payload still fits the
      context budget;
    * ``/resume`` -- run the agent on ``session.json`` (the default behaviour:
      ``run_agent`` replays the checkpoint and continues where the interrupted
      run stopped).
    """
    word = line.strip().split(maxsplit=1)[0].lower() if line.strip() else ""
    if word in ("/exit", "/compact", "/resume"):
        return word
    return None


def read_interactive_command() -> str | None:
    """Read one command line at the ``Prompt>`` prompt, or ``None`` for a prompt.

    Prints the prompt header, then reads a single line: one of the commands
    (:func:`parse_command`) is returned as-is; any other line (or EOF / Ctrl-D
    on an empty line, meaning "no command") is ``None``, i.e. the operator is
    typing a prompt. The command line is consumed by the command, not folded
    into the prompt text below it.
    """
    print(PROMPT_HEADER)
    print(COMMAND_HELP)
    try:
        line = input("Prompt> ")
    except EOFError:
        return None
    return parse_command(line)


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


def _report_resume(session_file: str) -> None:
    """Print what ``session_file`` holds, for the ``/resume`` command."""
    try:
        saved_task, step, turns = session.checkpoint_state(session_file, "")
    except session.NoSession as e:
        print(f"No session to resume from: {e}")
        return
    print(
        f"Resuming {session_file}: replaying {turns} saved turn(s); "
        f"continuing at step {step + 1}."
    )
    if saved_task:
        print(f"The saved conversation is about: {saved_task[:200]}")


def _resume_possible(session_file: str) -> bool:
    """Whether ``/resume`` has a conversation to play right now.

    A read-only look at the checkpoint file (no quarantine, no run): ``False``
    when there is no session file or it cannot be read as a session state, so
    the command can say what is missing instead of running an empty task.
    """
    try:
        session.checkpoint_state(session_file, "")
    except session.NoSession:
        return False
    return True


def _run(command: str, prompt: str | None = None) -> None:
    """Run the agent for ``command`` (``/compact`` or ``/resume``).

    ``prompt`` is the task to run on when there is no conversation to resume
    from (both commands work on a checkpointed conversation; ``/resume`` without
    one says so and the caller asks for a prompt, and ``/compact`` falls back to
    the freshly typed prompt so the forced compaction has a conversation to act
    on).
    """
    session_file = config.SESSION_FILE
    if command == "/resume":
        # ``run_agent`` already treats an existing session.json as the
        # conversation to continue (it replays the checkpoint and re-enters the
        # saved step); the command exists so that behaviour can be *asked for*
        # explicitly, so report what the file holds before the run.
        _report_resume(session_file)
        run_agent(prompt or "", session_file=session_file, resume=True)
        return
    # ``/compact``: the agent runs with a forced compaction of its first step.
    # The conversation is whatever the checkpoint (or a prompt typed after this
    # command) holds -- ``run_agent`` replays the session file as usual.
    run_agent(prompt or "", session_file=session_file, resume=True, force_compact=True)


def main() -> None:
    # Make sure any exception that escapes the whole run (a crash the loop
    # cannot catch) is appended to the log with its full traceback before the
    # interpreter exits.
    logger.install_excepthook()
    logger.setup_logging()
    logger.log(f"session starting (cwd={os.getcwd()})")

    prompt: str | None = None
    while True:
        command = read_interactive_command() if DEFAULT_PROMPT is None else None
        if command == "/exit":
            logger.log("session exited by the user (/exit)")
            print("Exiting.")
            return
        if command == "/resume" and not _resume_possible(config.SESSION_FILE):
            # Nothing to play: say so, then fall through to the prompt -- a
            # fresh conversation is the only thing this start can run.
            print(f"No session to resume from {config.SESSION_FILE}; type a prompt.")
            continue
        if command in ("/compact", "/resume"):
            logger.log(f"command: {command}")
            _run(command, prompt)
            return
        prompt = resolve_prompt()
        break

    logger.log(f"Prompt:\n{prompt}")

    try:
        run_agent(prompt)
    except KeyboardInterrupt:
        logger.log("session aborted by the user (KeyboardInterrupt)")
        raise
    logger.log("session finished")


if __name__ == "__main__":
    main()
