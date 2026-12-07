"""Command-line entry point for the agent.

Holds the (optional) default task so that the package console script,
``python -m coding_agent``, and the repo's ``main.py`` all share one
definition. When ``DEFAULT_PROMPT`` is ``None``, the prompt is read
interactively from the terminal at startup -- and the interactive prompt
understands the commands ``/exit`` (quit), ``/compact`` (force compaction
of the resumed conversation) and ``/resume`` (play ``session.json``), see
:func:`parse_command` and :func:`read_interactive_command`.
"""

import argparse
import os
import sys

from . import config, logger, run_agent, session
from .prompts import COMMAND_HELP, PROMPT_HEADER

# Commands understood *at a follow-up prompt* too: ``/exit`` quits, ``/compact``
# and ``/resume`` run the agent the way the startup commands do.
_FOLLOWUP_COMMANDS = ("/exit", "/compact", "/resume")

# ``None`` (the default) means the prompt is read interactively at startup (see
# ``resolve_prompt``); a non-empty string is used verbatim as the hardcoded task.
DEFAULT_PROMPT = """
The follow-up prompt mechanism implemented recently is broken.
In the following example, the model implemented an improvement of
the ui. Once done, the follow-up prompt was "Please commit your changes.".
2 issues:
1. The session has been replayed but it shouldn't as there was no restart of the tool.
2. The request to commit did not happen at all.
You will have to change DEFAULT_PROMPT back to None to make the tests pass.

Here is the last lines of the log:
⠸ Step 87 · waiting for the model 30.2s

╭─ Answer ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
│ Done — the Thinking panel now scrolls instead of freezing. Here's a summary:                                                                                                             │
│                                                                                                                                                                                          │
│ ## The problem                                                                                                                                                                           │
│                                                                                                                                                                                          │
│ The live Thinking panel is a `rich` `Live` display. Rich's `Live` crops (with an ellipsis) its renderable once it outgrows the console height — that's what made the panel stop updating │
│ mid-stream once the reasoning reached the screen size.                                                                                                                                   │
│                                                                                                                                                                                          │
│ ## The fix                                                                                                                                                                               │
│                                                                                                                                                                                          │
│ **New module `coding_agent/thinking_panel.py`:**                                                                                                                                         │
│ - `ScrollingPanel` — a custom renderable that draws the same blue-bordered "Thinking" panel, but windowing its body to the console height with a **tail-following offset**: as reasoning │
│ streams in, older lines scroll off the top (like `tail -f`) and the newest lines stay visible. The border and title stay fixed. A `scroll_offset` parameter (default `-1` = follow tail) │
│ allows pinning a position (used by tests).                                                                                                                                               │
│ - `thinking_panel(reasoning, console)` — returns the `ScrollingPanel` when there's a console tall enough to scroll; otherwise falls back to the plain `Panel` (non-terminal consoles,    │
│ tiny terminals), keeping piped/captured output unchanged.                                                                                                                                │
│                                                                                                                                                                                          │
│ **Wired into `agent.py`:**                                                                                                                                                               │
│ - `_run_completion` now builds the live renderable with `thinking_panel(..., console)` instead of the old `_thinking_panel`, and creates the `Live` with `vertical_overflow="crop"` so   │
│ Rich's own cropping doesn't truncate the self-clipping renderable first. (Rich's `stop()` switches to `"visible"` for the final render, and the plain panel is small by then since the   │
│ scrollable one is already clipped to screen height.)                                                                                                                                     │
│                                                                                                                                                                                          │
│ **Tests (`tests/test_thinking_panel.py`, 6 new):**                                                                                                                                       │
│ - Short reasoning renders like a plain panel (no regression)                                                                                                                             │
│ - The regression test: reasoning taller than the console keeps the **tail** visible (a frozen panel would show the head)                                                                 │
│ - Explicit `scroll_offset` is honoured verbatim; default follows the tail                                                                                                                │
│ - Window keeps following as more reasoning streams in                                                                                                                                    │
│ - Tiny/no console falls back to the plain `Panel`                                                                                                                                        │
│                                                                                                                                                                                          │
│ `make check` (lint + type-check + full suite) passes: 361 passed, 5 skipped.                                                                                                             │
╰─ Step 87 Context: 41,182 / 262,144 tokens (15.7%) ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯

[dim]Previous prompt: 'The reasoning blocks displays nicely live when the model is thinking but it stops when the block reaches the size of the console. Is it possible to let it scroll?\nThe working directory is /home/phoenix/pgeiser/ai/coding_agent\n\nRead AGENTS.md if it exists.'[/dim]
Type a follow-up prompt to refine the request, or press Enter / Ctrl-D to exit.
Commands: /exit, /compact, /resume (a command replaces the follow-up run).
Follow-up> Nice work! Please commit your changes!
─────────────────────────────────────────────────────────────────────────────────────── Coding Agent ───────────────────────────────────────────────────────────────────────────────────────
Resuming from session.json: the previous run did not finish (the file is only left behind when a run goes wrong).
Replayed 179 message(s) of the saved conversation and continuing at step 87; the interrupted run stopped at step 87.
The saved conversation is about a different prompt than the one typed at this start; it is replayed as it is and the new prompt is appended to it as a user turn.
Proxy model: /models/gguf/Qwen4-35B-A3B-Q4_K_M.gguf
Proxy context window: 262144 tokens
Warning: reasoning effort 'medium' is not supported by /models/gguf/Qwen4-35B-A3B-Q4_K_M.gguf; continuing with 'low' (the model's own reasoning setting).
Proxy reasoning effort: low
⠏ Step 87 · waiting for the model 190.6s

╭─ Answer ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
│  A live-streaming simulation against the real `Live` class also runs cleanly.                                                                                                            │
╰─ Step 87 Context: 41,520 / 262,144 tokens (15.8%) ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯

[dim]Previous prompt: 'Nice work! Please commit your changes!'[/dim]
Type a follow-up prompt to refine the request, or press Enter / Ctrl-D to exit.
Commands: /exit, /compact, /resume (a command replaces the follow-up run).
Follow-up> /exit
Exiting.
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line, so far only the optional ``--prompt``.

    ``--prompt="..."`` (also ``--prompt ...``) passes the task directly: the
    agent runs on it and exits when it has answered -- no interactive prompt at
    startup and no follow-up loop. Without it the prompt is read interactively
    (see :func:`resolve_prompt`), and after each answer the user is asked for a
    follow-up prompt to refine the previous request (see :func:`main`).
    """
    parser = argparse.ArgumentParser(
        prog="coding-agent",
        description=(
            "Local LLM-driven coding agent. Without --prompt the prompt is read "
            "interactively; after each answer a follow-up prompt can refine the "
            "previous request (empty line or Ctrl-D ends the session)."
        ),
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help=(
            "the task prompt, passed directly; the agent runs on it and exits "
            "when it has answered (no interactive prompt, no follow-up loop)"
        ),
    )
    return parser.parse_args(argv)


def read_interactive_command() -> tuple[str | None, str]:
    """Read one command line at the ``Prompt>`` prompt.

    Prints the prompt header, then reads a single line and returns
    ``(command, line)``: ``command`` is the command (:func:`parse_command`) or
    ``None`` when the line is prompt text; ``line`` is the raw line as typed
    (empty on EOF / Ctrl-D). The line is returned -- not just the command --
    because a line that is not a command is the *first line of the prompt*:
    it must not be thrown away, or a one-line prompt typed at ``Prompt>``
    would be lost and the run would see no prompt at all.
    """
    print(PROMPT_HEADER)
    print(COMMAND_HELP)
    try:
        line = input("Prompt> ")
    except EOFError:
        return None, ""
    return parse_command(line), line


def read_interactive_prompt(first_line: str = "") -> str:
    """Read a prompt interactively from stdin.

    Lines are entered one per line (``input()``) until the user presses
    Enter on an empty line, or stdin reaches EOF (Ctrl-D / piped input
    running out). The non-empty lines are joined with newlines, so a
    multi-line prompt is just several lines typed in a row. This needs no
    new dependency: plain line-oriented stdin cannot distinguish Ctrl-J or
    Shift-Enter from Enter anyway, so a terminal-aware readline library
    (e.g. prompt_toolkit) buys nothing here.

    ``first_line`` is a line that was already read (the command line that
    turned out not to be a command -- see :func:`read_interactive_command`);
    it is the first line of the prompt and is never re-read from stdin.
    """
    lines: list[str] = [first_line] if first_line.strip() else []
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


def resolve_prompt(first_line: str = "") -> str:
    """Return the full task prompt for this run.

    The prompt itself is either the interactive input (the ``DEFAULT_PROMPT
    is None`` case) or the hardcoded default; the run context (the working
    directory and the AGENTS.md pointer) is then appended in *both* cases,
    so the model sees the same framing however the prompt was entered.
    """
    prompt = (
        read_interactive_prompt(first_line)
        if DEFAULT_PROMPT is None
        else DEFAULT_PROMPT
    )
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


def _run(
    command: str, prompt: str | None = None, *, followups: list | None = None
) -> None:
    """Run the agent for ``command`` (``/compact`` or ``/resume``).

    ``prompt`` is the task to run on when there is no conversation to resume
    from (both commands work on a checkpointed conversation; ``/resume`` without
    one says so and the caller asks for a prompt, and ``/compact`` falls back to
    the freshly typed prompt so the forced compaction has a conversation to act
    on). ``followups`` is the interactive run's follow-up list (see
    :func:`main`); it is passed through to ``run_agent`` so the follow-up prompt
    still works after a command run.
    """
    session_file = config.SESSION_FILE
    if command == "/resume":
        # ``run_agent`` already treats an existing session.json as the
        # conversation to continue (it replays the checkpoint and re-enters the
        # saved step); the command exists so that behaviour can be *asked for*
        # explicitly, so report what the file holds before the run.
        _report_resume(session_file)
        run_agent(
            prompt or "",
            session_file=session_file,
            resume=True,
            followups=followups,
        )
        return
    # ``/compact``: the agent runs with a forced compaction of its first step.
    # The conversation is whatever the checkpoint (or a prompt typed after this
    # command) holds -- ``run_agent`` replays the session file as usual.
    run_agent(
        prompt or "",
        session_file=session_file,
        resume=True,
        force_compact=True,
        followups=followups,
    )


def read_followup_prompt(previous: str) -> str | None:
    """Ask for a follow-up prompt after an answer; ``None`` ends the session.

    The interactive mode's refinement loop (see :func:`main`): after the model
    has answered, the user can ask for something on top of it -- a follow-up
    run continues the conversation (``run_agent`` replays the session file /
    appends the new task as a user turn, so the model still sees what it just
    did). A line that is not a command is follow-up text; an **empty line** (or
    Ctrl-D) means "no follow-up" and ends the session, exactly like the empty
    line that submits the first prompt does for :func:`read_interactive_prompt`.
    The commands understood here are ``/exit`` (quit) and -- as at startup --
    ``/compact`` / ``/resume`` (run the agent on the checkpoint, which by now
    holds the conversation that was just answered).
    """
    print()
    print(f"[dim]Previous prompt: {previous!r}[/dim]")
    print(
        "Type a follow-up prompt to refine the request, or press Enter / "
        "Ctrl-D to exit."
    )
    print(
        "Commands: "
        + ", ".join(_FOLLOWUP_COMMANDS)
        + " (a command replaces the follow-up run)."
    )
    try:
        line = input("Follow-up> ")
    except EOFError:
        return None
    command = parse_command(line)
    if command in ("/compact", "/resume"):
        return command
    if command == "/exit":
        return None
    if not line.strip():
        return None
    return line.strip()


def _run_interactively(initial_prompt: str) -> None:
    """Run the agent interactively: answer, ask for a follow-up, repeat.

    The interactive startup's loop (see :func:`main`): the first run works on
    ``initial_prompt``; after each answer the user is asked for a follow-up
    prompt (see :func:`read_followup_prompt`) to refine the previous request.
    Every run in the loop is started with a ``followups`` slot, so a finished
    run *keeps* its checkpoint: the next run replays the answered conversation
    and the follow-up reaches the model as a user turn on top of what it just
    did. An empty follow-up (Enter / Ctrl-D), ``/exit``, or a run that did not
    reach an answer (step cap, crash, Ctrl-C) ends the session; when the user
    ends it the checkpoint left behind is removed, so the next start begins
    fresh.
    """
    prompt = initial_prompt
    answered = False
    try:
        while True:
            followups: list = []
            logger.log(f"Prompt:\n{prompt}")
            run_agent(prompt, followups=followups)
            if not followups:
                # The run did not reach an answer (it stopped on the step cap,
                # a crash, or an abort): there is nothing to refine, so the
                # session ends -- the checkpoint (if any) is there for the next
                # start to resume from.
                return
            answered = True
            followup = read_followup_prompt(prompt)
            if followup is None:
                logger.log("session ended by the user (no follow-up)")
                print("Exiting.")
                return
            if followup in ("/compact", "/resume"):
                logger.log(f"command: {followup}")
                _run(followup, followups=followups)
                return
            logger.log(f"follow-up prompt:\n{followup}")
            prompt = followup
    finally:
        # The session is over and no follow-up is coming: a checkpoint kept by
        # an answered run is no longer a resume point, so it is removed and the
        # next start begins fresh -- exactly as a one-shot run does. A run that
        # crashed or was interrupted never marks ``answered``, so its checkpoint
        # is left alone (that is what the next start resumes from).
        if answered and os.path.exists(config.SESSION_FILE):
            session.clear_session(config.SESSION_FILE)
            logger.log(f"session finished; removed {config.SESSION_FILE}")


def main(argv: list[str] | None = None) -> None:
    # Make sure any exception that escapes the whole run (a crash the loop
    # cannot catch) is appended to the log with its full traceback before the
    # interpreter exits.
    logger.install_excepthook()
    logger.setup_logging()
    logger.log(f"session starting (cwd={os.getcwd()})")

    # ``argv=None`` means "read the real command line" (``sys.argv[1:]``); an
    # explicit list is the caller's (a test's) own. Without this, a bare
    # ``main()`` would parse whatever the test runner passed as its arguments.
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.prompt is not None:
        # ``--prompt`` was passed: run on it verbatim and exit when the answer
        # is in -- the pre-argument behaviour, no interactive prompt and no
        # follow-up loop. ``DEFAULT_PROMPT`` still wins when it is set (the
        # hardcoded task is the stronger statement of intent).
        logger.log("prompt passed via --prompt")
        prompt = (DEFAULT_PROMPT if DEFAULT_PROMPT is not None else args.prompt).strip()
        if not prompt:
            # ``--prompt=""`` is an empty task: refuse to run it, exactly as an
            # empty interactive submission does.
            print("No prompt provided; exiting.", file=sys.stderr)
            raise SystemExit(1)
        prompt += f"\nThe working directory is {os.getcwd()}\n"
        prompt += "\nRead AGENTS.md if it exists."
        logger.log(f"Prompt:\n{prompt}")
        try:
            run_agent(prompt)
        except KeyboardInterrupt:
            logger.log("session aborted by the user (KeyboardInterrupt)")
            raise
        logger.log("session finished")
        return

    prompt: str | None = None
    first_line = ""
    while True:
        if DEFAULT_PROMPT is None:
            command, first_line = read_interactive_command()
        else:
            command = None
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
        prompt = resolve_prompt(first_line)
        break

    logger.log(f"Prompt:\n{prompt}")

    if DEFAULT_PROMPT is None:
        # No prompt was passed on the command line: the session is interactive,
        # so after the answer the user is asked for a follow-up prompt to
        # refine the previous request (see :func:`_run_interactively`).
        try:
            _run_interactively(prompt)
        except KeyboardInterrupt:
            logger.log("session aborted by the user (KeyboardInterrupt)")
            raise
    else:
        # A hardcoded task is a one-shot run: it exits when the answer is in,
        # exactly as before the follow-up loop existed.
        try:
            run_agent(prompt)
        except KeyboardInterrupt:
            logger.log("session aborted by the user (KeyboardInterrupt)")
            raise
    logger.log("session finished")


if __name__ == "__main__":
    main()
