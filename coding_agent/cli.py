"""Command-line entry point for the agent.

Holds the (optional) default task so that the package console script,
``python -m coding_agent``, and the repo's ``main.py`` all share one
definition. When ``DEFAULT_PROMPT`` is ``None``, the prompt is read
interactively from the terminal at startup -- and the interactive prompt
understands the commands ``/exit`` (quit), ``/compact`` (force compaction
of the resumed conversation) and ``/resume`` (play ``session.json``), see
:func:`parse_command` and :func:`read_interactive_command`. While a prompt is
being typed, Ctrl-C discards the line and brings the prompt back (a Ctrl-C on
an empty first prompt line quits -- see :func:`_interrupted_input`).

Every start is also checked for its sandbox: ``main`` calls
:func:`_warn_not_in_docker` (based on :func:`is_docker`), which prints a red
warning banner when the agent runs *outside* a Docker container -- the tools
then act on the host's real filesystem.
"""

import argparse
import os
import sys

from rich.panel import Panel

from . import config, logger, run_agent, session
from .prompts import COMMAND_HELP, INIT_PROMPT, PROMPT_HEADER

# Every command the interactive prompt and the follow-up prompt understand.
# ``/exit`` quits, ``/compact`` and ``/resume`` run the agent the way the
# startup commands do, ``/init`` runs the AGENTS.md task.
_COMMANDS = ("/exit", "/init", "/compact", "/resume")

# Commands understood *at a follow-up prompt* too (same set, kept separate
# because the follow-up prompt prints it in its own help line).
_FOLLOWUP_COMMANDS = _COMMANDS

# ``None`` (the default) means the prompt is read interactively at startup (see
# ``resolve_prompt``); a non-empty string is used verbatim as the hardcoded task.
DEFAULT_PROMPT = None


def _first_word(line: str) -> str:
    """The command-ish first word of ``line``, lower-cased (``""`` when empty)."""
    stripped = line.strip()
    return stripped.split(maxsplit=1)[0].lower() if stripped else ""


def unknown_command(line: str) -> str | None:
    """Return the mistyped command in ``line``, or ``None`` when there is none.

    A line is a *mistyped* command when its first word starts with ``/`` but is
    not one of :data:`_COMMANDS` -- the operator obviously meant to type a
    command (``/quuit``, ``/help``, ``/foo``), so silently sending it to the
    model as a prompt would be a surprise: the agent would answer a question
    nobody asked. The caller reports the typo and asks again instead.

    Only a *leading* slash counts: ``/home/phoenix`` as the first word of a
    prompt is still an error to report (a mistyped path), while a slash later in
    the line (``add / to the header``) is plain prompt text.
    """
    word = _first_word(line)
    if word.startswith("/") and word not in _COMMANDS:
        return word
    return None


def parse_command(line: str) -> str | None:
    """Return the command ``line`` types, or ``None`` when it is prompt text.

    Only a line whose first word is ``/exit``, ``/init``, ``/compact`` or
    ``/resume`` is a command (the word may carry arguments, which are ignored --
    none of them takes any); anything else is prompt text and is handled by the
    caller -- except a *leading* slash that names no command, which is a typo the
    caller should report rather than run (see :func:`unknown_command`). The
    commands are typed *instead of* a prompt, before the first line
    (see :func:`read_interactive_command`):

    * ``/exit`` -- quit without running anything (exit code 0);
    * ``/init`` -- run the agent on :data:`prompts.INIT_PROMPT`: create or
      update ``AGENTS.md`` from the repository's source code;
    * ``/compact`` -- run the agent on the resumed conversation with a *forced*
      compaction of its first step (``run_agent(..., force_compact=True)``), so
      the older turns are compressed even while the payload still fits the
      context budget;
    * ``/resume`` -- run the agent on ``session.json`` (the default behaviour:
      ``run_agent`` replays the checkpoint and continues where the interrupted
      run stopped).
    """
    word = _first_word(line)
    if word in _COMMANDS:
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
        "--log",
        action="store_true",
        help=(
            "explicitly enable file logging: everything is appended to "
            f"{config.LOG_FILE} (uncapped). Without it no log file is written."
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


class _PromptInterrupted(Exception):
    """Ctrl-C at an interactive prompt with nothing typed yet.

    Raised by :func:`_interrupted_input` when Ctrl-C lands while the prompt is
    still empty -- there is no half-typed line to bring back. A Ctrl-C with
    something typed is swallowed there instead and simply re-asks the prompt.
    What the caller does with the exception differs: at the first prompt it is
    the session's quit gesture (see :func:`read_interactive_prompt`), at the
    follow-up prompt it just asks again (see :func:`read_followup_prompt`).
    """


def _interrupted_input(prompt_text: str) -> str:
    """Read one line; a Ctrl-C discards the line and brings the prompt back.

    ``input()`` raises :exc:`EOFError` on Ctrl-D (an end of input: the caller
    treats that as "nothing typed") but :exc:`KeyboardInterrupt` on Ctrl-C.
    At an *interactive* prompt Ctrl-C means "bring the prompt back" rather
    than "end the session", so it is caught here and raised to the caller as
    :exc:`_PromptInterrupted`, which decides what the interrupt means at that
    prompt (quit at the first prompt, ask again at the follow-up prompt).
    """
    try:
        return input(prompt_text)
    except KeyboardInterrupt:
        print()  # leave the half-typed line behind, like a shell does
        raise _PromptInterrupted from None


def _report_unknown_command(line: str) -> None:
    """Tell the operator that ``line`` starts with an unknown ``/command``.

    Shared by the startup prompt, the continuation lines and the follow-up
    prompt: every place that reads a line asks :func:`unknown_command` first and
    re-asks on a typo, so a mistyped command never reaches the model as a
    prompt (which is what used to happen -- the text was answered as a task).
    """
    known = ", ".join(_COMMANDS)
    print(
        f"Unknown command: {unknown_command(line)} -- "
        f"commands are {known}. "
        "It is *not* sent to the agent as a prompt; type a prompt or a "
        "command instead.",
        file=sys.stderr,
    )
    logger.log(f"unknown command: {unknown_command(line)}")


def read_interactive_command() -> tuple[str | None, str]:
    """Read one command line at the ``Prompt>`` prompt.

    Prints the prompt header, then reads a single line and returns
    ``(command, line)``: ``command`` is the command (:func:`parse_command`) or
    ``None`` when the line is prompt text; ``line`` is the raw line as typed
    (empty on EOF / Ctrl-D). The line is returned -- not just the command --
    because a line that is not a command is the *first line of the prompt*:
    it must not be thrown away, or a one-line prompt typed at ``Prompt>``
    would be lost and the run would see no prompt at all.

    A line that *looks* like a command -- its first word starts with ``/`` but
    names none of them -- is a typo, not a prompt: it is reported (see
    :func:`_report_unknown_command`) and the prompt is asked again instead of
    being handed to the model as a task (see :func:`unknown_command`).
    """
    print(PROMPT_HEADER)
    print(COMMAND_HELP)
    while True:
        try:
            line = input("Prompt> ")
        except EOFError:
            return None, ""
        except KeyboardInterrupt:
            # Ctrl-C on the (empty) first prompt line is the quit gesture, like
            # it is in :func:`read_interactive_prompt` -- exit cleanly, no
            # traceback.
            logger.log("session exited by the user (Ctrl-C at prompt)")
            print("Exiting.")
            raise SystemExit(0) from None
        if unknown_command(line):
            _report_unknown_command(line)
            continue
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

    **Ctrl-C at the prompt.** Ctrl-C brings the prompt back (see
    :func:`_interrupted_input`): the line being typed is discarded and the
    prompt is asked again, so a half-typed or misread prompt can be corrected
    -- or extra information added -- without ending the session. A Ctrl-C
    while the prompt is still *empty* (the first ``Prompt>`` line, nothing
    typed yet, so there is nothing to bring back) is the quit gesture and
    exits cleanly, exactly as an empty prompt line or Ctrl-D does.
    """
    lines: list[str] = [first_line] if first_line.strip() else []
    while True:
        try:
            line = _interrupted_input("> " if lines else "Prompt> ")
        except EOFError:
            break  # Ctrl-D / piped input running out: submit what is there
        except _PromptInterrupted:
            # Ctrl-C on an empty prompt (nothing typed, nothing to bring
            # back) is the quit gesture; with lines already typed it is a
            # correction: bring the prompt back and let the user retype.
            if not lines:
                logger.log("session exited by the user (Ctrl-C at prompt)")
                print("Exiting.")
                raise SystemExit(0) from None
            logger.log("prompt input interrupted by the user (Ctrl-C)")
            print("[dim]Interrupted -- type the rest of the prompt.[/dim]")
            continue
        if not line.strip():
            break
        if unknown_command(line):
            # A mistyped command on a continuation line is a typo, not prompt
            # text: report it and ask for the line again rather than folding
            # ``/quuit`` into the task (see :func:`unknown_command`).
            _report_unknown_command(line)
            continue
        lines.append(line)
    prompt = "\n".join(lines).strip()
    if not prompt:
        print("No prompt provided; exiting.", file=sys.stderr)
        raise SystemExit(1)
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


def is_docker() -> bool:
    """Whether this process is running inside a Docker container.

    Docker writes a ``/proc/1/cgroup`` line naming ``docker`` (cgroup v1) or
    ``/docker.service`` / the ``docker-<id>.scope`` slice (cgroup v2), and --
    since Docker 22.06 (and containerd's own OCI hook, which is how the cgroup
    v2 marker appears) -- drops a ``/.dockerenv`` file at the container's root
    for every runtime. Podman and containerd-based stacks (Kubernetes) leave
    the ``containerd`` marker the same way, so those count too.

    The check is deliberately read-only and cheap (two ``os.path.exists`` /
    ``open`` calls, no subprocess): ``main`` runs it at *every* start to print
    the outside-docker warning (see ``_warn_not_in_docker``), so it must never
    fail or hang -- hence the bare ``except OSError``.
    """
    try:
        if os.path.exists("/.dockerenv"):
            return True
        with open("/proc/1/cgroup", encoding="utf-8") as handle:
            cgroup = handle.read()
    except OSError:
        return False
    return "docker" in cgroup or "containerd" in cgroup


def _warn_not_in_docker() -> None:
    """Print the red warning banner when the agent runs outside Docker.

    The agent's tools run commands directly on the host it was started on, so
    an accidental start outside a container can touch the real system; the
    banner makes that visible before the first prompt is read. A missing or
    unreadable ``/proc`` never breaks the start: if the check itself fails,
    the conservative (warn) answer is the safe one.
    """
    from rich.console import Console

    try:
        in_docker = is_docker()
    except OSError:  # pragma: no cover -- is_docker already guards this
        in_docker = False
    logger.log(f"docker check: {'in docker' if in_docker else 'NOT in docker'}")
    if in_docker:
        return
    banner = Console()
    banner.print(
        Panel(
            "[bold red]WARNING: the coding agent is NOT running inside a "
            "Docker container.[/bold red]\n"
            "Its tools (run_shell, write_file, delete_file, ...) execute "
            "directly on this machine's filesystem -- a mistake outside a "
            "container can damage real files. Start the agent inside a "
            "Docker container to keep the blast radius bounded.",
            title="Not in Docker",
            title_align="left",
            border_style="red",
        )
    )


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
    """Run the agent for ``command`` (``/init``, ``/compact`` or ``/resume``).

    ``prompt`` is the task to run on when there is no conversation to resume
    from (both commands work on a checkpointed conversation; ``/resume`` without
    one says so and the caller asks for a prompt, and ``/compact`` falls back to
    the freshly typed prompt so the forced compaction has a conversation to act
    on). ``followups`` is the interactive run's follow-up list (see
    :func:`main`); it is passed through to ``run_agent`` so the follow-up prompt
    still works after a command run.
    """
    session_file = config.SESSION_FILE
    if command == "/init":
        # ``/init`` is a fresh task, not a continuation: run the AGENTS.md
        # task on the current conversation's working directory.
        run_agent(
            prompt or INIT_PROMPT,
            session_file=session_file,
            followups=followups,
        )
        return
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
    The commands understood here are ``/exit`` (quit), ``/init`` (run the
    AGENTS.md task), and -- as at startup -- ``/compact`` / ``/resume`` (run the
    agent on the checkpoint, which by now holds the conversation that was just
    answered). A Ctrl-C likewise brings
    the follow-up prompt back without ending the session (see
    :func:`_interrupted_input`): an *empty* answer is what ends the session
    here, so a Ctrl-C must only ever re-ask; Ctrl-D still ends it.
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
    while True:
        try:
            line = _interrupted_input("Follow-up> ")
        except EOFError:
            return None
        except _PromptInterrupted:
            # Ctrl-C: bring the prompt back, do not end the session (an empty
            # answer is what ends the session here, so a Ctrl-C must only
            # re-ask, never quit).
            logger.log("follow-up prompt interrupted by the user (Ctrl-C)")
            print("[dim]Interrupted -- ask for the follow-up again.[/dim]")
            continue
        command = parse_command(line)
        if command in _COMMANDS:
            # ``/exit`` ends the session; the others replace the follow-up run.
            return None if command == "/exit" else command
        if not line.strip():
            return None
        if unknown_command(line):
            # A mistyped command at the follow-up prompt is a typo, not a
            # follow-up: report it and ask again (an empty line still ends the
            # session).
            _report_unknown_command(line)
            continue
        return line.strip()


def _run_interactively(initial_prompt: str) -> None:
    """Run the agent interactively: answer, ask for a follow-up, repeat.

    The interactive startup's loop (see :func:`main`): the first run works on
    ``initial_prompt``; after each answer the user is asked for a follow-up
    prompt (see :func:`read_followup_prompt`) to refine the previous request.
    Every run in the loop is started with a ``followups`` slot, so a finished
    run *keeps* its checkpoint: the next run **continues** the answered
    conversation (its turns replayed, the follow-up appended as a user turn on
    top of what the model just did -- see ``agent.py:_continued_messages``; a
    follow-up is *not* a resume of an interrupted run). An empty follow-up
    (Enter / Ctrl-D), ``/exit``, or a run that did not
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
            if followup in ("/init", "/compact", "/resume"):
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

    # ``argv=None`` means "read the real command line" (``sys.argv[1:]``); an
    # explicit list is the caller's (a test's) own. Without this, a bare
    # ``main()`` would parse whatever the test runner passed as its arguments.
    args = parse_args(sys.argv[1:] if argv is None else argv)

    # ``--log`` explicitly turns the uncapped ``log.txt`` logging on; without it
    # the logger stays disabled and nothing is appended to the log file.
    if args.log:
        logger.enable_logging(True)
        logger.setup_logging()
        logger.log(f"session starting (cwd={os.getcwd()})")
    # Verify (and warn about) the sandbox before anything is read or run: the
    # agent's tools act on whatever machine it was started on, so a start
    # outside a Docker container gets the red warning banner up front.
    _warn_not_in_docker()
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
        if command in ("/init", "/compact", "/resume"):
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
