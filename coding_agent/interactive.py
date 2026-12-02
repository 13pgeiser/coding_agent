"""Interactive driver: a REPL around the agent loop.

Wraps :func:`coding_agent.agent.run_agent` so a conversation can span many user
turns in a single process, with session resume, ``/compact``, ``/clear``, and
ctrl-c handling. ``main.py`` dispatches here for ``make run``; ``make demo``
bypasses this entirely (single fib pass, fresh, exit).
"""

import os
import select
import sys

from rich.console import Console

from coding_agent import context
from coding_agent.agent import apply_resume_anchor, force_compaction, load_session, run_agent, save_session
from coding_agent.config import (
    INIT_PROMPT,
    INPUT_IDLE_TIMEOUT,
    SESSION_PATH,
    SYSTEM_PROMPT,
)

console = Console()

PROMPT = "task> "

# Bytes of an incomplete line carried between ``_read_line`` calls: a single
# ``os.read`` can land more than one line (a paste), and we must not drop the
# rest. Kept at module scope so state survives across calls.
_leftover = b""

HELP = (
    "commands:\n"
    "  /init      prompt the agent with INIT_PROMPT (create/update AGENTS.md)\n"
    "  /compact   summarise the oldest turns now (keep recent history verbatim)\n"
    "  /clear     wipe history and delete the session file (next run starts fresh)\n"
    "  /quit      save and exit  (also: /exit, /q)\n"
    "  /help      show this help\n"
    "\n"
    "Anything not starting with '/' is treated as a new task."
)


def parse_command(line: str) -> tuple[str, list[str]] | None:
    """Return ``(name, args)`` for a ``'/cmd [args...]'`` line, else ``None``.

    Only a leading-slash token is a command; everything else (including a slash
    inside the text) is a normal task. The name is lower-cased and args are kept
    verbatim, so callers can match known commands and reject the rest.
    """
    stripped = line.strip()
    if not stripped or stripped[0] != "/":
        return None
    head, _, rest = stripped[1:].partition(" ")
    return head.lower(), [arg for arg in rest.split() if arg]


def _current_task(messages: list[dict]) -> str:
    """The content of the most recent user turn, for a checkpoint's task label."""
    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") == "user" and message.get("content"):
            return message["content"]
    return ""


def _is_interactive() -> bool:
    """True when stdin is a real terminal (not a pipe or file).

    Lets the REPL tell a genuine interactive session from a non-interactive one
    (piped input, a redirect, or a captured child) so it can warn and exit instead
    of blocking on a prompt that can't be answered. Monkeypatchable in tests.
    """
    try:
        return bool(sys.stdin.isatty())
    except (ValueError, AttributeError):
        return False


def _read_line(timeout: float | None, fd: int | None = None) -> str | None:
    """Read one line from stdin, bounded by an idle ``timeout`` (seconds).

    Returns the line (without its trailing newline) on input, ``""`` on EOF, or
    ``None`` if no complete line arrives within ``timeout``. Reads the raw fd so
    there's no text-stream buffer to race with ``select``. ``leftover`` from a
    chunk that held multiple lines is preserved between calls (a paste can land
    in one read), so nothing is dropped. Unix-only (relies on ``select()`` on
    the fd); ``fd`` defaults to ``sys.stdin`` and is injectable in tests.
    """
    if fd is None:
        fd = sys.stdin.fileno()
    global _leftover
    while True:
        # Drain completed lines already buffered (e.g. from a prior paste read)
        # before blocking, so nothing waits on select that's already ready.
        while b"\n" in _leftover:
            line, _leftover = _leftover.split(b"\n", 1)
            return line.decode("utf-8", "replace")
        readable, _, _ = select.select([fd], [], [], timeout)
        if not readable:
            return None  # idle timeout
        chunk = os.read(fd, 4096)
        if not chunk:
            return ""  # EOF
        _leftover += chunk


class _Driver:
    """Owns the shared conversation history and the session path for one
    interactive process. Runs the real :func:`run_agent` so all checkpointing,
    streaming, usage reporting, and auto-compaction keep working unchanged."""

    def __init__(self, path: str | None, messages: list[dict]) -> None:
        self.path = path
        self.messages = messages
        # Encoder for /compact's before/after counts (best-effort; None ok).
        self.encoding = context.get_encoding()

    def handle(self, line: str) -> bool:
        """Handle one line of input. Return ``False`` to quit the process."""
        parsed = parse_command(line)
        if parsed is None:
            self._run_task(line.strip())
            return True
        name, _args = parsed
        if name in ("quit", "exit", "q"):
            return False
        if name in ("help", "h", "?"):
            console.print(HELP, markup=False)
            return True
        if name == "clear":
            self._do_clear()
            return True
        if name == "compact":
            self._do_compact()
            return True
        if name == "init":
            self._do_init()
            return True
        console.print(f"[dim]unknown command '/{name}' — type /help[/]", markup=False)
        return True

    def _run_task(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})
        try:
            run_agent(initial_messages=self.messages, session_path=self.path)
        except KeyboardInterrupt:
            # ctrl-c mid-run: the last good checkpoint is already on disk.
            console.print("\n[interrupted — session saved. Give a new task, /compact, or /quit]")

    def _do_compact(self) -> None:
        result = force_compaction(self.messages, encoding=self.encoding)
        if result is None:
            console.print("[dim]nothing to compact yet (only the system prompt).[/]", markup=False)
        else:
            before, after = result
            console.print(f"[yellow]compacted: {before:,} → {after:,} tokens[/]")

    def _do_init(self) -> None:
        """Run the agent with ``INIT_PROMPT`` as the task prompt."""
        console.print("[dim]running INIT_PROMPT — this can run a while.[/]", markup=False)
        self._run_task(INIT_PROMPT)

    def _do_clear(self) -> None:
        self.messages[:] = [{"role": "system", "content": SYSTEM_PROMPT}]
        if self.path and os.path.exists(self.path):
            os.remove(self.path)
        # Keep self.path set so a later task re-creates the session file (new work
        # stays resumable); only a bare `make run` after /clear starts fresh.
        console.print("[dim]cleared — history reset (next run starts fresh).[/]", markup=False)

    def _checkpoint(self) -> None:
        """Safety-net save on exit; run_agent already checkpoints after each task."""
        if self.path:
            save_session(self.path, _current_task(self.messages), self.messages)


def run_interactive() -> None:
    """Resume an existing session if present, else start a fresh one, then loop.

    Resume-always: any existing session is continued before prompting; only
    ``make demo`` starts fresh. Exits with a clear message when stdin isn't a
    terminal (an interactive prompt can't run from a pipe or captured child).
    """
    if not _is_interactive():
        console.print(
            "[yellow]stdin is not a terminal.[/] Run interactively in a terminal, or use --demo for a one-shot task."
        )
        return

    path = SESSION_PATH
    if path and os.path.exists(path):
        payload = load_session(path)
        messages = payload["messages"]
        # Point the model at the original task so a bare "continue" doesn't make
        # it re-inspect the repo (see agent.apply_resume_anchor).
        apply_resume_anchor(messages, payload.get("task") or "")
        console.print(f"[bold]Resuming:[/] {payload.get('task', '')}\n")
    else:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        console.print("[bold]coding agent[/] — give a task, or type /help. Ctrl-c quits.\n")

    _loop(_Driver(path, messages))


def _loop(driver: _Driver) -> None:
    """Read one line at a time and dispatch.

    The read is guarded by a Unix ``select()`` idle-timeout (see
    ``INPUT_IDLE_TIMEOUT``) so an idle session exits instead of blocking forever
    on a prompt that can never be answered. EOF and ctrl-c at the prompt both
    exit (saving state); ctrl-c mid-run is caught inside ``_run_task``."""
    while True:
        console.print(PROMPT, end="", markup=False)
        try:
            line = _read_line(INPUT_IDLE_TIMEOUT)
        except KeyboardInterrupt:
            driver._checkpoint()
            console.print("[bye]")
            return
        if line is None:  # idle timeout
            driver._checkpoint()
            console.print(f"\n[dim]idle — no input for {INPUT_IDLE_TIMEOUT}s; exiting.[/]")
            return
        if not line:  # EOF (ctrl-d)
            driver._checkpoint()
            console.print("\n[bye]")
            return
        if not line.strip():
            continue
        if not driver.handle(line):
            driver._checkpoint()
            console.print("\n[bye]")
            return
