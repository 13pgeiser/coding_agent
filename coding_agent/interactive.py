"""Interactive driver: a REPL around the agent loop.

Wraps :func:`coding_agent.agent.run_agent` so a conversation can span many user
turns in a single process, with session resume, ``/compact``, ``/clear``, and
ctrl-c handling. ``main.py`` dispatches here for ``make run``; ``make demo``
bypasses this entirely (single fib pass, fresh, exit).
"""

import os

from rich.console import Console

from coding_agent import context
from coding_agent.agent import apply_resume_anchor, force_compaction, load_session, run_agent, save_session
from coding_agent.config import SESSION_PATH, SYSTEM_PROMPT

console = Console()

PROMPT = "task> "

HELP = (
    "commands:\n"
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
    ``make demo`` starts fresh.
    """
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
    """Read one line at a time and dispatch. ctrl-d / ctrl-c at the prompt exits
    (saving state); ctrl-c mid-run is caught inside ``_run_task``."""
    while True:
        try:
            line = input(PROMPT)
        except (EOFError, KeyboardInterrupt):
            driver._checkpoint()
            console.print("\n[bye]")
            return
        if not line.strip():
            continue
        if not driver.handle(line):
            driver._checkpoint()
            console.print("\n[bye]")
            return
