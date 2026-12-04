"""Session persistence for resuming a run where it stopped.

The agent loop checkpoints its conversation state -- the task, the step it is
on, and the full message history -- to a JSON file
(``config.py:SESSION_FILE``, gitignored) after every assistant turn and every
tool result. If the process is interrupted mid-run (a crash, a Ctrl-C, the
machine losing power) the next start finds the file, *replays* the saved
conversation (it is handed back to the model as the message history, so the
session continues exactly where it stopped), and the loop resumes from the
saved step. A run that finishes -- an answer, a deliberate stop -- removes the
file, so the next run starts fresh.

The file is written atomically (write to ``path + ".tmp"``, ``fsync``, then
``os.replace``), so a crash mid-write can never leave a truncated state the
next run would try to resume from: the previous complete checkpoint is still
in place.
"""

import json
import os
from typing import Any

from openai.types.chat import ChatCompletionMessageParam

__all__ = ["clear_session", "load_session", "save_session"]


def save_session(
    path: str, *, task: str, step: int, messages: list[ChatCompletionMessageParam]
) -> None:
    """Atomically write the session state to ``path``.

    ``step`` is the (0-based) index of the step the state belongs to, i.e. the
    step the resumed loop should re-enter; ``messages`` is the full
    conversation history (system prompt, task, every assistant/tool turn so
    far), always in a state valid to send to the proxy.
    """
    state = {"task": task, "step": step, "messages": messages}
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_session(path: str) -> dict[str, Any] | None:
    """Return the saved session state, or ``None`` when there is none usable.

    ``None`` means either the file does not exist or it is corrupt / not a
    session state -- callers start (or restart) a fresh session and should
    :func:`clear_session` in that case.
    """
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            state = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(state, dict) or not isinstance(state.get("messages"), list):
        return None
    return state


def clear_session(path: str) -> None:
    """Remove the session file (a no-op when it is already gone)."""
    try:
        os.remove(path)
    except OSError:
        return
