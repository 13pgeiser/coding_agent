"""Session persistence: restarting an interrupted run where it left off.

A run that does not finish -- a crash, a Ctrl-C, a machine that loses power
mid-task -- leaves its checkpoint (``config.py:SESSION_FILE``, default
``session.json``, gitignored) in place. **That file existing means the previous
run went wrong**, so the next start treats it as the conversation to continue:
:func:`resume_state` reads it and :func:`replay_messages` turns it back into the
*exact* message history that run had built up -- the system prompt, the task it
was working on, every assistant turn (with its reasoning and tool calls) and
every tool result -- and reports the step the loop must re-enter. The replayed
history is then handed to the proxy like any other history, so the model really
does see the previous steps again and the context is back in its previous state.

The resume is deliberately **independent of the prompt typed at startup**: the
saved conversation is what the model has to see, so a resumed run continues the
work the checkpoint describes ("whatever the current prompt") instead of
throwing the history away because the new prompt differs. A prompt that differs
from the saved one is delivered to the model as its own user turn (see
``agent.py:_append_prompt``), so whatever is asked of the run now is never
silently ignored.

Why the replay has to be careful
--------------------------------

A checkpoint is only as good as what can be rebuilt from it, so three things
are enforced here rather than left to the caller:

* **The replay is validated, turn by turn.** A history the proxy would reject
  is not replayed: every ``tool`` result must answer a ``tool_calls`` entry on
  the preceding assistant turn (an OpenAI-compatible API rejects an orphaned
  result, and a rejection *after* the checkpoint was loaded would just put the
  file back and repeat the same failure on every start), and a trailing
  assistant turn whose calls have no answers yet is *dropped*, so the loop
  re-requests that step instead of sending an incomplete turn.
* **The head is rebuilt from the live configuration.** A checkpoint that is old
  enough to predate a change of system prompt or of task (the working
  directory, the notes the user appended to ``cli.py``, the prompt's own text)
  carries a stale head; the fresh head is substituted and the saved turns are
  appended, so the model still gets the steps it took while the conversation it
  is handed reflects the code that is actually running.
* **Corrupt input is quarantined, not fatal.** Unreadable JSON, a state that is
  not a session state, messages that are not a mapping, a step that is not a
  number -- all of it resolves to "no replay" (:class:`NoSession`), the file is
  moved aside (``session.json.corrupt-<timestamp>``) so the evidence of what
  went wrong survives, and the run starts fresh.

The file itself is written atomically (``path + ".tmp"``, ``fsync``, then
``os.replace``), so a crash mid-write can never leave a truncated state to
resume from: the previous complete checkpoint is still in place.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping, Sequence
from typing import Any, cast

from openai.types.chat import ChatCompletionMessageParam

from . import logger
from .compaction import _replay_valid
from .prompts import SYSTEM_PROMPT

__all__ = [
    "NoSession",
    "ResumeState",
    "checkpoint_state",
    "clear_session",
    "handover",
    "load_session",
    "replay_messages",
    "resume_state",
    "save_session",
    "step_of",
    "task_changed",
]

# The keys the checkpoint's message list is read through. Everything a chat
# message needs is a plain JSON value, so a checkpoint round-trips through
# ``json`` without any custom encoding.
_MESSAGE_KEYS: tuple[str, ...] = (
    "role",
    "content",
    "reasoning",
    "reasoning_content",
    "tool_calls",
    "tool_call_id",
    "name",
    "refusal",
    "function_call",
)

# A tool call read back from a checkpoint: ``{"id", "type", "function"}`` with
# ``{"name", "arguments"}`` -- the shape the loop builds and the SDK accepts.
ToolCall = dict


# --------------------------------------------------------------------------- #
# Writing the checkpoint.
# --------------------------------------------------------------------------- #
def save_session(
    path: str,
    *,
    task: str,
    step: int,
    messages: list[ChatCompletionMessageParam],
) -> None:
    """Atomically write the session state to ``path``.

    ``step`` is the (0-based) index of the step the state belongs to, i.e. the
    step the resumed loop should re-enter; ``messages`` is the full
    conversation history (system prompt, task, every assistant/tool turn so
    far), always in a state valid to send to the proxy.

    The write is atomic -- ``path + ".tmp"``, ``fsync``, then ``os.replace`` --
    so a crash halfway through leaves the *previous* complete checkpoint in
    place rather than a truncated file the next start cannot read.
    """
    state = {"task": task, "step": step, "messages": _plain(messages)}
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# --------------------------------------------------------------------------- #
# Reading it back.
# --------------------------------------------------------------------------- #
class NoSession(Exception):
    """The checkpoint cannot be turned into a conversation to resume from.

    Raised when the file is missing, corrupt, not a session state, or holds a
    conversation that could never be sent to the proxy. :func:`resume_state`
    turns every such case into this one exception (with the reason in its
    message, so the caller can log and print it) and quarantines the file
    first, so a fresh start is always possible.
    """


class ResumeState:
    """The conversation a resumed run must re-enter with.

    Attributes:
        messages: the replayed history, ready to be sent to the proxy
            (system prompt, task, every assistant/tool turn so far).
        step: the (0-based) step the loop must re-enter.
        task: the task the checkpoint was taken on -- the conversation the
            replayed history belongs to, which is not necessarily the prompt
            typed at this start.
        saved_task: the raw ``task`` field of the checkpoint (``None`` when it
            carries none), kept so the caller can tell whether the current
            prompt differs from the one the saved conversation was about.
        resumed_step: the step the *interrupted* run stopped on (0-based),
            i.e. one past ``step`` when a complete step was checkpointed.
        note: a one-line, human-readable summary of what was replayed (or what
            had to be repaired), for the console and the log.
    """

    def __init__(
        self,
        messages: list[ChatCompletionMessageParam],
        *,
        step: int,
        task: str,
        saved_task: str | None = None,
        resumed_step: int = 0,
        note: str = "",
    ) -> None:
        self.messages = messages
        self.step = step
        self.task = task
        self.saved_task = saved_task
        self.resumed_step = resumed_step
        self.note = note

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"ResumeState(step={self.step}, resumed_step={self.resumed_step}, "
            f"messages={len(self.messages)}, task={self.task!r})"
        )


def resume_state(
    path: str,
    task: str,
    *,
    system_prompt: str | None = SYSTEM_PROMPT,
) -> ResumeState:
    """Return the conversation to resume ``path`` with, or raise :class:`NoSession`.

    ``task`` is the prompt this run was started with: it is *not* a precondition
    for the resume (a checkpoint is resumed whatever the current prompt is), it
    only decides how the head of the replayed history is built -- see
    :func:`replay_messages`. The old "a checkpoint from a different task is
    discarded" behaviour is gone on purpose: the saved conversation is what the
    model has to see, and throwing a whole interrupted run away because the
    operator typed something else is the bug this replaced.

    Every unusable checkpoint -- missing, corrupt, not a session state, or a
    conversation that could never be sent -- raises :class:`NoSession` after the
    file has been quarantined, so the caller starts fresh and the evidence of
    what went wrong is still on disk.
    """
    state = load_session(path)
    if state is None:
        if not os.path.exists(path):
            raise NoSession(f"{path} does not exist")
        # A file that is there but cannot be read as a session state (corrupt
        # JSON, or a state that is not a session): set it aside, so the evidence
        # survives and the next start is not stuck on it forever.
        detail = _quarantine(path, "it could not be read as a session state")
        raise NoSession(f"{path} is not a usable checkpoint ({detail})")
    saved_task = state.get("task")
    saved_task_text = saved_task if isinstance(saved_task, str) else None
    try:
        state["step"] = _step_of(state.get("step"))
    except ValueError as e:
        detail = _quarantine(path, f"an unusable step ({e})")
        raise NoSession(f"the checkpoint has an unusable step ({detail})") from e

    messages, replayed = replay_messages(
        state.get("messages"), task=task, system_prompt=system_prompt
    )
    if not replayed:
        # The checkpoint held nothing worth resuming: no saved turn survived
        # (head-only, or an incomplete trailing turn and nothing else -- a crash
        # before the first step, or a file that lost its turns). A head plus a
        # step number is not a conversation, so it is set aside and the run
        # starts fresh -- there is nothing in it to lose.
        detail = _quarantine(path, "no saved conversation to resume")
        raise NoSession(
            f"the checkpoint holds no conversation to resume from ({detail})"
        )

    resumed_step = state["step"] + 1
    note = f"the interrupted run stopped at step {resumed_step}"
    return ResumeState(
        messages,
        step=state["step"],
        # The conversation continues the one the checkpoint describes, not the
        # prompt typed at this start: that is what "resume where it left" means.
        task=saved_task_text or task,
        saved_task=saved_task_text,
        resumed_step=resumed_step,
        note=note,
    )


def replay_messages(
    messages: object,
    *,
    task: str,
    system_prompt: str | None = SYSTEM_PROMPT,
) -> tuple[list[ChatCompletionMessageParam], bool]:
    """Turn a checkpoint's ``messages`` into a history valid to send to the proxy.

    Returns ``(messages, replayed)``: the history to send, and whether any turn of
    the saved conversation is in it (``False`` when the checkpoint held nothing
    worth replaying -- a head only, or an incomplete trailing turn and nothing
    else -- so the caller sets the file aside and starts over rather than
    "resuming" a step number with no conversation behind it). Raises
    :class:`ValueError` for input that is not a session at all, so the caller can
    quarantine it.

    The history is rebuilt rather than passed through, for these reasons:

    * **A fresh head.** The system prompt and the task are taken from *this*
      run's configuration rather than from the checkpoint, and the saved turns
      are appended after them. A checkpoint that predates a change to the system
      prompt or to the task would otherwise hand the model a head it is no
      longer running on (see the module docstring).
    * **The trailing incomplete turn is dropped.** An assistant turn whose tool
      calls have no answers is not valid to send; dropping it makes the loop
      re-request that step.
    * **Anything orphaned is dropped, turn by turn.** A ``tool`` result whose
      answering assistant turn is gone (a checkpoint written by an older,
      buggier version, or truncated by hand) would be rejected by the proxy on
      every single start -- the same failure replayed forever -- so those turns
      go too, oldest first.

    Every turn that survives is replayed **verbatim**: no turn is dropped and
    nothing is summarised, so the steps the interrupted run took are exactly the
    steps the model sees again.
    """
    raw = _message_list(messages)
    try:
        saved = _messages_of(raw)
    except ValueError as e:
        # A file this loop could not have written: nothing in it can be trusted.
        raise ValueError(str(e)) from e

    saved = _drop_incomplete_tail(saved)
    saved = _drop_orphaned_turns(saved)
    # A checkpoint whose turns are only the two messages it opens with (its own
    # system prompt + task) holds no *conversation*: the head is rebuilt from this
    # run's configuration either way, so replaying it would hand the model the
    # same two messages it already has, under a saved step number.
    if len(saved) <= 2 and all(m.get("role") in ("system", "user") for m in saved):
        return _head(system_prompt, task), False
    # Drop the checkpoint's own head. The fresh head above already *is* one --
    # ``[system prompt, task]`` -- so keeping the saved pair too sent the model a
    # duplicated system prompt and a duplicated task on every resume (a run in
    # this repo replayed ``session replay [0] system`` and ``[2] system``, and
    # ``[3] user`` and ``[5] user``: two of each, ~1k tokens of it, plus a
    # conversation whose opening the model could not tell apart). The follow-up
    # path already stripped this pair (``agent.py:_continued_messages``); doing it
    # here means both paths agree, and it is where the duplicate head is created.
    saved = _drop_head(saved)
    # Stripping the head can leave nothing but a trailing incomplete/orphaned
    # fragment, so re-check that a *conversation* is left to send.
    if not _has_conversation(saved):
        return _head(system_prompt, task), False
    # The plain dicts read back from the checkpoint are the same chat messages the
    # loop sends (JSON round-trips them unchanged); the cast is only the type
    # checker being told so -- a checkpoint message that is not valid here would
    # already have been rejected by the validation above.
    return [
        *_head(system_prompt, task),
        *(cast(ChatCompletionMessageParam, m) for m in saved),
    ], True


def _drop_head(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return ``messages`` without a leading system-prompt + task pair.

    A checkpoint stores the whole conversation, head included (its system prompt
    and its task), and :func:`replay_messages` builds a *fresh* head from this
    run's configuration -- so the saved pair is redundant and, left in, a
    duplicate. Only a leading ``system``/``user`` pair is dropped: anything else
    (a conversation that starts on an assistant turn, a head already stripped by
    an older version) is left exactly as it is, because guessing at a task turn
    that is really part of the conversation would silently lose it.
    """
    if (
        len(messages) >= 2
        and messages[0].get("role") == "system"
        and messages[1].get("role") == "user"
    ):
        return messages[2:]
    return list(messages)


def _has_conversation(messages: list[dict[str, Any]]) -> bool:
    """Whether ``messages`` holds a turn the model has not already been told.

    ``False`` for a bare head (a system prompt and a task and nothing else):
    there is no work to hand back to the model, so a caller treats that as "no
    conversation to resume from" rather than replaying two messages it already
    has under a saved step number.
    """
    return any(m.get("role") not in ("system", "user") for m in messages)


def _head(system_prompt: str | None, task: str) -> list[ChatCompletionMessageParam]:
    """The head of a conversation: the system prompt and the task."""
    return [
        cast(ChatCompletionMessageParam, {"role": "system", "content": system_prompt}),
        cast(ChatCompletionMessageParam, {"role": "user", "content": task}),
    ]


def load_session(path: str) -> dict[str, Any] | None:
    """Return the saved session state, or ``None`` when there is none usable.

    ``None`` means either the file does not exist or it cannot be used -- a
    :func:`resume_state` call raises :class:`NoSession` for the same cases
    (with the reason), and every caller is expected to start (or restart) a
    fresh session in that case.
    """
    state = _read_state(path)
    if state is None:
        return None
    if not isinstance(state.get("messages"), list):
        return None
    return state


def handover(path: str) -> str:
    """Return the notes stored *in* a checkpoint, or ``""`` when it has none.

    A checkpoint normally carries none: the work log a run writes when it runs
    low on steps lives in ``config.py:HANDOVER_FILE`` next to it (one file, read
    by whoever resumes), because the checkpoint is rewritten after every step
    and is not the right place for a growing log. This reader is here so a
    checkpoint that *does* carry notes (an older or hand-written one) is still
    understood, and so the field can be read without quarantining the file --
    safe to call from a resume that is about to be rejected anyway.
    """
    state = _read_state(path)
    if state is None:
        return ""
    notes = state.get("handover")
    return notes.strip() if isinstance(notes, str) else ""


def _read_state(path: str) -> dict[str, Any] | None:
    """Return the JSON object stored at ``path``, or ``None`` for any failure."""
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            state = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    return state if isinstance(state, dict) else None


def clear_session(path: str) -> None:
    """Remove the session file (a no-op when it is already gone).

    A run that *finished* calls this: the checkpoint is gone, so the next start
    is a fresh one rather than a resume. It is unconditional on purpose -- the
    cleanup at the end of a run must clear the file whatever that run did, and
    skipping it for a run that never read one (``run_agent(..., resume=False)``)
    would leave a stale checkpoint behind to be replayed later.
    """
    try:
        os.remove(path)
    except OSError:
        return


def task_changed(task: str, saved_task: str | None) -> bool:
    """Whether ``saved_task`` differs from the prompt ``task`` this run uses.

    Used only to *report* that a resume is continuing a conversation about
    something else (the resume itself does not depend on it): the saved
    conversation is what the model has to see, whatever was typed at startup.
    """
    return bool(saved_task) and saved_task != task


def checkpoint_state(
    path: str,
    task: str,
) -> tuple[str | None, int, int]:
    """The (saved task, step, saved turn count) a checkpoint holds, or raise.

    The read-only view of ``session.json`` the ``/resume`` command reports
    before the loop starts: it goes through the same validation as
    :func:`resume_state` (a corrupt file quarantines like there, an incomplete
    trailing turn is dropped), but it never starts a run and never substitutes
    this run's head -- it reports what the *file* holds, so the operator can
    see what would be replayed. ``step`` is the step the loop re-enters (0-based,
    like :attr:`ResumeState.step`), ``turns`` the number of saved conversation
    turns (everything past the checkpoint's own two-message head). Raises
    :class:`NoSession` when there is nothing to resume from.
    """
    state = load_session(path)
    if state is None:
        if not os.path.exists(path):
            raise NoSession(f"{path} does not exist")
        detail = _quarantine(path, "it could not be read as a session state")
        raise NoSession(f"{path} is not a usable checkpoint ({detail})")
    saved_task = state.get("task")
    saved_task_text = saved_task if isinstance(saved_task, str) else None
    try:
        step = _step_of(state.get("step"))
    except ValueError as e:
        detail = _quarantine(path, f"an unusable step ({e})")
        raise NoSession(f"the checkpoint has an unusable step ({detail})") from e

    raw = _message_list(state.get("messages"))
    if raw is None:
        detail = _quarantine(path, "an unreadable message list")
        raise NoSession(f"the checkpoint has no message list ({detail})")
    try:
        saved = _messages_of(raw)
    except ValueError as e:
        detail = _quarantine(path, f"messages that are not chat messages ({e})")
        raise NoSession(
            f"the checkpoint holds messages that are not chat messages ({detail})"
        ) from e
    saved = _drop_incomplete_tail(saved)
    saved = _drop_orphaned_turns(saved)
    # A head-only checkpoint (or one whose only turns are its own head) holds no
    # conversation -- the same judgement ``resume_state`` makes.
    if len(saved) <= 2 and all(m.get("role") in ("system", "user") for m in saved):
        detail = _quarantine(path, "no saved conversation to resume")
        raise NoSession(
            f"the checkpoint holds no conversation to resume from ({detail})"
        )
    return saved_task_text, step, max(0, len(saved) - 2)


# --------------------------------------------------------------------------- #
# Helpers.
# --------------------------------------------------------------------------- #
def _quarantine(path: str, reason: str) -> str:
    """Move an unusable ``path`` aside and return a one-line ``reason; detail``.

    The checkpoint is *evidence*: it records what the run that went wrong had
    already done. Renaming it (``session.json.corrupt-<timestamp>``) keeps that
    out of the working tree -- the pattern is gitignored -- while leaving it on
    disk, and frees the path so the next start is a clean one. A file that cannot
    be moved (a read-only directory) is removed instead, so a broken checkpoint
    can never keep the agent from starting.
    """
    detail = _move_aside(path)
    logger.log(f"session checkpoint set aside ({reason}): {detail}")
    return f"{reason}; {detail}"


def _move_aside(path: str) -> str:
    """Rename ``path`` to ``path.corrupt-<timestamp>``, or remove it if that fails."""
    if not os.path.exists(path):
        return "the file was already gone"
    aside = f"{path}.corrupt-{time.time_ns()}"
    try:
        os.replace(path, aside)
    except OSError as e:
        # A checkpoint that cannot be moved must not be able to keep the agent
        # from starting either: remove it (and say so).
        try:
            os.remove(path)
        except OSError as remove_error:
            return (
                f"could not set it aside ({e}) or remove it "
                f"({remove_error}); it is left in place"
            )
        return f"could not set it aside ({e}); it was removed instead"
    return f"moved to {aside}"


def step_of(value: object) -> int:
    """Return the checkpoint's step as a non-negative ``int``.

    Public alias of :func:`_step_of`, used by callers that read a checkpoint
    without resuming it (the follow-up path in ``agent.py``, which continues an
    answered conversation and so needs its step number too, but not its
    "interrupted run" story).

    Raises :class:`ValueError` for anything that is not a step number (a
    truncated or hand-edited file): the caller quarantines the checkpoint rather
    than resuming at a nonsense step.
    """
    return _step_of(value)


def _step_of(value: object) -> int:
    """Return the checkpoint's step as a non-negative ``int``.

    Raises :class:`ValueError` for anything that is not a step number (a
    truncated or hand-edited file): the caller quarantines the checkpoint rather
    than resuming at a nonsense step.
    """
    if value is None or isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(0, value)
    if isinstance(value, float):
        return max(0, int(value))
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return 0
        try:
            return max(0, int(text))
        except ValueError:
            pass
    raise ValueError(f"not a step number: {value!r}")


def _message_list(messages: object) -> list[Any]:
    """Return the checkpoint's ``messages`` as a list (or raise ``ValueError``)."""
    if messages is None:
        return []
    if not isinstance(messages, list):
        # Not the list of chat messages a checkpoint holds: nothing here can be
        # trusted, so the caller quarantines the file rather than guessing. The
        # type is ``ValueError`` because that is what the caller catches and
        # reports; TRY004 would rather see ``TypeError``, but "wrong shape" here
        # is bad data read from a file, not a programming error by the caller.
        raise ValueError(f"the messages are a {type(messages).__name__}, not a list")  # noqa: TRY004
    return messages


def _messages_of(raw: Sequence[Any]) -> list[dict[str, Any]]:
    """Return the checkpoint's messages as plain dicts.

    Raises :class:`ValueError` when an entry is not a chat message at all (not an
    object, no ``role``): such a checkpoint was not written by this loop, so
    there is no reason to trust the rest of it -- the caller quarantines it.
    """
    saved: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        message = _message_of(item)
        if message is None:
            raise ValueError(f"message #{index} is not a chat message object")
        saved.append(message)
    return saved


def _message_of(item: object) -> dict[str, Any] | None:
    """Return one checkpoint message as a plain dict, or ``None`` when unusable.

    Only the chat-message fields are kept, and the tool calls are put back into
    the normalised shape (:func:`_tool_calls_of`), so a replayed turn is exactly
    the shape the loop builds and the SDK accepts.
    """
    if not isinstance(item, Mapping):
        return None
    message: dict[str, Any] = {key: item[key] for key in _MESSAGE_KEYS if key in item}
    role = message.get("role")
    if not isinstance(role, str) or not role.strip():
        return None
    tool_calls = _tool_calls_of(message.pop("tool_calls", None))
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return message


def _tool_calls_of(raw: object) -> list[ToolCall] | None:
    """Return a checkpoint's ``tool_calls`` in the normalised shape, or ``None``.

    A tool call that carries neither a name nor arguments is dropped, and so is
    a whole list that ends up empty: an assistant turn whose ``tool_calls`` is an
    empty list is not a tool-calling turn (and keeping an empty list would be
    indistinguishable from the field the loop writes for a turn that made no
    calls at all).
    """
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)):
        return []
    calls: list[ToolCall] = []
    for item in raw:
        call = _tool_call_of(item)
        if call is not None:
            calls.append(call)
    return calls or None


def _tool_call_of(item: object) -> ToolCall | None:
    """Return one tool call as ``{"id", "type", "function"}`` (or ``None``)."""
    if not isinstance(item, Mapping):
        return None
    function = item.get("function")
    if isinstance(function, Mapping):
        name = function.get("name")
        arguments = function.get("arguments")
        fn = {"name": name if isinstance(name, str) else "", "arguments": arguments}
    else:
        # Some proxies flatten the call (``{"name", "arguments"}`` at the top
        # level); accept that too rather than dropping the turn on the floor.
        fn = {
            "name": item.get("name") if isinstance(item.get("name"), str) else "",
            "arguments": item.get("arguments", ""),
        }
    if not fn["name"] and not fn["arguments"]:
        return None
    call_id = item.get("id")
    return (
        {"type": "function", "function": fn, "id": call_id}
        if isinstance(call_id, str) and call_id
        else {"type": "function", "function": fn}
    )


def _drop_incomplete_tail(saved: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop a trailing assistant turn whose tool calls have no answers.

    A crash between an assistant tool-call turn and its first tool result leaves
    exactly that state in the checkpoint. It is not valid to send -- and a proxy
    that rejects it would only put the checkpoint back -- so it is dropped and
    the loop re-requests the step instead.
    """
    while saved and _is_incomplete_assistant_turn(saved[-1]):
        saved.pop()
    return saved


def _is_incomplete_assistant_turn(message: Mapping[str, object]) -> bool:
    """Whether ``message`` is an assistant turn awaiting its tool answers."""
    if message.get("role") != "assistant":
        return False
    return bool(message.get("tool_calls"))


def _drop_orphaned_turns(saved: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove turns whose tool results are not answered, oldest first.

    ``_replay_valid`` (shared with :mod:`coding_agent.compaction`, which enforces
    the same invariant on its output) says whether the history can be sent at
    all. When it cannot, the *oldest* orphaning turn is dropped and the check
    repeated: dropping the oldest candidate keeps the conversation as intact as
    possible while leaving a prefix that is valid from the very first message,
    and the loop bounds the work by how many turns had to go.
    """
    while saved and not _replay_valid(saved):
        index = _first_orphaned_turn(saved)
        if index is None:  # pragma: no cover - defensive: the check said so
            break
        del saved[index]
    return saved


def _first_orphaned_turn(saved: list[dict[str, Any]]) -> int | None:
    """Index of the first turn that leaves a ``tool`` result unanswered.

    Scans message by message, tracking the ``tool_call_id`` values the assistant
    turns so far asked for: the first ``tool`` result that matches none of them
    is the orphan, and the turn it belongs to starts at the assistant message in
    front of the run of results (so dropping it drops the whole turn, not a
    result whose answer sits next to it).
    """
    answered: set[str] = set()
    index = 0
    while index < len(saved):
        message = saved[index]
        if message.get("role") == "assistant":
            answered = {str(_call_id(call)) for call in message.get("tool_calls") or []}
            index += 1
            continue
        if message.get("role") != "tool":
            index += 1
            continue
        call_id = message.get("tool_call_id")
        if isinstance(call_id, str) and call_id in answered:
            index += 1
            continue
        # An orphaned result: drop the whole turn (the assistant message whose
        # calls it should answer, when there is one). The results that follow it
        # answer the same calls, so they are checked by the next pass.
        start = index
        if start and saved[start - 1].get("role") == "assistant":
            start -= 1
        return start
    return None


def _call_id(call: object) -> object:
    """The ``id`` of a tool call (``""`` when it carries none)."""
    if isinstance(call, Mapping):
        call_id = call.get("id")
        if isinstance(call_id, str):
            return call_id
    return ""


def _plain(messages: Sequence[Any]) -> list[Any]:
    """Return ``messages`` as plain JSON-serialisable dicts.

    The loop builds chat messages out of the SDK's TypedDicts, which are plain
    dicts at runtime; going through ``Mapping`` keeps :func:`save_session`
    working for anything dict-shaped (including the dicts the tests build)
    without a ``default=str``-driven surprise in the file.
    """
    plain: list[Any] = []
    for message in messages:
        if isinstance(message, Mapping):
            plain.append(dict(message))
        else:  # pragma: no cover - defensive: the loop always appends dicts
            plain.append(message)
    return plain
