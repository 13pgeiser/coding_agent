"""The tool-calling agent loop.

A small, hand-rolled loop that repeatedly asks the local LLM for the next step
and executes any tools it requests until it stops asking for tools.

Output is rendered with the ``rich`` library so the three kinds of console
output are visually distinct -- the model's *reasoning* (its "thinking"), each
tool *call/result* as a step, and the final *answer* to the user:

* **Reasoning** is shown in its own **titled panel** (``Thinking``), with a
  blue border, so it reads as a private stream of thought that is *clearly
  separated* from tool output. Rendering it inline would let the model's
  thoughts bleed into the tool-output panel -- the very blur the docs warn
  against -- so it always stays in its own panel, *before* the tool call. The
  panel is nonetheless updated **live** as the reasoning streams in (a
  ``rich`` ``Live`` display in ``_run_completion``): it appears as soon as the
  first fragment arrives and grows in place on every later fragment, so a long
  thinking phase visibly progresses instead of looking like a hang, and the
  completed panel is left in place when the step's stream ends.
* **Spinner.** While a step waits on the proxy -- before any fragment has
  streamed in -- a subtle animated ``rich`` spinner with a live
  elapsed-time readout is shown (a ``Live`` display with ``auto_refresh``),
  so the wait between steps feels responsive instead of silent. It is
  replaced by the live Thinking panel as soon as reasoning starts streaming,
  and it is skipped entirely on non-terminal consoles (pipes, captures,
  tests), where the output is unchanged.
* **Steps** are grouped with ``rich`` horizontal rules and every tool call /
  result is wrapped in a ``rich`` panel with a coloured title, so the command
  output is obvious at a glance. The call line shows the JSON arguments in
  yellow, and ``run_shell`` output is coloured by section: ``STDOUT`` in
  green, ``STDERR`` in red (see ``_style_tool_output``).
* The final **answer** is shown in its own panel.
* **Context** usage is reported on every step as the *footer* of the step's
  panel (``Step N · Context: used / max tokens (pct%)``): when the proxy
  reports ``usage`` in the stream (asked for via
  ``stream_options: {"include_usage": true}``) the loop shows the proxy's own
  count; otherwise it falls back to counting locally with tiktoken (see
  :mod:`coding_agent.tokenizer`).

A tool's full output is fed back to the model unless it exceeds
``config.py:OUTPUT_MARGIN`` tokens, in which case the model gets a clear error
message instead (see ``coding_agent.tools.impl._bound_output``); only what is
printed to the console is line-capped (see ``config.py:TOOL_OUTPUT_MAX_LINES``).
"""

import json
import logging
import os
import time
from collections.abc import Mapping
from typing import cast

from openai import APIConnectionError, APIError, APITimeoutError
from openai.types import CompletionUsage
from openai.types.chat import ChatCompletionMessageParam
from rich.console import Console
from rich.live import Live
from rich.markup import escape
from rich.panel import Panel
from rich.spinner import Spinner
from rich.text import Text

from . import config, logger, proxy, session
from .compaction import CompactionResult, compact_conversation
from .config import (
    BASE_URL,
    COMPACT_MARGIN,
    HANDOVER_FILE,
    MAX_API_ERRORS,
    MAX_CONTEXT,
    MAX_EMPTY_TURNS,
    MAX_STEPS,
    REASONING_EFFORT,
    SESSION_FILE,
    STEP_WARN_FRACTION,
    STREAM_TIMEOUT,
    TIMEOUT,
    TOOL_OUTPUT_MAX_LINES,
    client,
)
from .prompts import SYSTEM_PROMPT, handover_prompt
from .thinking_panel import thinking_panel
from .tokenizer import tokens_in_messages
from .tools import TOOLS, execute_tool

# Whether to ask the proxy to report token usage in the final stream chunk
# (``stream_options: {"include_usage": true}``). Disabled permanently after the
# first request the proxy rejects for the unsupported parameter, so the loop
# then falls back to counting locally instead of failing every step.
_STREAM_USAGE_ENABLED = True

# Set by ``_run_completion`` when the proxy rejects the ``reasoning_effort`` it
# was given: that request is retried once without the parameter, and the loop
# reads this flag right after the call so it stops sending an effort for every
# remaining step (the model's own reasoning setting is used instead).
last_reasoning_effort_dropped = False

# The ``finish_reason`` the proxy reported for the last completion (e.g.
# ``"stop"``, ``"length"``). Set by ``_run_completion`` and read by the loop
# right after each call: ``"length"`` means the model was cut off mid-response
# (typically mid-arguments of a tool call), so the loop can tell the model its
# response was truncated through the tool result channel instead of letting a
# ``JSONDecodeError`` escape the loop.
last_finish_reason: str | None = None

# The system prompt lives in ``coding_agent/prompts.py`` (so the session
# replay can read it without importing this module -- see
# ``coding_agent.session.resume_state``); it is re-exported here because this
# is where the loop that uses it is defined.
__all__ = ["SYSTEM_PROMPT", "StepBudget", "StreamTimeoutError", "run_agent"]

# A normalised assistant message (dict) carrying any tool calls the model made,
# ready to append to the conversation history.
AssistantMessage = dict

# How many entries one handover's work log carries (see :class:`StepBudget`).
# Bounded so the notes cannot grow without limit on a run that spends thousands
# of steps (the log is written to a file, but it is also what the operator reads
# and what the next run is handed).
HANDOVER_MAX_ENTRIES = 40

# Bounds on one work-log entry (characters): a tool's arguments and its result
# can each be thousands of characters, and the handover is a *summary* a
# successor reads. The full text of every call is in ``log.txt`` (uncapped by
# design); these are the bounds on what the handover carries.
HANDOVER_ARG_CHARS = 300
HANDOVER_RESULT_CHARS = 600


class StepBudget:
    """Track how much of ``max_steps`` the run has used, and hand the rest over.

    The step cap is the run's *backstop*: a run normally finishes because the
    model stopped asking for tools, so the cap is only ever reached by a stuck
    or exceptionally long task -- and reaching it used to be a dead end (the
    loop printed "Reached maximum steps" and **deleted** the checkpoint, so the
    next start began from scratch with nothing to go on).

    This object turns that ending into a handover instead. It keeps the work log
    of the steps since the last handover, and at
    ``max_steps * config.STEP_WARN_FRACTION`` it reports how much is left; at the
    threshold it *and* when the cap is actually reached it writes that log to
    ``config.HANDOVER_FILE`` -- next to the checkpoint, which the cap then keeps
    instead of deleting -- so the run that resumes receives the notes as a user
    turn and carries on with what its predecessor did.

    The guard never stops a run: it only ever adds information.
    """

    def __init__(
        self,
        max_steps: int,
        *,
        task: str,
        handover_file: str | None = None,
        warn_fraction: float | None = STEP_WARN_FRACTION,
    ) -> None:
        self.max_steps = max_steps
        self.task = task
        self.handover_file = HANDOVER_FILE if handover_file is None else handover_file
        self.warn_fraction = warn_fraction
        # The threshold step (1-based) at which the run starts warning, and the
        # step (1-based) at which the handover is due; ``None`` when disabled.
        self.warn_at = self._threshold(warn_fraction)
        self.handover_at = self._threshold(warn_fraction) if warn_fraction else None
        self.entries: list[str] = []
        self.step = 0
        self.warned = False
        self.handed_over = False
        # Whether a handover is still due (the operator's copy unwritten). The
        # checkpoint copy is refreshed on every later step instead, so the run
        # always hands over its *latest* state rather than the state at the
        # threshold -- and the operator is not told the same thing twice.
        self.pending = self.handover_at is not None
        # The text of the last handover written (``""`` until one is): what the
        # operator's file holds, kept here so a caller can see it without
        # re-reading the file.
        self.last_notes: str = ""

    # -- the budget ------------------------------------------------------- #
    def _threshold(self, fraction: float | None) -> int | None:
        """The step (1-based) the guard fires on, or ``None`` when disabled."""
        if not fraction or fraction <= 0 or self.max_steps <= 0:
            return None
        return max(1, min(self.max_steps, int(self.max_steps * fraction)))

    @property
    def left(self) -> int:
        """Steps left after ``step`` of them (never negative)."""
        return max(0, self.max_steps - self.step)

    def due(self, step: int) -> bool:
        """Whether a handover is due at ``step`` (the operator's copy pending).

        Once written it stays ``False`` -- the checkpoint copy is refreshed on
        every later step instead (see :meth:`pending`), so the operator is not
        told the same thing over and over.
        """
        due_at = self.handover_at
        return (
            self.pending
            and not self.handed_over
            and due_at is not None
            and step >= due_at
        )

    # -- the work log ----------------------------------------------------- #
    def record(self, line: str) -> None:
        """Add one completed piece of work to the log the handover carries.

        ``line`` is already bounded by the caller (an argument and a result can
        each be thousands of characters), and the oldest entries are dropped once
        the log holds more than ``HANDOVER_MAX_ENTRIES`` of them, so the notes
        stay bounded however long the run gets.
        """
        if not line.strip():
            return
        self.entries.append(line)
        overflow = len(self.entries) - HANDOVER_MAX_ENTRIES
        if overflow > 0:
            del self.entries[:overflow]

    def render(self, *, step: int) -> str:
        """Render the work log as the handover text (Markdown).

        ``step`` is the (1-based) step the notes are written at: one rendering
        of what the run did, for the model that resumes and for the operator
        watching.
        """
        steps_left = max(0, self.max_steps - step)
        lines = [
            "# Handover from the previous run",
            "",
            f"- **Task**: {self.task.strip() or '(none)'}",
            f"- **Stopped after step**: {step} of {self.max_steps}",
            f"- **Steps left of that budget**: {steps_left}",
            "",
            "## What this run did",
            "",
        ]
        if self.entries:
            lines.extend(self.entries)
        else:
            lines.append("(no tool calls were recorded)")
        lines.extend(
            [
                "",
                "## Carrying on",
                "",
                "The conversation this run built up is replayed to you, so you",
                "are continuing it rather than starting over: pick the work up",
                "where these notes stop, verify the current state of the tree",
                "before assuming anything above still holds, and use the",
                "remaining steps for what is left rather than re-doing it.",
                "",
            ]
        )
        return "\n".join(lines)

    def write(self, *, step: int) -> str:
        """Write the handover file, remember the notes, return them.

        The file is the operator's copy *and* the way a later run finds the
        notes; the in-memory copy is how a run that ends here (the cap, a
        Ctrl-C) passes them to the run that resumes from its checkpoint within
        this process. A handover that cannot be written is not worth stopping
        for -- the notes are still delivered in memory -- so any OS error is
        logged and the run carries on.
        """
        text = self.render(step=step)
        self.handed_over = True
        self.last_notes = text
        try:
            with open(self.handover_file, "w", encoding="utf-8") as f:
                f.write(text)
        except OSError as e:
            logger.log(
                f"step {step}: the handover file could not be written "
                f"({e.__class__.__name__}: {e}); the notes are handed over in "
                "memory instead"
            )
            return text
        logger.log(
            f"step {step}: handover written to {self.handover_file} "
            f"({len(self.entries)} work-log entr"
            f"{'y' if len(self.entries) == 1 else 'ies'}, "
            f"{self.left} step(s) left of {self.max_steps})"
        )
        return text

    def warn(self, *, step: int) -> None:
        """Print the "running low on steps" warning, at most once per run."""
        if self.warned or self.warn_at is None or step < self.warn_at:
            return
        self.warned = True
        logger.log(
            f"step {step}: {self.left} of {self.max_steps} steps left "
            f"({self.warn_at} reached); a handover is due at step "
            f"{self.handover_at}"
        )


def run_agent(
    task: str,
    max_steps: int | None = None,
    session_file: str | None = None,
    resume: bool = True,
    force_compact: bool = False,
    followups: list | None = None,
) -> None:
    """Drive the agent on ``task``, returning when it stops requesting tools.

    ``max_steps`` defaults to ``config.py:MAX_STEPS`` (500). ``session_file``
    defaults to ``config.py:SESSION_FILE``.

    **Follow-up prompts (``followups``).** The interactive mode asks the user
    for a follow-up after each answer (see ``coding_agent.cli``); every follow-up
    is appended to ``followups`` (a list owned by the caller) as a plain string.
    A follow-up is only ever recorded -- it never changes this run: the run is
    over when the answer is printed, and the caller starts the *next* run with
    the follow-up as its task. The parameter also exists so the caller can tell
    whether the run was started interactively at all (``followups is not None``),
    which is how the cli decides to ask again instead of exiting.

    A run with a follow-up slot does **not** remove its checkpoint on a clean
    finish: the answered conversation is what the *next* run replays, or the
    follow-up would reach the model without the context it refines (a finished
    run only removes the file when no follow-up can come -- ``followups is None``).

    **A follow-up continues the conversation, it does not restart the tool.** The
    checkpoint a run with a follow-up slot finds is *not* the interrupted run of
    a previous start -- it is the conversation the previous run of *this* session
    just answered, kept deliberately (see above). So this run does **not** resume
    from it: it continues the answered conversation (the checkpoint's turns are
    replayed, with the follow-up as the task the model is asked) and it starts at
    the **last** step of that conversation rather than at the step number the
    checkpoint happens to carry. Resuming here was the bug: the tool "resumed" a
    session nobody had interrupted, re-entered an interrupted-looking step, and
    told the operator about a run that had never gone wrong.

    **Session resuming.** After every assistant turn and every tool result the
    conversation state (task, current step, full message history) is
    checkpointed to ``session_file`` (see :mod:`coding_agent.session`). If a
    previous run left one behind, that run *went wrong*, and the next start treats
    the checkpoint as the conversation to continue:
    :func:`coding_agent.session.resume_state` replays the saved turns -- every
    assistant turn, tool call and tool result -- into the history handed to the
    model, so the previous steps really are sent again and the context is back in
    its previous state, and the loop re-enters the saved step. A finished run
    removes the file so the next run starts fresh.

    The resume does **not** depend on the prompt typed at startup: the saved
    conversation is what the model has to see, so a different prompt no longer
    discards the history (doing so used to throw away a whole interrupted run).
    The head is rebuilt from this run's system prompt and task, and a prompt that
    is not already part of the conversation is appended to it as a user turn --
    delivered to the model like any other prompt, but never able to orphan a tool
    result. ``resume=False`` forces a fresh start without reading (or removing)
    the file.

    **``force_compact``.** ``True`` makes the first step of the run compact the
    conversation *before* it is requested, even when it still fits the token
    budget -- the ``/compact`` command's job (see ``coding_agent.cli``). The
    forced compaction runs the same strategy ladder and the same verification as
    the budget-triggered one, and a failure is a warning, never a dead run.

    **Ctrl-C is handled gracefully in the loop.** A ``KeyboardInterrupt``
    mid-run is caught, a clean abort message is logged and printed, and the
    checkpoint is (re)written with the conversation as it stands -- trimmed
    back to a replay-valid state when the signal lands mid-step (see
    :func:`_abort_resume_step`) -- so the next start resumes exactly where the
    run stopped. The interrupt is then re-raised, so the process still exits
    non-zero.

    Everything the run does is appended to the log file (``config.py:LOG_FILE``)
    by :mod:`coding_agent.logger` -- discovery, every step, full reasoning and
    tool output (uncapped), compaction, and every stop reason. Any exception
    that escapes the loop is logged with its full traceback, then re-raised
    (the session file is left in place, so the interrupted run can be resumed).
    """
    if max_steps is None:
        max_steps = MAX_STEPS
    if session_file is None:
        session_file = SESSION_FILE

    # The run's step budget: what it warns about, when the handover is due, and
    # (at the cap) what it leaves behind so the next start can carry on. See
    # ``config.py:STEP_WARN_FRACTION`` and :class:`StepBudget`. Named apart from
    # the per-step *token* budget (``max_context - COMPACT_MARGIN``) below, which
    # is a different thing entirely.
    #
    # The handover is written *next to the checkpoint* -- deliberately derived
    # from ``session_file`` rather than read from ``config.HANDOVER_FILE``: the
    # two are one unit of state (the notes only make sense for the run that
    # checkpoint belongs to), and a run pointed at a throwaway checkpoint (a
    # test, another working directory) must not write into this one's tree.
    steps = StepBudget(
        max_steps,
        task=task,
        handover_file=os.path.join(os.path.dirname(session_file) or ".", HANDOVER_FILE),
        # Read from the config *here*, at run time, rather than relying on the
        # class default (which is bound when this module is imported): the knob
        # has to be live so an operator (or a test) can turn the guard off.
        warn_fraction=config.STEP_WARN_FRACTION,
    )

    logger.log(f"agent run started (cwd={os.getcwd()}, max_steps={max_steps})")
    logger.log(f"Task:\n{task}")

    console = Console()
    console.rule("[b]Coding Agent[/b]", style="bold blue")

    # A run that is *asked* for a follow-up (the interactive loop, see
    # ``coding_agent.cli:_run_interactively``) continues a conversation this
    # session has already answered -- it is not a restart of an interrupted one.
    # The checkpoint it finds is the conversation the previous run of this
    # session answered and deliberately kept (see the docstring), so the "the
    # previous run did not finish" resume does not apply: the follow-up continues
    # that conversation (its turns are replayed, the follow-up is the task the
    # model is asked) instead of re-entering the step of a run that was never
    # interrupted.
    continue_conversation = followups is not None
    # Whether the previous run's handover notes are still relevant to this run.
    # They are the work log of the run that lost its step, so they are only worth
    # delivering when this run is a *successor* of that run: a follow-up continues
    # the conversation the notes belong to, and a handover for a run that was
    # never interrupted would only confuse the model (and the console).
    wants_handover = resume and not continue_conversation

    # The previous run's handover, if it left one. Read *here*, before the
    # resume below: the notes are what the run before this one did, and they are
    # worth delivering even when its checkpoint could not be resumed from (a
    # corrupt file is quarantined, a head-only one holds no conversation) -- in
    # that case they are the only record of the work that was lost.
    incoming_handover = read_handover(steps.handover_file) if wants_handover else ""

    # Session resuming: a checkpoint left behind by an earlier run means that
    # run went wrong, so replay its conversation and continue at the step it
    # stopped on instead of restarting from scratch (see
    # ``coding_agent.session.resume_state``, which also quarantines anything it
    # cannot turn back into a conversation valid to send).
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]
    start_step = 0
    if continue_conversation:
        # A follow-up run: the checkpoint holds the conversation this session
        # already answered, so it is *continued*, not resumed -- no "the previous
        # run did not finish" story, no re-entering of an interrupted step. The
        # saved turns are replayed verbatim (the model has to see what it did) and
        # the follow-up is delivered as the task of that conversation.
        try:
            saved = session.load_session(session_file)
        except OSError as e:  # pragma: no cover - defensive
            saved = None
            logger.log(f"the answered conversation could not be read ({e})")
        if saved is None:
            # Nothing to continue (no checkpoint at all, or one that cannot be
            # read): the follow-up simply starts a fresh run on its own task.
            logger.log(
                f"no answered conversation to continue from {session_file}; the "
                "follow-up starts a fresh run"
            )
            console.print(
                f"[dim]No answered conversation to continue from "
                f"{session_file}; this follow-up starts a fresh run.[/dim]"
            )
        else:
            # The checkpoint is read as a conversation, not as a resume point:
            # ``_continued_messages`` rebuilds it with this run's head and the
            # follow-up appended, and the step the loop re-enters is the *last*
            # step of that conversation (nothing was interrupted, so there is no
            # step to re-enter).
            messages, start_step = _continued_messages(
                saved, task, session_file, console=console
            )
    elif resume:
        try:
            saved = session.resume_state(session_file, task)
        except session.NoSession as e:
            # The checkpoint has been set aside, so this start is a clean one.
            # The reason is reported rather than swallowed: a checkpoint that
            # cannot be read means the earlier run did not finish the way it
            # should have.
            logger.log(f"no session to resume from {session_file}: {e}")
            console.print(f"[dim]No session to resume from: {e}[/dim]")
            if incoming_handover:
                # No conversation to replay, but the notes of the run that lost
                # it are still here -- and they are the *only* record of that
                # work left. Deliver them to the model rather than dropping them
                # with the checkpoint: the run starts fresh, but it starts
                # knowing what the previous one had already done.
                _append_handover(messages, incoming_handover, step_no=1)
                console.print(
                    "[dim]The previous run's handover has no conversation to "
                    "resume from; its notes are still delivered to the model as "
                    "a user turn, so the work it did is not lost.[/dim]"
                )
        else:
            messages = saved.messages
            start_step = saved.step
            logger.log(
                f"session resumed: replayed {len(messages)} message(s) from "
                f"{session_file}, continuing at step {start_step + 1} "
                f"({saved.note})"
            )
            # Say plainly that the checkpoint was there -- it only exists because
            # the earlier run did not finish -- and what was replayed from it.
            console.print(
                f"[yellow]Resuming[/yellow] from [b]{session_file}[/b]: the "
                "previous run did not finish (the file is only left behind when "
                "a run goes wrong)."
            )
            console.print(
                f"[dim]Replayed {len(messages)} message(s) of the saved "
                f"conversation and continuing at step {start_step + 1}; "
                f"{saved.note}.[/dim]"
            )
            if session.task_changed(task, saved.saved_task):
                # The resume ignores the current prompt (the saved conversation is
                # what the model has to see), so say that this run is continuing a
                # conversation about something else rather than doing it silently.
                console.print(
                    "[dim]The saved conversation is about a different prompt than "
                    "the one typed at this start; it is replayed as it is and the "
                    "new prompt is appended to it as a user turn.[/dim]"
                )
                logger.log(
                    "the resumed conversation was about a different prompt: the "
                    f"saved task starts {saved.saved_task!r}, this start's task "
                    f"starts {task[:120]!r}"
                )
            if task not in _message_texts(messages):
                # The prompt typed at this start did not survive the replay as a
                # user turn of its own (the conversation already carries it when
                # the checkpoint was taken on this very prompt), so append it: the
                # model has to be told what is being asked of it now, and a new
                # user turn can never orphan a tool result (it is inserted before
                # the trailing assistant/tool block, see ``_append_prompt``).
                _append_prompt(messages, task, step_no=start_step + 1)
                console.print(
                    "[dim]The prompt typed at this start is not in the replayed "
                    "conversation; it is appended as a user turn (step "
                    f"{start_step + 1}).[/dim]"
                )
            if incoming_handover:
                # The interrupted run ran low on steps (or hit the cap) and left
                # its work log behind: hand it to the model as its own user turn,
                # so this run continues the work with the notes its predecessor
                # wrote instead of rediscovering the tree. The notes come from
                # the handover file next to the checkpoint -- the one copy both a
                # same-process and a later-process successor can read (the
                # checkpoint itself never carries a work log: it is rewritten
                # after every step). The turn goes at the end of the replayed
                # conversation, so the notes are the last thing the model reads
                # before it carries on.
                _append_handover(messages, incoming_handover, step_no=start_step + 1)
                console.print(
                    "[dim]The previous run left a handover (it ran low on "
                    "steps); its notes are delivered to the model as a user "
                    "turn.[/dim]"
                )
            # Hand the replayed steps to the model again, and record them doing
            # so: every replayed turn is logged uncapped (exactly like a live
            # one), so ``log.txt`` shows the conversation the resumed run is
            # really working from -- the evidence that the steps went back in.
            _log_replayed_messages(messages)

    # The step currently in flight; a Ctrl-C abort records it in the checkpoint
    # (the loop re-binds ``step`` on every iteration, so this starts at the
    # step a resumed run would re-enter). ``assistant_step`` is the step that
    # requested the last assistant turn in ``messages``: the abort handler
    # needs it to know which step a completed trailing conversation belongs to
    # (a Ctrl-C at the start of a step and one right after the previous step
    # finished look identical in the conversation alone).
    step = start_step
    assistant_step = start_step

    # The conversation's size, measured the way the proxy measures it (see
    # :class:`PayloadSize` and ``config.py:TRUST_PROXY_TOKENS``). Empty until the
    # first step counts it: before any request has been sent nothing is known.
    size = PayloadSize()

    try:
        # Discover the proxy's model, context window, and reasoning support once,
        # up front. These calls hit the network, so if the proxy is not up (or a
        # wedged proxy never answers) they fail with ``APIConnectionError`` --
        # catch that and tell the operator what to bring up instead of dumping a
        # raw SDK traceback.
        try:
            # When ``config.py:MODEL`` is unset (the default) the proxy's first
            # exposed model is used -- see ``coding_agent.proxy.resolve_model`` --
            # so the loop works against whatever proxy is running at ``base_url``
            # without a hardcoded name.
            model = proxy.resolve_model()
            console.print(f"[dim]Proxy[/dim] model: [b]{model}[/b]")
            logger.log(f"resolved model: {model}")

            # Discover the proxy's context window (in tokens) once, up front, so
            # the loop knows the model's budget without hard-coding it in
            # config.py:MODEL.
            max_context = proxy.resolve_max_context(model)
            if MAX_CONTEXT:
                max_context = min(max_context, MAX_CONTEXT)

            console.print(
                f"[dim]Proxy[/dim] context window: [b]{max_context} tokens[/b]"
            )
            logger.log(f"proxy context window: {max_context} tokens")

            # Resolve the reasoning effort for this model *before* anything is
            # sent: ``None`` when the model does not support reasoning, and --
            # whenever the configured ``REASONING_EFFORT`` cannot be verified as
            # supported -- a level the model accepts, or no effort at all (see
            # ``coding_agent.proxy.resolve_reasoning_effort``). Sending a level
            # the model's chat template rejects fails *every* completion, so the
            # check happens here, at startup, and the run continues with the
            # model's own reasoning setting instead of aborting.
            reasoning_effort = proxy.resolve_reasoning_effort(model, REASONING_EFFORT)
            configured = (REASONING_EFFORT or "").strip().lower()
            resolved = (reasoning_effort or "").strip().lower()
            if configured and resolved != configured:
                # The configured effort is not what will be sent: warn the
                # operator (on the console and in the log) rather than silently
                # overriding their configuration, but never stop the run.
                using = f"{reasoning_effort!r}" if reasoning_effort else "none"
                console.print(
                    f"[yellow]Warning[/yellow]: reasoning effort "
                    f"{REASONING_EFFORT!r} is not supported by "
                    f"[b]{model}[/b]; continuing with {using} "
                    "(the model's own reasoning setting)."
                )
                logger.log(
                    f"configured reasoning effort {REASONING_EFFORT!r} is not "
                    f"supported by {model}; continuing with {using}"
                )
            if reasoning_effort:
                console.print(
                    f"[dim]Proxy[/dim] reasoning effort: [b]{reasoning_effort}[/b]"
                )
                logger.log(f"reasoning effort: {reasoning_effort}")
        except APIConnectionError as e:
            # The proxy did not answer at all (not up, or a wedged proxy that
            # accepted the connection and never sent anything). Tell the operator
            # exactly what to bring up, then re-raise: the outer handler logs the
            # crash and the process still exits non-zero.
            console.print(
                f"[red]Proxy not reachable at {BASE_URL}[/red] "
                f"({e.__class__.__name__}: {e}). The agent needs an "
                f"OpenAI-compatible server running there before it can start "
                f"(e.g. vLLM / llama.cpp / FastFlowLM); bring one up and try "
                f"again. Running your engine on another port? Set "
                f"OPENAI_BASE_URL to point the agent at it."
            )
            logger.log(f"proxy not reachable at {BASE_URL}: {e}")
            raise

        # Count consecutive empty turns (reasoning with no content) so the loop
        # can give up retrying after ``MAX_EMPTY_TURNS`` and fall back to showing
        # the reasoning it did produce as the answer.
        empty_turns = 0
        # Count consecutive proxy failures (a connection error or an SDK error
        # the in-step recoveries do not cover) so a persistently broken proxy
        # ends the run after ``MAX_API_ERRORS`` steps instead of retrying every
        # step forever; any step that completes resets it (see
        # ``config.py:MAX_API_ERRORS``).
        api_errors = 0

        for step in range(start_step, max_steps):
            # The 1-based step number every log line, panel and checkpoint uses.
            # Bound once here (rather than recomputing ``step + 1`` thirty times
            # in the body) so the step budget below -- which is counted in these
            # same numbers -- can never drift out of agreement with what is
            # printed or written to the checkpoint.
            step_no = step + 1
            steps.step = step_no
            # Token size of the conversation at the start of this step; the
            # per-step context display adds on what the step appends (see
            # ``PayloadSize``). ``size`` carries the *proxy's* measurement of
            # this conversation across steps, so the compaction trigger below
            # budgets against the same number the console prints (see
            # ``config.py:TRUST_PROXY_TOKENS``).
            sent_tokens = tokens_in_messages(messages)
            size.local = sent_tokens
            logger.log(
                f"step {step_no}: requesting completion "
                f"({sent_tokens:,} tokens of conversation sent)"
            )
            # Tell the operator how much of the step budget is left, once, on
            # the way to the cap -- so a long run is never a surprise (see
            # ``config.py:STEP_WARN_FRACTION``).
            steps.warn(step=step_no)

            # One number for "how much of the context window is left for the
            # conversation", shared by the compaction below and the check after
            # it: the two used to compute it separately, so a change to the
            # margin reached one and not the other and the loop could quietly
            # stop protecting the budget. ``config.compact_budget`` is now the
            # single definition, and the margin *scales with the payload* (see
            # ``config.py:COMPACT_MARGIN_FACTOR``) -- a fixed 32,768 was smaller
            # than the tokenizer/proxy gap the loop had already measured.
            budget = config.compact_budget(max_context, sent_tokens)

            # Before requesting the next step, make sure the conversation still
            # fits within the proxy's context budget. Once the budget is spent,
            # compact (compressing the older turns) so the model can keep the
            # task going without overflowing the context window. ``force`` is
            # the ``/compact`` command: it compacts on the first step even when
            # the conversation still fits.
            #
            # ``used_tokens`` is the proxy's measurement of this payload (or the
            # local count when it has reported none), which is the number the
            # per-step display shows: the trigger used to decide on a tiktoken
            # count that ran 17.5% *below* what the proxy saw, so a conversation
            # that was already past the context window read as having headroom
            # and compaction never fired.
            _maybe_compact(
                console,
                messages,
                max_context,
                model=model,
                budget=budget,
                used_tokens=(
                    size.sync(tokens_in_messages(messages))
                    if config.TRUST_PROXY_TOKENS
                    else None
                ),
                # The forced compaction (``/compact``) runs before the *second*
                # step: the first step always starts from the bare head (the
                # system prompt + the task, or a replayed conversation), and
                # compaction needs the first step's turns to compress.
                force=force_compact and step > start_step,
            )

            # Re-measure the payload in *tokens* after compaction: token size per
            # turn is uneven, so a compaction's reduced message count is no proof
            # that the payload now fits the budget (and ``sent_tokens`` was taken
            # before compaction, so it is stale once history was replaced).
            #
            # A compaction replaced the history, so the proxy's measurement of
            # the *old* one no longer describes what will be sent: drop it and
            # let the next completion's usage re-establish it. Keeping a stale
            # large number would keep warning about a payload that is gone.
            sent_tokens = tokens_in_messages(messages)
            size = PayloadSize(sent_tokens)
            if sent_tokens > budget:
                logger.log(
                    f"conversation is still over the compaction budget after "
                    f"compaction ({sent_tokens:,} / {budget:,} tokens); the "
                    "protected turns (system prompt, task, replay-valid recent "
                    "suffix) cannot be dropped further, so continuing on the "
                    "reduced payload"
                )
                console.print(
                    f"[yellow]Warning[/yellow]: the conversation is still over "
                    f"the compaction budget after compaction "
                    f"({sent_tokens:,} / {budget:,} tokens); the protected "
                    "recent turns cannot be dropped further, so the request is "
                    "sent on the reduced payload.",
                    justify="center",
                )

            try:
                message, reasoning, usage = _run_completion(
                    console, messages, reasoning_effort, model, step_no=step + 1
                )
            except StreamTimeoutError as e:
                # The step exceeded ``config.STREAM_TIMEOUT`` in total: the
                # stream was closed and nothing was appended to the history
                # (the assistant turn is added only after a successful
                # completion). Tell the operator, log it, and keep going --
                # the checkpoint is untouched (it still holds the state
                # before this step), so the same step is retried and a crash
                # now resumes here too. A step that times out is a slow or
                # wedged proxy, not a broken conversation, so the loop does
                # not tell the model anything (there is no tool result to
                # carry the message); the retry is what recovers the run.
                logger.log(
                    f"step {step + 1}: completion timed out after "
                    f"{STREAM_TIMEOUT:.0f}s ({e}); retrying the step"
                )
                session.save_session(
                    session_file, task=task, step=step, messages=messages
                )
                console.print(
                    f"[yellow]Step {step + 1} timed out[/yellow] "
                    f"({STREAM_TIMEOUT:.0f}s, config.STREAM_TIMEOUT); "
                    "retrying the step.",
                    justify="center",
                )
                api_errors = 0
                continue
            except APITimeoutError as e:
                # The SDK's per-phase timeout fired (the proxy accepted the
                # connection but went silent mid-request -- ``config.TIMEOUT``).
                # Same handling as a total stream timeout: the checkpoint still
                # holds the state before this step (nothing was appended), so
                # the step is retried and a crash now resumes here too.
                # Bounded like every other failure (see ``api_errors`` below):
                # a wedged proxy costs one step per failure, never the run.
                logger.log(
                    f"step {step + 1}: proxy request timed out "
                    f"(config.TIMEOUT={TIMEOUT:.0f}s): {e}; retrying the step"
                )
                console.print(
                    f"[yellow]Step {step + 1} request timed out[/yellow] "
                    f"({TIMEOUT:.0f}s, config.TIMEOUT); retrying the step.",
                    justify="center",
                )
                api_errors += 1
                if not _api_error_retry(api_errors, step, e, console):
                    return
                continue
            except (APIConnectionError, APIError) as e:
                # The proxy failed the request outright (refused the connection
                # mid-run, an SDK-level error the in-step recoveries in
                # ``_run_completion`` do not cover). Local proxies flap, so a
                # single failure is retried like a stream timeout -- but only
                # for a bounded number of *consecutive* steps
                # (``config.MAX_API_ERRORS``): a persistently broken proxy
                # ends the run instead of retrying every step forever. The
                # counter resets on any step that completes.
                logger.log(
                    f"step {step + 1}: proxy request failed ({e.__class__.__name__}: "
                    f"{e})"
                )
                api_errors += 1
                if not _api_error_retry(api_errors, step, e, console):
                    return
                continue
            # The proxy may still reject the effort we negotiated for it (a
            # template that only checks a level once a real conversation is
            # sent): ``_run_completion`` then retries the same request without
            # it and reports the drop, so the loop keeps the model's own
            # reasoning setting instead of failing every remaining step.
            if reasoning_effort and last_reasoning_effort_dropped:
                # Tell the operator too: their configured effort was refused by
                # the model after all, and the run is going on without one.
                console.print(
                    f"[yellow]Warning[/yellow]: the model refused the reasoning "
                    f"effort [b]{reasoning_effort}[/b]; continuing with none "
                    "(the model's own reasoning setting)."
                )
                logger.log(f"step {step + 1}: continuing without a reasoning effort")
                reasoning_effort = None
            # ``_run_completion`` records the proxy's finish reason for this
            # completion (``last_finish_reason``); capture it here so the loop
            # can spot a response that was cut off mid-way (``"length"``).
            finish_reason = last_finish_reason

            # The proxy's own count of the payload it just processed (plus the
            # assistant turn now appended to it). This is the measurement the
            # compaction trigger and the per-step display share -- see
            # :class:`PayloadSize` and ``config.py:TRUST_PROXY_TOKENS``. Recording
            # it here, once per step, is what keeps the two in agreement: the
            # trigger used to budget on a tiktoken count that ran well below what
            # the proxy actually saw.
            size.observe(tokens_in_messages(messages), usage)

            # A step that reached the proxy and came back intact: the
            # consecutive-failure counter (see ``config.MAX_API_ERRORS``)
            # starts over from here.
            api_errors = 0

            # The model's reasoning was already shown live as it was streamed in
            # (see ``_run_completion``); here we only append its turn (content +
            # any tool calls) to history.
            messages.append(cast(ChatCompletionMessageParam, message))
            assistant_step = step

            # Checkpoint the session: a crash now re-enters the loop at *this*
            # step -- on replay the trailing (incomplete) assistant turn is
            # dropped and the step is re-run (see the startup resume logic).
            # The step completes when its last tool result is appended below.
            session.save_session(session_file, task=task, step=step, messages=messages)

            if reasoning:
                logger.log(f"step {step + 1} reasoning:\n{reasoning}")
            if message.get("content"):
                logger.log(f"step {step + 1} content:\n{message['content']}")

            tool_calls = message.get("tool_calls") or []

            # The proxy cut the response off mid-way (``finish_reason ==
            # "length"``) -- typically mid-arguments of a tool call, leaving
            # behind arguments that are not valid JSON. Tell the model through
            # the normal tool result channel that its response was truncated
            # and to retry with a shorter one, instead of letting a
            # ``JSONDecodeError`` escape the loop and aborting the run. When
            # the turn carried no tool calls, treat it like an empty turn (a
            # truncated turn is no genuine answer): retry a few times, then
            # fall back to showing whatever content/reasoning it produced.
            if finish_reason == "length":
                logger.log(
                    f"step {step + 1}: response truncated "
                    "(finish_reason='length'); "
                    + (
                        f"telling the model to retry with a shorter response "
                        f"({len(tool_calls)} tool call(s) answered with a "
                        "truncation error)"
                        if tool_calls
                        else "treating it as an empty turn and retrying"
                    )
                )
                if tool_calls:
                    truncated_error = (
                        "Error executing {name}: the model's response was "
                        "truncated mid-way (finish_reason='length'); the "
                        "tool-call arguments may be incomplete. Retry the "
                        "same call with a shorter response."
                    )
                    for tool_call in tool_calls:
                        name = tool_call.get("function", {}).get("name", "unknown")
                        result = truncated_error.format(name=name)
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tool_call["id"],
                                "content": result,
                            }
                        )
                        logger.log(f"step {step + 1} tool result ({name}): {result}")
                        step_used = size.sync(tokens_in_messages(messages))
                        _log_context(step + 1, step_used, max_context)
                        console.print(
                            Panel(
                                result,
                                title=(
                                    f"[b]Step {step + 1}[/b] · "
                                    f"[cyan]{name}[/cyan] output"
                                ),
                                title_align="left",
                                subtitle=_context_subtitle(
                                    step + 1, step_used, max_context
                                ),
                                subtitle_align="left",
                                style="default",
                            )
                        )
                    session.save_session(
                        session_file,
                        task=task,
                        step=step + 1,
                        messages=messages,
                    )
                    continue
                empty_turns += 1
                if empty_turns <= MAX_EMPTY_TURNS:
                    _print_context(
                        console,
                        step + 1,
                        size.sync(tokens_in_messages(messages)),
                        max_context,
                    )
                    continue
                # A follow-up slot exists (interactive run): the checkpoint is
                # *kept* -- the next run replays this answered conversation, so
                # the follow-up reaches the model with the context it refines.
                if followups is not None:
                    followups.append("")
                    logger.log(
                        f"session finished; checkpoint {session_file} kept for "
                        "a follow-up prompt"
                    )
                else:
                    session.clear_session(session_file)
                    logger.log(f"session finished; removed {session_file}")
                console.print()
                console.print(
                    Panel(
                        (message.get("content") or "") or reasoning or "",
                        title="[b]Answer[/b]",
                        title_align="left",
                        style="bold green",
                    )
                )
                return

            # If the model didn't call a tool, it's finished and replying to the
            # user
            if not tool_calls:
                used = size.sync(tokens_in_messages(messages))
                _log_context(step + 1, used, max_context)
                if (message.get("content") or "").strip():
                    # A normal turn has content; that is the answer.
                    logger.log(f"step {step + 1} final answer:\n{message['content']}")
                    # A follow-up slot exists (the run is an interactive one):
                    # mark this answer as complete so the cli can ask for a
                    # follow-up prompt instead of exiting (see the docstring),
                    # and *keep* the checkpoint -- the follow-up run replays this
                    # answered conversation, so the model still sees what it did.
                    if followups is not None:
                        followups.append("")
                        logger.log(
                            f"session finished; checkpoint {session_file} kept "
                            "for a follow-up prompt"
                        )
                    else:
                        session.clear_session(session_file)
                        logger.log(f"session finished; removed {session_file}")
                    # The step's reasoning, if any, was already shown live in
                    # its own Thinking panel while it streamed in (see
                    # ``_run_completion``); the answer panel goes above it.
                    console.print()
                    console.print(
                        Panel(
                            message.get("content") or "",
                            title="[b]Answer[/b]",
                            title_align="left",
                            subtitle=_context_subtitle(step + 1, used, max_context),
                            subtitle_align="left",
                            style="bold green",
                        )
                    )
                    return
                # An empty turn (reasoning with no content -- e.g. the proxy
                # streams reasoning then finishes with empty content, dropping
                # the final content chunk) is not a genuine answer. Ask once more
                # for the same turn (the retry recovers a dropped final chunk);
                # if the proxy keeps producing empty turns, give up after
                # ``MAX_EMPTY_TURNS`` and fall back to showing the reasoning it
                # did produce as the answer.
                empty_turns += 1
                if empty_turns <= MAX_EMPTY_TURNS:
                    # A retried empty turn shows no panel, so the context report
                    # is printed on its own line here.
                    logger.log(
                        f"step {step + 1}: empty turn (reasoning only); retrying"
                    )
                    _print_context(console, step + 1, used, max_context)
                    continue
                logger.log(
                    f"step {step + 1}: {empty_turns} consecutive empty turns; "
                    "falling back to the reasoning produced so far as the answer"
                )
                # As above: a follow-up slot keeps the checkpoint so the next
                # run can replay this answered conversation.
                if followups is not None:
                    followups.append("")
                    logger.log(
                        f"session finished; checkpoint {session_file} kept for "
                        "a follow-up prompt"
                    )
                else:
                    session.clear_session(session_file)
                    logger.log(f"session finished; removed {session_file}")
                console.print()
                console.print(
                    Panel(
                        reasoning or "",
                        title="[b]Answer[/b]",
                        title_align="left",
                        subtitle=_context_subtitle(step + 1, used, max_context),
                        subtitle_align="left",
                        style="bold green",
                    )
                )
                return

            empty_turns = 0

            # The step's reasoning, if any, was already shown live in its own
            # Thinking panel while it streamed in (see ``_run_completion``),
            # above the tool calls; it is not printed again here.

            # Execute every tool the model requested.
            # This agent only supports function tools; a custom tool call
            # (type="custom") carries a ``custom`` payload rather than
            # ``function`` and is unsupported.
            for call_index, tool_call in enumerate(tool_calls):
                # ``func_name`` is referenced by the (always-run) output print
                # below, so default it before the branch that assigns the real
                # name.
                func_name = tool_call.get("function", {}).get("name", "unknown")
                if tool_call.get("type") != "function" or not tool_call.get("function"):
                    result = "Unknown tool: only function tools are supported"
                    logger.log(
                        f"step {step + 1}: unsupported tool call ignored: "
                        f"{json.dumps(tool_call, default=str)}"
                    )
                else:
                    func_name = tool_call["function"]["name"]
                    # Models do emit malformed arguments JSON; keep it from
                    # escaping the loop -- answer that one call with an error
                    # telling the model to retry, and move on.
                    try:
                        func_args = json.loads(
                            tool_call["function"]["arguments"] or "{}"
                        )
                    except json.JSONDecodeError as e:
                        result = (
                            f"Error executing {func_name}: arguments were not "
                            f"valid JSON: {e}. Retry the call with well-formed "
                            "JSON arguments."
                        )
                        logger.log(
                            f"step {step + 1}: {func_name} arguments were not "
                            f"valid JSON ({e}); raw arguments: "
                            f"{tool_call['function']['arguments']}"
                        )
                    else:
                        if not isinstance(func_args, dict):
                            # Valid JSON, but not an object: the models'
                            # function arguments are always a JSON object, so
                            # an array, a bare string, ``null`` or a number is
                            # a malformed call. Answer it through the same
                            # retry channel the JSON-decode failure uses
                            # instead of letting the tool's internals raise an
                            # opaque ``AttributeError`` about ``.get`` /
                            # iteration on the wrong type.
                            result = (
                                f"Error executing {func_name}: arguments must "
                                f"be a JSON object, got "
                                f"{type(func_args).__name__}. Retry the call "
                                "with well-formed JSON arguments."
                            )
                            logger.log(
                                f"step {step + 1}: {func_name} arguments were "
                                f"valid JSON but not an object "
                                f"({type(func_args).__name__}); raw "
                                f"arguments: "
                                f"{tool_call['function']['arguments']}"
                            )
                        else:
                            logger.log(
                                f"step {step + 1} tool call: {func_name} "
                                f"args={json.dumps(func_args, default=str)}"
                            )
                            console.print(
                                f"[dim]Step {step + 1}[/dim] "
                                f"Calling [cyan]{func_name}[/cyan]"
                                f"[yellow]({escape(str(func_args))})[/yellow]"
                            )
                            result = execute_tool(func_name, func_args)

                # Feed the tool output back into the conversation history first,
                # so the per-step context figure in the panel footer reflects the
                # conversation as it stands now (this step's additions included).
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call["id"],
                        "content": result,
                    }
                )

                # Record what this call did, for the handover a run that runs
                # low on steps leaves behind (see ``config.py:STEP_WARN_FRACTION``
                # and :class:`StepBudget`): the tool, its arguments and its
                # result, so the next run knows what has already been done
                # instead of doing it again. Every call is recorded (a step may
                # carry several), each entry naming the step it belongs to.
                steps.record(_work_log_entry(step_no, func_name, tool_call, result))

                # Checkpoint when the step completes (its last tool result has
                # been appended): a crash now resumes at the *next* step, with
                # a conversation state that is valid to send. The state is not
                # checkpointed mid-step -- that would leave the assistant turn
                # with some of its tool calls unanswered, which the proxy would
                # reject -- so a crash between tool calls re-runs the step from
                # its assistant turn (see the checkpoint right after it).
                #
                # A handover that is due is written *after* this checkpoint (the
                # notes are the file's, not the checkpoint's), so a crash in
                # between leaves a checkpoint without notes -- which the next
                # start resumes from exactly as it would have.
                if call_index == len(tool_calls) - 1:
                    session.save_session(
                        session_file,
                        task=task,
                        step=step + 1,
                        messages=messages,
                    )
                    # At the threshold, leave the operator's copy of the handover
                    # too, and say so: the run is going to spend its remaining
                    # steps on work that may not land, and the next start is
                    # ready to carry on from here if it does not.
                    if steps.due(step_no):
                        steps.write(step=step_no)
                        console.print(
                            f"[yellow]Running low on steps[/yellow] "
                            f"({steps.left} of {steps.max_steps} left): a "
                            f"handover has been written to "
                            f"[b]{steps.handover_file}[/b], so the next start "
                            "carries on from there with these notes if this one "
                            "does not finish.",
                            justify="center",
                        )

                step_used = size.sync(tokens_in_messages(messages))
                _log_context(step + 1, step_used, max_context)

                # Cap only what is printed to the console; the full output is
                # already stored in ``result`` (and fully logged). The per-step
                # context usage sits in the panel footer, so the operator always
                # sees how close the loop is to the proxy's limit (and to
                # compaction) right where the output is shown.
                console.print(
                    Panel(
                        _style_tool_output(
                            _truncate_lines(result, TOOL_OUTPUT_MAX_LINES)
                        ),
                        title=f"[b]Step {step + 1}[/b] · [cyan]{func_name}[/cyan] output",
                        title_align="left",
                        subtitle=_context_subtitle(step + 1, step_used, max_context),
                        subtitle_align="left",
                        style="default",
                    )
                )

        # The step cap: the run did *not* finish, so this is not a clean end.
        #
        # A resumed run can land here without having run a single step: its saved
        # step is already at or past this run's limit (the checkpoint was taken
        # by a run with a larger budget than this one). That is not "reached the
        # maximum" -- nothing was done -- so it is reported as what it is and the
        # checkpoint is left alone for the handover to speak for itself.
        if start_step >= max_steps:
            logger.log(
                f"the run resumes at step {start_step + 1}, which is already at "
                f"or past this run's limit of {max_steps}: no step is run, and "
                f"the checkpoint {session_file} is left as it is. To continue it, "
                f"set config.MAX_STEPS to at least {start_step + 1}"
            )
            console.print(
                "[yellow]Nothing to do[/yellow]: the resumed run starts at "
                f"step [b]{start_step + 1}[/b], past this run's limit of "
                f"[b]{max_steps}[/b]. The checkpoint "
                f"[b]{session_file}[/b] is left in place.",
                justify="center",
            )
            # The exact remedy, on its own short line (a wrapped paragraph hides
            # it -- see the cap message above).
            console.print(
                f"[dim]No step was run. To continue this checkpoint, set "
                f"[b]config.MAX_STEPS[/b] to at least [b]{start_step + 1}[/b] "
                "and start again.[/dim]",
                justify="center",
            )
            return

        # The checkpoint is **kept** (it used to be deleted -- which threw away
        # the whole run's state, the one thing a resumed start needs) and, when
        # the guard is on, the work log is written as a handover, so the next
        # start resumes from here carrying the notes of what this run did (see
        # ``config.py:STEP_WARN_FRACTION``; with the guard off the run behaves
        # exactly as it always did).
        if steps.due(max_steps):
            steps.write(step=max_steps)
        logger.log(
            f"stopped: reached maximum steps ({max_steps}); checkpoint "
            f"{session_file} kept"
            + (
                f" and a handover written to {steps.handover_file} -- the next "
                f"run resumes at step {max_steps + 1} with those notes"
                if steps.last_notes
                else ""
            )
            + f"; to let it run further, set config.MAX_STEPS above {max_steps}"
        )
        console.print(
            "[yellow]Stopped[/yellow]: reached the maximum of "
            f"[b]{max_steps}[/b] steps."
            + (
                " The session was [b]kept[/b] in "
                f"[b]{session_file}[/b] and a handover was written to "
                f"[b]{steps.handover_file}[/b]: the next start resumes this run "
                "with those notes instead of beginning from scratch."
                if steps.last_notes
                else ""
            ),
            justify="center",
        )
        # The remedy, on its own line: a suggestion buried in a wrapped paragraph
        # is what left an operator raising ``MAX_STEPS`` by hand to discover that
        # the resumed run then starts past its own limit and does nothing.
        console.print(
            f"[dim]To let it run further, set [b]config.MAX_STEPS[/b] above "
            f"[b]{max_steps}[/b]; the resumed run would otherwise start past "
            "this limit and run no step.[/dim]",
            justify="center",
        )
    except KeyboardInterrupt:
        # Graceful in-loop abort: a Ctrl-C mid-run is caught here instead of
        # propagating raw. Log a clean abort message and (re)write the
        # checkpoint with the conversation as it stands -- trimmed back to a
        # replay-valid state when the signal lands mid-step -- so the next
        # start resumes exactly where this run stopped, even when the
        # interrupt arrives between a tool call and the checkpoint write that
        # would otherwise cover it. The file is left in place (never cleared):
        # a finished run removes it, an aborted one keeps it, which is
        # precisely what makes the next run a resume.
        resume_step = _abort_resume_step(messages, step, assistant_step)
        session.save_session(
            session_file, task=task, step=resume_step, messages=messages
        )
        # A Ctrl-C is exactly how a long run ends, so when the run was already
        # near its step limit the work log is written here too: the checkpoint
        # above is the resume point, and the handover next to it is what the next
        # start needs to carry on rather than start over.
        if steps.due(step + 1):
            steps.write(step=step + 1)
        logger.log(
            f"session aborted by the user (Ctrl-C) during step {step + 1}; "
            f"checkpoint {session_file} (re)written -- the next run resumes "
            f"at step {resume_step + 1}"
        )
        console.print(
            "[yellow]Aborted[/yellow]: interrupted by Ctrl-C; the session was "
            f"checkpointed to [b]{session_file}[/b] -- the next run resumes "
            "where it left off.",
            justify="center",
        )
        # Re-raise so the process still exits non-zero (and the cli's handler
        # / excepthook still record the interrupt).
        raise
    except Exception:
        # Append the crash (with its full traceback) to the log, then re-raise
        # so the process still exits non-zero / the caller still sees it.
        logger.log_exception(f"agent run crashed on task: {task!r}")
        raise


def _api_error_retry(
    api_errors: int, step: int, exc: Exception, console: Console
) -> bool:
    """Handle one consecutive proxy failure; return ``True`` to retry the step.

    Local proxies flap (a restart, a reload, a moment of full KV cache), so a
    single failed step is retried -- the checkpoint still holds the state
    before it, nothing was appended to the history, and a crash now resumes
    here too (the same recovery the ``STREAM_TIMEOUT`` path uses). The retry
    is bounded by ``config.MAX_API_ERRORS`` *consecutive* failures: a
    persistently broken proxy ends the run with a clear message instead of
    retrying every step forever. The caller resets the counter on any step
    that completes.
    """
    limit = MAX_API_ERRORS
    if limit is None or api_errors <= limit:
        logger.log(
            f"step {step + 1}: proxy failed ({exc.__class__.__name__}: {exc}); "
            f"retrying the step ({api_errors} of "
            f"{'unlimited' if limit is None else limit} consecutive failure(s) "
            "allowed)"
        )
        console.print(
            f"[yellow]Step {step + 1}: proxy request failed[/yellow] "
            f"({exc.__class__.__name__}: {exc}); retrying the step.",
            justify="center",
        )
        return True
    logger.log(
        f"stopped: {api_errors} consecutive proxy failures (config."
        f"MAX_API_ERRORS={limit}); the checkpoint is left for a resume"
    )
    console.print(
        f"[red]Stopping[/red]: the proxy failed [b]{api_errors}[/b] steps in a "
        f"row (config.MAX_API_ERRORS is [b]{limit}[/b]). The run can be "
        "restarted once the proxy is healthy; a run that had completed at "
        "least one step keeps its checkpoint and resumes from there.",
        justify="center",
    )
    return False


class StreamTimeoutError(RuntimeError):
    """A streamed completion exceeded ``config.STREAM_TIMEOUT`` in total.

    The SDK's per-phase timeout only fires *between* stream chunks, so a proxy
    that keeps trickling bytes (or never finishes at all) can hold a step open
    forever -- the "waiting for the model" phase once ran for ~10 hours with no
    output. ``_run_completion`` raises this (after closing the stream) when the
    total wall-clock bound is hit; the loop turns it into a clear error for the
    model through the normal tool-result channel and continues, so a wedged
    proxy costs one step instead of the whole run.
    """


def _check_stream_deadline(
    started: float,
    step_no: int | None,
    console: Console,
    messages: list,
    stream,
) -> None:
    """Raise :class:`StreamTimeoutError` once the total step bound is spent.

    Called from the stream loop on every chunk (and once more after it): the
    bound is a *total* wall-clock limit on one completion, not a per-chunk one.
    When it fires the stream is closed first, so the wedged connection cannot
    linger, and the error names the bound and the step.
    """
    elapsed = time.monotonic() - started
    if STREAM_TIMEOUT is None or elapsed <= STREAM_TIMEOUT:
        return
    limit = STREAM_TIMEOUT
    step_label = f"step {step_no}" if step_no else "the completion"
    logger.log(
        f"{step_label} exceeded the stream timeout ({elapsed:.0f}s > "
        f"{limit:.0f}s); closing the stream and aborting the step"
    )
    console.print(
        f"[red]Step {step_no or '?'} timed out[/red]: the model did not "
        f"finish within {limit:.0f}s "
        f"(config.STREAM_TIMEOUT); aborting the step.",
        justify="center",
    )
    # Best effort: close the wedged stream so its connection is released.
    close = getattr(stream, "close", None)
    if callable(close):
        try:
            close()
        except Exception as e:  # noqa: BLE001 - closing must never mask the timeout
            logger.log(f"closing the timed-out stream failed: {e!s}")
    raise StreamTimeoutError(
        f"the model did not finish {step_label} within {limit:.0f}s "
        f"(config.STREAM_TIMEOUT); the request was aborted"
    )


def _abort_resume_step(messages: list, step: int, assistant_step: int) -> int:
    """Trim ``messages`` in place to a state valid to replay after a Ctrl-C
    abort during ``step``, and return the step a resumed loop should re-enter.

    ``assistant_step`` is the step that requested the last assistant turn in
    ``messages`` (it equals ``step`` while ``step`` is in flight). A Ctrl-C
    can land mid-step: after the assistant turn has been appended but before
    any tool result, or *between* tool calls (some of the turn's calls
    answered, others not). The latter leaves the conversation with an
    assistant turn whose tool calls are only partly answered -- a state the
    proxy would reject -- so the whole step (the turn and its partial
    results) is trimmed and re-run on resume. When the conversation instead
    ends on a *complete* step, the resume continues at the step after the one
    that produced it (``assistant_step + 1``) -- the same value a Ctrl-C at
    the start of the next step's completion would compute, since that step has
    not yet contributed an assistant turn to ``messages``.
    """
    if not messages:
        return step
    last = messages[-1]
    if last.get("role") == "assistant":
        # No tool results after this turn yet: with tool calls, replay drops
        # the trailing turn and re-runs the step; without, the turn is simply
        # asked for again at the same step.
        return step
    # The last message is a tool result: walk back to the assistant turn whose
    # calls these results answer.
    for i in range(len(messages) - 2, -1, -1):
        prev = messages[i]
        if prev.get("role") != "assistant":
            continue
        calls = prev.get("tool_calls")
        if not calls:
            # An assistant turn without tool calls ends the answered block.
            break
        answered = {
            m.get("tool_call_id") for m in messages[i + 1 :] if m.get("role") == "tool"
        }
        if len(answered) >= len(calls):
            # Every call in the step has its result: the step is complete, so
            # the resume continues at the step after the one that produced it.
            return assistant_step + 1
        # Partial results: drop the step (assistant turn + its partial
        # results) so the checkpoint replays to a conversation valid to send.
        del messages[i:]
        return step
    return step


def _continued_messages(
    state: Mapping[str, object],
    task: str,
    session_file: str,
    *,
    console: Console,
) -> tuple[list[ChatCompletionMessageParam], int]:
    """Rebuild an answered conversation for a follow-up run.

    Returns ``(messages, start_step)``: the history to send (the saved turns with
    *this* run's head, and the follow-up appended as the task the model is asked
    now) and the step the loop starts at -- the **last** step of that conversation,
    because nothing was interrupted: there is no half-finished step to re-enter,
    and re-entering the checkpoint's step number (what a resume does) would re-run
    a step the previous run had already completed.

    This is the follow-up's path (``run_agent(..., followups=...)``); a run that
    *restarts* the tool uses :func:`coding_agent.session.resume_state` instead --
    see the module docstring and the ``run_agent`` docstring.
    """
    raw = state.get("messages") if isinstance(state, Mapping) else None
    replayed, has_conversation = session.replay_messages(raw, task=task)
    if not has_conversation:
        # The checkpoint holds no conversation worth replaying (head only, or a
        # handful of turns): continuing it would hand the model the same two
        # messages it already has, so the follow-up starts fresh instead.
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": task},
        ], 0
    # The saved turns are replayed verbatim, but the *head* is this conversation's
    # own: the follow-up continues the prompt the checkpoint was taken on, so the
    # replayed history keeps that prompt as its task (``replay_messages`` would
    # otherwise put the follow-up in the head *and* as an appended turn). The
    # follow-up is then appended at the end of the answered block -- after what
    # the model did, which is where "please do X on top of it" belongs.
    saved_task = state.get("task")
    head_task = saved_task if isinstance(saved_task, str) and saved_task else task
    # ``replay_messages`` rebuilt the history as ``[this run's head, *saved]``;
    # the saved part still carries the checkpoint's own two-message head (its
    # system prompt + its task), which is dropped here -- the head below is this
    # conversation's own, and the saved turns follow it verbatim.
    saved = replayed[2:]
    if len(saved) >= 2 and all(
        isinstance(m, Mapping) and m.get("role") in ("system", "user")
        for m in saved[:2]
    ):
        saved = saved[2:]
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": head_task},
        *saved,
    ]
    # The follow-up is the task of this run, and the conversation it continues
    # carries the *previous* prompt -- so the follow-up is appended as its own
    # user turn at the very **end** of the answered conversation (the model has
    # already done the work the previous prompt asked for; the follow-up is what
    # to do *on top of it*). ``_append_prompt`` would insert it before the
    # trailing assistant/tool block (the resume's invariant), which is not where
    # a follow-up belongs, so the turn is appended directly here -- and a user
    # turn at the end can never orphan a tool result.
    if task not in _message_texts(messages):
        messages.append(
            cast(ChatCompletionMessageParam, {"role": "user", "content": task})
        )
        logger.log(
            f"follow-up run: the follow-up prompt was appended to the answered "
            f"conversation as a user turn ({len(messages)} messages)"
        )
    console.print(
        f"[dim]Continuing the conversation of [b]{session_file}[/b]: "
        f"{len(messages)} message(s) replayed, the follow-up appended as the "
        f"task of this run.[/dim]"
    )
    logger.log(
        f"follow-up run: continuing the answered conversation of "
        f"{session_file} ({len(messages)} messages), starting at step "
        f"{_saved_step(state) + 1}"
    )
    # Hand the answered conversation to the model again, and record it doing so
    # (exactly as a resume does), so ``log.txt`` shows what the follow-up run
    # really works from.
    _log_replayed_messages(messages)
    return messages, _saved_step(state)


def _saved_step(state: Mapping[str, object]) -> int:
    """The step number a checkpoint's ``step`` field carries (0 when unusable).

    A checkpoint a follow-up continues is read for its *conversation*, so an
    unusable step number is not a reason to give up on it: it falls back to 0 and
    the run simply starts at its first step.
    """
    try:
        return session.step_of(state.get("step"))
    except ValueError:
        return 0


def _message_texts(messages: list) -> set[str]:
    """The ``str`` contents of every message in ``messages``.

    Used to tell whether the prompt typed at this start is already part of a
    replayed conversation (it is, when the checkpoint was taken on that very
    prompt) without comparing whole message dicts -- a checkpointed message is a
    plain JSON dict, so identity comparisons tell nothing.
    """
    texts: set[str] = set()
    for message in messages:
        if isinstance(message, Mapping):
            content = message.get("content")
            if isinstance(content, str):
                texts.add(content)
    return texts


def _append_prompt(
    messages: list[ChatCompletionMessageParam], task: str, *, step_no: int
) -> None:
    """Append ``task`` to ``messages`` as the user turn the model must see.

    A resumed run's replayed history carries the *saved* task, so a prompt typed
    at this start that differs from it is not in the conversation at all -- and
    whatever the operator asks now has to reach the model, or the resume would
    silently ignore it. The turn is inserted at the *end of the answered block*,
    never straight after a trailing tool result: keeping the replay-valid suffix
    intact is the invariant :mod:`coding_agent.compaction` protects (and the one
    the next checkpoint is taken from), so the resume can be replayed again.
    """
    insert_at = len(messages)
    while insert_at > 0:
        previous = messages[insert_at - 1]
        role = previous.get("role") if isinstance(previous, Mapping) else None
        if role not in ("assistant", "tool"):
            break
        insert_at -= 1
    messages.insert(
        insert_at, cast(ChatCompletionMessageParam, {"role": "user", "content": task})
    )
    logger.log(
        f"step {step_no}: the prompt typed at this start was appended to the "
        f"resumed conversation as a user turn ({len(messages)} messages)"
    )


def _append_handover(
    messages: list[ChatCompletionMessageParam],
    notes: str,
    *,
    step_no: int,
) -> None:
    """Deliver a previous run's handover notes to the model as a user turn.

    The notes are what the interrupted run left behind when it ran low on steps
    (or hit the cap): what it did, step by step, and how much of its budget was
    left. Without them the next run replays a long conversation and still has to
    work out for itself where the work stopped -- which is most of what a step
    budget gets spent on. ``prompts.handover_prompt`` builds the turn.

    It goes at the **end** of the conversation. A handover is an instruction
    about what to do *now*, so it belongs where the model's attention is; and a
    user turn appended there can never orphan a tool result -- every prefix of a
    history the proxy accepts is itself acceptable to it, which is the invariant
    :mod:`coding_agent.compaction` protects. A history that does not end on a
    tool result (a resumed run re-entering a step whose assistant turn was
    dropped, or one that ends mid-block) gets the turn inserted before that
    block instead, exactly as :func:`_append_prompt` does for a new prompt.
    """
    turn = handover_prompt(notes, step=step_no - 1)
    if (
        messages
        and isinstance(messages[-1], Mapping)
        and messages[-1].get("role") == "tool"
    ):
        messages.append(
            cast(ChatCompletionMessageParam, {"role": "user", "content": turn})
        )
        logger.log(
            f"step {step_no}: the previous run's handover "
            f"({len(notes):,} characters of notes) was appended to the end of "
            "the replayed conversation as a user turn"
        )
    else:
        _append_prompt(messages, turn, step_no=step_no)


def read_handover(path: str) -> str:
    """Return the notes of a handover file, or ``""`` when there are none.

    The operator's copy a run writes next to its checkpoint when it runs low on
    steps (or hits the cap). A missing or unreadable file is simply "no notes":
    the handover is an addition to a resume, never a precondition for one.
    """
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


def _work_log_entry(step_no: int, name: str, tool_call: Mapping, result: str) -> str:
    """One bounded line of the handover's work log: what a tool call did.

    The entry carries the tool, its arguments and its result, each bounded (an
    unbounded ``grep`` result would otherwise land in the checkpoint, which is
    rewritten after every step). The *full* text of every call is in ``log.txt``
    already, which is uncapped by design -- this is the summary a successor
    reads, not the record.
    """
    arguments = str(tool_call.get("function", {}).get("arguments", ""))
    return (
        f"- step {step_no}: **{name}** "
        f"({_clip(arguments, HANDOVER_ARG_CHARS)}) -> "
        f"{_clip(result, HANDOVER_RESULT_CHARS)}"
    )


def _clip(text: str, limit: int) -> str:
    """Return ``text`` on one line, clipped to ``limit`` characters."""
    flat = " ".join(str(text).split())
    if len(flat) <= limit:
        return flat
    return f"{flat[:limit]}... ({len(flat) - limit:,} characters clipped)"


def _log_replayed_messages(messages: list[ChatCompletionMessageParam]) -> None:
    """Log the replayed conversation, turn by turn, so a resume is auditable.

    A resume is only correct if the previous steps are *sent again* to the model,
    so what they were is written out here too: every replayed message with its
    full content and every tool call with its full arguments (uncapped, exactly
    like the live turns ``run_agent`` logs), followed by the size of the payload
    the model is about to receive. That is the record proving the context really
    was restored -- ``log.txt`` is uncapped by design for precisely this.
    """
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping):  # pragma: no cover - defensive
            continue
        role = message.get("role")
        for call in message.get("tool_calls") or []:
            if not isinstance(call, Mapping):  # pragma: no cover - defensive
                continue
            function = call.get("function")
            function = function if isinstance(function, Mapping) else {}
            logger.log(
                f"session replay [{index}] {role} tool call: "
                f"{function.get('name', 'unknown')} "
                f"args={json.dumps(function.get('arguments'), default=str)}"
            )
        content = message.get("content")
        if isinstance(content, str) and content:
            logger.log(f"session replay [{index}] {role}:\n{content}")
    logger.log(
        f"session replay: handing {len(messages)} message(s) back to the model "
        f"({tokens_in_messages(messages):,} tokens)"
    )


class PayloadSize:
    """The conversation's token size, measured the way the proxy measures it.

    The loop has **two** token counts available and they disagree:

    * ``tokens_in_messages`` -- ``cl100k_base`` over the messages, computed
      locally, exact for whatever it is handed; and
    * ``usage.prompt_tokens`` -- the proxy's own count of the payload it just
      processed (and, for chat models, of the *rendered* prompt: the tool
      schemas, the chat template's control tokens and the reasoning scaffolding
      are all in the proxy's number and none of them are in the messages).

    A run measured the two at 228,715 and 268,907 for the same conversation --
    a 40,192-token gap that grew monotonically with the payload. Deciding on
    the local one meant the compaction budget was checked against a number the
    proxy never agreed with, and ``COMPACT_MARGIN`` (32,768) was entirely
    consumed by the discrepancy: the loop believed it had headroom while it was
    already over the context window (see ``config.py:TRUST_PROXY_TOKENS``).

    This class is the **single source of truth** for "how big is this payload",
    so the per-step display and the compaction trigger can never read different
    numbers again. It keeps the largest measurement the proxy has ever made of
    this conversation (a proxy's count is not strictly monotonic -- a
    re-rendered prompt can come back smaller -- and the *largest* is the one
    that says how much of the window the conversation really occupies), plus
    the local count of the turns appended since that measurement.

    Attributes:
        local: the current ``tokens_in_messages`` of the whole conversation.
        proxy: the proxy's ``prompt_tokens`` for the payload it last saw, or
            ``None`` when it has reported none.
    """

    __slots__ = ("local", "proxy", "proxy_local_baseline")

    def __init__(self, local: int = 0, proxy: int | None = None) -> None:
        self.local = local
        self.proxy = proxy
        # ``tokens_in_messages`` at the moment ``proxy`` was measured. The
        # tokens appended *after* that measurement are only knowable locally,
        # so they are added to the proxy's number rather than double-counted.
        self.proxy_local_baseline = local if proxy is not None else 0

    def observe(self, local: int, usage: CompletionUsage | None) -> None:
        """Record a fresh local count and whatever the proxy reported for it.

        ``usage`` is the ``CompletionUsage`` of the completion that was sent
        this payload (``None`` when the proxy reported none, or when the
        request was rejected before any usage came back).
        """
        self.local = local
        prompt = getattr(usage, "prompt_tokens", None) if usage is not None else None
        if prompt is not None:
            # Keep the *largest* count the proxy has reported: the conversation
            # only grows within a step, and a later, smaller report for a
            # re-rendered prompt does not mean the window has room again.
            self.proxy = max(int(prompt), self.proxy or 0)
            self.proxy_local_baseline = local

    def note(self, added: int) -> None:
        """Record ``added`` tokens appended to the conversation since ``observe``."""
        self.local += added

    @property
    def used(self) -> int:
        """The payload size to display and to budget against.

        The proxy's count plus the turns appended since it was taken when the
        proxy has reported one; the local count otherwise. With
        ``config.py:TRUST_PROXY_TOKENS`` off the local count wins outright,
        which is the pre-existing behaviour.
        """
        if config.TRUST_PROXY_TOKENS and self.proxy is not None:
            return max(
                self.proxy + max(self.local - self.proxy_local_baseline, 0),
                self.local,
            )
        return self.local

    def sync(self, local: int) -> int:
        """Refresh the local count of the whole conversation; return :attr:`used`.

        Call this before reading :attr:`used` once the history has grown (a tool
        result appended, a compaction that replaced turns): the proxy's number
        describes the payload it last saw, so the *local* count has to be current
        for the tokens appended after that measurement to be accounted for.
        Deriving it here -- instead of asking each of the loop's display sites to
        remember -- is what keeps the percentage printed on a step and the number
        the compaction trigger budgets against from drifting apart again.

        ``local`` is the *whole* conversation, so re-basing the proxy's baseline
        to it is what makes this idempotent: calling it twice with the same
        history gives the same answer, instead of adding the same tokens twice.
        """
        self.local = local
        if self.proxy is not None:
            self.proxy_local_baseline = local
        return self.used

    def __repr__(self) -> str:  # pragma: no cover - diagnostics
        return f"PayloadSize(local={self.local}, proxy={self.proxy}, used={self.used})"


def _context_used(
    sent_tokens: int, usage: CompletionUsage | None, messages: list
) -> int:
    """Return the conversation's token size now, as precisely as available.

    Kept for the callers that only have a ``usage`` and a message list to hand.
    It is :meth:`PayloadSize.used` for the one-step case; the loop proper carries
    a :class:`PayloadSize` so the compaction trigger and the display share a
    measurement (see ``config.py:TRUST_PROXY_TOKENS``).
    """
    size = PayloadSize(sent_tokens)
    size.note(tokens_in_messages(messages) - sent_tokens)
    size.observe(sent_tokens, usage)
    return size.sync(tokens_in_messages(messages))


def _context_subtitle(step_no: int, used: int, max_context: int) -> str:
    """Rich markup for the per-step context usage: used / max tokens (pct%).

    Shown as a panel ``subtitle`` (the box's bottom border) under each step's
    tool output -- e.g. ``Step 1 Context: 6,040 / 262,144 tokens (2.3%)`` --
    so the context report sits inside the box next to the output it belongs to.

    At or over the context window the subtitle turns **red and says so**, because
    a run spent 125 steps printing ``102.8%`` in a dim grey nobody read while the
    loop believed it had headroom (see ``config.py:TRUST_PROXY_TOKENS``). A
    percentage the operator should act on has to look like one.
    """
    if max_context > 0 and used >= max_context:
        return (
            f"[red]Step {step_no}[/red] [bold red]Context OVER the window:[/bold red] "
            f"[b]{used:,} / {max_context:,} tokens "
            f"({100.0 * used / max_context:.1f}%)[/b]"
        )
    if max_context > 0 and used >= max_context * 0.9:
        return (
            f"[yellow]Step {step_no}[/yellow] [yellow]Context nearly full:[/yellow] "
            f"[b]{used:,} / {max_context:,} tokens "
            f"({100.0 * used / max_context:.1f}%)[/b]"
        )
    return (
        f"[dim]Step {step_no}[/dim] Context: [b]{used:,} / {max_context:,} tokens "
        f"({100.0 * used / max_context:.1f}%)"
    )


def _print_context(console: Console, step_no: int, used: int, max_context: int) -> None:
    """Print the per-step context usage line: used / max tokens (pct)."""
    console.print(_context_subtitle(step_no, used, max_context))


def _log_context(step_no: int, used: int, max_context: int) -> None:
    """Append the per-step context usage to the log: used / max tokens (pct).

    A step at or over the context window is logged at ``WARNING`` (and says
    ``OVER the context window``), not buried among the ``INFO`` lines: the run
    that motivated this printed ``step 500 context: 269,418 / 262,144 tokens
    (102.8%)`` at ``INFO`` and the loop carried on for 125 more steps.
    """
    over = max_context > 0 and used >= max_context
    message = (
        f"step {step_no} context: {used:,} / {max_context:,} tokens "
        f"({100.0 * used / max_context:.1f}%)"
    )
    if over:
        logger.log(
            f"{message} -- OVER the context window: compaction could not bring "
            "the protected turns (system prompt, task, replay-valid recent "
            "suffix) down to fit, so the next request is over-budget and the "
            "proxy may reject it",
            level=logging.WARNING,
        )
    else:
        logger.log(message)


def _maybe_compact(
    console: Console,
    messages: list[ChatCompletionMessageParam],
    max_context: int,
    model: str,
    *,
    budget: int | None = None,
    supported: bool | None = None,
    force: bool = False,
    used_tokens: int | None = None,
) -> CompactionResult | None:
    """Compact ``messages`` in place if it has grown past the context budget.

    The budget is ``max_context - COMPACT_MARGIN`` tokens. While the conversation
    fits, nothing happens; once it exceeds the budget the loop compacts (choosing
    the highest-success strategy, and falling back to the deterministic one when
    the best one fails) so the next step can run without overflowing the proxy's
    context window. ``force`` (the ``/compact`` command) compacts *before* the
    conversation is over budget too -- the ladder and every guarantee below apply
    unchanged, only the "still within budget, nothing to do" short-circuit is
    skipped. Returns the :class:`CompactionResult`, or ``None`` when no
    compaction was needed (or could be attempted).

    **The trigger measures what the proxy measures, not what tiktoken does.**
    ``used_tokens`` is the caller's :attr:`PayloadSize.used` -- the proxy's own
    ``prompt_tokens`` for the payload it last saw, plus the turns appended since.
    It is the number the per-step display prints, so the trigger and the display
    can no longer disagree. A run that measured 228,715 locally against the
    proxy's 268,907 was over the 262,144 window for its last 125 steps while the
    local count said it had headroom (``config.py:TRUST_PROXY_TOKENS``). When
    ``used_tokens`` is ``None`` the payload is counted locally, exactly as before
    -- the fallback for a caller with no usage to report (a forced compaction on
    the first step, a test, ``TRUST_PROXY_TOKENS`` off).

    The *strategies* still compact ``messages`` and still measure them with
    tiktoken: what the proxy sees cannot be edited message by message, and a
    local measurement is the only one that can tell two candidate rewrites apart.
    Only the decision to compact at all is taken on the proxy's number.

    **A failed compaction is never fatal.** ``compact_conversation`` normalises
    every strategy failure to ``CompactionError`` (a ``RuntimeError``; see
    ``coding_agent.compaction``) and falls back from a strategy that fails to the
    deterministic one, but the catch here is deliberately ``except Exception``:
    a compaction runs arbitrary code against a *local* proxy whose behaviour this
    loop cannot trust (an SDK error it does not wrap, a malformed reply, an
    ``AttributeError`` from a proxy that answers something unexpected). Letting
    anything else escape would abort the whole run here, even though the
    deterministic ``trim`` strategy -- which needs no proxy at all -- was one
    step away from saving it. So *any* exception becomes a warning: the failure
    (with its traceback) is logged, the operator is told, and the run continues.

    A returned result only proves the conversation *shrank*; whether it is now
    within the budget is reported by :attr:`CompactionResult.within_budget` and
    re-measured by the caller. When the protected turns alone (system prompt, user
    task, replay-valid recent suffix -- with the oversized tool results inside it
    condensed) still do not fit, the caller continues on the reduced payload rather
    than stopping a run whose conversation it could not shrink any further.
    """
    if budget is None:
        # A caller that did not compute the budget gets the standard one: the
        # margin grows with the payload so the fixed 32,768 cannot be outgrown
        # by the tokenizer/proxy gap (see ``config.py:COMPACT_MARGIN_FACTOR``).
        budget = config.compact_budget(max_context, tokens_in_messages(messages))

    # Free to run: still within the safety budget (and not a forced compaction).
    # The proxy's measurement when the caller has one (see the docstring).
    used = used_tokens if used_tokens is not None else tokens_in_messages(messages)
    if used <= budget and not force:
        return None
    if force:
        logger.log(
            f"compaction forced by the operator (/compact): compacting "
            f"{used:,} tokens of conversation (budget {budget:,})"
        )
    else:
        logger.log(
            f"context budget exceeded ({used:,} tokens > {budget:,} budget); compacting"
        )

    if budget <= 0:
        # The *margin* is larger than the context window (a stubbed discovery in a
        # test, or a model whose window is smaller than ``COMPACT_MARGIN``): there is
        # no payload that could fit, so no compaction could ever help. Saying "the
        # conversation could not be compacted" here would be a lie -- the loop
        # continues on the payload it has and lets the proxy answer.
        logger.log(
            f"the compaction budget is not positive ({budget:,} tokens: "
            f"max_context={max_context:,}, COMPACT_MARGIN={COMPACT_MARGIN:,}); "
            "nothing can be compacted to fit, continuing on the payload as it is"
        )
        console.print(
            f"[yellow]Warning[/yellow]: the compaction budget is not positive "
            f"({budget:,} tokens), so no compaction can make the conversation fit; "
            "continuing on the payload as it is.",
            justify="center",
        )
        return None

    # Not enough turns to compact (system prompt + task only).
    if len(messages) <= 2:
        logger.log(
            "nothing to compact: the conversation is the system prompt and the task "
            "only, and it is already over the budget"
        )
        console.print(
            "[yellow]Warning[/yellow]: the conversation is only the system prompt "
            "and the task, and it is already over the compaction budget, so there "
            "is nothing to compact.",
            justify="center",
        )
        return None

    # Probe the proxy's reasoning support (once per compaction) to score the
    # compaction strategy; summarization is only viable when it is supported.
    # The probe is a live proxy call like any other, so a proxy that misbehaves
    # here (a 5xx, a connection reset) must not kill the run either: without a
    # probe the safe default is "not supported", i.e. the deterministic trim
    # strategy.
    if supported is None:
        try:
            supported = proxy.supports_reasoning(model)
        except Exception as e:  # noqa: BLE001 - any proxy failure means trim
            logger.log(
                f"reasoning support could not be probed ({e.__class__.__name__}: "
                f"{e}); assuming unsupported and using the trim strategy"
            )
            supported = False

    try:
        result = compact_conversation(
            messages,
            budget=budget,
            max_context=max_context,
            supported=supported,
        )
    except Exception as e:  # noqa: BLE001 - compaction talks to a proxy we cannot trust
        # A failed compaction is non-fatal: warn the model rather than abort.
        # The failure (with its traceback) is logged for later debugging.
        # ``Exception`` (not just ``RuntimeError``): compaction talks to a proxy
        # this loop cannot trust, so an unexpected exception type must degrade
        # to a warning too -- exactly like the strategy failure it replaces.
        # ``KeyboardInterrupt`` / ``SystemExit`` are ``BaseException`` and are
        # deliberately *not* swallowed: the loop's Ctrl-C handling still applies.
        logger.log_exception(f"compaction failed: {e!s}")
        console.print(
            f"[yellow]Compaction warning[/yellow]: {e.__class__.__name__}: {e}",
            style="yellow",
        )
        return None

    logger.log(
        f"compacted ({result.strategy}): {result.reason} "
        f"({result.dropped_tokens} tokens dropped -> {result.kept_count} message(s))"
    )
    console.print(
        f"[dim]Proxy[/dim] compacted ({result.strategy}): {result.reason} "
        f"({result.dropped_tokens} tokens -> {result.kept_count} message(s))",
        style="yellow",
    )
    # A compaction that could not reach the budget says so here, instead of leaving
    # the operator to read it out of the loop's next warning: the payload is as small
    # as this conversation can be made while the system prompt, the task and the
    # replay-valid recent turn(s) stay intact.
    if not result.within_budget:
        console.print(
            f"[yellow]Warning[/yellow]: compaction reduced the conversation as far "
            f"as it can ({result.strategy}), but the protected recent turn(s) alone "
            "are larger than the budget.",
            style="yellow",
        )
    return result


class _StepSpinner:
    """A renderable showing an animated spinner and the elapsed time.

    Displayed in a ``rich`` ``Live`` (``auto_refresh=True``) while a step
    waits on the proxy -- before any fragment has streamed in -- so the loop
    gives the operator a live sense of activity instead of silence. The
    spinner frame and the elapsed readout are recomputed on every refresh, so
    both animate while the step is in flight.
    """

    def __init__(self, label: str) -> None:
        self._label = label
        self._spinner = Spinner("dots")
        self._start = time.monotonic()

    def __rich__(self) -> Text:
        now = time.monotonic()
        text = Text()
        text.append_text(cast(Text, self._spinner.render(now)))
        text.append(f" {self._label}", style="dim")
        text.append(f" {now - self._start:.1f}s", style="bold")
        return text


def _run_completion(
    console: Console,
    messages: list[ChatCompletionMessageParam],
    reasoning_effort: str | None,
    model: str,
    step_no: int | None = None,
) -> tuple[AssistantMessage, str, CompletionUsage | None]:
    """Run one streamed completion and return ``(message, reasoning, usage)``.

    Streams the response so the model's reasoning can be shown *live*, in its
    own titled ``Thinking`` panel (blue border), as it is produced. The panel
    is rendered the moment the first reasoning fragment arrives and updated in
    place (a ``rich`` ``Live`` display) on every later fragment, so a long
    thinking phase visibly progresses instead of looking like a hang; when the
    step's stream ends the completed panel is left in place. This keeps the
    reasoning *distinct* from tool output -- the model thinks *before* it
    calls a tool, so rendering it inline would bleed into the tool-output
    panel -- while still showing it live rather than only after the step.

    While the step is still waiting on the proxy -- before any fragment has
    arrived -- an animated ``rich`` spinner with a live elapsed-time readout
    (``_StepSpinner`` in a ``Live`` display with ``auto_refresh``) is shown,
    so each step visibly indicates activity instead of silence between steps.
    The display is handed over to the live Thinking panel the moment reasoning
    starts streaming. On a non-terminal console the spinner is skipped
    entirely (``rich`` cannot animate there), so piped/captured output is
    unchanged. ``step_no`` (optional) names the step in the spinner label.

    Proxies differ in convention, so both are checked -- OpenAI o-series
    expose ``delta.reasoning`` while llama.cpp proxies surface each fragment
    under ``delta.model_extra["reasoning_content"]``. Content and function
    tool calls are accumulated and returned in a normalised assistant message
    ready to append to ``messages``. The returned ``reasoning`` is the
    concatenation of all fragments.

    ``usage`` is the proxy-reported :class:`CompletionUsage` from the final
    stream chunk (requested via ``stream_options: {"include_usage": true}``),
    or ``None`` when the proxy reports none -- callers then count tokens
    locally. If the proxy rejects the ``stream_options`` parameter outright,
    the request is retried once without it, and :data:`_STREAM_USAGE_ENABLED`
    is disabled for every later step so usage falls back to local counting.

    The same safety net covers the ``reasoning_effort``: a proxy that rejects the
    level anyway (its chat template only checks it once a real conversation is
    sent) gets this request retried once without the parameter, and
    :data:`last_reasoning_effort_dropped` is set so the loop stops sending an
    effort for every remaining step -- the model's own reasoning setting is used
    instead of the run failing at every step.
    """
    global _STREAM_USAGE_ENABLED, last_reasoning_effort_dropped

    last_reasoning_effort_dropped = False
    request_started = time.monotonic()

    create_kwargs: dict = {
        "stream": True,
        "tools": TOOLS,
        "messages": messages,
        "model": model,
    }
    if reasoning_effort:
        create_kwargs["reasoning_effort"] = reasoning_effort
    if _STREAM_USAGE_ENABLED:
        # Ask the proxy to report token usage in the final stream chunk, so
        # the per-step context display can show the proxy's own count rather
        # than only our local tiktoken estimate.
        create_kwargs["stream_options"] = {"include_usage": True}

    logger.log(
        f"completion request: model={model!r} messages={len(messages)} "
        f"reasoning_effort={reasoning_effort!r} "
        f"stream_options={'on' if _STREAM_USAGE_ENABLED else 'off'}"
    )

    try:
        stream = client.chat.completions.create(**create_kwargs)
    except APIError as e:
        # The reasoning effort is the one parameter whose rejection is worth
        # recovering from *inside* the step: the level is negotiated at startup
        # (see ``coding_agent.proxy.resolve_reasoning_effort``), but a chat
        # template can still refuse it once a real conversation is sent -- and
        # then every step would fail. Retry this request without the parameter
        # and tell the loop (``last_reasoning_effort_dropped``) to stop sending
        # one, so the run continues on the model's own reasoning setting.
        if "reasoning_effort" in create_kwargs and proxy.is_unsupported_effort(e):
            last_reasoning_effort_dropped = True
            logger.log(
                f"proxy rejected reasoning effort "
                f"{create_kwargs['reasoning_effort']!r} ({e!s}); retrying without "
                "it and continuing with the model's own reasoning setting"
            )
            console.print(
                f"[yellow]Warning[/yellow]: the proxy rejected the reasoning "
                f"effort {create_kwargs['reasoning_effort']!r}; continuing "
                "without one (the model's own reasoning setting).",
                style="yellow",
            )
            create_kwargs.pop("reasoning_effort", None)
            stream = client.chat.completions.create(**create_kwargs)
        # Some proxies reject the stream_options parameter; drop it -- for good,
        # since they will keep rejecting it -- and fall back to local counting.
        elif _STREAM_USAGE_ENABLED and "stream_options" in str(e).lower():
            _STREAM_USAGE_ENABLED = False
            logger.log(
                f"proxy rejected stream_options ({e!s}); retrying without it and "
                "falling back to local token counting for every later step"
            )
            console.print(
                "[dim]Proxy[/dim] does not support stream_options; falling back "
                "to local token counting",
                style="dim",
            )
            create_kwargs.pop("stream_options", None)
            stream = client.chat.completions.create(**create_kwargs)
        else:
            logger.log_exception(f"completion request failed: {e!s}")
            raise

    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls: dict[int, dict] = {}
    finish_reason: str | None = None
    usage: CompletionUsage | None = None

    # Live "Thinking" panel: the reasoning is rendered as its own panel *as
    # it streams in* (the panel appears on the first fragment and is updated
    # in place on every later one), so a long thinking phase visibly
    # progresses instead of looking like a hang. Stopping the Live display
    # leaves the completed panel on the console.
    live: Live | None = None

    # Spinner: while the step waits for the first streamed fragment the
    # console would otherwise be silent, so show an animated spinner with a
    # live elapsed-time readout. Skipped on non-terminal consoles, where
    # ``rich`` cannot animate and the captured output stays unchanged.
    spinner: Live | None = None
    if console.is_terminal:
        label = (
            f"Step {step_no} · waiting for the model"
            if step_no
            else "waiting for the model"
        )
        spinner = Live(
            _StepSpinner(label),
            console=console,
            auto_refresh=True,
            refresh_per_second=4,
        )
        spinner.start()

    try:
        for chunk in stream:
            # Total wall-clock bound on the step (``config.STREAM_TIMEOUT``).
            # The SDK's per-phase timeout only fires *between* chunks, so a
            # proxy that trickles bytes (or never finishes) would otherwise
            # hold the step open indefinitely -- a run was once seen stuck in
            # "waiting for the model" for ~10 hours. Check the deadline on
            # every chunk (and after the loop, for a stream that ended without
            # ever yielding one) and give up when it is spent.
            if STREAM_TIMEOUT is not None:
                _check_stream_deadline(
                    request_started, step_no, console, messages, stream
                )
            # The final stream chunk carries the proxy-reported token usage
            # (requested via stream_options) and no choices.
            if getattr(chunk, "usage", None) is not None:
                usage = chunk.usage
            for choice in chunk.choices or []:
                delta = choice.delta
                finish_reason = choice.finish_reason or finish_reason

                # Live reasoning: show it as it streams in. Two conventions are
                # in use across proxies/models: OpenAI o-series expose
                # ``delta.reasoning``, while llama.cpp proxies surface each
                # fragment under ``delta.model_extra["reasoning_content"]``.
                # Check both so live reasoning displays regardless of which
                # convention the proxy uses.
                reasoning = getattr(delta, "reasoning", None)
                if reasoning is None:
                    extra = getattr(delta, "model_extra", None) or {}
                    reasoning = extra.get("reasoning_content")
                if reasoning:
                    reasoning_parts.append(reasoning)
                    # Reasoning is streaming now: hand the display over from
                    # the wait spinner to the live Thinking panel below.
                    if spinner is not None:
                        spinner.stop()
                        spinner = None
                    # Keep the Thinking panel in sync with the streamed text:
                    # start the Live display on the first fragment, then
                    # update (and refresh) it on every later one so the panel
                    # grows in place instead of appearing only when the step
                    # has finished. Once it outgrows the console it scrolls
                    # (the tail stays visible) instead of freezing.
                    panel = thinking_panel("".join(reasoning_parts), console)
                    if live is None:
                        # ``vertical_overflow="crop"``: the renderable
                        # (``thinking_panel``) clips itself to the console
                        # height and keeps the tail visible, so the panel
                        # scrolls while the reasoning grows; Live's own
                        # cropping must not truncate it first.
                        live = Live(
                            panel,
                            console=console,
                            auto_refresh=False,
                            vertical_overflow="crop",
                        )
                        live.start()
                    else:
                        live.update(panel, refresh=True)

                content = getattr(delta, "content", None)
                if content:
                    content_parts.append(content)

                # Accumulate function tool calls across deltas (id/name/arguments
                # may arrive fragmented, hence the per-index string accumulation).
                for call in getattr(delta, "tool_calls", None) or []:
                    index = getattr(call, "index", 0)
                    entry = tool_calls.setdefault(
                        index, {"id": None, "name": "", "arguments": ""}
                    )
                    if getattr(call, "id", None):
                        entry["id"] = call.id
                    fn = getattr(call, "function", None)
                    if fn is not None:
                        if getattr(fn, "name", None):
                            entry["name"] += fn.name
                        if getattr(fn, "arguments", None):
                            entry["arguments"] += fn.arguments
        # A stream that finished without ever yielding a chunk is still
        # subject to the total bound (e.g. one slow chunk right at the end).
        if STREAM_TIMEOUT is not None:
            _check_stream_deadline(request_started, step_no, console, messages, stream)
    finally:
        # Finalise the displays (leaving the completed panel on the console),
        # or undo them if the stream died mid-way.
        if spinner is not None:
            spinner.stop()
        if live is not None:
            live.stop()

    if usage is not None:
        logger.log(
            f"proxy reported usage: prompt_tokens="
            f"{getattr(usage, 'prompt_tokens', None)} completion_tokens="
            f"{getattr(usage, 'completion_tokens', None)} total_tokens="
            f"{getattr(usage, 'total_tokens', None)}"
        )
    logger.log(f"completion finished: finish_reason={finish_reason!r}")

    global last_finish_reason
    last_finish_reason = finish_reason

    tool_call_list = [
        {
            "id": tool_calls[i]["id"],
            "type": "function",
            "function": {
                "name": tool_calls[i]["name"],
                "arguments": tool_calls[i]["arguments"] or "{}",
            },
        }
        for i in sorted(tool_calls)
        if tool_calls[i]["name"]
    ]

    message: AssistantMessage = {
        "role": "assistant",
        "content": "".join(content_parts) or None,
        "tool_calls": tool_call_list,
    }
    return message, "".join(reasoning_parts), usage


def _style_tool_output(text: str) -> Text:
    """Render a tool result so ``STDOUT`` and ``STDERR`` are visibly distinct.

    ``run_shell`` prefixes its output with ``STDOUT:`` / ``STDERR:`` section
    labels (``STDOUT so far:`` / ``STDERR so far:`` on timeout). A line
    starting with ``STDOUT`` switches the body colour to green, one starting
    with ``STDERR`` to red (the label lines themselves are bold). Results from
    the other tools carry no such labels, so they pass through unstyled and the
    plain text rendered is identical either way.
    """
    styled = Text()
    body_style: str | None = None
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("STDOUT"):
            body_style = "green"
        elif line.startswith("STDERR"):
            body_style = "red"
        base = body_style or "default"
        style = f"bold {body_style}" if line.startswith(("STDOUT", "STDERR")) else base
        styled.append(line, style=style)
        if i != len(lines) - 1:
            styled.append("\n", style=base)
    return styled


def _truncate_lines(text: str, max_lines: int) -> str:
    """Return ``text`` trimmed to ``max_lines`` lines, noting any remainder."""
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return text
    hidden = len(lines) - max_lines
    return "\n".join((*lines[:max_lines], f"... ({hidden} more lines hidden)"))
