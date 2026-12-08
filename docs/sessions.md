# Session resuming, follow-ups and the step budget

## Session resuming

An interrupted run (a crash, a Ctrl-C, a machine that loses power mid-task) can
be picked up where it stopped, instead of restarting from scratch:

- **Checkpointing.** `coding_agent/session.py` writes the conversation state
  -- task, current step, and the full message history -- to a JSON file,
  `config.py:SESSION_FILE` (default `session.json`, resolved against the
  working directory, gitignored). Each write is atomic (write to
  `session.json.tmp`, `fsync`, then `os.replace`), so a crash mid-write can
  never leave a truncated state behind: the previous complete checkpoint is
  still in place.
- **When it checkpoints.** After every assistant turn (the step is incomplete;
  a resume re-runs that step -- on replay the trailing assistant tool-call
  turn with no tool results is dropped, keeping the saved conversation valid
  to send) and after a step's *last* tool result (the step is complete; a
  resume continues at the next step). Nothing is checkpointed mid-step,
  because a state where an assistant turn has some of its tool calls
  answered and others not would be rejected by the proxy.
- **Graceful Ctrl-C (in-loop abort).** A Ctrl-C mid-run is caught *inside the
  loop* (`agent.py:run_agent`) instead of propagating raw: the loop logs a
  clean abort message and (re)writes the checkpoint with the conversation as it
  stands -- trimming it back to a replay-valid state when the signal lands
  mid-step (between two tool calls, where some of an assistant turn's calls are
  answered and others not -- a state the proxy would reject) -- so the next
  start resumes exactly where the run stopped, even when the interrupt arrives
  between a tool call and the checkpoint write that would otherwise cover it.
  The interrupt is then re-raised, so the process still exits non-zero (the
  cli's handler and the excepthook still record it).
- **Replaying at startup.** *A session file existing means something went
  wrong*: only a run that did not finish leaves one behind. So when
  `session.json` exists at startup `run_agent` treats it as the conversation to
  continue: `session.resume_state` turns the stored turns back into a message
  history -- the system prompt, the task, every assistant turn with its content
  and tool calls, every tool result -- that becomes the history handed to the
  proxy, and the loop re-enters the saved step. The **steps are really passed
  again to the model**: nothing is summarised, no turn is dropped (except the
  ones below that could not be sent), and the log records the replay turn by
  turn -- that is the record proving the context was restored. The console says
  `Resuming from <file>: the previous run did not finish ...` plus how many
  messages were replayed and which step the run continues at. Nothing is
  replayed for its own sake: the payload the first request of the resumed run
  sends *is* the replayed conversation (verified in
  `tests/test_session.py::test_resume_replays_history_and_continues`, which
  inspects the messages the stubbed client receives), and the run then continues
  from the saved step, so step numbers and the context display keep counting
  from where the interrupted run left off.
- **Whatever the current prompt.** The resume does *not* depend on the prompt
  typed at this start (the old "a checkpoint whose task differs is discarded"
  rule is gone -- it threw away a whole interrupted run because the operator
  typed something else). The saved conversation is what the model has to see; a
  prompt that differs from it is reported (`The saved conversation is about a
  different prompt ...`) and delivered to the model as its own user turn, so it
  is never silently dropped. When the conversation already carries the prompt
  (the checkpoint was taken on that very prompt) nothing is added, so it is
  never sent twice.
- **A fresh head.** The system prompt and the task are taken from *this* run's
  configuration (`coding_agent/prompts.py:SYSTEM_PROMPT` -- moved out of
  `agent.py` so the replay can read it without importing the loop -- and the
  prompt typed at this start), and the saved turns are appended after them. A
  checkpoint that predates a change to either would otherwise hand the model a
  head it is no longer running on.
- **The checkpoint's own head is dropped, not replayed**
  (`session.py:_drop_head`). A checkpoint stores the whole conversation, head
  included, and `replay_messages` builds a *fresh* head -- so leaving the saved
  pair in sent the model **two system prompts and two tasks** on every resume
  (a real run logged `session replay [0] system` *and* `[2] system`,
  `[3] user` *and* `[5] user`: ~1k tokens of duplicate payload and a
  conversation whose opening the model could not tell apart). Only a leading
  `system` + `user` pair is dropped, so a conversation that starts on an
  assistant turn (or a head an older version already stripped) is left exactly
  as it is. The follow-up path (`agent.py:_continued_messages`) already
  stripped this pair; doing it in `replay_messages` is what makes both paths
  agree.
- **The replay is validated.** A history the proxy would reject is not replayed:
  a trailing assistant turn whose tool calls have no answers is dropped (the
  step is requested again), and turns whose `tool` results answer nothing are
  dropped too (an orphaned result is rejected by the proxy *and* the checkpoint
  would be put straight back, repeating the failure on every start). A
  checkpoint whose turns are only its own head holds no conversation, so it is
  set aside and the run starts fresh instead of honouring a step number with
  nothing behind it.
- **Corrupt input is quarantined, not fatal.** Unreadable JSON, a state that is
  not a session state, a message that is not a chat message, a step that is not
  a number: all of them resolve to `session.NoSession` (the reason is printed
  and logged), the file is *moved aside* to `session.json.corrupt-<timestamp>`
  (gitignored) rather than deleted -- it is the evidence of what the earlier run
  did -- and the run starts fresh. A file that cannot be moved is removed, so a
  broken checkpoint can never keep the agent from starting.
- **Cleanup.** A run that ends (final answer, the empty-turn reasoning
  fallback, or max steps) *removes* the file, so the next run starts fresh --
  **unless it was started with a `followups` slot** (the interactive follow-up
  loop): such a run *keeps* its checkpoint on a finished answer, so the
  follow-up **continues** that answered conversation. A crash leaves it in
  place, and a graceful Ctrl-C abort re-writes it for the exact abort point
  before leaving it in place too -- either way that is precisely what makes the
  next start a resume.
- The session file path is parameterisable: `run_agent(task, max_steps=None,
  session_file=None, resume=True, force_compact=False, followups=None)`
  defaults `session_file` to `config.py:SESSION_FILE` (tests point it at a
  per-test temp file); `resume=False` forces a fresh start and never reads the
  file. `followups` is the interactive mode's follow-up list: every completed
  answer appends a marker to it, which is how `cli.py` knows the run reached an
  answer and can ask for a follow-up.
- **A run that ran out of steps keeps its checkpoint** (see *Step budget /
  handover* below): a run that reaches `MAX_STEPS` no longer deletes
  `session.json`, it writes `handover.md` next to it and leaves both in place,
  so the next start resumes the run *and* receives the notes of what it did.

## Follow-up prompts (interactive mode only)

When the prompt was entered interactively (no `--prompt` argument and no
`DEFAULT_PROMPT`), the session does not end with the first answer:
`cli.py:_run_interactively` asks for a **follow-up prompt**
(`cli.py:read_followup_prompt`, at a `Follow-up>` prompt) so the user can
refine the previous request. Every run of the loop is started with a
`followups` slot, so a finished run **keeps** its checkpoint: the follow-up run
**continues** the answered conversation -- the saved turns are replayed
verbatim, the conversation's own prompt stays its head, and the follow-up is
appended as a user turn on top of what the model just did, with the loop
starting at the conversation's *last* step.

A follow-up is **not** a resume: the checkpoint it finds was kept deliberately
(the answer above), so there is no "the previous run did not finish" story and
no interrupted step to re-enter (`agent.py:_continued_messages`). An **empty
line** (Enter / Ctrl-D) ends the session -- and the kept checkpoint is then
removed, so the next start begins fresh -- and `/exit`, `/compact` and `/resume`
work there too (the latter two run the agent on the checkpoint, which by now
holds the answered conversation). A run that does not reach an answer (step cap,
crash, Ctrl-C) ends the session without asking -- there is nothing to refine --
and its checkpoint is left for the next start to resume from.

## Step budget / handover

A run normally **finishes** -- the model stops asking for tools -- so the step
cap (`config.py:MAX_STEPS`, 500) is only ever reached by a stuck or
exceptionally long task, and reaching it used to be the worst possible ending:
the loop printed `Stopped: Reached maximum steps.` and **deleted** the
checkpoint, so the next start began from scratch with nothing to go on.

That mattered more than it looks. The run that motivated this spent **426 steps
(1h50m)** on a task that did finish -- and its last ~30 steps were the model
re-running checks it had already run, at the very end of a conversation it had
already lost the thread of. The cost of those steps is not the model's time, it
is the *payload*: every step re-sends the whole conversation, so that run fed the
proxy **49.1M tokens of history to get 144k tokens of work out** (342x), with a
median payload of 116k tokens (59% of the 196k window) and a largest of 178k
(90%). A step is not cheap, and a step spent rediscovering what was already done
is the most expensive kind.

`config.py:STEP_WARN_FRACTION` (default `0.75`, `None` disables the guard) turns
that ending into a **handover**:

- **At the threshold** (`max_steps * STEP_WARN_FRACTION`, i.e. step 375 of 500)
  the loop warns the operator once -- `Running low on steps (125 of 500 left)` --
  and writes the run's **work log** to `config.py:HANDOVER_FILE`
  (`handover.md`, next to the checkpoint): the task, the step it stopped on, how
  much of the budget is left, and every tool call since the last handover with
  its arguments and its result. The full text of every call is in `log.txt`
  anyway (uncapped by design); the handover is the *summary* a successor reads,
  so each entry is clipped (`HANDOVER_ARG_CHARS` / `HANDOVER_RESULT_CHARS`) and
  the log itself is bounded (`HANDOVER_MAX_ENTRIES`, oldest first dropped) -- it
  is stored next to a checkpoint that is rewritten after every step.
- **At the cap** the checkpoint is **kept** (no longer deleted) and the same
  handover is written, so the run ends as a resumable handover rather than a dead
  end: `Stopped: reached the maximum of 500 steps. The session was kept in
  session.json and a handover was written to handover.md ...`.
- **The next run receives the notes.** A resumed run reads `handover.md` and
  delivers it to the model as a **user turn at the end of the replayed
  conversation** (`prompts.handover_prompt`), so the model carries on with what
  its predecessor did instead of rediscovering the tree -- which is what a step
  budget is actually spent on. A user turn appended after the last tool result
  can never orphan a tool result (every prefix of a history the proxy accepts is
  acceptable to it, the invariant compaction protects); a history that does not
  end on a tool result gets the turn inserted before that block, as
  `_append_prompt` does for a new prompt. The turn is logged like every replayed
  message, so the log shows the notes really reached the model.
- **The guard never stops a run.** It only ever *adds* information: the warning
  and the file are console/log output, and the notes are one more user turn. With
  `STEP_WARN_FRACTION = None` the loop behaves exactly as it always did.
- **A resume that starts past its own limit does nothing.** A checkpoint taken by
  a run with a *larger* budget than this one re-enters at a step that is already
  at or past this run's cap; the loop says so (`Nothing to do: the resumed run
  starts at step 6, past this run's limit of 5 ...`) and leaves both the
  checkpoint and the handover untouched -- no step is run, and the earlier run's
  notes are not overwritten by a run that did no work.
- **Both cap messages name the number to set.** `Stopped: reached the maximum of
  500 steps` and the `Nothing to do` line above each print the remedy with a
  concrete value (`set config.MAX_STEPS above 500` / `set config.MAX_STEPS to at
  least 501`), on their own line so Rich's wrapping cannot hide it.
- The handover is written next to the **checkpoint** (derived from
  `session_file`, not read from the working directory), so a run pointed at a
  throwaway checkpoint -- a test, another working directory -- never writes into
  the tree it was started from. A handover that cannot be written is logged, not
  fatal: the notes are an addition to a resume, never a precondition for one.

`agent.py:StepBudget` is the object that holds all of it (the threshold
arithmetic, the work log, the warning, the file); `tests/test_steps.py` covers
the arithmetic, the threshold and cap behaviour, the guard being off, the
handover reaching the next run's payload, and the bounds on the log.