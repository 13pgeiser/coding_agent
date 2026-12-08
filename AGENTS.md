# AGENTS.md

Local LLM-driven coding agent built as a hand-rolled OpenAI tool-calling loop.

## Run

```bash
make          # bootstrap the venv (if needed), install requirements, run main.py
make run      # same as `make`
make lint     # lint/format-check with ruff (dev-only; see requirements-dev.txt)
make ty       # type-check with ty (dev-only; see requirements-dev.txt)
make test     # run the pytest suite (no proxy needed; the client is stubbed)
make coverage # run the pytest suite with a per-line coverage report
make check    # lint + format-check + type-check + tests (make lint && make ty && make test)
make release  # compile the single deployable binary: dist/coding-agent (see *Release build*)
make install  # build the release binary and copy it to ~/bin/coding-agent
make mrproper # remove the venv and all generated/build artifacts
```

The venv (`./venv`) is the build sentinel: it is created and **all** requirements
(runtime via `requirements.txt` plus dev tooling via `requirements-dev.txt`, i.e.
ruff, ty, pytest, and Nuitka for `make release`) are installed exactly once, the
first time any `make` target runs (or after `make mrproper`). Every subsequent
invocation reuses the existing venv and never reinstalls anything.

Manual setup (same effect as `make run`):

```bash
python3 -m venv venv && \
  ./venv/bin/pip install -r requirements.txt && \
  ./venv/bin/pip install -r requirements-dev.txt
./venv/bin/python main.py
```

Requirements are pinned in `requirements.txt`: `openai==3.60.0` (the OpenAI
SDK used to talk to the proxy) and `rich==13.9.4` (styling the console output).

## Linting / formatting

Ruff (lint/format) and ty (type checker) are dev-only tools, configured in
`pyproject.toml` / installed from `requirements-dev.txt` (`ruff==0.17.6`,
`ty==1.1.0`, plus `pytest==8.4.0` / `pytest-cov==7.0.0` for the tests and
`nuitka==4.4.1` / `patchelf==0.19.3.0` for `make release`), since none of them is
needed to run the agent. Run the checks with:

```bash
make check   # or make lint && make ty
./venv/bin/ruff check . && ./venv/bin/ruff format --check .
./venv/bin/ty check --python ./venv
```

`ty check` is pointed at the venv with `--python` so the third-party `openai`
imports resolve. The messages and tools passed to the OpenAI SDK are typed with
the SDK's own TypedDicts (`ChatCompletionMessageParam`,
`ChatCompletionFunctionToolParam`), which is what lets `ty` validate them.

## Testing

The suite lives in the top-level `tests/` directory (outside the `coding_agent`
package) and runs **without a proxy**: the agent loop is driven against a stubbed
OpenAI client, and the tool implementations are exercised directly.

```bash
make test        # or: ./venv/bin/python -m pytest
make coverage     # or: ./venv/bin/python -m pytest --cov=coding_agent --cov-report=term-missing
```

Coverage is configured in `pyproject.toml` (`[tool.pytest.ini_options]` sets
`testpaths = ["tests"]` and `pythonpath = ["."]`; `[tool.coverage.run]` sets
`source = ["coding_agent"]`). The whole suite runs on `make check`.

Test layout:

```
tests/
├── conftest.py         # shared fixtures (e.g. the tool-call builder)
├── test_agent.py       # the tool-calling loop (stubbed client), incl. the compaction it must survive, the reasoning-effort negotiation, and the total stream timeout
├── test_binary.py      # the compiled binary from `make release`: runs without a venv, acts as an interpreter, runs the agent against a proxy, resumes a checkpoint (skipped until dist/coding-agent exists)
├── test_compaction.py  # compaction: scoring, the four rungs of the ladder (summarize / trim / shrink / condense), and every proxy failure the fallback must survive
├── test_context_budget.py # the context budget the trigger reads: PayloadSize (the proxy's count vs tiktoken's), the scaling margin, the loud over-window display, and the cap naming the limit to raise
├── test_config_cli.py  # proxy config + CLI prompt assembly (incl. interactive prompt)
├── test_impl.py        # each tool implementation + shared helpers
├── test_logging.py     # the append-only log.txt logger (exceptions, tracebacks)
├── test_proxy.py       # proxy discovery (context window, model, reasoning support / effort, incl. effort probing)
├── test_session.py     # session resuming (checkpoints, replay/resume whatever the prompt, quarantine of corrupt files, the log proof that the steps went back to the model)
├── test_steps.py       # the step budget: the threshold warning, the handover file, the cap keeping the checkpoint, and the notes reaching the next run's payload
├── test_tokenizer.py   # precise token counting
└── test_tools.py       # execute_tool dispatch + tool schema shapes
```

`tests/test_tools.py` (plus `test_impl.py`) is the pytest port of the repo's
original hand-rolled `test_tools.py` runner — its assertions are preserved and
folded into the same suite, so there is now one runner that `make check` runs.

## Prerequisites (the thing that breaks)

The agent loop calls a **local LLM proxy**, not a real API. It must be running
and reachable at `http://localhost:9931/v1` before `main.py` runs. There is no
fallback endpoint and no config file to point elsewhere — the URL is hardcoded in
`main.py` (`client = OpenAI(base_url=...)`). Bring up your own server there
(e.g. an OpenAI-compatible server such as vLLM / llama.cpp / text-generation-inference).
If the proxy is not up (or a wedged proxy accepts the connection and sends
nothing), the startup discovery in `run_agent` catches the SDK's
`APIConnectionError` and prints a clear `Proxy not reachable at
http://localhost:9931/v1` message naming what to bring up before the run aborts,
instead of dumping a raw SDK traceback. Every proxy request is also bounded
explicitly (see *Robustness*): `config.py:TIMEOUT` (default `120` seconds per
request phase), `config.py:MAX_RETRIES` (default `1`), passed to `OpenAI(...)`,
and `config.py:STREAM_TIMEOUT` (default `1800` seconds — the *total* bound on
one streamed completion, the "waiting for the model" phase; the SDK's per-phase
timeout only fires between chunks, so a trickling or never-finishing stream
would otherwise hold the run open indefinitely — it once ran ~10 hours with no
output) — the SDK defaults (a 600 s read timeout, 2 retries) would let a wedged
proxy cost ~10 minutes per step.

## Task / behavior

- The task comes either from a command-line argument or, when none is passed,
  from `coding_agent/cli.py:DEFAULT_PROMPT` (run via `main.py`,
  `make run`, or `python -m coding_agent`).
  `--prompt="..."` (also `--prompt ...`) passes the task directly: the agent
  runs on it and **exits when it has answered** -- no interactive prompt at
  startup and no follow-up loop (the behaviour before the flag existed). An
  empty value (`--prompt=`) is an empty task: a clean exit, like an empty
  interactive submission. Without the flag the prompt is
  **entered interactively** at startup: `cli.py:read_interactive_prompt` prints
  a header and reads lines one at a time (`input()`) until the user presses
  Enter on an **empty line** or stdin reaches **EOF** (Ctrl-D, or piped input
  running out). The non-empty lines are joined with newlines to form the
  prompt, so a multi-line prompt is just several lines typed in a row. An
  empty submission (immediate empty line / Ctrl-D) exits cleanly with a
  message instead of running an empty task. To run a hardcoded task instead,
  set `DEFAULT_PROMPT` to a non-empty string.
- **Follow-up prompts (interactive mode only).** When the prompt was entered
  interactively (no `--prompt` argument and no `DEFAULT_PROMPT`), the session
  does not end with the first answer: `cli.py:_run_interactively` asks for a
  **follow-up prompt** (`cli.py:read_followup_prompt`, at a `Follow-up>`
  prompt) so the user can refine the previous request. Every run of the loop is
  started with a `followups` slot, so a finished run **keeps** its checkpoint:
  the follow-up run **continues** the answered conversation -- the saved turns
  are replayed verbatim, the conversation's own prompt stays its head, and the
  follow-up is appended as a user turn on top of what the model just did, with
  the loop starting at the conversation's *last* step. A follow-up is **not** a
  resume: the checkpoint it finds was kept deliberately (the answer above), so
  there is no "the previous run did not finish" story and no interrupted step to
  re-enter (`agent.py:_continued_messages`). An **empty line** (Enter / Ctrl-D)
  ends the session -- and the kept checkpoint is then removed, so the next
  start begins fresh -- and `/exit`, `/compact` and `/resume` work there too
  (the latter two run the agent on the checkpoint, which by now holds the
  answered conversation). A run that does not reach an answer (step cap, crash,
  Ctrl-C) ends the session without asking -- there is nothing to refine -- and
  its checkpoint is left for the next start to resume from.
- **Interactive commands** (`cli.py:parse_command` /
  `cli.read_interactive_command`). Before the prompt is typed, the first line
  entered at the `Prompt>` prompt is checked for a command (the header prints
  them; `prompts.py:COMMAND_HELP`):
  - `/exit` quits without running anything (exit code 0).
  - `/compact` runs the agent with a **forced compaction** of the resumed
    conversation: `run_agent(..., force_compact=True)` makes the loop compact
    (the same strategy ladder, the same guarantees) before its *second* step --
    the first step always starts from the bare head / replayed conversation, and
    compaction needs the first step's turns to compress -- even while the payload
    still fits the context budget. A forced compaction that fails is a warning,
    never a dead run.
  - `/resume` plays `session.json`: it reports what the checkpoint holds
    (`session.py:checkpoint_state`, the read-only view of the file) and then runs
    the agent -- `run_agent` already treats an existing checkpoint as the
    conversation to continue (replaying it and re-entering the saved step), so
    the command is that behaviour made explicit. With no usable checkpoint it
    says so and falls through to the normal prompt.
  A command line is consumed by the command, not folded into the prompt text;
  anything that is not a command is prompt text. Commands only exist for the
  interactive prompt (`DEFAULT_PROMPT is None`).
- **Multi-line input, deliberately dependency-free.** Ctrl-J and Shift-Enter
  are indistinguishable from a plain Enter in line-oriented stdin (Ctrl-J is
  just the LF byte, and most terminals send nothing special for Shift-Enter),
  so a terminal-aware readline library such as `prompt_toolkit` -- the usual
  dependency for multi-line prompts -- cannot reliably offer the "Ctrl-J to
  break the line" behavior in the first place, and `rich` (already a
  dependency) has no multi-line prompt primitive. The "empty line submits"
  protocol above gives multi-line prompts in any terminal with no new
  dependency, and it degrades gracefully for piped/`echo` input.
- The agent has eleven tools:
  - `run_shell` (bash, bounded by a 120s timeout — see *Robustness* below)
  - `write_file` (write/overwrite a file, creating parent dirs)
  - `read_file` (read a file, optionally a 1-indexed `start_line`..`end_line` range)
  - `edit_file` (replace a unique `old_string` with `new_string`, or replace a line range)
  - `glob` (find files matching a glob pattern, optionally under a `path`)
  - `list_dir` (list a directory, marking dirs vs files)
  - `append_file` (append content to a file, creating it if it does not exist)
  - `multi_edit` (apply multiple unique `old_string` -> `new_string` replacements to a file in one call)
  - `grep` (search file contents for a regex, returning `path:line:content` per match)
  - `delete_file` (delete a file)
  - `apply_patch` (apply a unified-diff patch to a file)
- Loop is capped at `max_steps=MAX_STEPS` (500, set in `config.py`); stop when the model stops requesting tools. The cap is the run's **backstop, not its budget** -- see *Step budget / handover* below for what happens as a run approaches it (`config.py:STEP_WARN_FRACTION`). Responses are **streamed**, so the model's *reasoning* ("thinking") is shown live in the console as it is produced. Reasoning fragments are handled under both conventions -- OpenAI o-series expose ``delta.reasoning`` while llama.cpp-style proxies (this repo's local proxy) surface each fragment under ``delta.model_extra["reasoning_content"]`` -- so live reasoning displays either way. A tool's full output is fed back to the model unless it exceeds `config.py:OUTPUT_MARGIN` tokens, in which case a bounded head/tail **condensation** of it is fed back instead (see *Robustness*); only the portion printed to the console is line-capped (see `config.py:TOOL_OUTPUT_MAX_LINES`, default 50 lines).

## Console output

The loop (`coding_agent/agent.py`) renders with the
[`rich`](https://github.com/Textualize/rich) library so the three kinds of
console output are visually distinct, and so a tool's *command output* and the
model's *reasoning* never blur together:

- **Reasoning** is shown in its own **titled panel** (``Thinking``, blue
  border), and it is **live**: the panel is rendered as soon as the *first*
  reasoning fragment arrives and updated in place on every later fragment (a
  `rich` `Live` display inside `_run_completion`), so a long thinking phase
  visibly progresses instead of making the model look stuck; the completed
  panel is left in place when the step's stream ends. It is **not** rendered
  inline: the model thinks *before* it calls a tool, so inline reasoning would
  stream in *before* the tool-output panel and bleed into it -- the exact blur
  this loop's design warns against. Keeping it in its own panel, *before* the
  tool call, means "thinking" is always visually distinct from "tool output"
  and is never double-printed. Reasoning fragments are handled under both
  conventions -- OpenAI o-series expose ``delta.reasoning`` while llama.cpp-style
  proxies (this repo's local proxy) surface each fragment under
  ``delta.model_extra["reasoning_content"]`` -- so live reasoning displays
  either way. The panel **scrolls instead of freezing**: once the reasoning
  outgrows the console it keeps the **tail** visible (the newest lines, like
  ``tail -f``) rather than showing a frozen head -- `rich`'s own `Live`
  cropping would truncate it, so the renderable in
  `thinking_panel.py:ScrollingPanel` clips itself to the console height and the
  `Live` display runs with `vertical_overflow="crop"`. A console too small to
  fit a border, a title and one body line (and a non-terminal stdout, which
  hands no console at all) gets the plain, non-scrolling panel. On a non-terminal stdout (pipes, captures, tests) `rich` degrades
  gracefully: no in-place redrawing happens and the completed panel is simply
  printed once the stream ends.
- **Per-step wait spinner.** While a step waits on the proxy -- before any
  streamed fragment has arrived -- the console shows a subtle animated `rich`
  spinner with a live elapsed-time readout (a `Live` display with
  `auto_refresh`, e.g. `⠋ Step 1 · waiting for the model 12.3s`), so the loop
  never looks silent or stuck between steps. The spinner is handed over to the
  live `Thinking` panel the moment reasoning starts streaming, and it is
  skipped entirely on a non-terminal stdout (pipes, captures, tests), where
  the output is unchanged.
- **Steps** are grouped with a `Coding Agent` horizontal rule and a per-step
  call line (`Step N Calling tool(args)`); every tool call and its result is
  wrapped in a coloured **panel** with a title (`Step N · tool output`), and the
  output text is shown inside the panel body. This is the primary visual
  separation between command output and reasoning. The call line's JSON
  arguments are shown in **yellow** (`[yellow]({args})[/yellow]`, escaped so
  brackets in arguments cannot break Rich markup), and `run_shell` output is
  coloured per section — **`STDOUT` green, `STDERR` red** (bold labels; the
  `STDOUT so far:` / `STDERR so far:` timeout sections match too, and all other
  tools' results pass through unstyled). See `agent.py:_style_tool_output`.
- **Per-step context usage** (`Step N Context: used / max tokens (pct%)`) is
  shown **inside the box**, as the *footer* of each step's panel (the bottom
  border of the tool-output box, left-aligned; the final answer panel carries
  it too) so you always see how close the loop is to the proxy's context
  window, right next to the output it belongs to; it prefers the proxy's own
  usage number (see *Context window / compaction*).
- **The final answer** (the model's closing, tool-call-free turn) is shown in
  its own titled panel.
- **Proxy discovery** (context window / reasoning support) is printed as
  dimmed `[dim]…[/dim]` status lines up front; a reasoning effort the model does
  not support is reported as a yellow `Warning` line (and never stops the run --
  see *Reasoning effort* under *Model discovery*).

Console markup (`[b]`, `[dim]`, etc.) and Rich panels are produced directly;
pytest's `capsys` capture strips the markup tags, so tests assert on the plain
text Rich renders rather than the markup.

## Logging

Everything going on is appended to `log.txt` (`config.py:LOG_FILE`, resolved
against the working directory). The log is gitignored, append-only, and
**uncapped and unrotated**: unlike the console -- which line-caps tool output --
the log records the model's *full* reasoning, the tool call arguments, and the
*full* tool results for every step, so a whole session can be replayed line by
line in a later debugging session.

`coding_agent/logger.py` builds on the standard library `logging` module (one
append-mode `FileHandler` on a process-level logger) and exposes
`setup_logging` / `get_logger` / `log` / `log_exception` / `install_excepthook`.
Every entry is timestamped and prefixed with its level.

What is logged:

- session start (working directory + full prompt) and session end/abort;
- a resumed run's whole replay, turn by turn -- every replayed message with its
  content, every replayed tool call with its arguments, and the size of the
  payload handed back (`session resumed: ...`, `session replay [N] <role>: ...`,
  `session replay [N] assistant tool call: <name> args=...`, `session replay:
  handing N message(s) back to the model (X tokens)`) -- the record that the
  previous steps really went back to the model; also the reason a checkpoint
  could not be resumed from, when one was set aside;
- proxy discovery (exposed models, resolved model, context window, reasoning
  support, the reasoning-effort probe results, and the resolved effort --
  including a configured effort that was not supported);
- every completion request (model, message count, `stream_options` state) and
  what the proxy reported back (usage, finish reason, `stream_options`
  fallback);
- the model's full reasoning and full content for every step (no cap);
- every tool call (name + full arguments) and its full result (no cap),
  including tool errors and the full output condensed for exceeding `OUTPUT_MARGIN`;
- per-step context usage;
- every compaction decision (strategy scores, outcome, whether the payload is
  within the budget afterwards) and every stop/abort reason (max steps, compaction
  failure, the graceful Ctrl-C abort);
- the step budget: how many steps are left at the warning threshold, when a
  handover is written (`step N: handover written to handover.md (... work-log
  entries, N step(s) left of 500)`), when one cannot be written, and when the
  previous run's notes are delivered to the model as a user turn;

Exceptions and crashes are appended too, with their full tracebacks, to help
future improvements and debugging sessions:

- any exception a tool raises is logged (with its traceback) before it is
  normalised to the usual `Error executing {name}: ...` message;
- a failed compaction is logged with its traceback before the loop warns and
  continues, and a compaction *strategy* that failed on the way to a working
  fallback is logged with its reason too (`compaction strategy 'summarize'
  failed (CompactionError: the proxy could not summarize the older turns
  (APIStatusError: ...)); falling back to the next candidate`), so the log shows
  both what the proxy did and which strategy finally compacted the history;
- an exception that escapes `run_agent` is logged with its traceback and then
  re-raised, so the process still exits non-zero;
- `cli.py` installs a wrapper around `sys.excepthook`, so any *unhandled*
  exception at the top level (a crash the loop could not catch) -- and a
  Ctrl-C (`KeyboardInterrupt`) -- is appended to the log before the
  interpreter prints it and exits.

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
  turn (`session replay [N] <role>: ...`, `session replay [N] assistant tool
  call: <name> args=...`, then `session replay: handing N message(s) back to the
  model (X tokens)`) -- that is the record proving the context was restored.
  The console says `Resuming from <file>: the previous run did not finish ...`
  plus how many messages were replayed and which step the run continues at.
  Nothing is replayed for its own sake: the payload the first request of the
  resumed run sends *is* the replayed conversation (verified in
  `tests/test_session.py::test_resume_replays_history_and_continues`, which
  inspects the messages the stubbed client receives), and the run then
  continues from the saved step, so step numbers and the context display keep
  counting from where the interrupted run left off.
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
- **The checkpoint's own head is dropped, not replayed** (`session.py:_drop_head`).
  A checkpoint stores the whole conversation, head included, and `replay_messages`
  builds a *fresh* head -- so leaving the saved pair in sent the model **two
  system prompts and two tasks** on every resume (a real run logged
  `session replay [0] system` *and* `[2] system`, `[3] user` *and* `[5] user`:
  ~1k tokens of duplicate payload and a conversation whose opening the model
  could not tell apart). Only a leading `system` + `user` pair is dropped, so a
  conversation that starts on an assistant turn (or a head an older version
  already stripped) is left exactly as it is. The follow-up path
  (`agent.py:_continued_messages`) already stripped this pair; doing it in
  `replay_messages` is what makes both paths agree.
- **The replay is validated.** A history the proxy would reject is not replayed:
  a trailing assistant turn whose tool calls have no answers is dropped (the step
  is requested again), and turns whose `tool` results answer nothing are dropped
  too (an orphaned result is rejected by the proxy *and* the checkpoint would be
  put straight back, repeating the failure on every start). A checkpoint whose
  turns are only its own head holds no conversation, so it is set aside and the
  run starts fresh instead of honouring a step number with nothing behind it.
- **Corrupt input is quarantined, not fatal.** Unreadable JSON, a state that is
  not a session state, a message that is not a chat message, a step that is not
  a number: all of them resolve to `session.NoSession` (the reason is printed
  and logged), the file is *moved aside* to `session.json.corrupt-<timestamp>`
  (gitignored) rather than deleted -- it is the evidence of what the earlier run
  did -- and the run starts fresh. A file that cannot be moved is removed, so a
  broken checkpoint can never keep the agent from starting.
- **Cleanup.** A run that ends (final answer, the empty-turn reasoning
  fallback, or max steps) *removes* the file,
  so the next run starts fresh -- **unless it was started with a `followups`
  slot** (the interactive follow-up loop): such a run *keeps* its checkpoint on
  a finished answer, so the follow-up **continues** that answered conversation
  (its turns replayed, the follow-up appended as a user turn, starting at the
  conversation's last step -- not a resume, see *Follow-up prompts* above); the
  cli removes that checkpoint when the user ends the session. A crash leaves it
  in place, and a graceful
  Ctrl-C abort (see above) re-writes it for the exact abort point before
  leaving it in place too -- either way that is precisely what makes the next
  start a resume.
- The session file path is parameterisable: `run_agent(task, max_steps=None,
  session_file=None, resume=True, force_compact=False, followups=None)`
  defaults `session_file` to
  `config.py:SESSION_FILE` (tests point it at a per-test temp file);
  `resume=False` forces a fresh start and never reads the file. `followups` is
  the interactive mode's follow-up list (see *Follow-up prompts* above): every
  completed answer appends a marker to it, which is how `cli.py` knows the run
  reached an answer and can ask for a follow-up.
- **A run that ran out of steps keeps its checkpoint** (see *Step budget /
  handover*): a run that reaches `MAX_STEPS` no longer deletes `session.json`, it
  writes `handover.md` next to it and leaves both in place, so the next start
  resumes the run *and* receives the notes of what it did. A run that finishes
  normally still removes the checkpoint, as before.

## Step budget / handover

A run normally **finishes** -- the model stops asking for tools -- so the step cap
(`config.py:MAX_STEPS`, 500) is only ever reached by a stuck or exceptionally
long task, and reaching it used to be the worst possible ending: the loop printed
`Stopped: Reached maximum steps.` and **deleted** the checkpoint, so the next
start began from scratch with nothing to go on.

That mattered more than it looks. The run that motivated this spent **426 steps
(1h50m)** on a task that did finish -- and its last ~30 steps were the model
re-running checks it had already run, at the very end of a conversation it had
already lost the thread of. The cost of those steps is not the model's time, it
is the *payload*: every step re-sends the whole conversation, so that run fed the
proxy **49.1M tokens of history to get 144k tokens of work out** (342x), with a
median payload of 116k tokens (59% of the 196k window) and a largest of 178k
(90%). A step is not cheap, and a step spent rediscovering what was already done
is the most expensive kind. (Those figures are from the run's own log; it has
since been rotated away, and this paragraph is what is left of them.)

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
  message (`session replay [N] user: ...`), so the log shows the notes really
  reached the model.
- **The guard never stops a run.** It only ever *adds* information: the warning
  and the file are console/log output, and the notes are one more user turn. With
  `STEP_WARN_FRACTION = None` the loop behaves exactly as it always did (no
  warning, no file, and the cap stops the run as before).
- **A resume that starts past its own limit does nothing.** A checkpoint taken by
  a run with a *larger* budget than this one re-enters at a step that is already
  at or past this run's cap; the loop says so (`Nothing to do: the resumed run
  starts at step 6, past this run's limit of 5 ...`) and leaves both the
  checkpoint and the handover untouched -- no step is run, and the earlier run's
  notes are not overwritten by a run that did no work.
- **Both cap messages name the number to set.** `Stopped: reached the maximum of
  500 steps` and the `Nothing to do` line above each print the remedy with a
  concrete value (`set config.MAX_STEPS above 500` / `set config.MAX_STEPS to at
  least 501`), on their own line so Rich's wrapping cannot hide it. The old text
  said only "raise config.MAX_STEPS" -- so an operator raised it by hand and then
  found the resumed run *still* started past its own limit and ran no step, which
  is the dead end the handover was supposed to remove.
- The handover is written next to the **checkpoint** (derived from
  `session_file`, not read from the working directory), so a run pointed at a
  throwaway checkpoint -- a test, another working directory -- never writes into
  the tree it was started from. A handover that cannot be written is logged, not
  fatal: the notes are an addition to a resume, never a precondition for one.

`agent.py:StepBudget` is the object that holds all of it (the threshold
arithmetic, the work log, the warning, the file); `tests/test_steps.py` covers
the arithmetic, the threshold and cap behaviour, the guard being off, the
handover reaching the next run's payload, and the bounds on the log.

## Robustness

`run_shell` is the one tool that can block indefinitely, so it is bounded and
cleaned up deliberately:

- **Timeout is configurable in `config.py:SHELL_TIMEOUT`** (default `120`
  seconds). `run_shell` spawns the command in its own session / process group
  (`start_new_session=True`, so `shell=True` and the whole subtree of processes
  it can spawn share one group). The bound is made *precise* rather than
  "about 120s-ish": `communicate` runs in a dedicated worker thread, and a
  separate watchdog thread SIGKILLs the process group the instant the
  wall-clock limit is hit (and joins the worker to unblock the capture) -- so
  a command that never terminates, or that buffers its output without ever
  flushing, is hard-bounded at `SHELL_TIMEOUT` rather than at
  `SHELL_TIMEOUT + time-to-capture`. Whatever stdout/stderr was captured before
  the kill is returned for context.
- **Clear error on timeout.** When the timeout fires the tool does *not* raise a
  raw `subprocess.TimeoutExpired`; it returns an unambiguous message that names
  the timeout, the offending command, and that its processes were terminated
  (`Error executing run_shell: command timed out after 120s...`), so the model
  always knows exactly what happened.
- **The whole process tree is terminated between steps.** On timeout the entire
  process group is signalled (SIGTERM, escalating to SIGKILL) and the tool waits
  for the group to exit before returning, guaranteeing that no leftover process
  from a timed-out command survives into the next step. This is what stops a
  runaway `sleep`/`curl | ...` pipeline from hanging the agent forever.
- **Every wait *after* the kill is bounded too.** Killing the *process group*
  does not cover every escape hatch: a grandchild that left the group (double-
  fork, `setsid`, `nohup ... &`, `disown`) while still holding the inherited
  pipe fds means `communicate()` never sees EOF; and a direct child stuck in
  uninterruptible sleep (D state, e.g. blocked on NFS) cannot be SIGKILLed at
  all. So the post-kill waits have hard bounds set by
  `config.py:SHELL_KILL_GRACE` (default `5` seconds): `worker.join(timeout=...)`
  after the deadline abandons the daemon capture worker if it is still alive and
  returns the partial capture with `timed_out=True`, and `proc.wait(timeout=...)`
  in `_kill_process_group` treats a child still alive after SIGKILL + grace as
  gone-for-our-purposes (logging it) instead of hanging. A hanging command can
  therefore never wedge the agent loop past the bound.
- **Binary output is decoded, never fatal.** `run_shell` decodes stdout/stderr
  as UTF-8 with `errors="replace"` (the same permissive family `_grep` uses)
  instead of `text=True`, whose default strict decoding raises
  `UnicodeDecodeError` on non-UTF-8 bytes. That exception used to die *inside
  the daemon worker thread* — a raw traceback on the agent's stderr while the
  tool reported `STDOUT:` / `STDERR:` empty, so any `cat`/`xxd`/build output
  touching non-UTF-8 bytes appeared to succeed with no output. Now the bad
  bytes come back as U+FFFD and the decodable content is preserved; and any
  other exception the capture thread hits is recorded and re-raised on the
  main thread, where `execute_tool` normalizes it to the usual
  `Error executing run_shell: ...` message instead of swallowing it.

These are the same guarantees the agent loop needs so that each step starts from
a clean process state and a slow or hanging command can never wedge the loop.

**Proxy requests are bounded, and a missing proxy is a clear message, not a
traceback.** A *wedged* proxy (one that accepts the connection and then sends
nothing) is the loop's network equivalent of a hanging `run_shell`: with the SDK
defaults the request would wait out a 600 s read timeout — plus two retries — so
a single stuck step cost ~10 minutes of silent spinner. The client in
`config.py` therefore passes an explicit `timeout=TIMEOUT` (default `120.0`
seconds, applied to every request phase) and `max_retries=MAX_RETRIES` (default
`1`), so a stuck request fails fast and the worst case per step is two attempts
of 120 s instead of three of 600 s.

**The "waiting for the model" phase is bounded in total, too.** The SDK's
per-phase timeout only fires *between* stream chunks, so a proxy that keeps
trickling bytes (or never finishes at all) can hold a step open forever — a run
was once observed stuck at "waiting for the model" for ~10 hours with no output.
`config.py:STREAM_TIMEOUT` (default `1800.0` seconds = 30 minutes; `None`
disables the bound) is the *total* wall-clock limit on one streamed completion:
`agent.py:_run_completion` records when the request was sent and checks the
deadline on every chunk (and once more after the stream ends), and on expiry it
closes the wedged stream and raises `agent.StreamTimeoutError`. The loop catches
it per step: nothing was appended to the history (the assistant turn is only
added after a successful completion) and the checkpoint is untouched, so the
same step is simply retried — a slow or wedged proxy costs one step, never the
whole run — and both the timeout and the retry are logged and printed to the
console (`Step N timed out (1800s, config.STREAM_TIMEOUT); retrying the step.`). And when the proxy is simply not up, the
startup discovery calls in `run_agent` (model / context window / reasoning
support) are wrapped in `try/except APIConnectionError`: the operator gets a
clear `Proxy not reachable at http://localhost:9931/v1 …` line naming what to
bring up, the failure is logged, and the exception is re-raised so the process
still exits non-zero — no raw SDK traceback.

**Malformed or truncated tool-call arguments never abort the run.** Models do
emit invalid JSON in a tool call's `arguments`, and a response cut off mid-way
(`finish_reason == "length"`, typically mid-arguments) leaves behind arguments
that are not valid JSON either. Neither case crashes the loop:

- The per-call parse (`json.loads` of `tool_call["function"]["arguments"]`) is
  guarded with `try/except json.JSONDecodeError`: a bad call is answered
  through the normal tool result channel with
  `Error executing {name}: arguments were not valid JSON: ...` (and logged
  with the raw arguments), the tool is not executed, and the loop continues so
  the model can simply retry the call.
- The proxy's `finish_reason` for each completion is recorded by
  `_run_completion` (exposed as `agent.last_finish_reason`) and inspected by
  the loop. A turn with `finish_reason == "length"` that requested tools is
  answered for every one of those calls with a clear
  "the model's response was truncated mid-way ... retry with a shorter
  response" tool result; a truncated turn with no tool calls is treated like
  an empty turn (retried up to `MAX_EMPTY_TURNS`, then what the model produced
  is shown as the answer).

**Tool output is bounded to `config.py:OUTPUT_MARGIN` (default `16384` tokens).**
Any of the eleven tools can produce an output larger than the compaction
budget (an unbounded `grep`, a whole large file via `read_file`, a chatty
`run_shell`), and compaction can only drop the *older* turns (the replay-valid
recent suffix is always kept, see *Context window / compaction*) -- so a single
result that large on its own would make the
whole conversation uncompactable and stop the loop. To keep every result
compactable by construction, `execute_tool` (the single choke point every tool
result passes through) counts every output and **condenses** anything over
`OUTPUT_MARGIN` (`compaction.py:condense_tool_output`) instead of feeding it to
the model verbatim or throwing it away: the result keeps the beginning and the end
of its text (where the command, its first results and the error live), states how
many tokens were dropped, and tells the model how to ask for the rest (a line
range instead of the whole file, `head`/`tail`/`grep`, a narrower glob, or
redirecting to a file and reading it in parts). Discarding it outright was the
other half of the compaction bug: the model learned nothing from the call it had
made, and a conversation that had already grown past the window could not be
trimmed back into it. `OUTPUT_MARGIN` is deliberately much smaller than
`COMPACT_MARGIN` so any single result always fits even when the conversation is
already nearly full. Tool *errors* (never large) pass through unbounded, and the
full output of every call is always in `log.txt`, which is uncapped by design.

## Context window / compaction

The loop talks to a proxy whose **context window** (in tokens) is discovered
once up front via `coding_agent/proxy.py:resolve_max_context`, which prefers
the OpenAI-standard `context_window` field, then `max_model_len` (the field
vLLM-style proxies expose), then llama.cpp's `meta.n_ctx`, and finally
`meta.n_ctx_train` (the model's *trained* window, which llama.cpp reports for a
model loaded with a smaller `n_ctx`; the loaded window wins when both are
present, since that is the budget the server honours).
(A model exposing none of them is a hard error, not a guessed default -- the
budget must be the proxy's real one.)

`config.py:MAX_CONTEXT` is an **upper bound on that discovered window**, not a
second source for it: the loop uses `min(discovered, MAX_CONTEXT)`, so it can
only make the budget *smaller*, never invent a window the proxy did not report
(`None` / `0` disables the cap and runs against the full discovered window).
The default is `262144` (256K): llama.cpp models routinely report huge windows
(Qwen4-35B reaches 1048576, and llama.cpp reports the *loaded* `n_ctx` first),
and letting the conversation grow to a million tokens is slow to serve, heavy on
KV cache, and -- when the server was started with a smaller `--ctx-size` -- not
what the server will actually honour. It is a cap only: the loop still compacts
at `MAX_CONTEXT - COMPACT_MARGIN` and every tool result stays bounded by
`OUTPUT_MARGIN`.

Token counts use [`tiktoken`](https://github.com/openai/tiktoken) — OpenAI's
byte-level BPE tokenizer — via `coding_agent/tokenizer.py:count_tokens`, so the
budget accounts for the *full* payload (system prompt, user turn, every
assistant message and tool result, including tool-call ids/names/arguments),
not just the latest turn.

As history grows the loop keeps a **safety budget**: while
`max_context - COMPACT_MARGIN` tokens remain it runs freely; once the budget is
spent it compacts (compressing older turns) before requesting the next step.

- **Compaction margin** is configurable in `config.py:COMPACT_MARGIN` (default
  `32768`). While under it the loop runs without interruption; once spent it
  compacts before the next step. It is a *floor*, not the whole margin:
  `config.py:COMPACT_MARGIN_FACTOR` (default `0.05`) adds 5% of the payload on
  top, because the gap the margin has to cover is **proportional to the payload**,
  not constant (see *The trigger measures what the proxy measures* below).
  `config.compact_budget(max_context, payload_tokens)` is the single definition
  of the budget, capped so the margin can never eat more than half the window
  (a margin larger than the window would make every budget zero and turn every
  compaction into "nothing can be compacted to fit").
- **The trigger measures what the proxy measures** (`config.py:TRUST_PROXY_TOKENS`,
  default `True`). The loop has *two* token counts and they disagree, by an amount
  that **grows with the payload**: a run measured `cl100k_base` at **228,715**
  while the proxy reported `prompt_tokens=268,907` for the very same conversation
  -- a 17.5% gap, **40,192 tokens** the budget check did not know about. The
  proxy's number includes what the messages do not: the tool schemas, the chat
  template's control tokens and the reasoning scaffolding, all rendered per turn.
  Deciding on the *local* count meant `COMPACT_MARGIN` (32,768) was smaller than
  that discrepancy, so the margin was **consumed by the miscount**: the loop
  concluded it still had ~700 tokens of headroom and ran on -- 500 steps, past the
  262,144 window it was protecting, with the console printing `102.8%` and
  **compaction never firing once**. `agent.py:PayloadSize` is now the single
  source of truth for "how big is this payload": it keeps the largest
  `prompt_tokens` the proxy has reported plus the turns appended since, and both
  the compaction trigger (`_maybe_compact(used_tokens=...)`) and the per-step
  display read it, so the percentage the operator sees is the number the loop
  acts on. Set to `False` for the old tiktoken-only behaviour. The *strategies*
  still measure `messages` with tiktoken (what the proxy sees cannot be edited
  message by message); only the decision to compact at all is taken on the
  proxy's number. `tests/test_context_budget.py` pins this with the run's own
  numbers.
- **A step at or over the context window is loud.** A run printed
  `step 500 context: 269,418 / 262,144 tokens (102.8%)` at `INFO` in dim grey and
  carried on for 125 more steps, so the display now escalates: at 90% of the
  window the subtitle turns **yellow** (`Context nearly full`), at or over it
  **red** (`Context OVER the window`), and `_log_context` writes that step at
  `logging.WARNING` naming the fact that the proxy may reject the request. A
  percentage the operator should act on has to look like one.
- **Tool-output margin** is a separate, much smaller budget, `config.py:OUTPUT_MARGIN`
  (default `16384`): every tool result is bounded to it before it is fed back to
  the model -- an over-budget result is *condensed* to a bounded head/tail summary,
  not discarded (see *Robustness*) -- so any single result always fits in the
  context window and is always something compaction could still protect. This is
  why the loop never re-uses `COMPACT_MARGIN` for that check.
- **Condensation bounds** live in `coding_agent/compaction.py`:
  `SHRINK_HEAD_CHARS` / `SHRINK_TAIL_CHARS` (the head and tail a condensation may
  keep), `SHRINK_MAX_TOKENS` (the ceiling on one condensed result), and
  `SHRINK_MAX_PASSES` (how many tool results one condensation sweep gives up on --
  the bound that keeps a compaction from spending unbounded CPU re-measuring a huge
  payload, see below).
- **Per-step context display.** After every step the loop shows
  `Step N Context: used / max tokens (pct%)` as the *footer* of the step's
  panel (the box's bottom border; the final answer panel carries it too).
  The number is the proxy's own
  where possible: `_run_completion` requests `stream_options: {"include_usage": true}`
  so the proxy reports a `CompletionUsage` in the final stream chunk, and the
  loop shows `usage.prompt_tokens` plus the tokens that step appended (counted
  locally). When the proxy reports no usage -- or rejects the `stream_options`
  parameter outright (the request is retried once without it, a dim status line
  is printed, and `stream_options` is disabled for every later step) -- the
  loop falls back to counting the whole conversation locally with tiktoken.
  Either way the displayed size is the payload the next request will send.
- Compaction is scored, not hard-coded. `coding_agent/compaction.py` offers
  **four** strategies -- a ladder -- and picks the one most likely to let the task
  continue correctly, then falls down it until one lands:

  - **`summarize`** (score 90) — asks the model to write a prose summary of the
    older turns (highest-success when the proxy supports reasoning, since it
    preserves the most task intent).
  - **`trim`** (score 60) — deterministically drops the oldest turns until the
    payload actually fits within the budget (the system prompt, the user task, and
    a replay-valid recent suffix are always kept), and when there is no droppable
    turn left it **condenses the tool results of the protected suffix** instead of
    reporting a compaction that did not happen. Chosen when summarization is
    unavailable, *and* used as the fallback whenever `summarize` fails, so
    compaction never fails just because the proxy lacks a reasoning capability or
    misbehaves during the summarization call.
  - **`shrink_recent_tools`** (score 20) — condenses the oversized tool results
    *inside* the protected recent suffix, largest first, asking the proxy for a
    summary of each output and falling back to a deterministic head/tail
    condensation (the beginning identifies the command, the end carries the error).
  - **`condense_recent_tools`** (score 10) — the last rung: the same condensation,
    deterministic only (no proxy round trip), squeezing every result in the
    protected suffix -- including the newest one, which is what the model is acting
    on right now -- down to what the budget leaves room for. It scores last because
    it gives up verbatim output, but it is what makes the ladder *terminate*: it is
    the only thing that can bring a conversation whose protected suffix alone is
    over the budget back under it.

  The scores live in `compaction.py:STRATEGIES` / `score_strategy`.

  All four protect a **replay-valid suffix**, not "the last message".
  Compaction runs at the start of a step, where the conversation always ends
  on the previous step's last tool result — an OpenAI-compatible API rejects a
  `tool` message that does not answer a preceding assistant `tool_calls`
  message, so the protected tail is that run of trailing tool results *plus*
  the assistant turn whose calls they answer (the same invariant the
  session-resume logic in `agent.py` enforces), and the user task (index 1)
  is always kept out of the dropped middle — it is cheap, and it is the thing
  the summary is supposed to preserve. Getting this wrong used to orphan the
  last tool result, so the step after compaction was rejected; since
  compaction mutates the conversation in place after the last checkpoint
  write, every later resume replayed the same state and hit the same
  rejection — a deterministic crash loop.

  **The strategies agree on what may be dropped.** They all build their output from
  `compaction.py:_old_turns`, the single definition of the head (system prompt +
  task), the droppable middle, and the replay-valid tail, so no strategy can
  invent its own idea of what the proxy must still see.

  **Success is verified in tokens, not messages.** A reported "successful"
  compaction is provably a real reduction: `compact_conversation` raises unless the
  strategy made the conversation smaller -- in payload tokens, or in message count
  (which is what a condensing strategy does when the budget is smaller than
  anything it can give up) -- and never grew it. And the loop re-measures the
  payload with tiktoken *after* compaction.

  **An over-budget conversation is compacted, not abandoned.** The reported dead end
  -- *"the protected recent turn(s) are too large to drop, so it cannot be compacted
  to fit within the proxy's context window"* -- had three causes, and each is now
  fixed:

  - *The suffix could not be shrunk.* A single oversized tool result inside the
    protected suffix used to be untouchable, so `trim` dropped every droppable turn
    and still reported success on a payload that did not fit (`trim` condenses the
    suffix now -- `compaction.py:_condense_within_budget`), and the condensing
    rungs exist for the same job when `trim` is not the chosen strategy.
  - *The summary was judged by its length.* `_MIN_SUMMARY_RATIO` rejected any
    summary shorter than 5% of the payload it replaced -- so the concise reply a
    model asked to "keep it concise" always produced was scored as *truncated*, the
    intent-preserving strategy never ran on a long conversation, and every
    compaction degraded to a blind trim. A summary is now judged on what the **reply
    itself** reports (`_looks_truncated`: a `finish_reason` of `length`, an explicit
    truncation marker, or prose that stops mid-sentence when it was long enough for
    the proxy to have run out of room) -- never on how short it is. A bare `...` is
    *not* a truncation marker: ellipses are ordinary prose, and the note a condensed
    tool result carries starts with one.
  - *The compaction was unboundedly slow.* Every candidate re-counted the whole
    payload per message, so a compaction on a long conversation spent minutes of
    CPU inside a single step (a compaction that looked exactly like a hang). The
    payload is now measured once per condensation sweep, `SHRINK_MAX_PASSES`
    (default 8) bounds how many tool results a sweep gives up on, `count_tokens`
    memoises its results (`tokenizer.py`), and a summarization request is refused
    when the payload it is asked about is larger than
    `_SUMMARY_MAX_INPUT_FACTOR` (4) times the completion it may ask back for --
    a request that cannot plausibly succeed is not worth the round trip, and the
    deterministic rungs behind it need no proxy.

  When the conversation *still* does not fit -- the system prompt, the task and the
  replay-valid recent turn(s) are larger than the budget on their own -- the loop
  says so (`CompactionResult.within_budget` is `False`, and the console prints a
  warning naming the strategy it used) and **continues on the reduced payload**
  rather than throwing the run away: a smaller payload is strictly better than the
  one it had, and a proxy that refuses it answers with an error the loop can report.
  A *non-positive* budget (the margin larger than the window) is reported as such --
  "no compaction can make this fit" -- instead of pretending the conversation could
  not be compacted.

  **A failed strategy is a fallback, never a dead run.** `summarize` is the only
  strategy that talks to the proxy, and a local proxy fails in every way a local
  proxy can: a 5xx, a connection reset, a timeout, a rejected parameter, a reply
  with no `choices`, an empty or non-text reply, a reply that looks truncated.
  None of that may abort the session, because `trim` and the two condensing rungs
  need no proxy cooperation to work, and were one step away from saving it:

  - `_summarize_with_model` normalises **every** failure to
    `compaction.CompactionError` (a `RuntimeError` subclass, so existing
    `except RuntimeError` keeps working), chaining the original exception
    (`raise ... from e`) so the log still shows what the proxy did. The reply is
    read defensively (`_reply_text` / `_field` / `_text_of`): no `choices`, a
    dict-shaped message, a raw-completion `text` field, a `bytes` content, a
    `None` content — all become "no usable summary", never an `IndexError` or an
    `AttributeError`.
  - The summarization request is refused **before** it is sent when the older
    turns do not fit inside the budget together with the summary prompt: a
    request that overflows the context window would be rejected by the proxy
    anyway, and that failure would throw away the most intent-preserving
    strategy.
  - `compact_conversation` walks the candidates in score order and catches
    `Exception` — not just `RuntimeError` — around each one, so a strategy that
    fails with *any* type (an SDK error, a bug, a proxy that answers something
    unexpected) is scored as failed and the next candidate is tried. Only when
    every candidate fails does an error reach the loop, and it names every
    failure. The result records them too (`CompactionResult.failures`), and the
    log shows them (`compaction done (trim, ...): ... (after fallback:
    summarize: ...)`).
  - Every candidate is **verified before it is committed**: it must make the
    conversation smaller (in payload tokens, or in message count when the budget is
    smaller than anything it can give up), must not grow the payload in tokens, must
    not orphan a `tool` result (`_replay_valid`), and must report a self-consistent
    result.
    The conversation is only rewritten once one of them passes, so a compaction
    that cannot work leaves the history exactly as it was.
  - `agent.py:_maybe_compact` then catches `Exception` (not only
    `RuntimeError`) around `compact_conversation`: the failure — with its
    traceback — is logged, a `Compaction warning: <Type>: <message>` line is
    printed, and the loop continues. `KeyboardInterrupt` / `SystemExit` are
    `BaseException` and are deliberately *not* swallowed, so the loop's Ctrl-C
    handling still applies.
  - The reasoning-support probe that runs right before compaction is a live proxy
    call too, so a failing probe is logged and treated as "not supported"
    (i.e. `trim`) instead of killing the run.

  The chosen strategy is reported on the console (e.g.
  `Proxy compacted (trim): dropped oldest turn(s)...`), and a failed compaction
  is non-fatal (the loop warns rather than aborting).

- Precise token counting (`coding_agent/tokenizer.py:count_tokens`,
  `tokens_in_messages`) and compaction (`coding_agent/compaction.py`) are
  exposed from the package namespace.

## Model discovery

The model the loop requests is **discovered, not hard-coded**, unless you ask
for a specific one. In `config.py:MODEL`:

- `None` (the **default**) means *auto-discovery*: the loop asks the proxy which
  model(s) it exposes and uses the **first** one, so it runs against whatever
  proxy is running at `base_url` without a hardcoded name.
- A specific string asks the proxy for that model, matched first exactly, then
  case/whitespace-insensitively, then as a substring (so a nickname that differs
  from the proxy's exposed id still resolves) -- and, as a last resort, falls
  back to the first exposed model if nothing matches.

The discovery functions in `coding_agent/proxy.py` honour this: `resolve_model`
returns the configured model (or the first exposed one when `MODEL` is `None`),
and `resolve_max_context` / `supports_reasoning` / `resolve_reasoning_effort`
take the resolved model name so they all read off the *same* model. The loop
calls each once, up front, and threads the name through `_run_completion` and
compaction (so the summarization call in `coding_agent/compaction.py` uses the
resolved model too). The resolved model name is printed to the console as a
dim `[dim]Proxy[/dim]` status line up front, so you always see which model the
loop locked onto.

**Reasoning effort** is likewise discovered, not assumed -- and it is *checked
before it is ever sent*, because a level the model's chat template rejects fails
*every* completion (i.e. the whole run). `coding_agent/proxy.py:resolve_reasoning_effort`
returns the level the loop sends, or `None` when no effort may be sent at all:

- `config.py:REASONING_EFFORT` (default `"medium"`) is only a **preference**;
- a model that advertises the efforts it accepts (a top-level
  `supports_reasoning` flag, or a list such as vLLM-style
  `capabilities.reasoning_efforts` / `supported_reasoning_efforts`) is checked
  against that list -- the preference is used when it is one of them, otherwise
  the model's **strongest advertised effort** (the last entry the proxy lists,
  skipping the `none` sentinel);
- a model that advertises **no list** is *probed* instead of being sent the
  preference blind (`proxy.py:probe_reasoning_efforts`): each candidate level is
  sent as a tiny throw-away completion (at most four) and the first one the proxy
  does not reject is used. This is the llama.cpp case -- its `/v1/models` reports
  nothing about reasoning, and its chat template raises on an unknown effort
  (`Unexpected reasoning effort medium. Supported efforts are xhigh, high, low
  and off.`), reported as a **500**, so the levels it names in that message are
  parsed and the strongest usable one is the fallback. A model that advertises
  nothing about reasoning is probed once with `low` for the same reason: a
  template that *requires* a level fails every completion when none is sent;
- anything else -- a failure unrelated to the effort (an unrelated 5xx, a
  connection reset, a timeout), or a model that rejects every probed level --
  means **no effort is sent** and the model runs with its own default reasoning.
  An unrelated failure is never read as "this level is unsupported": probing
  stops and nothing is trusted;
- when what the loop ends up sending is **not** the configured preference, the
  loop prints a `[yellow]Warning[/yellow]` line naming the configured level, the
  model and what it will use instead, and **continues** -- an unsupported effort
  is a configuration mismatch, not a reason to stop.

A proxy that only refuses the level once a *real* conversation is sent (rather
than at startup) is covered too: `_run_completion` recognises that rejection
(`proxy.is_unsupported_effort`, matching both the SDK's 4xx message and
llama.cpp's template 500), retries the same request once without the parameter,
prints the same warning, and sets `agent.last_reasoning_effort_dropped` so the
loop stops sending an effort for every remaining step.

## Structure

The Python code lives in the `coding_agent` package; `main.py` is just a thin
entry point that runs the agent on the task from `DEFAULT_PROMPT` or the
`--prompt` argument (typed interactively when neither is given).

```
coding_agent/
├── __init__.py      # public API: run_agent, TOOLS, execute_tool, resolve_max_context, ...
├── config.py        # OpenAI client (explicit timeout + max_retries), base URL, model (auto-discoverable), margins, log + session files (proxy settings)
├── logger.py        # append-only log.txt logging: everything, uncapped, exceptions + tracebacks
├── prompts.py       # SYSTEM_PROMPT + the handover turn, on their own so the session replay can read them without importing the loop
├── proxy.py         # discover the proxy's context window / reasoning support & effort / model name
├── tokenizer.py     # precise token counting (tiktoken: count_tokens, tokens_in_messages)
├── compaction.py    # conversation compaction: the strategy ladder (summarize / trim / shrink / condense) + scoring (compact_conversation, CompactionError)
├── session.py       # session resuming: atomic JSON checkpoints (save_session/load_session) + the validated replay (resume_state/replay_messages/NoSession)
├── thinking_panel.py # the live `Thinking` panel renderable: scrolls (keeps the tail visible) once the reasoning outgrows the console
├── agent.py         # the hand-rolled tool-calling loop (run_agent) + the step budget (StepBudget: the warning, the handover) + Rich console output
└── tools/
    ├── __init__.py  # re-exports TOOLS / execute_tool / TOOL_FUNCTIONS
    ├── schema.py    # tool schemas (declarative, OpenAI function format)
    └── impl.py      # tool implementations + helpers (execute_tool)
```

Schemas and implementations are split from the loop, and proxy settings are
isolated in `config.py`, so each concern can be changed independently.

`cli.py` also holds `is_binary()`, the flag `main.py` uses to keep the released
binary usable as an interpreter (`coding-agent -c ...`, `coding-agent script.py`;
see *Release build*). It is a check on `sys.argv[0]`, on purpose: it used to be
`__name__ == "__main__"`, which is never true for `coding_agent.cli` -- the module
is imported under its own name, so the *entry* module is `__main__` -- and the
binary therefore handed every `-c` argument back to the agent instead of running
it.

- `Makefile` — venv bootstrap + run/lint/ty/test wrapper (`make run` / `make
  test` / `make coverage` / `make check`), plus the `make release` recipe that
  compiles the one-file binary (see *Release build*).
- `main.py` — the repo entry point *and* the entry point that gets compiled into
  the release binary; it keeps a compiled binary usable as an interpreter
  (`coding-agent -c ...`), so the build can be inspected (see *Release build*).
- `nuitka-package.config.yml` — the build's own Nuitka package configuration: the
  anti-bloat rule that keeps `sniffio`'s shipped test suite (and the `pytest` it
  imports) out of the binary, in the format Nuitka uses for packages it knows
  (see *Release build*).
- `docs/release.md` — the release build in full: what the binary is, why each
  Nuitka flag is there, and what is expected of it.

## Release build

`make release` compiles the agent into **one executable**, `dist/coding-agent`,
using [Nuitka](https://Nuitka.org) -- interpreter, `coding_agent` package, the
OpenAI SDK, tiktoken *with its BPE data file* and rich are all packed into that
single file. Deploying is then copying that file to a machine that has neither
Python nor this repository: no venv, no `pip install`, no `main.py`.

```bash
make release          # a few minutes; needs a C compiler + `patchelf`
./dist/coding-agent   # run it from the directory the agent should work in
```

The binary behaves exactly like `make run`: the prompt is typed
interactively (`DEFAULT_PROMPT` is `None`), and `log.txt` / `session.json` /
`handover.md` are resolved against the *current working directory*, so run it
from the tree you want it to work on.

What the recipe does, and the traps it sidesteps (the full version is in
[`docs/release.md`](docs/release.md)):

- **`--mode=onefile`** is what makes it a single file. On Linux it needs
  `patchelf` to rewrite the executable's RPATH: `requirements-dev.txt` pins the
  pip `patchelf` package and the recipe puts the venv's `bin` first on `PATH`, so
  a machine with no system `patchelf` can still build.
- **`--python-flag=no_site`** keeps the site-packages of whatever Python the
  target machine happens to have out of the binary's import path.
- **`--main=main.py`** (rather than a positional argument) makes Nuitka compile
  the entry point as an ordinary module instead of `__main__`, which is what lets
  `main.py` notice it is inside a binary and act as an interpreter
  (`coding-agent -c '...'`, `coding-agent script.py`) instead of restarting the
  agent on every invocation; **`--no-deployment-flag=self-execution`** keeps
  Nuitka from refusing those invocations first. That is also how
  `tests/test_binary.py` inspects a build.
- **`--include-package=...` lists every dependency the agent reaches
  *dynamically*, and this is not optional.** The OpenAI SDK resolves
  `client.chat.completions` through a lazy `__getattr__`
  (`importlib.import_module("openai.resources.chat.chat")`), so no static import
  of that submodule exists in the code; tiktoken loads its BPE file at runtime
  and discovers its encoding plugins through the `tiktoken_ext` registry. Omit
  these and the binary builds, starts, prints its startup banner -- and then dies
  on the *first completion* with `ModuleNotFoundError: No module named
  'openai.resources.chat.chat'`, the failure mode that is hardest to spot because
  everything before the first proxy call looks fine. The rest of the SDK's
  import graph (`pydantic`, `pydantic_core`, `typing_inspection`, `certifi`,
  `anyio`, `sniffio`, `httpcore2`, `httpx2`, `h11`, `idna`, `urllib3`, `requests`,
  `truststore`) is listed too, so the whole graph is compiled rather than left to
  import-time discovery.
- **`--nofollow-import-to=...` keeps the *test code of those dependencies* out of
  the binary.** `--include-package` takes every submodule of a package, and
  several of them ship their test suite inside the distribution, so each one
  reached `pytest` or `unittest` -- which is what Nuitka's anti-bloat plugin
  reports (`anti-bloat: Undesirable import of 'pytest' in
  'sniffio._tests.test_sniffio'`, see
  <https://nuitka.net/info/unwanted-module.html>): a whole test framework
  compiled into the artifact only to produce a warning, and a slower build for a
  file that never runs. Nuitka's own package configuration already drops
  `regex`'s and `certifi`'s tests; the recipe names the ones it does not know
  about (`anyio.pytest_plugin`, `sniffio._tests`, `*.tests`). A pattern matches a
  module **and everything below it**, which is why the one name
  `sniffio._tests` is enough for the whole of sniffio's test suite -- and why
  `*.tests` covers `certifi.tests`, `regex.tests` and anything else added later.
  The warning is answered by *excluding* the tests, never by muting it --
  `--noinclude-pytest-mode=allow` or `--nowarn-mnemonic=unwanted-module` would
  keep compiling pytest, and `tests/test_binary.py` asserts neither is used.
- **`--user-package-configuration-file=nuitka-package.config.yml`** holds the same
  exclusion in the form Nuitka itself uses -- an `anti-bloat` / `no-auto-follow`
  rule for `sniffio` -- so the exclusion is written twice: once as the option that
  provably works, once in Nuitka's package-configuration format (the entry a
  contribution to Nuitka would add for `sniffio`). Both are kept because they are
  independent guards on the same file, and `tests/test_binary.py` checks the
  recipe names both, that the file's checksum is the one Nuitka computes for it,
  and that neither mutes the warning.
- **Nuitka's build tree is deleted after the build** (`dist/main.build`,
  `dist/main.onefile-build` — a few hundred MB of C sources and objects), so
  `dist/` holds the artifact alone. Both `dist/` and `build/` are gitignored and
  `make mrproper` removes them with the venv.

`tests/test_binary.py` verifies the artifact instead of trusting the recipe: from
an empty temporary directory (no venv, no `PYTHONPATH`, no `main.py` in sight) it
checks that the binary refuses an empty prompt, that `coding-agent -c ...` runs and
the compiled package can count tokens (so tiktoken's data file is really inside),
that the whole agent runs against an OpenAI-compatible proxy, and that a
checkpoint left behind by a run whose proxy was unreachable is *resumed* -- the
saved turns replayed, the run finished. The proxy is the one on
`config.BASE_URL` (a compile-time constant, so nothing inside the binary is
patched): the tests stand a minimal stub up on that port when nothing listens
there, and use the real proxy when something does. They **skip themselves** until
`dist/coding-agent` exists, so `make check` stays a fast run that needs no
toolchain; `make release` is what produces the thing they test.

The same file also checks the *recipe*, which needs no binary: that the
`--nofollow-import-to` exclusions of the dependency test code are still there,
that the recipe points Nuitka at `nuitka-package.config.yml` (with the `sniffio`
rule in it, and a checksum Nuitka accepts for it), and that no option mutes the
anti-bloat warning instead of fixing it. Note that `_run` above feeds the binary
an **empty** prompt by default -- a test that does not care what is typed must
never become a full agent run against the real proxy on that port.
