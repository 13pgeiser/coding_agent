# Logging

File logging is **opt-in**: it is only written when the agent is started with
the `--log` flag (`main.py --log` -- which `make run` always passes), or when
`logger.enable_logging()` is called explicitly (the tests do this when they
retarget the logger). Without it, `log` / `log_exception` are no-ops and no log
file is created.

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

## What is logged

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
  previous run's notes are delivered to the model as a user turn.

## Exceptions and crashes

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
  exception at the top level (a crash the loop could not catch) -- and a Ctrl-C
  (`KeyboardInterrupt`) -- is appended to the log before the interpreter prints
  it and exits.