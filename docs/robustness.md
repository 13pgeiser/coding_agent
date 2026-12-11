# Robustness

Every blocking or failure-prone operation in the agent is bounded, and every
failure the model can trigger is reported as a tool result rather than a crash.

## `run_shell`: bounded and cleaned up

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

## Bounded proxy requests

**A missing proxy is a clear message, not a traceback.** A *wedged* proxy (one
that accepts the connection and then sends nothing) is the loop's network
equivalent of a hanging `run_shell`: with the SDK defaults the request would
wait out a 600 s read timeout — plus two retries — so a single stuck step cost
~10 minutes of silent spinner. The client in `config.py` therefore passes an
explicit `timeout=TIMEOUT` (default `120.0` seconds, applied to every request
phase) and `max_retries=MAX_RETRIES` (default `1`), so a stuck request fails
fast and the worst case per step is two attempts of 120 s instead of three of
600 s. When the proxy is simply not up, the startup discovery calls in
`run_agent` (model / context window / reasoning support) are wrapped in
`try/except APIConnectionError`: the operator gets a clear
`Proxy not reachable at http://localhost:9931/v1 …` line naming what to bring
up, the failure is logged, and the exception is re-raised so the process still
exits non-zero. The address in that message is `config.BASE_URL`, whatever it
resolved to -- including an `OPENAI_BASE_URL` override -- so the line always
names the proxy the run actually tried, and says how to point the agent at
another one.

**A mid-run proxy failure is retried, but only for a bounded number of steps.**
A step whose request fails with a connection error or an SDK `APIError` (the
ones the in-step recoveries in `_run_completion` do not already cover -- a
rejected reasoning effort or `stream_options`, both retried in place) does not
end the run: local proxies flap, so the failed step is retried with the
checkpoint untouched -- the same recovery the stream timeout uses. The retry is
bounded by `config.py:MAX_API_ERRORS` (default `3`) *consecutive* failures: a
persistently broken proxy ends the run after that many with a clear message
instead of retrying every step forever, and the counter resets on any step that
completes, so a flapping proxy that recovers between failures never accumulates
toward the bound. (A run that had completed at least one step keeps its
checkpoint, so the next start resumes from there.)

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
console (`Step N timed out (1800s, config.STREAM_TIMEOUT); retrying the step.`).

## Malformed or truncated tool-call arguments

Models do emit invalid JSON in a tool call's `arguments`, and a response cut off
mid-way (`finish_reason == "length"`, typically mid-arguments) leaves behind
arguments that are not valid JSON either. Neither case crashes the loop:

- The per-call parse (`json.loads` of `tool_call["function"]["arguments"]`) is
  guarded with `try/except json.JSONDecodeError`: a bad call is answered
  through the normal tool result channel with
  `Error executing {name}: arguments were not valid JSON: ...` (and logged with
  the raw arguments), the tool is not executed, and the loop continues so the
  model can simply retry the call.
- Arguments that parse but are **not a JSON object** (an array, a bare string,
  `null`, a number) are answered the same way --
  `Error executing {name}: arguments must be a JSON object, got ...` -- instead
  of letting a tool's internals raise an opaque `AttributeError` about `.get` /
  iteration on the wrong type.
- The proxy's `finish_reason` for each completion is recorded by
  `_run_completion` (exposed as `agent.last_finish_reason`) and inspected by
  the loop. A turn with `finish_reason == "length"` that requested tools is
  answered for every one of those calls with a clear "the model's response was
  truncated mid-way ... retry with a shorter response" tool result; a truncated
  turn with no tool calls is treated like an empty turn (retried up to
  `MAX_EMPTY_TURNS`, then what the model produced is shown as the answer).

## Tool output is bounded (`config.py:OUTPUT_MARGIN`)

Any of the eleven tools can produce an output larger than the compaction budget
(an unbounded `grep`, a whole large file via `read_file`, a chatty `run_shell`),
and compaction can only drop the *older* turns (the replay-valid recent suffix
is always kept, see [compaction.md](compaction.md)) — so a single result that
large on its own would make the whole conversation uncompactable and stop the
loop. To keep every result compactable by construction, `execute_tool` (the
single choke point every tool result passes through) counts every output and
**condenses** anything over `OUTPUT_MARGIN` (`compaction.py:condense_tool_output`,
default `16384` tokens) instead of feeding it to the model verbatim or throwing
it away: the result keeps the beginning and the end of its text (where the
command, its first results and the error live), states how many tokens were
dropped, and tells the model how to ask for the rest (a line range instead of
the whole file, `head`/`tail`/`grep`, a narrower glob, or redirecting to a file
and reading it in parts). If token counting itself raises on some pathological
input, the condensation falls back to a byte-budget slice (`limit` × ~4 bytes,
head/tail, same note) — a raise-proof guarantee that the step is never taken
down from inside its own bound; the failure is logged.

Discarding it outright was the other half of the compaction bug: the model
learned nothing from the call it had made, and a conversation that had already
grown past the window could not be trimmed back into it. `OUTPUT_MARGIN` is
deliberately much smaller than `COMPACT_MARGIN` so any single result always fits
even when the conversation is already nearly full. The *only* results exempt
from the bound are the failure messages `execute_tool` builds **itself** (an
unknown-tool message, a normalised `Error executing ...`) -- decided by
*provenance*, never by sniffing the result's prefix: a tool's output is
untrusted text and may legitimately begin with `Error executing ` (a `grep` over
the project's own source, say), and such a result is bounded like any other --
otherwise one line of prefix would smuggle an arbitrarily large result past the
bound. The full output of every call is always in `log.txt`, which is uncapped
by design.

Only the portion printed to the **console** is line-capped, by
`config.py:TOOL_OUTPUT_MAX_LINES` (default 50 lines).