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
make mrproper # remove the venv and all generated/build artifacts
```

The venv (`./venv`) is the build sentinel: it is created and **all** requirements
(runtime via `requirements.txt` plus dev tooling via `requirements-dev.txt`, i.e.
ruff, ty, and pytest) are installed exactly once, the first time any `make` target
runs (or after `make mrproper`). Every subsequent invocation reuses the existing
venv and never reinstalls anything.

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
`ty==1.1.0`, plus `pytest==8.4.0` / `pytest-cov==7.0.0` for the tests), since
neither is needed to run the agent. Run the checks with:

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
├── test_agent.py       # the tool-calling loop (stubbed client)
├── test_config_cli.py  # proxy config + CLI prompt assembly
├── test_impl.py        # each tool implementation + shared helpers
├── test_logging.py     # the append-only log.txt logger (exceptions, tracebacks)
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

## Task / behavior

- The task is **hardcoded** in `coding_agent/cli.py` as `DEFAULT_PROMPT` (run via
  `main.py`, `make run`, or `python -m coding_agent`). Edit `DEFAULT_PROMPT` to
  change what the agent does; there is no CLI argument.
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
- Loop is capped at `max_steps=MAX_STEPS` (500, set in `config.py`); stop when the model stops requesting tools. Responses are **streamed**, so the model's *reasoning* ("thinking") is shown live in the console as it is produced. Reasoning fragments are handled under both conventions -- OpenAI o-series expose ``delta.reasoning`` while llama.cpp-style proxies (this repo's local proxy) surface each fragment under ``delta.model_extra["reasoning_content"]`` -- so live reasoning displays either way. A tool's full output is fed back to the model unless it exceeds `config.py:OUTPUT_MARGIN` tokens, in which case the model gets a clear error instead (see *Robustness*); only the portion printed to the console is line-capped (see `config.py:TOOL_OUTPUT_MAX_LINES`, default 50 lines).

## Console output

The loop (`coding_agent/agent.py`) renders with the
[`rich`](https://github.com/Textualize/rich) library so the three kinds of
console output are visually distinct, and so a tool's *command output* and the
model's *reasoning* never blur together:

- **Reasoning** streams **inline and dimmed** (`style="italic dim"`) as it is
  produced, on its own line, so it reads as a private stream of thought rather
  than output. It is never double-printed (the live display is the primary
  path).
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
  dimmed `[dim]…[/dim]` status lines up front.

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
- proxy discovery (exposed models, resolved model, context window, reasoning
  support);
- every completion request (model, message count, `stream_options` state) and
  what the proxy reported back (usage, finish reason, `stream_options`
  fallback);
- the model's full reasoning and full content for every step (no cap);
- every tool call (name + full arguments) and its full result (no cap),
  including tool errors and output discarded for exceeding `OUTPUT_MARGIN`;
- per-step context usage;
- every compaction decision (strategy scores, outcome) and every stop/abort
  reason (max steps, uncompactable conversation, compaction failure).

Exceptions and crashes are appended too, with their full tracebacks, to help
future improvements and debugging sessions:

- any exception a tool raises is logged (with its traceback) before it is
  normalised to the usual `Error executing {name}: ...` message;
- a failed compaction is logged with its traceback before the loop warns and
  continues;
- an exception that escapes `run_agent` is logged with its traceback and then
  re-raised, so the process still exits non-zero;
- `cli.py` installs a wrapper around `sys.excepthook`, so any *unhandled*
  exception at the top level (a crash the loop could not catch) -- and a
  Ctrl-C (`KeyboardInterrupt`) -- is appended to the log before the
  interpreter prints it and exits.

## Robustness

`run_shell` is the one tool that can block indefinitely, so it is bounded and
cleaned up deliberately:

- **Timeout is configurable in `config.py:SHELL_TIMEOUT`** (default `120`
  seconds). `run_shell` spawns the command in its own session / process group
  (`start_new_session=True`, so `shell=True` and the whole subtree of processes
  it can spawn share one group). The command runs with
  `proc.communicate(timeout=SHELL_TIMEOUT)`.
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

These are the same guarantees the agent loop needs so that each step starts from
a clean process state and a slow or hanging command can never wedge the loop.

**Tool output is bounded to `config.py:OUTPUT_MARGIN` (default `8192` tokens).**
Any of the eleven tools can produce an output larger than the compaction
budget (an unbounded `grep`, a whole large file via `read_file`, a chatty
`run_shell`), and compaction can only drop the *older* turns (the most recent
turn is always kept) -- so a single result that large on its own would make the
whole conversation uncompactable and stop the loop. To keep every result
compactable by construction, `execute_tool` (the single choke point every tool
result passes through) counts every output and replaces anything over
`OUTPUT_MARGIN` with a clear, actionable error in the usual
`Error executing {name}: ...` format: it names the tool, the token size, that
the output was discarded to protect the context window, and how to retry with
a smaller, more targeted call (a line range instead of the whole file,
`head`/`tail`/`grep`, a narrower glob, or redirecting to a file and reading it
in parts). `OUTPUT_MARGIN` is deliberately much smaller than `COMPACT_MARGIN`
so any single result always fits even when the conversation is already nearly
full. Tool *errors* (never large) pass through unbounded.

## Context window / compaction

The loop talks to a proxy whose **context window** (in tokens) is discovered
once up front via `coding_agent/proxy.py:resolve_max_context` (prefers the
OpenAI-standard `context_window` field, then falls back to llama.cpp's
`meta.n_ctx`; here the running proxy reports `n_ctx=262144`).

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
  compacts before the next step.
- **Tool-output margin** is a separate, much smaller budget, `config.py:OUTPUT_MARGIN`
  (default `8192`): every tool result is bounded to it before it is fed back to
  the model, so any single result always fits in the context window and is
  always something compaction could still protect (see *Robustness*). This is
  why the loop never re-uses `COMPACT_MARGIN` for that check.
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
- Compaction is scored, not hard-coded. `coding_agent/compaction.py` offers two
  strategies and picks the one most likely to let the task continue correctly:

  - **`summarize`** — asks the model to write a prose summary of the older
    turns (highest-success when the proxy supports reasoning, since it preserves
    the most task intent).
  - **`trim`** — deterministically drops the oldest turns (system prompt and
    the most recent turns are always kept). Chosen when summarization is
    unavailable, so compaction never fails just because the proxy lacks a
    reasoning capability.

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
and `resolve_max_context` / `supports_reasoning` take the resolved model name so
they all read off the *same* model. The loop calls each once, up front, and
threads the name through `_run_completion` and compaction (so the summarization
call in `coding_agent/compaction.py` uses the resolved model too). The resolved
model name is printed to the console as a dim `[dim]Proxy[/dim]` status line up
front, so you always see which model the loop locked onto.

## Structure

The Python code lives in the `coding_agent` package; `main.py` is just a thin
entry point that runs the agent on the hardcoded task.

```
coding_agent/
├── __init__.py      # public API: run_agent, TOOLS, execute_tool, resolve_max_context, ...
├── config.py        # OpenAI client, base URL, model (auto-discoverable), margins, log file (proxy settings)
├── logger.py        # append-only log.txt logging: everything, uncapped, exceptions + tracebacks
├── proxy.py         # discover the proxy's context window / reasoning support / model name
├── tokenizer.py     # precise token counting (tiktoken: count_tokens, tokens_in_messages)
├── compaction.py    # conversation compaction + strategy scoring (compact_conversation)
├── agent.py         # the hand-rolled tool-calling loop (run_agent) + Rich console output
└── tools/
    ├── __init__.py  # re-exports TOOLS / execute_tool / TOOL_FUNCTIONS
    ├── schema.py    # tool schemas (declarative, OpenAI function format)
    └── impl.py      # tool implementations + helpers (execute_tool)
```

Schemas and implementations are split from the loop, and proxy settings are
isolated in `config.py`, so each concern can be changed independently.

- `Makefile` — venv bootstrap + run/lint/ty/test wrapper (`make run` / `make
  test` / `make coverage` / `make check` / `make mrproper`).
