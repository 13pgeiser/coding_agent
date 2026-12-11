# Task input: CLI, prompts and interactive commands

## Where the task comes from

- The task comes either from a command-line argument or, when none is passed,
  from `coding_agent/cli.py:DEFAULT_PROMPT` (run via `main.py`, `make run`, or
  `python -m coding_agent`).
- `--prompt="..."` (also `--prompt ...`) passes the task directly: the agent
  runs on it and **exits when it has answered** -- no interactive prompt at
  startup and no follow-up loop. An empty value (`--prompt=`) is an empty task:
  a clean exit, like an empty interactive submission.
- Without the flag the prompt is **entered interactively** at startup:
  `cli.py:read_interactive_prompt` prints a header and reads lines one at a
  time (`input()`) until the user presses Enter on an **empty line** or stdin
  reaches **EOF** (Ctrl-D, or piped input running out). The non-empty lines are
  joined with newlines, so a multi-line prompt is just several lines typed in a
  row. An empty submission exits cleanly with a message instead of running an
  empty task.
- To run a hardcoded task instead, set `DEFAULT_PROMPT` to a non-empty string.

## Multi-line input, deliberately dependency-free

Ctrl-J and Shift-Enter are indistinguishable from a plain Enter in
line-oriented stdin (Ctrl-J is just the LF byte, and most terminals send nothing
special for Shift-Enter), so a terminal-aware readline library such as
`prompt_toolkit` -- the usual dependency for multi-line prompts -- cannot
reliably offer the "Ctrl-J to break the line" behavior in the first place, and
`rich` (already a dependency) has no multi-line prompt primitive. The
"empty line submits" protocol above gives multi-line prompts in any terminal
with no new dependency, and it degrades gracefully for piped/`echo` input.

## Interactive commands

`cli.py:parse_command` / `cli.read_interactive_command`. Before the prompt is
typed, the first line entered at the `Prompt>` prompt is checked for a command
(the header prints them; `prompts.py:COMMAND_HELP`):

- `/exit` quits without running anything (exit code 0).
- `/init` runs the agent on `prompts.py:INIT_PROMPT` -- a fixed task that
  creates or updates `AGENTS.md` from the repository's source code -- as a
  fresh run on the current conversation.
- `/compact` runs the agent with a **forced compaction** of the resumed
  conversation: `run_agent(..., force_compact=True)` makes the loop compact (the
  same strategy ladder, the same guarantees) before its *second* step -- the
  first step always starts from the bare head / replayed conversation, and
  compaction needs the first step's turns to compress -- even while the payload
  still fits the context budget. A forced compaction that fails is a warning,
  never a dead run.
- `/resume` plays `session.json`: it reports what the checkpoint holds
  (`session.py:checkpoint_state`, the read-only view of the file) and then runs
  the agent -- `run_agent` already treats an existing checkpoint as the
  conversation to continue, so the command is that behaviour made explicit. With
  no usable checkpoint it says so and falls through to the normal prompt.

A command line is consumed by the command, not folded into the prompt text;
anything that is not a command is prompt text. Commands only exist for the
interactive prompt (`DEFAULT_PROMPT is None`), and at a `Follow-up>` prompt too
-- where `/init` runs the same task as at startup.

### The Docker sandbox check

`cli.py:main` runs the sandbox check at *every* start (both the `--prompt` and
the interactive path), before anything is read or run: `cli.py:is_docker` looks
for Docker's own markers -- the `/.dockerenv` file and the `docker` /
`/kubepods` lines Docker (or Podman) writes to `/proc/1/cgroup` -- and
`cli.py:_warn_not_in_docker` prints a **red `Not in Docker` warning banner**
(a `rich` panel with a red border) when neither is there, because the agent's
tools (`run_shell`, `write_file`, ...) execute directly on the machine the
agent was started on. The check is read-only and cheap; the result is also
written to the log, and a failed check (no `/proc`, e.g.) never breaks the
start -- it just prints the warning.

### A `/word` that names no command is an error, not a prompt

`cli.py:unknown_command` decides it: a line whose *first word* starts with `/`
but is not one of `/exit`, `/init`, `/compact`, `/resume` is a mistyped command
(`/quuit`, `/help`, `/foo`). The line is reported -- `Unknown command: /quuit --
commands are /exit, /init, ...`, plus a note that it is *not* being sent to the
agent -- and the prompt is asked again, so the text never reaches the model as a
task (which is what happened before: the typo was answered as a prompt). This
applies at every prompt that reads a line: the `Prompt>` command line, the
continuation lines of a multi-line prompt, and the `Follow-up>` prompt. A slash
anywhere else (`add a / to the header`, `a/b`) is plain prompt text, and an empty
line at `Follow-up>` still ends the session.

## Follow-up prompts

See [sessions.md](sessions.md#follow-up-prompts-interactive-mode-only): after
an answered interactive run the loop asks at a `Follow-up>` prompt, keeps the
checkpoint so the next run continues the answered conversation, and ends the
session on an empty line / Ctrl-D.

## The tools

The agent has eleven tools, declared in `coding_agent/tools/schema.py` and
implemented in `coding_agent/tools/impl.py`:

| tool | notes |
| --- | --- |
| `run_shell` | bash, bounded by `config.SHELL_TIMEOUT` (see [robustness.md](robustness.md)) |
| `write_file` | write/overwrite a file, creating parent dirs |
| `read_file` | read a file, optionally a 1-indexed `start_line`..`end_line` range |
| `edit_file` | replace a unique `old_string` with `new_string`, or replace a line range |
| `multi_edit` | apply multiple unique `old_string` -> `new_string` replacements in one call |
| `append_file` | append content to a file, creating it if it does not exist |
| `delete_file` | delete a file |
| `glob` | find files matching a glob pattern, optionally under a `path` |
| `grep` | search file contents for a regex, returning `path:line:content` per match |
| `list_dir` | list a directory, marking dirs vs files |
| `apply_patch` | apply a unified-diff patch to a file |

The loop is capped at `max_steps=MAX_STEPS` (500, `config.py`) and stops when
the model stops requesting tools. Responses are **streamed**, so the model's
*reasoning* is shown live in the console as it is produced (see
[console-output.md](console-output.md)). A tool's full output is fed back to the
model unless it exceeds `config.OUTPUT_MARGIN` tokens, in which case a bounded
head/tail **condensation** of it is fed back instead; only the portion printed
to the console is line-capped (`config.TOOL_OUTPUT_MAX_LINES`, default 50).