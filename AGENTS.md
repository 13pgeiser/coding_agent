# AGENTS.md

Local LLM-driven coding agent: a hand-rolled OpenAI tool-calling loop that talks
to a local model server instead of a paid API.

## Commands

```bash
make run          # bootstrap venv, then start the interactive agent (resume-always)
make demo         # bootstrap venv, run the fixed fib task once, fresh (smoke test)
make check        # DEFAULT TARGET: mdformat on *.md + ruff (format/lint) + ty (type-check)
make test         # run the unit tests (no LLM proxy required)
make mrproper     # delete the venv and caches
```

- `make` with no target runs **checks**, not the agent (`.DEFAULT_GOAL := check`).
- `make test` needs no proxy: the tests exercise the tools and loop helpers directly.

## Prerequisites (the thing that breaks)

- The agent calls a **local LLM proxy**, not a paid API. It must be running at
  `http://localhost:9931/v1` before `main.py` runs (`BASE_URL` in
  `coding_agent/config.py`; there is no other endpoint). Any OpenAI-compatible
  server works (vLLM, llama.cpp, text-generation-inference).
- The proxy must support **SSE streaming** — `STREAM=True` by default so the
  model's reasoning streams live. A proxy without SSE streaming will break.
- `ty` resolves imports against the ambient environment; `make check` points it
  at the venv via `VIRTUAL_ENV`. Don't run `ty` manually without the venv.

## Run / resume behavior

- `make run` **resumes the latest session by default**: `SESSION_PATH` in
  `config.py` defaults to `.agent_session.json` (gitignored). Restart and it
  continues the interrupted task; only `make demo` starts fresh (no session file
  left behind). Set `SESSION_PATH = None` to disable persistence.
- On resume a `<resume-session>` directive names the original task, so a bare
  `continue` doesn't make the model re-read the repo.
- REPL commands (`interactive.py`): `/init` (prompt the agent with `INIT_PROMPT`
  from `config.py` — create/update AGENTS.md), `/compact` (force compaction now),
  `/clear` (wipe history + delete session), `/quit` (save & exit). Ctrl-c
  mid-run saves state and returns to the prompt.

## The task

- `make demo` runs the **hardcoded** `DEMO_TASK` in `main.py`. With `make run`
  the task is whatever you type at the prompt — nothing to hard-code unless you
  want a different demo.
- The loop is capped at `MAX_STEPS` (100) in `config.py`; it stops when the
  model stops requesting tools.

## Architecture

- `coding_agent/` — the package.
  - `config.py` — OpenAI client, `BASE_URL`, `MODEL`, and tunables
    (`MAX_STEPS`, `SHELL_TIMEOUT`, `INPUT_IDLE_TIMEOUT`, `STREAM`, `REASONING_EFFORT`, `SESSION_PATH`,
    compaction / context-window knobs, and `TOOL_OUTPUT_MAX_LINES` — the line cap
    for a tool's rendered console output, where `0` disables printing it).
  - `tools.py` — the 11 tool definitions (`TOOLS`) and their local implementations.
  - `agent.py` — the loop (`run_agent`), compaction (`force_compaction`), and
    session save/restore (`resume_session`, `resume_directive`).
  - `context.py` — token counting + context-window resolution (pure helpers).
  - `interactive.py` — the REPL driver (`run_interactive`).
- `main.py` — thin entry point: `--demo` (one task, fresh) vs the REPL
  (resume-always).

## Gotchas

- `edit_file` **fails loudly** if `old_string` is missing or occurs more than
  once, and writes a `.bak` backup — it won't silently edit the wrong spot.
- `search` skips dotfiles and ignored dirs (`.git`, `.venv`, `node_modules`,
  …) by default and caps at 100 results; `ls` hides dotfiles by default.
- Context auto-compacts when the running token count reaches
  `MAX_CONTEXT - COMPACTION_MARGIN` (`MAX_CONTEXT` defaults to `None`, so the
  window is discovered from the proxy, falling back to 64k).
- Token counting is best-effort: it falls back to a byte estimate when
  `tiktoken` is missing, so the agent still runs without it.
- The interactive REPL won't hang: the prompt read has a Unix `select()`
  idle-timeout (`INPUT_IDLE_TIMEOUT` in `config.py`) — an idle session exits
  instead of blocking forever, and a non-terminal stdin (a piped or captured
  child, e.g. the built binary) warns and exits rather than wedging on a prompt.
- Tool subprocesses (`run_shell`, `git`, diagnostics) run with `stdin=DEVNULL`
  so a child can never grab the interactive TTY and block the loop.

See `README.md` for the full tool table.
