# AGENTS.md

Local LLM-driven coding agent built as a hand-rolled OpenAI tool-calling loop.

## Run

```bash
make run       # creates venv, installs requirements, starts the interactive agent
make demo      # runs the demo task once and exits (quick smoke test)
```

`make run` launches a REPL (`coding_agent/interactive.py`) that resumes any
existing session and lets you hand the agent new tasks in one conversation. It
stops on Ctrl-c (saving state) and understands `/compact`, `/clear`, and `/quit`.
`make demo` bypasses the REPL and runs the demo task once, fresh. Resume is
enabled by default (`SESSION_PATH` in `coding_agent/config.py` defaults to
`.agent_session.json`, gitignored); set it to `None` to disable persistence.

Manual setup (same effect as `make run`):

```bash
python3 -m venv venv && ./venv/bin/pip install -r requirements.txt
./venv/bin/python main.py
```

Runtime dependencies are `openai` (the LLM client) and `rich` (terminal output); `ruff` and `ty` are dev tools. All are listed in `requirements.txt`.

## Prerequisites (the thing that breaks)

The agent loop calls a **local LLM proxy**, not a real API. It must be running
and reachable at `http://localhost:9931/v1` before `main.py` runs. The endpoint
is `BASE_URL` in `coding_agent/config.py`; there is no other endpoint to point it
at. Bring up your own server there
(e.g. an OpenAI-compatible server such as vLLM / llama.cpp / text-generation-inference).

## Task / behavior

- The demo task is **hardcoded** in `main.py` (`DEMO_TASK`, used by `make demo`).
  With `make run` the task is whatever you type at the prompt, so there is
  nothing to hard-code unless you want a different demo. `main.py` takes a
  `--demo` flag to run the fixed task non-interactively.
- The agent has nine tools: `run_shell` (bash, `SHELL_TIMEOUT` = 240s), `read_file`, `write_file`, `edit_file`, `search`, `git`, `ls`, `notes` (scratchpad), `fetch` + `web_search` (HTTP/web), `diagnostics` (structured ruff/ty/pytest). See `tool_implementation.md` for behavior and robustness notes.
- Loop is capped at `max_steps` (= 10); stop when the model stops requesting tools.
- Tunables (`max_steps`, `SHELL_TIMEOUT`, `SYSTEM_PROMPT`) live in `coding_agent/config.py`.

## Structure

- `coding_agent/` — the package: everything except the entry point.
  - `config.py` — OpenAI client, endpoint (`BASE_URL`), `MODEL`, and agent
    constants (`SYSTEM_PROMPT`, `max_steps`, `run_shell` timeout, `SESSION_PATH`).
  - `tools.py` — tool definitions and the local tool implementations.
  - `agent.py` — the agent loop (`run_agent`), compaction, session save/restore.
  - `interactive.py` — the REPL driver (`run_interactive`) wrapping the loop.
- `main.py` — thin entry point: dispatches `make demo` (`--demo`) vs the
  interactive REPL (`make run`, resume-always).
- `tests/` — unit tests for `coding_agent/tools.py` and `coding_agent/agent.py`
  (run with `make test`; they need no LLM proxy).
- `Makefile` — `make run` (bootstrap venv + run), `make check` (format + lint +
  type-check), `make mrproper` (delete venv and temp files).
