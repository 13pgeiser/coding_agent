# AGENTS.md

Local LLM-driven coding agent built as a hand-rolled OpenAI tool-calling loop.

## Run

```bash
make run       # bootstrap the venv (if needed), install requirements, run main.py
make lint      # lint/format-check with ruff (dev-only; see requirements-dev.txt)
make mrproper  # remove the venv and all generated/build artifacts
```

Manual setup (same effect as `make run`):

```bash
python3 -m venv venv && ./venv/bin/pip install -r requirements.txt
./venv/bin/python main.py
```

Requirements are pinned in `requirements.txt` (`openai==3.60.0`).

## Linting / formatting

Ruff is configured in `pyproject.toml` and kept as a **dev-only** dependency in
`requirements-dev.txt` (`ruff==0.17.6`), since it is not needed to run the agent.
Install it (after the venv exists) and run the checks with:

```bash
./venv/bin/pip install -r requirements-dev.txt   # or: make lint
./venv/bin/ruff check . && ./venv/bin/ruff format --check .
```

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
- The agent has six tools:
  - `run_shell` (bash, 240s timeout)
  - `write_file` (write/overwrite a file, creating parent dirs)
  - `read_file` (read a file, optionally a 1-indexed `start_line`..`end_line` range)
  - `edit_file` (replace a unique `old_string` with `new_string`, or replace a line range)
  - `glob` (find files matching a glob pattern, optionally under a `path`)
  - `list_dir` (list a directory, marking dirs vs files)
- Loop is capped at `max_steps=100`; stop when the model stops requesting tools.

## Structure

The Python code lives in the `coding_agent` package; `main.py` is just a thin
entry point that runs the agent on the hardcoded task.

```
coding_agent/
├── __init__.py      # public API: run_agent, TOOLS, execute_tool, ...
├── config.py        # OpenAI client, base URL, and model (proxy settings)
├── agent.py         # the hand-rolled tool-calling loop (run_agent)
└── tools/
    ├── __init__.py  # re-exports TOOLS / execute_tool / TOOL_FUNCTIONS
    ├── schema.py    # tool schemas (declarative, OpenAI function format)
    └── impl.py      # tool implementations + helpers (execute_tool)
```

Schemas and implementations are split from the loop, and proxy settings are
isolated in `config.py`, so each concern can be changed independently.

- `Makefile` — venv bootstrap + run wrapper (`make run` / `make mrproper`).
