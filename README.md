# coding_agent

A tiny, local LLM-driven coding agent — a hand-rolled OpenAI tool-calling loop
that talks to your own model server instead of a paid API.

The agent reads, writes, and runs shell commands to complete a task end-to-end
(write code, run tests, debug) until the model replies without calling a tool.

## How it works

1. The `coding_agent` package defines three tools for the model: `run_shell`, `write_file`, `read_file`.
2. It sends the task + tool definitions to an OpenAI-compatible endpoint.
3. The model calls a tool, `main.py` runs it locally, feeds the output back,
   and repeats — up to `max_steps` (default 10).
4. When the model stops requesting tools, it's done.

## Prerequisites

- **A local LLM server** reachable at `http://localhost:9931/v1`
  (any OpenAI-compatible server: vLLM, llama.cpp, text-generation-inference, …).
  This is the only external dependency; without it the agent can't run.
- Python 3 with `pip`.

## Run

```bash
bash main.sh      # creates the venv, installs deps, and runs main.py
```

`main.sh` sets up a virtualenv on first run. Equivalent manual setup:

```bash
python3 -m venv venv && ./venv/bin/pip install -r requirements.txt
./venv/bin/python main.py
```

## Checks

Format, lint, and type-check the repo:

```bash
bash check.sh
```

This runs shfmt + shellcheck on the shell scripts and ruff (format + lint) and
ty (type-check) on the `coding_agent/` package. `check.sh` bootstraps the venv
on first run.

## Configure

- **Task** — the prompt is hardcoded in `__main__` at the bottom of `main.py`
  (there is no CLI argument). Edit that variable to change what the agent does.
- **Model** — set `MODEL` in `coding_agent/config.py` to whatever your
  proxy serves (defaults to `local`).
- **Endpoint** — the base URL is `BASE_URL` in `coding_agent/config.py`; point
  it at your server.
- **Behavior** — the step cap (`max_steps`, default 10) and the `run_shell`
  timeout (`SHELL_TIMEOUT`, 240s) are also in `coding_agent/config.py`.

## Tools available to the agent

| Tool         | Behavior                                             |
|--------------|------------------------------------------------------|
| `run_shell`  | Runs a bash command (240s timeout)                     |
| `write_file` | Writes/overwrites a file with the given content      |
| `read_file`  | Reads a file's contents                              |

## Layout

- `coding_agent/` — the package: everything except the entry point.
  - `config.py` — OpenAI client, endpoint (`BASE_URL`), `MODEL`, and agent
    tunables (`SYSTEM_PROMPT`, `max_steps`, `run_shell` timeout).
  - `tools.py` — tool definitions and the local tool implementations.
  - `agent.py` — the agent loop (`run_agent`).
- `main.py` — thin entry point with the hardcoded demo task.
- `main.sh` — venv bootstrap + run wrapper.
- `check.sh` — format + lint + type-check: shfmt and shellcheck (scripts),
  ruff (format + lint) and ty (type-check) on `coding_agent/`.
- `ruff.toml` — ruff config (line length 120, rules E/F/I).
- `requirements.txt` — dependencies (`openai`, plus `ruff` and `ty` dev tools).
- `AGENTS.md` — notes for future agents working in this repo.
