# AGENTS.md

Local LLM-driven coding agent built as a hand-rolled OpenAI tool-calling loop.

## Run

```bash
bash main.sh   # creates venv, installs requirements, runs main.py
```

Manual setup (same effect as `main.sh`):

```bash
python3 -m venv venv && ./venv/bin/pip install -r requirements.txt
./venv/bin/python main.py
```

Runtime dependency is `openai`; `ruff` and `ty` are dev tools. All are listed in `requirements.txt`.

## Prerequisites (the thing that breaks)

The agent loop calls a **local LLM proxy**, not a real API. It must be running
and reachable at `http://localhost:9931/v1` before `main.py` runs. There is no
fallback endpoint and no config file to point elsewhere — the URL is hardcoded in
`main.py` (`client = OpenAI(base_url=...)`). Bring up your own server there
(e.g. an OpenAI-compatible server such as vLLM / llama.cpp / text-generation-inference).

## Task / behavior

- The task is **hardcoded** in `main.py` `__main__` as the `prompt` variable.
  Edit that variable to change what the agent does; there is no CLI argument.
- The agent has three tools: `run_shell` (bash, 240s timeout), `write_file`, `read_file`.
- Loop is capped at `max_steps=10`; stop when the model stops requesting tools.

## Structure

- `coding_agent/` — the package: everything except the entry point.
  - `config.py` — OpenAI client, endpoint (`BASE_URL`), and `MODEL`.
  - `tools.py` — tool definitions and the local tool implementations.
  - `agent.py` — the agent loop (`run_agent`).
- `main.py` — thin entry point (imports `run_agent` from the package and runs the
  hardcoded demo task).
- `main.sh` — venv bootstrap + run wrapper.
