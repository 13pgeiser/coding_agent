# coding_agent

A tiny, local LLM-driven coding agent — a hand-rolled OpenAI tool-calling loop
that talks to your own model server instead of a paid API.

The agent reads, writes, and runs shell commands to complete a task end-to-end
(write code, run tests, debug) until the model replies without calling a tool.

## How it works

1. The `coding_agent` package defines eleven tools for the model: `run_shell`,
   `read_file`, `write_file`, `edit_file`, `search`, `git`, `ls`, `notes`,
   `fetch` (+ `web_search`), and `diagnostics`.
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
make run          # creates the venv, installs deps, then starts the interactive agent
make demo         # same venv; runs the fibonacci task once and exits (quick smoke test)
```

`make run` starts an interactive REPL (see [Interactive mode](#interactive-mode))
that resumes any existing session. `make demo` bypasses the REPL and runs one
fixed task fresh, so it's the fast way to sanity-check a proxy or a change.

## Interactive mode

`make run` launches a REPL around the agent loop. Every turn shares one
conversation, which is checkpointed to a session file after each step so it can
be resumed.

- Type a task and press Enter: the agent works on it, then returns to the prompt.
- `/compact` — force a compaction now (summarise the oldest turns).
- `/clear` — wipe the conversation and delete the session file.
- `/quit` (also `/exit` or `/q`) — save and exit; `/help` lists the commands.
- Ctrl-c mid-run stops just that turn (state is saved) and returns to the
  prompt; Ctrl-c at the prompt exits.

The conversation is resumable: it is checkpointed to a session file after each
step, so `/quit` + restart continues where you left off. `SESSION_PATH` in
`coding_agent/config.py` defaults to `.agent_session.json` (gitignored); set it
to `None` to disable persistence. On resume a `<resume-session>` directive
names the original task, so a bare `continue` doesn't make the agent re-read
the repo from scratch.

## Checks

Format, lint, and type-check the repo:

```bash
make check        # (the default target)
```

This runs mdformat on the markdown, ruff (format + lint) and ty (type-check) on
the `coding_agent/` package. `make check` bootstraps the venv on first run.
(Docker is no longer needed — there are no shell scripts to format or lint.)

Run the unit tests (no LLM proxy required — they exercise the tools and the
loop helpers directly):

```bash
make test
```

Tests live in `tests/` and cover `coding_agent/tools.py` (every tool:
`run_shell`, `read_file`, `write_file`, `edit_file`, `search`, `git`, `ls`,
`notes`, `fetch`/`web_search`, `diagnostics`) and `coding_agent/agent.py` (the
pure tool-call helpers). Git and shell tests create throwaway worktrees in a
temp dir so the repo under test is never modified.

Clean up temporary files (the venv and caches):

```bash
make mrproper
```

## Configure

- **Task** — the demo task is the `DEMO_TASK` string in `main.py` (used by
  `make demo`). With `make run` the task is whatever you type at the prompt, so
  there is nothing to hard-code unless you want a different demo.
- **Model** — set `MODEL` in `coding_agent/config.py` to whatever your
  proxy serves (defaults to `local`).
- **Endpoint** — the base URL is `BASE_URL` in `coding_agent/config.py`; point
  it at your server.
- **Behavior** — the step cap (`max_steps`, default 10) and the `run_shell`
  timeout (`SHELL_TIMEOUT`, 240s) are also in `coding_agent/config.py`.
- **Context window** — the agent prints its running token count after every step
  and auto-compacts (summarises the oldest turns) before it runs out of context.
  The cap (`MAX_CONTEXT`) and the trigger margin (`COMPACTION_MARGIN`, 32k) are
  tuned in `coding_agent/config.py`. `MAX_CONTEXT` defaults to `None`, so the
  window is discovered from the proxy at start (it reads the standard
  `context_window` field, then llama.cpp's `meta.n_ctx`), falling back to
  `DEFAULT_MAX_TOKENS` (64k) when the proxy reports nothing.

## Tools available to the agent

| Tool | Behavior |
|--------------|------------------------------------------------------|
| `run_shell` | Runs a bash command (240s timeout) |
| `read_file` | Reads a file's contents |
| `write_file` | Writes/overwrites a file with the given content |
| `edit_file` | Replaces an exact snippet (or line range) in a file, atomically |
| `search` | Regex search across files → `path:line: match` (bounded) |
| `git` | Structured git ops: status, diff, commit, push, stash, restore_stash |
| `ls` | Bounded, indented directory listing (dotfiles hidden by default) |
| `notes` | Persistent scratchpad — read/append/reset notes outside the context window (plan & findings) |
| `diagnostics` | Bounded, structured ruff/ty/pytest summaries → `file:line: severity: rule: message` |
| `fetch` | Fetch an http(s) URL (timeout, byte cap, retries) → text/markdown |
| `web_search` | Lightweight web search (DuckDuckGo HTML) → title / url / snippet |

## Layout

- `coding_agent/` — the package: everything except the entry point.
  - `config.py` — OpenAI client, endpoint (`BASE_URL`), `MODEL`, and agent
    tunables (`SYSTEM_PROMPT`, `max_steps`, `run_shell` timeout).
  - `tools.py` — tool definitions and the local tool implementations.
  - `agent.py` — the agent loop (`run_agent`), compaction, and session
    save/restore.
  - `interactive.py` — the REPL driver (`run_interactive`) wrapping the loop,
    with `/compact`, `/clear`, and ctrl-c handling.
- `main.py` — thin entry point: dispatches `make demo` (`--demo`, one task,
  fresh) vs the interactive REPL (`make run`, resume-always).
- `Makefile` — `make run` (bootstrap venv + run), `make check` (format + lint +
  type-check), and `make mrproper` (delete venv and temp files).
- `ruff.toml` — ruff config (line length 120, rules E/F/I).
- `requirements.txt` — runtime dependencies (`openai` for the client, `rich` for output, `tiktoken` for token counting).
- `requirements-dev.txt` — test + static-analysis tools (`pytest`, `ruff`, `ty`, `mdformat`).
- `AGENTS.md` — notes for future agents working in this repo.
