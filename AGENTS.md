# AGENTS.md

Local LLM-driven coding agent built as a hand-rolled OpenAI tool-calling loop.

This file is the short map: what to run, what must be true for a run to work,
and where the details live. Each area has its own document under [`docs/`](docs/)
— read the one you are about to change.

| doc | what it covers |
| --- | --- |
| [docs/cli.md](docs/cli.md) | task input (`--prompt`, `DEFAULT_PROMPT`, interactive prompt), `/exit` `/init` `/compact` `/resume`, the eleven tools |
| [docs/console-output.md](docs/console-output.md) | the `rich` rendering: live `Thinking` panel, spinner, step panels, context footer |
| [docs/logging.md](docs/logging.md) | the uncapped `log.txt`: what is recorded, tracebacks, the excepthook |
| [docs/sessions.md](docs/sessions.md) | `session.json` checkpoints, replay/resume rules, Ctrl-C abort, follow-ups, step budget & `handover.md` |
| [docs/robustness.md](docs/robustness.md) | shell/process bounds, proxy timeouts, malformed tool-call arguments, tool-output condensation |
| [docs/compaction.md](docs/compaction.md) | context window discovery, the budget, the four-rung compaction ladder and its fallbacks |
| [docs/model-discovery.md](docs/model-discovery.md) | model / context window / reasoning-effort negotiation with the proxy (`context_window`, `max_model_len`, `context_length`, llama.cpp's `meta.n_ctx`) |
| [docs/testing.md](docs/testing.md) | the pytest suite, its layout and its conventions |
| [docs/release.md](docs/release.md) | the Nuitka one-file binary: every flag and what `tests/test_binary.py` checks |

## Run

```bash
make          # bootstrap the venv (if needed), install requirements, run main.py
make run      # same as `make`
make lint     # lint/format-check with ruff (dev-only)
make ty       # type-check with ty (dev-only)
make test     # run the pytest suite (no proxy needed; the client is stubbed)
make coverage # pytest with a per-line coverage report
make check    # lint + format-check + type-check + tests
make release  # compile the single deployable binary: dist/coding-agent
make install  # build the release binary and copy it to ~/bin/coding-agent
make mrproper # remove the venv and all generated/build artifacts
```

The venv (`./venv`) is the build sentinel: it is created and **all**
requirements (runtime via `requirements.txt`, dev tooling via
`requirements-dev.txt` — ruff, ty, pytest, and Nuitka + patchelf for
`make release`) are installed exactly once, the first time any `make` target
runs (or after `make mrproper`); every later invocation reuses it and never
reinstalls. Manual setup:

```bash
python3 -m venv venv && ./venv/bin/pip install -r requirements.txt \
  && ./venv/bin/pip install -r requirements-dev.txt
./venv/bin/python main.py
```

Runtime deps are pinned in `requirements.txt`: `openai==3.60.0` (SDK used to
talk to the proxy) and `rich==13.9.4` (console styling). Lint/format/type/test
tools are dev-only, configured in `pyproject.toml`, and are not needed to run
the agent. `ty check` is pointed at the venv (`--python ./venv`) so the
third-party `openai` imports resolve; SDK TypedDicts
(`ChatCompletionMessageParam`, `ChatCompletionFunctionToolParam`) are what let
`ty` validate the messages and tools passed to it.

## Prerequisites (the thing that breaks)

The agent loop calls a **local LLM proxy**, not a real API. It must be running
and reachable at `http://localhost:9931/v1` before `main.py` runs. The address
is set in `coding_agent/config.py:BASE_URL`, and `OPENAI_BASE_URL` (the
environment variable the OpenAI SDK itself reads) overrides it — so a second
engine on another port needs no edit and no rebuild:

```bash
OPENAI_BASE_URL=http://localhost:9932/v1 python main.py   # or ./dist/coding-agent
```

There is no other fallback and no config file to point elsewhere. Bring up your
own OpenAI-compatible server (vLLM / llama.cpp / FastFlowLM /
text-generation-inference).

If the proxy is not up, the startup discovery catches the SDK's
`APIConnectionError` and prints a clear `Proxy not reachable at
http://localhost:9931/v1` message naming what to bring up (and how to point the
agent elsewhere) before the run aborts, instead of dumping a raw SDK traceback.
Every proxy request is explicitly
bounded — `config.TIMEOUT` (120 s per request phase), `config.MAX_RETRIES` (1),
`config.STREAM_TIMEOUT` (1800 s *total* bound on one streamed completion; the
SDK's per-phase timeout only fires between chunks) — see
[docs/robustness.md](docs/robustness.md).

## Behaviour in one paragraph

The task comes from `--prompt` (run and exit when answered) or, with no flag,
from an interactive prompt typed line by line until an empty line / Ctrl-D,
where `/exit`, `/init`, `/compact` and `/resume` are recognised and answered runs are
followed by a `Follow-up>` prompt. The loop then hands the conversation to the
model and executes the eleven tools it asks for (`run_shell`, `write_file`,
`read_file`, `edit_file`, `multi_edit`, `append_file`, `delete_file`, `glob`,
`grep`, `list_dir`, `apply_patch`), streaming the model's reasoning into its own
panel, capping each tool result at `config.OUTPUT_MARGIN` tokens, showing
per-step context usage, and compacting older turns when the payload nears the
proxy's context window. A run is capped at `config.MAX_STEPS` (500); a Ctrl-C
mid-run writes a resumable checkpoint, and a run that exhausts the cap keeps its
checkpoint plus a `handover.md` the next run receives. Details:
[docs/cli.md](docs/cli.md), [docs/sessions.md](docs/sessions.md),
[docs/compaction.md](docs/compaction.md).

## Invariants to preserve when editing

- **Never orphan a `tool` result.** A `tool` message must always answer a
  preceding assistant `tool_calls` message; every history the proxy accepts has
  this property, and compaction, resume-replay and handover turns all enforce it.
- **A failure the model caused is a tool result, not a crash.** Bad JSON
  arguments (invalid, or valid JSON that is not an object), truncated responses,
  tool exceptions, proxy errors and a failed compaction all degrade into a
  message the loop continues from.
- **Nothing blocking is unbounded.** Every wait — shell commands, proxy
  requests, the stream, post-kill cleanup, compaction's own token counting — has
  an explicit bound in `config.py` or `compaction.py`. A proxy that fails
  mid-run is retried, but only for `config.MAX_API_ERRORS` (3) consecutive
  steps; a tool result that merely *starts with* `Error executing ` is still
  condensed — the condensation exemption is by provenance, not by prefix.
- **The context budget is decided on the proxy's number** (`TRUST_PROXY_TOKENS`),
  and the console shows exactly the number the loop acts on.
- **`log.txt` is uncapped by design**; only the *console* is capped.
- **Tests assert on rendered text, not Rich markup**, and always point
  `run_agent` at a temp `session_file`.
- **The release recipe is tested, not trusted** — changing `make release` means
  checking `tests/test_binary.py` still describes it (and never muting the
  anti-bloat warning; exclude the offending test code instead).

## Structure

```
coding_agent/
├── __init__.py       # public API: run_agent, TOOLS, execute_tool, resolve_max_context, ...
├── config.py         # OpenAI client (explicit timeout + max_retries), base URL, model, margins, log/session/handover files
├── logger.py         # append-only log.txt logging: everything, uncapped, exceptions + tracebacks
├── prompts.py        # SYSTEM_PROMPT + the handover turn, on their own so the session replay can read them without importing the loop
├── proxy.py          # discover the proxy's context window / reasoning support & effort / model name
├── tokenizer.py      # precise token counting (tiktoken: count_tokens, tokens_in_messages)
├── compaction.py     # compaction ladder (summarize / trim / shrink / condense) + scoring
├── session.py        # atomic JSON checkpoints + the validated replay
├── thinking_panel.py # the live `Thinking` panel renderable (keeps the tail visible)
├── cli.py            # prompt input, interactive commands, follow-up loop, is_binary()
├── agent.py          # the tool-calling loop (run_agent) + the step budget (StepBudget) + Rich output
└── tools/
    ├── __init__.py   # re-exports TOOLS / execute_tool / TOOL_FUNCTIONS
    ├── schema.py     # tool schemas (declarative, OpenAI function format)
    └── impl.py       # tool implementations + helpers (execute_tool)

Makefile                  # venv bootstrap + run/lint/ty/test wrappers + `make release`
main.py                   # entry point, also the entry point compiled into the binary (acts as an interpreter inside it)
nuitka-package.config.yml # the build's anti-bloat rule for `sniffio`
docs/*.md                 # the details behind this file
```

Schemas and implementations are split from the loop, and proxy settings are
isolated in `config.py`, so each concern can be changed independently.
`cli.py:is_binary()` checks `sys.argv[0]` on purpose — it used to be
`__name__ == "__main__"`, which is never true for `coding_agent.cli`, so the
binary handed every `-c` argument to the agent instead of running it (see
[docs/release.md](docs/release.md)).