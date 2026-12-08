# Testing

The suite lives in the top-level `tests/` directory (outside the `coding_agent`
package) and runs **without a proxy**: the agent loop is driven against a stubbed
OpenAI client, and the tool implementations are exercised directly.

```bash
make test        # or: ./venv/bin/python -m pytest
make coverage    # or: ./venv/bin/python -m pytest --cov=coding_agent --cov-report=term-missing
```

Coverage is configured in `pyproject.toml` (`[tool.pytest.ini_options]` sets
`testpaths = ["tests"]` and `pythonpath = ["."]`; `[tool.coverage.run]` sets
`source = ["coding_agent"]`). The whole suite runs on `make check`.

## Test layout

```
tests/
├── conftest.py         # shared fixtures (e.g. the tool-call builder)
├── test_agent.py       # the tool-calling loop (stubbed client), incl. the compaction it must survive, the reasoning-effort negotiation, and the total stream timeout
├── test_binary.py      # the compiled binary from `make release`: runs without a venv, acts as an interpreter, runs the agent against a proxy, resumes a checkpoint (skipped until dist/coding-agent exists)
├── test_compaction.py  # compaction: scoring, the four rungs of the ladder (summarize / trim / shrink / condense), and every proxy failure the fallback must survive
├── test_context_budget.py # the context budget the trigger reads: PayloadSize (the proxy's count vs tiktoken's), the scaling margin, the loud over-window display, and the cap naming the limit to raise
├── test_config_cli.py  # proxy config + CLI prompt assembly (incl. interactive prompt)
├── test_impl.py        # each tool implementation + shared helpers
├── test_logging.py     # the append-only log.txt logger (exceptions, tracebacks)
├── test_proxy.py       # proxy discovery (context window, model, reasoning support / effort, incl. effort probing)
├── test_session.py     # session resuming (checkpoints, replay/resume whatever the prompt, quarantine of corrupt files, the log proof that the steps went back to the model)
├── test_steps.py       # the step budget: the threshold warning, the handover file, the cap keeping the checkpoint, and the notes reaching the next run's payload
├── test_tokenizer.py   # precise token counting
├── test_thinking_panel.py # the scrolling `Thinking` panel renderable
└── test_tools.py       # execute_tool dispatch + tool schema shapes
```

`tests/test_tools.py` (plus `test_impl.py`) is the pytest port of the repo's
original hand-rolled `test_tools.py` runner — its assertions are preserved and
folded into the same suite, so there is now one runner that `make check` runs.

## Conventions worth knowing

- **Console assertions are on plain text.** Rich markup (`[b]`, `[dim]`, …) is
  stripped by pytest's `capsys` capture, so tests assert on the text Rich
  *renders*, never on the markup.
- **The session file is always parameterised.** `run_agent(..., session_file=...)`
  points at a per-test temp file; `resume=False` forces a fresh start and never
  reads the file.
- **The binary tests skip themselves** until `dist/coding-agent` exists, so
  `make check` stays a fast run that needs no toolchain (see
  [release.md](release.md)). When they do run, they stand a minimal OpenAI stub
  up on `config.BASE_URL` if nothing listens there, and never feed the binary an
  accidental prompt that would become a full agent run.
- **A test that does not care what the model is asked must say so.** Feed an
  empty prompt (or an explicit task) rather than relying on `DEFAULT_PROMPT`.