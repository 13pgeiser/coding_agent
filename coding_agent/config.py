"""Configuration and constants for the local LLM-driven agent."""

from openai import OpenAI

# Endpoint for your local LLM proxy. Must be running before the agent runs.
BASE_URL = "http://localhost:9931/v1"

# Model name must match what your local proxy (localhost:9931) exposes.
MODEL = "local"

# System prompt prepended to every conversation.
SYSTEM_PROMPT = """
You are an autonomous coding agent. Use the provided tools to write,
test, and debug code until the user's task is fully verified.

# Communication
- Use clear file paths when referring to files.
- Keep responses clear and concise, and avoid unnecessary technical jargon.

# Working in codebases
- Keep changes consistent with the structure, naming, style, and patterns of the surrounding code.
- Treat unfamiliar files or changes as potential user work and investigate before deleting or overwriting them.
- When it exists, read AGENTS.md
"""

INIT_PROMPT = """
Create or update `AGENTS.md` for this repository.

The goal is a compact instruction file that helps future OpenCode sessions avoid mistakes and ramp
up quickly. Every line should answer: "Would an agent likely miss this without help?" If not, leave
it out.

User-provided focus or constraints (honor these):

## How to investigate

Read the highest-value sources first:
- `README*`, root manifests, workspace config, lockfiles
- build, test, lint, formatter, typecheck, and codegen config
- CI workflows and pre-commit / task runner config
- existing instruction files (`AGENTS.md`, `CLAUDE.md`, `.cursor/rules/`, `.cursorrules`,
  `.github/copilot-instructions.md`)
- repo-local OpenCode config such as `opencode.json`

If architecture is still unclear after reading config and docs, inspect a small number of
representative code files to find the real entrypoints, package boundaries, and execution flow.
Prefer reading the files that explain how the system is wired together over random leaf files.

Prefer executable sources of truth over prose. If docs conflict with config or scripts, trust the
executable source and only keep what you can verify.

## What to extract

Look for the highest-signal facts for an agent working in this repo:
- exact developer commands, especially non-obvious ones
- how to run a single test, a single package, or a focused verification step
- required command order when it matters, such as `lint -> typecheck -> test`
- monorepo or multi-package boundaries, ownership of major directories, and the real
  app/library entrypoints
- framework or toolchain quirks: generated code, migrations, codegen, build artifacts,
  special env loading, dev servers, infra deploy flow
- testing quirks: fixtures, integration test prerequisites, snapshot workflows,
  required services, flaky or expensive suites
- important constraints from existing instruction files worth preserving

Good `AGENTS.md` content is usually hard-earned context that took reading multiple files to infer.

## Questions

Only ask the user questions if the repo cannot answer something important. Use the `question` tool
for one short batch at most.

Good questions:
- undocumented team conventions
- branch / PR / release expectations
- missing setup or test prerequisites that are known but not written down

Do not ask about anything the repo already makes clear.

## Writing rules

Include only high-signal, repo-specific guidance such as:
- exact commands and shortcuts the agent would otherwise guess wrong
- architecture notes that are not obvious from filenames
- conventions that differ from language or framework defaults
- setup requirements, environment quirks, and operational gotchas
- references to existing instruction sources that matter

Exclude:
- generic software advice
- long tutorials or exhaustive file trees
- obvious language conventions
- speculative claims or anything you could not verify
- content better stored in another file referenced via `opencode.json` `instructions`

When in doubt, omit.

Prefer short sections and bullets. If the repo is simple, keep the file simple. If the repo is
large, summarize the few structural facts that actually change how an agent should work.

If `AGENTS.md` already exists, improve it in place rather than rewriting blindly. Preserve verified
useful guidance, delete fluff or stale claims, and reconcile it with the current codebase.
"""

# Max number of tool-calling steps before the agent stops.
MAX_STEPS = 200

# Reasoning effort passed to the model for every request. Omit `extra_body` to
# disable; this model streams its reasoning into `reasoning_content`.
REASONING_EFFORT = "medium"

# Stream each request (server-sent events) so the model's reasoning appears live
# instead of only after the whole reply is buffered. When False, fall back to the
# single non-streaming request and print reasoning as a block afterwards. The
# local proxy at BASE_URL must support SSE streaming; the OpenAI-compatible
# `stream=True` path is what enables live reasoning.
STREAM = True

# Timeout (seconds) for run_shell. A child that outlives this is terminated.
SHELL_TIMEOUT = 240

# Idle timeout (seconds) for the interactive prompt. The REPL read is guarded by
# a Unix `select()` (see coding_agent.interactive), so a session that goes idle
# — you step away, or stdin is an open-but-idle pipe — exits instead of waiting
# forever. No-op when 0.
INPUT_IDLE_TIMEOUT = 240

# --- Tool tunables -----------------------------------------------------------

# Memory / scratchpad (`notes`). A single small markdown file the agent can
# read/append/reset to hold its plan and findings outside the conversation, so
# they survive past the context window / step budget. It lives in the working
# directory (gitignored) and is skipped by `search`/`ls` (dotfiles).
SCRATCHPAD_PATH = ".agent_scratchpad.md"
SCRATCHPAD_MAX_CHARS = 6000

# Line cap for a tool's rendered output in the console (`_render_tool_result`).
# A single command's stdout is capped so a huge result can't flood the terminal.
# Set to 0 to disable rendering the tool output entirely.
TOOL_OUTPUT_MAX_LINES = 50

# Web / HTTP fetch (`fetch`, `web_search`). stdlib-only (urllib), so no extra
# dependency. Bounded by a timeout and a hard byte cap; results are sliced to
# `FETCH_MAX_BYTES` for the model. Network egress is required.
FETCH_TIMEOUT = 20
FETCH_MAX_BYTES = 20_000
# Retry transient network failures (timeouts, 5xx, connection resets) this many
# times, with a short exponential backoff. 4xx client errors are never retried
# (retrying won't fix a bad request).
NETWORK_MAX_ATTEMPTS = 3

# Structured diagnostics (`diagnostics`). Default cap on returned lines.
DIAG_MAX_RESULTS = 50

# Session save / restore. When set, `run_agent` checkpoints the conversation to
# this path after every step and on completion, and `resume_session(path)`
# continues it. A single shared file holds the latest session (overwrite each
# run), and it is gitignored so the shared session never gets committed. Enabled
# by default so `make run` / `quit` + restart resumes where you left off.
SESSION_PATH: str = ".agent_session.json"

# --- Compaction / context window -------------------------------------------
# The running conversation is counted in tokens (see coding_agent/context.py).
# When the running count reaches MAX_CONTEXT - COMPACTION_MARGIN, the oldest
# part of the conversation is summarised and replaced so the agent can keep
# working past the cap.
#
# MAX_CONTEXT (int | None): the model's context window in tokens. None (the
# default) opts into discovering the window from the model registry via
# `client.models.list()` at start (this repo's llama.cpp proxy reports it via
# `meta.n_ctx`); a concrete value is the authoritative cap instead. When
# discovery fails, the window falls back to DEFAULT_MAX_TOKENS, so the agent
# always has a ceiling -- it never runs uncapped. 0 disables compaction (pure
# token counting).
MAX_CONTEXT = None
# Concrete fallback context window (tokens) when the proxy can't report one.
# 64k fits most local models; discovery (see context.resolve_max_context) takes
# precedence over this.
DEFAULT_MAX_TOKENS = 65_536
# Tokens of head-room kept below the ceiling before compaction fires. This is
# the single trigger: compaction fires once the running count reaches
# MAX_CONTEXT - COMPACTION_MARGIN. It is the value the task explicitly asks to
# be configurable.
COMPACTION_MARGIN = 32_000
# One-line prompt used to ask the model to summarise the old context.
COMPACTION_SUMMARY_HINT = (
    "Summarise the following conversation in enough detail that a "
    "coding agent could continue the work without the original text. "
    "Keep code, file paths, and decisions."
)
# Number of the most recent messages to keep verbatim around a summary so the
# recent context stays exact after compaction.
COMPACTION_KEEP_RECENT = 6

# OpenAI-compatible client.
client = OpenAI(
    base_url=BASE_URL,
    api_key="ignored-locally",
)
