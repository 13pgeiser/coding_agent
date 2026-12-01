"""Configuration and constants for the local LLM-driven agent."""

from openai import OpenAI

# Endpoint for your local LLM proxy. Must be running before the agent runs.
BASE_URL = "http://localhost:9931/v1"

# Model name must match what your local proxy (localhost:9931) exposes.
MODEL = "local"

# System prompt prepended to every conversation.
SYSTEM_PROMPT = (
    "You are an autonomous coding agent. Use the provided tools to write, "
    "test, and debug code until the user's task is fully verified."
)

# Max number of tool-calling steps before the agent stops.
MAX_STEPS = 100

# Reasoning effort passed to the model for every request. Omit `extra_body` to
# disable; this model streams its reasoning into `reasoning_content`.
REASONING_EFFORT = "medium"

# Stream each request (server-sent events) so the model's reasoning appears live
# instead of only after the whole reply is buffered. When False, fall back to the
# single non-streaming request and print reasoning as a block afterwards. The
# local proxy at BASE_URL must support SSE streaming; the OpenAI-compatible
# `stream=True` path is what enables live reasoning.
STREAM = True

# Timeout (seconds) for run_shell.
SHELL_TIMEOUT = 240

# --- Tool tunables -----------------------------------------------------------

# Memory / scratchpad (`notes`). A single small markdown file the agent can
# read/append/reset to hold its plan and findings outside the conversation, so
# they survive past the context window / step budget. It lives in the working
# directory (gitignored) and is skipped by `search`/`ls` (dotfiles).
SCRATCHPAD_PATH = ".agent_scratchpad.md"
SCRATCHPAD_MAX_CHARS = 6000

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
# continues it. Disabled by default so `make run` writes nothing; enable to
# recover from interruptions or to continue past the step cap.
SESSION_PATH: str | None = None

# OpenAI-compatible client.
client = OpenAI(
    base_url=BASE_URL,
    api_key="ignored-locally",
)
