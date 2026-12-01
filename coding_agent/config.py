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

# OpenAI-compatible client.
client = OpenAI(
    base_url=BASE_URL,
    api_key="ignored-locally",
)
