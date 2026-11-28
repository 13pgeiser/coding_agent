"""Client configuration for the local LLM proxy."""

from openai import OpenAI

# Endpoint for your local LLM proxy. Must be running before the agent runs.
BASE_URL = "http://localhost:9931/v1"

# Model name must match what your local proxy (localhost:9931) exposes.
MODEL = "local"

# OpenAI-compatible client.
client = OpenAI(
    base_url=BASE_URL,
    api_key="ignored-locally",
)
