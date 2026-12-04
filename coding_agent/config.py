"""Package configuration.

The agent loop talks to a *local* OpenAI-compatible LLM proxy (e.g. vLLM,
llama.cpp, or text-generation-inference) rather than a real API endpoint.
Everything the loop needs to reach that proxy lives here so it can be tuned in
one place.
"""

from openai import OpenAI

# The proxy must be running and reachable here before the agent runs.
# There is no fallback endpoint and no config file to point elsewhere.
BASE_URL = "http://localhost:9931/v1"

# The API key is only required by the SDK; it is ignored by the local proxy.
API_KEY = "ignored-locally"

# The model name must match what the local proxy exposes at ``base_url``.
MODEL = "ornith-1.5:35b-a3b"

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
