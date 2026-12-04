"""Command-line entry point for the agent.

Holds the (hardcoded) default task so that the package console script,
``python -m coding_agent``, and the repo's ``main.py`` all share one definition.
"""

import os

from . import run_agent

# The task is hardcoded here (there is no CLI argument). Edit this variable to
# change what the agent does.
DEFAULT_PROMPT = """
When running with hipfire engine, the process starts and works a while but
suddenly, the tool stops after a reasoning chapter with an empty
Answer box. An example is below. Can you investigate and maybe fix?

---

But wait, is that what the user wants? "a specific string to ask for a
particular model" — yes, they want to ask for a particular model.
 If the string matches, we ask for that model. If it doesn't match 
 but is a nickname, we fall back. This is the existing behavior for
  context discovery, so it's consistent.

OK here's my concern though. Let me reconsider whether to send the 
resolved id or the configured string. 

Let me look at this from a different angle. What does the proxy 
actually accept? The proxy is an OpenAI-compatible server. It exposes 
a list of models via `/v1/models`. When you make a completion request,
 you specify `model` in the request body. The proxy matches this against 
 its known models.

In the test stub, the exposed model is 
`/models/gguf/Ornith-1.5-35B-Q4_K_M.gguf`. This is what the proxy
 knows. So the completion request should use this id.

When `MODEL = None` (auto-discovery), we pick the 
first model → "/models/gguf/Ornith-1.5-35B-Q4_K_M.gguf".

When `MODEL = "ornith-

╭─ Answer ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
│                                                                                                                                                                                          │
╰──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
phoenix@ai350:~/pgeiser/ai/coding_agent$ 
"""


def main() -> None:
    prompt = DEFAULT_PROMPT + f"\nThe working directory is {os.getcwd()}\n"
    prompt += "\nRead AGENTS.md if it exists."
    run_agent(prompt)


if __name__ == "__main__":
    main()
