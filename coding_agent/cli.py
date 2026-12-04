"""Command-line entry point for the agent.

Holds the (hardcoded) default task so that the package console script,
``python -m coding_agent``, and the repo's ``main.py`` all share one definition.
"""

import os

from . import run_agent

# The task is hardcoded here (there is no CLI argument). Edit this variable to
# change what the agent does.
DEFAULT_PROMPT = """
Please fix:

│ Proxy compacted (trim): dropped oldest turn(s); no summarization available (28 tokens -> 3 message(s))                                                                                   │
│ Step 6 Calling write_file({'path': 'x', 'content': 'hi'})                                                                                                                                │
│ ╭─ Step 6 · write_file output                                                                                                                                                            │
│ ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╮                           │
│ │ Successfully wrote 2 characters to x                                                                                                                                                   │
│ │                                                                                                                                                                                        │
│ ╰─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────── │
│ ───╯                                                                                                                                                                                     │
│ Proxy compacted (trim): dropped oldest turn(s); no summarization available (28 tokens -> 3 message(s))                                                                                   │
│ Step 7 Calling write_file({'path': 'x', 'content': 'hi'})                                                                                                                                │
│ ╭─ Step 7 · write_file output                                                                                                                                                            │
│ ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╮                           │
│ │ Successfully wrote 2 characters to x                                                                                                                                                   │
│ │                                                                                                                                                                                        │
│ ╰─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────── │
│ ───╯                                                                                                                                                                                     │
│ Proxy compacted (trim): dropped oldest turn(s); no summarization available (28 tokens -> 3 message(s))                                                                                   │
│ Step 8 Calling write_file({'path': 'x', 'content': 'hi'})                                                                                                                                │
│ ╭─ Step 8 · write_file output                                                                                                                                                            │
│ ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╮                           │
│ │ Successfully wrote 2 characters to x                                                                                                                                                   │
│ │                                                                                                                                                                                        │
│ ╰─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────── │
│ ───╯                                                                                                                                                                                     │
│ Proxy compacted (trim): dropped oldest turn(s); no summarization available (28 tokens -> 3 message(s))                                                                                   │
│ Step 9 Calling write_file({'path': 'x', 'content': 'hi'})                                                                                                                                │
│ ╭─ Step 9 · write_file output                                                                                                                                                            │
│ ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╮                           │
│ │ Successfully wrote 2 characters to x                                                                                                                                                   │
│ │                                                                                                                                                                                        │
│ ╰─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────── │
│ ───╯                                                                                                                                                                                     │
│ Proxy compacted (trim): dropped oldest turn(s); no summarization available (28 tokens -> 3 message(s))                                                                                   │
│ Step 10 Calling write_file({'path': 'x', 'content': 'hi'})                                                                                                                               │
│ ... (6464 more lines hidden)                                                                                                                                                             │
╰──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
Proxy compacted (trim): dropped oldest turn(s); no summarization available (29210 tokens -> 145 message(s))
Traceback (most recent call last):
  File "/home/phoenix/pgeiser/ai/coding_agent/main.py", line 10, in <module>
    main()
    ~~~~^^
  File "/home/phoenix/pgeiser/ai/coding_agent/coding_agent/cli.py", line 25, in main
    # the current directory, so a run can be reconstructed for later debugging.
  File "/home/phoenix/pgeiser/ai/coding_agent/coding_agent/agent.py", line 97, in run_agent
    # within the proxy's context budget. Once the budget is spent, compact
  File "/home/phoenix/pgeiser/ai/coding_agent/coding_agent/agent.py", line 249, in _run_completion
    style="yellow",
         ^^^^^^^^^^
  File "/home/phoenix/pgeiser/ai/coding_agent/venv/lib/python3.13/site-packages/openai/_utils/_utils.py", line 298, in wrapper
    return func(*args, **kwargs)
  File "/home/phoenix/pgeiser/ai/coding_agent/venv/lib/python3.13/site-packages/openai/resources/chat/completions/completions.py", line 1611, in create
    return self._post(
           ~~~~~~~~~~^
        "/chat/completions",
        ^^^^^^^^^^^^^^^^^^^^
    ...<53 lines>...
        stream_cls=Stream[ChatCompletionChunk],
        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    )
    ^
  File "/home/phoenix/pgeiser/ai/coding_agent/venv/lib/python3.13/site-packages/openai/_base_client.py", line 1474, in post
    return cast(ResponseT, self.request(cast_to, opts, stream=stream, stream_cls=stream_cls))
                           ~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/phoenix/pgeiser/ai/coding_agent/venv/lib/python3.13/site-packages/openai/_base_client.py", line 1248, in request
    raise self._make_status_error_from_response(err.response) from None
openai.BadRequestError: Error code: 400 - request (275604 tokens) exceeds the available context size (262144 tokens), try increasing it

"""


def main() -> None:
    prompt = DEFAULT_PROMPT + f"\nThe working directory is {os.getcwd()}\n"
    prompt += "\nRead AGENTS.md if it exists."
    run_agent(prompt)


if __name__ == "__main__":
    main()
