"""Command-line entry point for the agent.

Holds the (optional) default task so that the package console script,
``python -m coding_agent``, and the repo's ``main.py`` all share one
definition. When ``DEFAULT_PROMPT`` is ``None``, the prompt is read
interactively from the terminal at startup.
"""

import os
import sys

from . import logger, run_agent

# ``None`` (the default) means the user types the prompt interactively at
# startup; a non-None string is used verbatim as the hardcoded task.
DEFAULT_PROMPT = """
./venv/bin/python main.py
────────────────────────────────────────────────────────────────────────────────────── Coding Agent ───────────────────────────────────────────────────────────────────────────────────────
Proxy model: qwen4-35b-a3b-iqr-v4
Traceback (most recent call last):
  File "/home/phoenix/pgeiser/ai/coding_agent/main.py", line 10, in <module>
    main()
    ~~~~^^
  File "/home/phoenix/pgeiser/ai/coding_agent/coding_agent/cli.py", line 120, in main
    run_agent(prompt)
    ~~~~~~~~~^^^^^^^^
  File "/home/phoenix/pgeiser/ai/coding_agent/coding_agent/agent.py", line 237, in run_agent
    max_context = proxy.resolve_max_context(model)
  File "/home/phoenix/pgeiser/ai/coding_agent/coding_agent/proxy.py", line 102, in resolve_max_context
    window = _context_window_for(_select_model(_list_models(), target))
  File "/home/phoenix/pgeiser/ai/coding_agent/coding_agent/proxy.py", line 87, in _context_window_for
    raise RuntimeError(
        f"proxy model {model.id!r} exposes neither 'context_window' nor 'meta.n_ctx'"
    )
RuntimeError: proxy model 'qwen4-35b-a3b-iqr-v4' exposes neither 'context_window' nor 'meta.n_ctx'

-------


Session file session.json belongs to a different task; starting fresh
Proxy model: /models/gguf/Qwen4-35B-A3B-Q4_K_M.gguf
Proxy context window: 1048576 tokens
Traceback (most recent call last):
  File "/home/phoenix/pgeiser/ai/coding_agent/main.py", line 10, in <module>
    main()
    ~~~~^^
  File "/home/phoenix/pgeiser/ai/coding_agent/coding_agent/cli.py", line 75, in main
    run_agent(prompt)
    ~~~~~~~~~^^^^^^^^
  File "/home/phoenix/pgeiser/ai/coding_agent/coding_agent/agent.py", line 324, in run_agent
    message, reasoning, usage = _run_completion(
                                ~~~~~~~~~~~~~~~^
        console, messages, reasoning_effort, model, step_no=step + 1
        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    )
    ^
  File "/home/phoenix/pgeiser/ai/coding_agent/coding_agent/agent.py", line 902, in _run_completion
    stream = client.chat.completions.create(**create_kwargs)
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
openai.InternalServerError: Error code: 500 - 
------------
While executing CallExpression at line 100, column 24 in source:
...low', 'off') -%}↵    {{- raise_exception('Unexpected reasoning effort ' ~ reason...
                                           ^
Error: Jinja Exception: Unexpected reasoning effort medium. Supported efforts are xhigh, high, low and off.

------

I have forced reasoning to 'high' as a ugly workaround.
Please fix cleanly, update AGENTS.md if needed and commit your changes
when you're done.
"""

_PROMPT_HEADER = (
    "Type the prompt (one or more lines); press Enter on an empty line "
    "to submit it, or press Ctrl-D at an empty prompt."
)


def read_interactive_prompt() -> str:
    """Read a prompt interactively from stdin.

    Lines are entered one per line (``input()``) until the user presses
    Enter on an empty line, or stdin reaches EOF (Ctrl-D / piped input
    running out). The non-empty lines are joined with newlines, so a
    multi-line prompt is just several lines typed in a row. This needs no
    new dependency: plain line-oriented stdin cannot distinguish Ctrl-J or
    Shift-Enter from Enter anyway, so a terminal-aware readline library
    (e.g. prompt_toolkit) buys nothing here.
    """
    print(_PROMPT_HEADER)
    lines: list[str] = []
    while True:
        try:
            line = input("> " if lines else "Prompt> ")
        except EOFError:
            break
        if not line.strip():
            break
        lines.append(line)
    prompt = "\n".join(lines).strip()
    if not prompt:
        print("No prompt provided; exiting.", file=sys.stderr)
        raise SystemExit(1)
    return prompt


def resolve_prompt() -> str:
    """Return the task prompt: the hardcoded default, or interactive input."""
    if DEFAULT_PROMPT is None:
        return read_interactive_prompt()
    return DEFAULT_PROMPT


def main() -> None:
    # Make sure any exception that escapes the whole run (a crash the loop
    # cannot catch) is appended to the log with its full traceback before the
    # interpreter exits.
    logger.install_excepthook()
    logger.setup_logging()
    logger.log(f"session starting (cwd={os.getcwd()})")

    prompt = resolve_prompt()
    prompt += f"\nThe working directory is {os.getcwd()}\n"
    prompt += "\nRead AGENTS.md if it exists."
    logger.log(f"Prompt:\n{prompt}")

    try:
        run_agent(prompt)
    except KeyboardInterrupt:
        logger.log("session aborted by the user (KeyboardInterrupt)")
        raise
    logger.log("session finished")


if __name__ == "__main__":
    main()
