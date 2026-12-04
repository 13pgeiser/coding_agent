"""The tool-calling agent loop.

A small, hand-rolled loop that repeatedly asks the local LLM for the next step
and executes any tools it requests until it stops asking for tools.
"""

import json
from typing import cast

from openai.types.chat import ChatCompletionMessageParam
from openai.types.chat.chat_completion_message_function_tool_call import (
    ChatCompletionMessageFunctionToolCall,
)

from . import proxy
from .config import MODEL, client
from .tools import TOOLS, execute_tool

SYSTEM_PROMPT = (
    "You are an autonomous coding agent. Use the provided tools to write, "
    "test, and debug code until the user's task is fully verified.\n\n"
    "The supported tools are:\n"
    "- run_shell: Execute a shell command (e.g., run python scripts, pytest, ls, git) (bash, 240s timeout).\n"
    "- write_file: Write or overwrite a file with given content. Creates parent directories if needed.\n"
    "- read_file: Read the contents of a file, optionally a 1-indexed start_line..end_line range.\n"
    "- edit_file: Replace the first unique old_string with new_string, or replace a 1-indexed start_line..end_line range with new_string.\n"
    "- glob: Find files matching a glob pattern, optionally under a path.\n"
    "- list_dir: List the entries in a directory, marking each as a directory or a file.\n"
    "- append_file: Append content to a file, creating it if it does not exist.\n"
    "- multi_edit: Apply multiple unique old_string -> new_string replacements to a single file in one call.\n"
    "- grep: Search file contents for a regex pattern, returning 'path:line:content' for each match.\n"
    "- delete_file: Delete a file.\n"
    "- apply_patch: Apply a unified-diff patch to a file.\n"
)


def run_agent(task: str, max_steps: int = 100):
    """Drive the agent on ``task``, returning when it stops requesting tools."""
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]

    # Discover the proxy's context window (in tokens) once, up front, so the
    # loop knows the model's budget without hard-coding it in config.py:MODEL.
    max_context = proxy.resolve_max_context()
    print(f"[Proxy] context window: {max_context} tokens")

    for step in range(max_steps):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
        )

        msg = response.choices[0].message
        # The response object is structurally a valid message param for the next
        # request; ``cast`` keeps the list typed without a runtime copy.
        messages.append(cast(ChatCompletionMessageParam, msg))

        # If the model didn't call a tool, it's finished and replying to the user
        if not msg.tool_calls:
            print(f"\n[Done]: {msg.content}")
            return

        # Execute every tool the model requested.
        # This agent only supports function tools; a custom tool call (type="custom")
        # carries a ``custom`` payload rather than ``function`` and is unsupported.
        for tool_call in msg.tool_calls:
            if not isinstance(tool_call, ChatCompletionMessageFunctionToolCall):
                result = "Unknown tool: only function tools are supported"
            else:
                func_name = tool_call.function.name
                func_args = json.loads(tool_call.function.arguments)
                print(f"[Step {step + 1}] Calling {func_name}({func_args})")
                result = execute_tool(func_name, func_args)

            # Feed the tool output back into the conversation history
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                }
            )

    print("\n[Stopped]: Reached maximum steps.")
