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

from .config import MODEL, client
from .tools import TOOLS, execute_tool

SYSTEM_PROMPT = (
    "You are an autonomous coding agent. Use the provided tools to write, "
    "test, and debug code until the user's task is fully verified."
)


def run_agent(task: str, max_steps: int = 100):
    """Drive the agent on ``task``, returning when it stops requesting tools."""
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]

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
