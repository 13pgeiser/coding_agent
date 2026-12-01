"""The agent loop."""

import json
from typing import Any, cast

from openai.types.chat import ChatCompletionMessageFunctionToolCall

from coding_agent.config import (
    MAX_STEPS,
    MODEL,
    REASONING_EFFORT,
    SYSTEM_PROMPT,
    client,
)
from coding_agent.tools import TOOLS, execute_tool


def run_agent(task: str, max_steps: int = MAX_STEPS) -> None:
    """Drive the agent until the model stops requesting tools (or max_steps)."""
    messages: list[Any] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]

    for step in range(max_steps):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            extra_body={"reasoning_effort": REASONING_EFFORT},
        )

        msg = response.choices[0].message
        messages.append(msg)

        # Show the model's internal reasoning when the proxy streams it. The
        # field isn't in this SDK's static types, so read it off the model.
        reasoning = getattr(msg, "reasoning_content", None)
        if reasoning:
            print(f"\n[Reasoning]: {reasoning.strip()}")

        # If the model didn't call a tool, it's finished and replying to the user.
        if not msg.tool_calls:
            print(f"\n[Done]: {msg.content}")
            return

        # All tools defined by this agent are function tools, so narrow the SDK's
        # function/custom tool-call union down to the function variant.
        func_tool_calls = cast("list[ChatCompletionMessageFunctionToolCall]", msg.tool_calls)

        # Execute every tool the model requested.
        for tool_call in func_tool_calls:
            func_name = tool_call.function.name
            func_args = json.loads(tool_call.function.arguments)
            print(f"[Step {step + 1}] Calling {func_name}({func_args})")

            result = execute_tool(func_name, func_args)

            # Feed the tool output back into the conversation history.
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                }
            )

    print("\n[Stopped]: Reached maximum steps.")
