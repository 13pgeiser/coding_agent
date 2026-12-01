"""The agent loop."""

import json
from typing import Any, cast

from openai.types.chat import ChatCompletionMessageFunctionToolCall
from rich.console import Console
from rich.markdown import Markdown

from coding_agent.config import (
    MAX_STEPS,
    MODEL,
    REASONING_EFFORT,
    SYSTEM_PROMPT,
    client,
)
from coding_agent.tools import TOOLS, execute_tool

console = Console()

# Long string args (e.g. file contents) are collapsed to this many characters so
# a single tool call can't flood the terminal.
_MAX_ARG_CHARS = 500


def _collapse(value: str) -> str:
    """Truncate long strings so big tool arguments stay readable."""
    if len(value) > _MAX_ARG_CHARS:
        return value[:_MAX_ARG_CHARS] + "\u2026"
    return value


def _render_reasoning(reasoning: str) -> None:
    """Show the model's internal reasoning as a styled block."""
    console.print("[dim]reasoning[/]", style="dim")
    console.print(Markdown(reasoning.strip()))
    console.print()


def _render_tool_call(step: int, func_name: str, func_args: dict[str, Any]) -> None:
    """Show a tool request with its arguments (long strings collapsed)."""
    collapsed = {key: _collapse(value) if isinstance(value, str) else value for key, value in func_args.items()}
    console.rule(f"[bold green]{func_name}[/]  \u2022  Step {step}")
    console.print_json(data=collapsed)


def _render_done(content: str) -> None:
    """Render the model's final, tool-free reply as Markdown."""
    console.print(Markdown(content.strip()))


def run_agent(task: str, max_steps: int = MAX_STEPS) -> None:
    """Drive the agent until the model stops requesting tools (or max_steps)."""
    console.print(f"[bold]Task:[/] {task}\n")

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
            _render_reasoning(reasoning)

        # If the model didn't call a tool, it's finished and replying to the user.
        if not msg.tool_calls:
            if msg.content:
                _render_done(msg.content)
            return

        # All tools defined by this agent are function tools, so narrow the SDK's
        # function/custom tool-call union down to the function variant.
        func_tool_calls = cast("list[ChatCompletionMessageFunctionToolCall]", msg.tool_calls)

        # Execute every tool the model requested.
        for tool_call in func_tool_calls:
            func_name = tool_call.function.name
            func_args = json.loads(tool_call.function.arguments)
            _render_tool_call(step + 1, func_name, func_args)

            result = execute_tool(func_name, func_args)

            # Feed the tool output back into the conversation history.
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                }
            )

    console.print("[red]Reached maximum steps.[/]")
