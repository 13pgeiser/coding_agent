"""The tool-calling agent loop.

A small, hand-rolled loop that repeatedly asks the local LLM for the next step
and executes any tools it requests until it stops asking for tools.

Responses are streamed so the model's *reasoning* (its "thinking") can be shown
live in the console as it is produced. A tool's full output is always fed back
to the model; only what is printed to the console is capped (see
``config.py:TOOL_OUTPUT_MAX_LINES``).
"""

import json
from typing import cast

from openai.types.chat import ChatCompletionMessageParam

from . import proxy
from .config import (
    MAX_STEPS,
    MODEL,
    REASONING_EFFORT,
    TOOL_OUTPUT_MAX_LINES,
    client,
)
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

# A normalised assistant message (dict) carrying any tool calls the model made,
# ready to append to the conversation history.
AssistantMessage = dict


def run_agent(task: str, max_steps: int | None = None) -> None:
    """Drive the agent on ``task``, returning when it stops requesting tools.

    ``max_steps`` defaults to ``config.py:MAX_STEPS`` (500).
    """
    if max_steps is None:
        max_steps = MAX_STEPS

    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]

    # Discover the proxy's context window (in tokens) once, up front, so the
    # loop knows the model's budget without hard-coding it in config.py:MODEL.
    max_context = proxy.resolve_max_context()
    print(f"[Proxy] context window: {max_context} tokens")

    # Only send ``reasoning_effort`` when the model reports that it supports
    # reasoning; sending it to a non-reasoning model is unsupported.
    reasoning_effort = REASONING_EFFORT if proxy.supports_reasoning() else None
    if reasoning_effort:
        print(f"[Proxy] reasoning effort: {reasoning_effort}")

    for step in range(max_steps):
        message, _ = _run_completion(messages, reasoning_effort)

        # The model's reasoning was already shown live as it was streamed in
        # (see ``_run_completion``); here we only append its turn (content +
        # any tool calls) to history.
        messages.append(cast(ChatCompletionMessageParam, message))

        tool_calls = message.get("tool_calls") or []

        # If the model didn't call a tool, it's finished and replying to the user
        if not tool_calls:
            print(f"\n[Done]: {message.get('content')}")
            return

        # Execute every tool the model requested.
        # This agent only supports function tools; a custom tool call (type="custom")
        # carries a ``custom`` payload rather than ``function`` and is unsupported.
        for tool_call in tool_calls:
            # ``func_name`` is referenced by the (always-run) output print below,
            # so default it before the branch that assigns the real name.
            func_name = tool_call.get("function", {}).get("name", "unknown")
            if tool_call.get("type") != "function" or not tool_call.get("function"):
                result = "Unknown tool: only function tools are supported"
            else:
                func_name = tool_call["function"]["name"]
                func_args = json.loads(tool_call["function"]["arguments"] or "{}")
                print(f"[Step {step + 1}] Calling {func_name}({func_args})")
                result = execute_tool(func_name, func_args)

            # Cap only what is printed to the console; the full output is already
            # stored in ``result`` and fed back into the conversation below.
            print(
                f"[Step {step + 1}] {func_name} output:\n"
                f"{_truncate_lines(result, TOOL_OUTPUT_MAX_LINES)}"
            )

            # Feed the tool output back into the conversation history
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": result,
                }
            )

    print("\n[Stopped]: Reached maximum steps.")


def _run_completion(
    messages: list[ChatCompletionMessageParam],
    reasoning_effort: str | None,
) -> tuple[AssistantMessage, str]:
    """Run one streamed completion and return ``(message, reasoning)``.

    Streams the response so the model's reasoning can be shown live. Reasoning
    fragments are printed live as they arrive: proxies differ in convention, so
    both are checked -- OpenAI o-series expose ``delta.reasoning`` while
    llama.cpp proxies surface each fragment under
    ``delta.model_extra["reasoning_content"]``. Content and function tool calls
    are accumulated and returned in a normalised assistant message ready to
    append to ``messages``. The returned ``reasoning`` is the concatenation of
    all fragments; callers that want to show it may reuse it, but the live
    display is the primary path so it is never printed twice.
    """
    create_kwargs: dict = {
        "stream": True,
        "tools": TOOLS,
        "messages": messages,
        "model": MODEL,
    }
    if reasoning_effort:
        create_kwargs["reasoning_effort"] = reasoning_effort

    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls: dict[int, dict] = {}
    finish_reason: str | None = None

    stream = client.chat.completions.create(**create_kwargs)
    for chunk in stream:
        for choice in chunk.choices or []:
            delta = choice.delta
            finish_reason = choice.finish_reason or finish_reason

            # Live reasoning: print it as it streams in. Two conventions are in
            # use across proxies/models: OpenAI o-series expose ``delta.reasoning``,
            # while llama.cpp proxies surface each fragment under
            # ``delta.model_extra["reasoning_content"]``. Check both so live
            # reasoning displays regardless of which convention the proxy uses.
            reasoning = getattr(delta, "reasoning", None)
            if reasoning is None:
                extra = getattr(delta, "model_extra", None) or {}
                reasoning = extra.get("reasoning_content")
            if reasoning:
                reasoning_parts.append(reasoning)
                print(reasoning, end="", flush=True)

            content = getattr(delta, "content", None)
            if content:
                content_parts.append(content)

            # Accumulate function tool calls across deltas (id/name/arguments may
            # arrive fragmented, hence the per-index string accumulation).
            for call in getattr(delta, "tool_calls", None) or []:
                index = getattr(call, "index", 0)
                entry = tool_calls.setdefault(
                    index, {"id": None, "name": "", "arguments": ""}
                )
                if getattr(call, "id", None):
                    entry["id"] = call.id
                fn = getattr(call, "function", None)
                if fn is not None:
                    if getattr(fn, "name", None):
                        entry["name"] += fn.name
                    if getattr(fn, "arguments", None):
                        entry["arguments"] += fn.arguments

    if reasoning_parts:
        print()  # newline after the live reasoning stream

    tool_call_list = [
        {
            "id": tool_calls[i]["id"],
            "type": "function",
            "function": {
                "name": tool_calls[i]["name"],
                "arguments": tool_calls[i]["arguments"] or "{}",
            },
        }
        for i in sorted(tool_calls)
        if tool_calls[i]["name"]
    ]

    message: AssistantMessage = {
        "role": "assistant",
        "content": "".join(content_parts) or None,
        "tool_calls": tool_call_list,
    }
    return message, "".join(reasoning_parts)


def _truncate_lines(text: str, max_lines: int) -> str:
    """Return ``text`` trimmed to ``max_lines`` lines, noting any remainder."""
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return text
    hidden = len(lines) - max_lines
    return "\n".join((*lines[:max_lines], f"... ({hidden} more lines hidden)"))
