"""The tool-calling agent loop.

A small, hand-rolled loop that repeatedly asks the local LLM for the next step
and executes any tools it requests until it stops asking for tools.

Output is rendered with the ``rich`` library so the three kinds of console
output are visually distinct -- the model's *reasoning* (its "thinking"), each
tool *call/result* as a step, and the final *answer* to the user:

* **Reasoning** streams live, inline, dimmed, so it reads as a private stream
  of thought rather than output.
* **Steps** are grouped with ``rich`` horizontal rules and every tool call /
  result is wrapped in a ``rich`` panel with a coloured title, so the command
  output is obvious at a glance.
* The final **answer** is shown in its own panel.

A tool's full output is always fed back to the model; only what is printed to
the console is capped (see ``config.py:TOOL_OUTPUT_MAX_LINES``).
"""

import json
from typing import cast

from openai.types.chat import ChatCompletionMessageParam
from rich.console import Console
from rich.panel import Panel

from . import proxy
from .compaction import CompactionResult, compact_conversation
from .config import (
    COMPACT_MARGIN,
    MAX_EMPTY_TURNS,
    MAX_STEPS,
    REASONING_EFFORT,
    TOOL_OUTPUT_MAX_LINES,
    client,
)
from .tokenizer import tokens_in_messages
from .tools import TOOLS, execute_tool

SYSTEM_PROMPT = (
    "You are an autonomous coding agent. Use the provided tools to write, "
    "test, and debug code until the user's task is fully verified.\n\n"
    "The supported tools are:\n"
    "- run_shell: Execute a shell command (e.g., run python scripts, pytest, ls, git) (bash, 120s timeout).\n"
    "- write_file: Write or overwrite a file with given content. Creates parent directories if needed.\n"
    "- read_file: Read the contents of a file, optionally a 1-indexed start_line..end_line range.\n"
    "- edit_file: Replace the first occurrence of old_string with new_string, or replace a 1-indexed start_line..end_line range with new_string. Provide either the string pair or the line range, not both.\n"
    "- glob: Find files matching a glob pattern, optionally under a path.\n"
    "- list_dir: List the entries in a directory, marking each as a directory or a file.\n"
    "- append_file: Append content to a file, creating it if it does not exist. Does not modify existing content.\n"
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

    console = Console()
    console.rule("[b]Coding Agent[/b]", style="bold blue")

    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]

    # Discover which model to ask for once, up front. When ``config.py:MODEL``
    # is unset (the default) the proxy's first exposed model is used -- see
    # ``coding_agent.proxy.resolve_model`` -- so the loop works against whatever
    # proxy is running at ``base_url`` without a hardcoded name.
    model = proxy.resolve_model()
    console.print(f"[dim]Proxy[/dim] model: [b]{model}[/b]")

    # Discover the proxy's context window (in tokens) once, up front, so the
    # loop knows the model's budget without hard-coding it in config.py:MODEL.
    max_context = proxy.resolve_max_context(model)
    console.print(f"[dim]Proxy[/dim] context window: [b]{max_context} tokens[/b]")

    # Only send ``reasoning_effort`` when the model reports that it supports
    # reasoning; sending it to a non-reasoning model is unsupported.
    reasoning_effort = REASONING_EFFORT if proxy.supports_reasoning(model) else None
    if reasoning_effort:
        console.print(f"[dim]Proxy[/dim] reasoning effort: [b]{reasoning_effort}[/b]")

    # Count consecutive empty turns (reasoning with no content) so the loop can
    # give up retrying after ``MAX_EMPTY_TURNS`` and fall back to showing the
    # reasoning it did produce as the answer.
    empty_turns = 0

    for step in range(max_steps):
        # Before requesting the next step, make sure the conversation still fits
        # within the proxy's context budget. Once the budget is spent, compact
        # (compressing the older turns) so the model can keep the task going
        # without overflowing the context window.
        _maybe_compact(console, messages, max_context, model=model)

        # Compaction can only drop the *older* turns -- the most recent turn is
        # protected -- so if a single recent turn (e.g. a very large tool
        # result) already exceeds the compaction budget, trimming keeps it and
        # the payload still overflows. The conversation therefore cannot be
        # compacted to fit, so stop here rather than sending a request the
        # proxy would reject for exceeding its context window.
        if tokens_in_messages(messages) > max_context - COMPACT_MARGIN:
            console.print(
                "[yellow]Stopped[/yellow]: The most recent turn is larger than "
                "the compaction budget; the conversation cannot be compacted to "
                "fit within the proxy's context window.",
                justify="center",
            )
            return

        message, reasoning = _run_completion(console, messages, reasoning_effort, model)

        # The model's reasoning was already shown live as it was streamed in
        # (see ``_run_completion``); here we only append its turn (content +
        # any tool calls) to history.
        messages.append(cast(ChatCompletionMessageParam, message))

        tool_calls = message.get("tool_calls") or []

        # If the model didn't call a tool, it's finished and replying to the user
        if not tool_calls:
            if (message.get("content") or "").strip():
                # A normal turn has content; that is the answer.
                console.print()
                console.print(
                    Panel(
                        message.get("content") or "",
                        title="[b]Answer[/b]",
                        title_align="left",
                        style="bold green",
                    )
                )
                return
            # An empty turn (reasoning with no content -- e.g. the proxy streams
            # reasoning then finishes with empty content, dropping the final
            # content chunk) is not a genuine answer. Ask once more for the same
            # turn (the retry recovers a dropped final chunk); if the proxy keeps
            # producing empty turns, give up after ``MAX_EMPTY_TURNS`` and fall
            # back to showing the reasoning it did produce as the answer.
            empty_turns += 1
            if empty_turns <= MAX_EMPTY_TURNS:
                continue
            console.print()
            console.print(
                Panel(
                    reasoning or "",
                    title="[b]Answer[/b]",
                    title_align="left",
                    style="bold green",
                )
            )
            return

        empty_turns = 0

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
                console.print(
                    f"[dim]Step {step + 1}[/dim] "
                    f"Calling [cyan]{func_name}[/cyan][dim]({func_args})[/dim]"
                )
                result = execute_tool(func_name, func_args)

            # Cap only what is printed to the console; the full output is already
            # stored in ``result`` and fed back into the conversation below.
            console.print(
                Panel(
                    _truncate_lines(result, TOOL_OUTPUT_MAX_LINES),
                    title=f"[b]Step {step + 1}[/b] · [cyan]{func_name}[/cyan] output",
                    title_align="left",
                    style="default",
                )
            )

            # Feed the tool output back into the conversation history
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": result,
                }
            )

    console.print("[yellow]Stopped[/yellow]: Reached maximum steps.", justify="center")


def _maybe_compact(
    console: Console,
    messages: list[ChatCompletionMessageParam],
    max_context: int,
    model: str,
    *,
    budget: int | None = None,
    supported: bool | None = None,
) -> CompactionResult | None:
    """Compact ``messages`` in place if it has grown past the context budget.

    The budget is ``max_context - COMPACT_MARGIN`` tokens. While the conversation
    fits, nothing happens; once it exceeds the budget the loop compacts (choosing
    the highest-success strategy) so the next step can run without overflowing
    the proxy's context window. Returns the :class:`CompactionResult`, or
    ``None`` when no compaction was needed.
    """
    if budget is None:
        budget = max_context - COMPACT_MARGIN

    # Free to run: still within the safety budget.
    if tokens_in_messages(messages) <= budget:
        return None

    # Not enough turns to compact (system prompt + task only).
    if len(messages) <= 2:
        console.print(
            "[yellow]Stopped[/yellow]: Context budget exhausted with no "
            "conversation to compact.",
            justify="center",
        )
        return None

    # Probe the proxy's reasoning support (once per compaction) to score the
    # compaction strategy; summarization is only viable when it is supported.
    if supported is None:
        supported = proxy.supports_reasoning(model)

    try:
        result = compact_conversation(
            messages,
            budget=budget,
            max_context=max_context,
            supported=supported,
        )
    except RuntimeError as e:
        # A failed compaction is non-fatal: warn the model rather than abort.
        console.print(f"[yellow]Compaction warning[/yellow]: {e}", style="yellow")
        return None

    console.print(
        f"[dim]Proxy[/dim] compacted ({result.strategy}): {result.reason} "
        f"({result.dropped_tokens} tokens -> {result.kept_count} message(s))",
        style="yellow",
    )
    return result


def _run_completion(
    console: Console,
    messages: list[ChatCompletionMessageParam],
    reasoning_effort: str | None,
    model: str,
) -> tuple[AssistantMessage, str]:
    """Run one streamed completion and return ``(message, reasoning)``.

    Streams the response so the model's reasoning can be shown live. Reasoning
    fragments are printed live as they arrive (inline, dimmed, so they read as
    a private stream of thought): proxies differ in convention, so both are
    checked -- OpenAI o-series expose ``delta.reasoning`` while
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
        "model": model,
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
                console.print(reasoning, end="", style="italic dim")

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
        console.print()  # newline after the live reasoning stream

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
