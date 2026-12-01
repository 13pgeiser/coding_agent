"""The agent loop."""

import json
from typing import Any

from rich.console import Console
from rich.markdown import Markdown

from coding_agent.config import (
    MAX_STEPS,
    MODEL,
    REASONING_EFFORT,
    STREAM,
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


def _msg_tool_calls(msg: Any) -> list[dict[str, Any]]:
    """Normalise either an SDK message or a streamed dict to tool-call entries.

    Each entry is `{"id", "name", "arguments"}` so the execution loop below can
    handle the non-streaming SDK object and the streaming dict uniformly.
    """
    if isinstance(msg, dict):
        entries = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            entries.append({"id": tc.get("id"), "name": fn.get("name"), "arguments": fn.get("arguments", "")})
        return entries
    return [{"id": tc.id, "name": tc.function.name, "arguments": tc.function.arguments} for tc in msg.tool_calls or []]


def _stream_step(messages: list[Any]) -> dict:
    """Drive one request as an SSE stream, rendering reasoning live.

    The local proxy streams reasoning per token via `delta.reasoning_content`
    (the same field the non-streaming message exposes) and content/tool calls as
    deltas. Tool calls accumulate by their `index` because the name and arguments
    arrive across several chunks. Returns a dict-shaped assistant message, as the
    OpenAI API expects one in the conversation history.
    """
    # NOTE: attribute access only. Calling model_dump() on each streamed chunk
    # segfaults this SDK's pydantic v2 build (extra-allow fields); getattr is
    # safe and is how the proxy's custom fields (reasoning_content) are read.
    stream = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=TOOLS,
        extra_body={"reasoning_effort": REASONING_EFFORT},
        stream=True,
    )

    content_parts: list[str] = []
    tool_calls: dict[int, dict] = {}
    streamed_label = False
    try:
        for chunk in stream:
            if not getattr(chunk, "choices", None):
                continue
            delta = chunk.choices[0].delta
            reasoning = getattr(delta, "reasoning_content", None)
            if reasoning:
                # Stream it live as it is generated, dim like the non-stream block,
                # with a one-time label so the block is identifiable.
                if not streamed_label:
                    console.print()
                    console.print("[dim]reasoning[/]", style="dim")
                    streamed_label = True
                console.print(reasoning, end="", style="dim", soft_wrap=True)
                continue
            content = getattr(delta, "content", None)
            if content:
                content_parts.append(content)
            for tool_call in getattr(delta, "tool_calls", None) or []:
                index = tool_call.index
                entry = tool_calls.setdefault(
                    index, {"id": tool_call.id, "type": tool_call.type, "name": "", "arguments": ""}
                )
                fn = getattr(tool_call, "function", None)
                if fn and getattr(fn, "name", None):
                    entry["name"] += fn.name
                if fn and getattr(fn, "arguments", None):
                    entry["arguments"] += fn.arguments
    finally:
        console.print()  # newline after the live reasoning run
        stream.close()

    content = "".join(content_parts)
    msg: dict = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = [
            {
                "id": tc["id"],
                "type": tc["type"],
                "function": {"name": tc["name"], "arguments": tc["arguments"]},
            }
            for tc in tool_calls.values()
        ]
    return msg


# --------------------------------------------------------------------------- #
# Session save / restore                                                       #
# --------------------------------------------------------------------------- #
def _message_to_dict(msg: Any) -> dict:
    """Normalise a history entry to a plain, JSON-serialisable dict.

    Streamed steps are already dicts; the non-streaming SDK message is turned
    into the same shape (tool_calls included) so the whole history round-trips
    through JSON and can be fed back to the API on resume.
    """
    if isinstance(msg, dict):
        return msg
    entry: dict[str, Any] = {"role": "assistant", "content": getattr(msg, "content", None)}
    tool_calls = getattr(msg, "tool_calls", None)
    if tool_calls:
        entry["tool_calls"] = [
            {
                "id": tc.id,
                "type": tc.type,
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in tool_calls
        ]
    return entry


def save_session(path: str, task: str, messages: list[Any]) -> str:
    """Persist the conversation to ``path`` so a run can be resumed later."""
    payload = {"task": task, "messages": [_message_to_dict(m) for m in messages]}
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return f"Session saved ({len(payload['messages'])} messages) to {path}"


def load_session(path: str) -> dict[str, Any]:
    """Load a conversation previously written by :func:`save_session`."""
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if "messages" not in payload or not payload["messages"]:
        raise ValueError(f"{path} is not a valid session file (no messages)")
    return payload


def resume_session(path: str, max_steps: int = MAX_STEPS) -> None:
    """Resume a conversation previously saved by :func:`save_session`."""
    payload = load_session(path)
    run_agent(max_steps=max_steps, session_path=path, initial_messages=payload["messages"])


def run_agent(
    task: str | None = None,
    max_steps: int = MAX_STEPS,
    *,
    session_path: str | None = None,
    initial_messages: list[dict[str, Any]] | None = None,
) -> None:
    """Drive the agent until the model stops requesting tools (or max_steps).

    When ``session_path`` is given the conversation is checkpointed after every
    step and on completion, so an interrupted run (or one that hits the step
    cap) can be continued with :func:`resume_session`.
    """
    if initial_messages is not None:
        messages: list[Any] = initial_messages
        task = next(
            (m.get("content") for m in messages if isinstance(m, dict) and m.get("role") == "user"),
            task or "",
        )
        console.print(f"[bold]Resuming:[/] {task}\n")
    else:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": task},
        ]
        console.print(f"[bold]Task:[/] {task}\n")

    # `task` is `str | None` in the type system (resume can default it), but the
    # checkpoint below only needs it for logging/replay, so pin it to a str.
    active_task: str = task or ""

    # Checkpoint the conversation for resume when a session path was requested.
    # A nested helper (rather than inline `is not None` guards) keeps the call
    # sites clean and the narrowing honest.
    if session_path is not None:
        current_save_path: str = session_path

        def _checkpoint(history: list[Any]) -> None:
            save_session(current_save_path, active_task, history)
    else:

        def _checkpoint(history: list[Any]) -> None:
            return None

    for step in range(max_steps):
        if STREAM:
            msg: Any = _stream_step(messages)
        else:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=TOOLS,
                extra_body={"reasoning_effort": REASONING_EFFORT},
            )
            msg = response.choices[0].message
            # Show the model's internal reasoning when the proxy streams it. The
            # field isn't in this SDK's static types, so read it off the model.
            reasoning = getattr(msg, "reasoning_content", None)
            if reasoning:
                _render_reasoning(reasoning)

        messages.append(msg)

        # If the model didn't call a tool, it's finished and replying to the user.
        tool_calls = _msg_tool_calls(msg)
        if not tool_calls:
            _checkpoint(messages)
            content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", None)
            if content:
                _render_done(content)
            return

        # Every tool defined by this agent is a function tool, so each entry is
        # {"id", "name", "arguments"} regardless of streaming mode.
        for tool_call in tool_calls:
            func_args = json.loads(tool_call["arguments"] or "{}")
            _render_tool_call(step + 1, tool_call["name"], func_args)

            result = execute_tool(tool_call["name"], func_args)

            # Feed the tool output back into the conversation history.
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": result,
                }
            )

        _checkpoint(messages)

    _checkpoint(messages)  # leave a checkpoint past the cap
    console.print("[red]Reached maximum steps.[/]")
