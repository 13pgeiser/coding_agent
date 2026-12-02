"""The agent loop."""

import json
from typing import Any

from rich.console import Console
from rich.markdown import Markdown

from coding_agent import context
from coding_agent.config import (
    COMPACTION_KEEP_RECENT,
    COMPACTION_MARGIN,
    COMPACTION_SUMMARY_HINT,
    MAX_CONTEXT,
    MAX_STEPS,
    MODEL,
    REASONING_EFFORT,
    STREAM,
    SYSTEM_PROMPT,
    TOOL_OUTPUT_MAX_LINES,
    client,
)
from coding_agent.tools import TOOLS, execute_tool

console = Console()

# Long string args (e.g. file contents) are collapsed to this many characters so
# a single tool call can't flood the terminal.
_MAX_ARG_CHARS = 500

# A resumed session's newest user turn is often just "continue", which gives the
# model nothing to point at. This marker prefixes the resume directive so a
# re-resume can detect and skip an already‑inserted one (idempotent).
_RESUME_DIRECTIVE_PREFIX = "<resume-session>"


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


def _render_tool_result(step: int, func_name: str, result: str) -> None:
    """Show a tool's stdout/result so a transcript/ log has it, not just the request.

    ``execute_tool`` returns the result but the loop only fed it to the model;
    printing it here is what lets a human (or a saved replay) see command output
    in the console. Errors are rendered like a short inline block; anything else
    is shown verbatim, capped so a huge result can't flood the terminal.

    A configured cap of ``0`` disables printing the result entirely (see
    ``TOOL_OUTPUT_MAX_LINES``).
    """
    if TOOL_OUTPUT_MAX_LINES <= 0:
        return
    console.rule(f"[bold green]{func_name}[/]  \u2022  Result")
    body = result.strip()
    if body.startswith("Error"):
        console.print(f"[red]{body}[/]")
    else:
        _render_tool_result_block(body)


def _render_tool_result_block(body: str) -> None:
    """Print a tool-result body with a max-lines cap so it can't flood output."""
    lines = body.splitlines()
    shown = lines[:TOOL_OUTPUT_MAX_LINES]
    extra = len(lines) - len(shown)
    console.print("\n".join(shown), soft_wrap=True)
    if extra > 0:
        console.print(f"[dim]... (capped at {TOOL_OUTPUT_MAX_LINES} lines; {extra} more)[/]")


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


def _stream_step(messages: list[Any]) -> tuple[dict, tuple[int, int | None, str | None] | None]:
    """Drive one request as an SSE stream, rendering reasoning live.

    The local proxy streams reasoning per token via `delta.reasoning_content`
    (the same field the non-streaming message exposes) and content/tool calls as
    deltas. Tool calls accumulate by their `index` because the name and arguments
    arrive across several chunks. Returns a dict-shaped assistant message (as the
    OpenAI API expects one in the conversation history) plus, when the proxy
    streams usage, a ``(used, prompt_tokens, model_id)`` snapshot (see
    :func:`context.estimate_usage_from_last`) so the loop can display an exact
    count; ``None`` when no usage was streamed.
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
    usage: tuple[int, int | None, str | None] | None = None
    try:
        for chunk in stream:
            if not getattr(chunk, "choices", None):
                continue
            delta = chunk.choices[0].delta
            chunk_usage = getattr(delta, "usage", None)
            if chunk_usage is not None:
                # Usage lands in the final chunk; keep the latest snapshot so we
                # report the completed call's prompt + completion totals.
                prompt = getattr(chunk_usage, "prompt_tokens", None)
                completion = getattr(chunk_usage, "completion_tokens", None)
                total = getattr(chunk_usage, "total_tokens", None)
                if total is not None:
                    used = total
                elif completion is not None:
                    used = (prompt or 0) + completion
                elif prompt is not None:
                    used = prompt
                else:
                    used = 0
                usage = (used, prompt, MODEL)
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
    return msg, usage


# --------------------------------------------------------------------------- #
# Compaction                                                                   #
# --------------------------------------------------------------------------- #
def _summarise(history: list[Any]) -> str:
    """Ask the model to summarise ``history`` (used by compaction).

    Non-streaming is fine here; returns the summary text, or ``""`` when the
    model fails to produce one. A module-level function so tests can inject a
    fake summariser via ``monkeypatch``.
    """
    if STREAM:
        summary_msg, _usage = _stream_step(history)
    else:
        response = client.chat.completions.create(
            model=MODEL,
            messages=history,
            extra_body={"reasoning_effort": REASONING_EFFORT},
        )
        summary_msg = response.choices[0].message
    content = summary_msg.get("content") if isinstance(summary_msg, dict) else getattr(summary_msg, "content", None)
    return content or ""


def _compact_messages(messages: list[Any], summarise) -> list[Any]:
    """Summarise the oldest slice, keeping the most recent messages verbatim.

    ``summarise(history) -> str`` is injected so tests can drive this without an
    LLM. Returns a new list ``[{system: summary}, *keep]``; returns ``messages``
    unchanged when there is nothing to summarise or the summary is empty.
    """
    n = max(0, len(messages) - COMPACTION_KEEP_RECENT)
    summary_slice = messages[:n]
    keep = messages[n:]
    if not summary_slice:
        return messages
    summary = summarise([{"role": "system", "content": COMPACTION_SUMMARY_HINT}, *summary_slice])
    if not summary or not summary.strip():
        return messages
    return [{"role": "system", "content": summary}, *keep]


def force_compaction(messages: list[Any], summarise=None, encoding=None) -> tuple[int, int] | None:
    """Run compaction now, on demand (e.g. a `/compact` command).

    Returns ``(before, after)`` token counts for the conversation, or ``None``
    when there was nothing to summarise. Mutates ``messages`` in place via
    :func:`_compact_messages`; ``summarise`` and ``encoding`` are injected so
    tests can drive it without an LLM / tokenizer.
    """
    summarise = summarise or _summarise
    enc = encoding or context.get_encoding()
    before = context.count_context_tokens(messages, enc)
    compacted = _compact_messages(messages, summarise)
    if compacted is messages:
        return None
    messages[:] = compacted  # apply in place (mirrors the loop's compaction)
    after = context.count_context_tokens(messages, enc)
    return before, after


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
        # Drop any internal-only keys (e.g. the usage snapshot a streamed step
        # carries) so only real conversation entries are persisted.
        return {key: value for key, value in msg.items() if not key.startswith("_")}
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


def resume_directive(original_task: str) -> dict:
    """A system message telling the model it is continuing an interrupted task.

    Prepending this to a resumed conversation (where the newest user turn is
    typically just ``"continue"``) points the model at the original task and
    steers it to build on the existing history instead of re‑inspecting the
    repository from scratch.
    """
    return {
        "role": "system",
        "content": (
            f"{_RESUME_DIRECTIVE_PREFIX} This is a resumed session. "
            f"The original task was: {original_task}. You were interrupted "
            f"earlier; build on the history already in this conversation and "
            f"continue until the task is fully verified. Do not re-read the "
            f"repository from scratch."
        ),
    }


def apply_resume_anchor(messages: list[Any], original_task: str) -> None:
    """Prepend :func:`resume_directive` once, so a resume is self‑explaining.

    Mutates ``messages`` in place. A no-op when ``original_task`` is empty or an
    anchor is already present (so re‑resumes don't stack directives).
    """
    if not original_task:
        return
    if any(
        isinstance(message, dict)
        and message.get("role") == "system"
        and str(message.get("content") or "").startswith(_RESUME_DIRECTIVE_PREFIX)
        for message in messages
    ):
        return
    messages.insert(0, resume_directive(original_task))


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
    messages = payload["messages"]
    apply_resume_anchor(messages, payload.get("task") or "")
    run_agent(max_steps=max_steps, session_path=path, initial_messages=messages)


def run_agent(
    task: str | None = None,
    max_steps: int = MAX_STEPS,
    *,
    session_path: str | None = None,
    initial_messages: list[dict[str, Any]] | None = None,
    max_context: int | None = None,
    encoding: Any | None = None,
) -> None:
    """Drive the agent until the model stops requesting tools (or max_steps).

    When ``session_path`` is given the conversation is checkpointed after every
    step and on completion, so an interrupted run (or one that hits the step
    cap) can be continued with :func:`resume_session`.

    ``max_context`` / ``encoding`` are resolved lazily here from ``config`` (and,
    when ``max_context`` is ``None``, from the model registry) so the caller stays
    thin and the existing call sites need no changes.
    """
    if initial_messages is not None:
        messages: list[Any] = initial_messages
        # Show the most recent user turn as the resume label (not the first), so
        # a resumed or multi-turn interactive session reports the task actually
        # being continued.
        user_contents = [
            m.get("content") for m in messages if isinstance(m, dict) and m.get("role") == "user" and m.get("content")
        ]
        task = user_contents[-1] if user_contents else (task or "")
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

    # Resolve the context window and tokenizer once. A concrete configured cap
    # is authoritative; the default None opts into discovering the window from
    # the model registry (falling back to DEFAULT_MAX_TOKENS). `resolve_max_context`
    # never raises.
    enc = context.get_encoding() if encoding is None else encoding
    # A None `max_context` means "use the configured cap (None = discover from
    # the proxy)"; only a concrete value passed by a caller overrides it.
    requested_for_resolve = max_context if max_context is not None else MAX_CONTEXT
    resolved_max, fetched = context.resolve_max_context(requested_for_resolve, client)
    # A concrete requested cap is authoritative (nothing to say). When the
    # configured cap is None and discovery couldn't read a window, the proxy
    # fell back to DEFAULT_MAX_TOKENS, so flag it.
    if requested_for_resolve is None and not fetched:
        console.print(f"[dim]context window: {resolved_max:,} tokens (fallback; proxy didn't report one)[/]")

    # Per-step context display + compaction, living inside the loop so they see
    # the full history that will be sent on the next call. Prefer a fresh usage
    # snapshot when the proxy streams it; otherwise count the CURRENT
    # conversation so the displayed count keeps growing as history accumulates
    # (a proxy that never streams usage must still show a rising count, not one
    # frozen at the first step).
    last_used: int | None = None
    last_prompt_tokens: int | None = None
    last_model_id: str | None = None

    def _context_used(usage: tuple[int, int | None, str | None] | None) -> int:
        nonlocal last_used, last_prompt_tokens, last_model_id
        if usage is not None:
            used, prompt, model_id = usage
            # A real usage snapshot always carries prompt_tokens; the
            # "no usage" sentinel is ``(0, None, None)`` (see
            # ``context.estimate_usage_from_last``), so ``prompt is None`` is
            # the signal that the proxy reported nothing.
            if prompt is not None:
                last_used = used
                last_prompt_tokens = prompt
                last_model_id = model_id
                return used
        # No usage streamed this step (or the proxy reported none): count the
        # current conversation as an always-best-effort, always-current fallback
        # so the displayed count grows as history accumulates instead of
        # freezing at whatever the first step reported.
        last_used = context.count_context_tokens(messages, enc)
        return last_used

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
            step_result = _stream_step(messages)
            msg: Any = step_result[0]
            usage = step_result[1]
        else:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=TOOLS,
                extra_body={"reasoning_effort": REASONING_EFFORT},
            )
            msg = response.choices[0].message
            usage = context.estimate_usage_from_last(response)
            # Show the model's internal reasoning when the proxy streams it. The
            # field isn't in this SDK's static types, so read it off the model.
            reasoning = getattr(msg, "reasoning_content", None)
            if reasoning:
                _render_reasoning(reasoning)

        messages.append(msg)

        # If the model didn't call a tool, it's finished and replying to the user.
        tool_calls = _msg_tool_calls(msg)
        if not tool_calls:
            console.print(
                context.format_context_line(_context_used(usage), resolved_max, COMPACTION_MARGIN, last_model_id)
            )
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
            _render_tool_result(step + 1, tool_call["name"], result)

            # Feed the tool output back into the conversation history.
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": result,
                }
            )

        # Display the running count, then compact if we've breached the margin.
        used = _context_used(usage)
        console.print(context.format_context_line(used, resolved_max, COMPACTION_MARGIN, last_model_id))
        if resolved_max and resolved_max > 0 and used > resolved_max - COMPACTION_MARGIN:
            compacted = _compact_messages(messages, _summarise)
            if compacted is not messages:
                before = used
                messages[:] = compacted
                after = context.count_context_tokens(messages, enc)
                last_used = after
                last_prompt_tokens = None
                console.print(f"[yellow]compacted: {before:,} → {after:,} tokens[/]")

        _checkpoint(messages)

    _checkpoint(messages)  # leave a checkpoint past the cap
    console.print("[red]Reached maximum steps.[/]")
