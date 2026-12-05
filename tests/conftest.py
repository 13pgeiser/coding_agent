"""Shared pytest fixtures for the coding_agent test suite.

Everything here lets the whole suite run without a running LLM proxy: the agent
loop is exercised against a stubbed OpenAI client, and the tool implementations
are tested directly.
"""

import pytest
from openai.types.chat.chat_completion_message_function_tool_call import (
    ChatCompletionMessageFunctionToolCall,
    Function,
)


def _big_text(n: int = 500) -> str:
    """A long, token-heavy string (used to spend a context budget)."""
    return "word " * n


def _tool_call(call_id: str, name: str = "run_shell") -> dict:
    """A normalised function tool call (as the loop stores it in history)."""
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": "{}"},
    }


@pytest.fixture
def conversation():
    """Return a realistic conversation at the start of a compaction.

    It begins with the system prompt + user task and *ends on the previous
    step's last tool result* -- exactly the shape ``agent._maybe_compact``
    always sees, because compaction runs before the next completion request.
    The two older turns are token-heavy so a small budget is already spent.
    """
    return [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "task"},
        {
            "role": "assistant",
            "content": "older turn",
            "tool_calls": [_tool_call("c1")],
        },
        {"role": "tool", "tool_call_id": "c1", "content": _big_text()},
        {
            "role": "assistant",
            "content": "recent turn",
            "tool_calls": [_tool_call("c2")],
        },
        {"role": "tool", "tool_call_id": "c2", "content": _big_text()},
    ]


@pytest.fixture
def make_fn_call():
    """Build a valid ``function`` tool-call payload for agent-loop tests."""

    def _make(call_id: str = "call_1", name: str = "run_shell", arguments: str = "{}"):
        return ChatCompletionMessageFunctionToolCall(
            id=call_id,
            type="function",
            function=Function(name=name, arguments=arguments),
        )

    return _make
