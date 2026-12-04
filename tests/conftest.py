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
