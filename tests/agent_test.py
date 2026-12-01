"""Unit tests for the agent loop's pure helpers (coding_agent/agent.py).

These cover the string/tool-call handling that doesn't require the LLM proxy,
so they run without a server running at ``BASE_URL``.
"""

from coding_agent import agent
from coding_agent.agent import _collapse, _msg_tool_calls


class _Delta:
    """Minimal stand-in for a streamed `delta` object."""

    def __init__(self, reasoning_content=None, content=None, tool_calls=None):
        self.reasoning_content = reasoning_content
        self.content = content
        self.tool_calls = tool_calls


class _Chunk:
    """Minimal stand-in for a streamed chunk carrying one `choices` entry."""

    def __init__(self, delta: _Delta):
        self.choices = [type("C", (), {"delta": delta})()]


def test_collapse_short_string_untouched():
    assert _collapse("hello") == "hello"


def test_collapse_long_string_is_truncated():
    value = "x" * 1000
    collapsed = _collapse(value)
    assert len(collapsed) == agent._MAX_ARG_CHARS + 1  # the ellipsis char is kept
    assert collapsed.endswith("\u2026")


def test_msg_tool_calls_from_dict():
    msg = {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "run_shell", "arguments": '{"command": "ls"}'},
            }
        ],
    }
    entries = _msg_tool_calls(msg)
    assert len(entries) == 1
    assert entries[0] == {
        "id": "call_1",
        "name": "run_shell",
        "arguments": '{"command": "ls"}',
    }


def test_msg_tool_calls_handles_missing_tool_calls():
    # A dict with no tool calls returns an empty list (model is finished).
    assert _msg_tool_calls({"role": "assistant"}) == []


def test_msg_tool_calls_handles_empty_list():
    assert _msg_tool_calls({"role": "assistant", "tool_calls": []}) == []


class _Fn:
    def __init__(self, name, arguments):
        self.name = name
        self.arguments = arguments


class _ToolCall:
    def __init__(self, id, name, arguments, index=0):
        self.id = id
        self.function = _Fn(name, arguments)
        self.type = "function"
        self.index = index


class _SdkMsg:
    """Stand-in for a non-streaming SDK `message` object."""

    def __init__(self, tool_calls: list[_ToolCall]):
        self.tool_calls = tool_calls


def test_msg_tool_calls_from_sdk_message():
    msg = _SdkMsg([_ToolCall("c1", "read_file", '{"path": "a.py"}')])
    entries = _msg_tool_calls(msg)
    assert len(entries) == 1
    assert entries[0]["name"] == "read_file"
    assert entries[0]["arguments"] == '{"path": "a.py"}'


def test_msg_tool_calls_none_tool_calls():
    assert _msg_tool_calls(_SdkMsg(None)) == []
