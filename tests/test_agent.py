"""Unit tests for the tool-calling loop (``coding_agent/agent.py``).

The loop normally talks to a local LLM proxy; these tests stub the OpenAI
client so the loop can be exercised without a server running. ``proxy
.resolve_max_context`` is stubbed (autouse) so the loop never lists the proxy's
models during these tests either.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from coding_agent import agent, proxy
from coding_agent.agent import SYSTEM_PROMPT, run_agent

# A plausible context window for the stubbed discovery in these tests.
_STUB_CONTEXT = 262144


@pytest.fixture(autouse=True)
def stub_context(monkeypatch):
    """Prevent the loop from listing the proxy's models during agent tests."""
    monkeypatch.setattr(proxy, "resolve_max_context", lambda: _STUB_CONTEXT)


def test_system_prompt_nonempty():
    assert SYSTEM_PROMPT.strip()


def test_reports_discovered_context_window(capsys, monkeypatch):
    """``run_agent`` reports the proxy's discovered context window once."""
    _install_client(monkeypatch, _Always(_Msg(tool_calls=[])))
    run_agent("task")
    out = capsys.readouterr().out
    assert f"[Proxy] context window: {_STUB_CONTEXT} tokens" in out


class _Msg:
    """Minimal stand-in for ``response.choices[0].message``."""

    def __init__(self, tool_calls=None, content="All done."):
        self.tool_calls = tool_calls or []
        self.content = content


class _Choice:
    def __init__(self, message):
        self.message = message


class _Resp:
    def __init__(self, message):
        self.choices = [_Choice(message)]


class _Queued:
    """``create`` pops the next canned message on each call."""

    def __init__(self, messages):
        self._messages = list(messages)

    def create(self, **kwargs):
        return _Resp(self._messages.pop(0))


class _Always:
    """``create`` always returns the same canned message."""

    def __init__(self, message):
        self._message = message

    def create(self, **kwargs):
        return _Resp(self._message)


def _install_client(monkeypatch, completions):
    """Patch ``agent.client`` with a stub whose ``.chat.completions.create``
    returns the given ``completions`` factory, without a running proxy."""
    chat = SimpleNamespace(completions=completions)
    wrapper = SimpleNamespace(chat=chat)
    monkeypatch.setattr(agent, "client", wrapper)


def test_empty_tool_call_list_returns_immediately(monkeypatch):
    exec_mock = MagicMock(return_value="ok")
    with patch.object(agent, "execute_tool", exec_mock):
        _install_client(monkeypatch, _Always(_Msg(tool_calls=[])))
        run_agent("task")
    exec_mock.assert_not_called()


def test_executes_every_requested_tool(monkeypatch, make_fn_call):
    exec_mock = MagicMock(return_value="ok")
    with patch.object(agent, "execute_tool", exec_mock):
        _install_client(
            monkeypatch,
            _Queued(
                [
                    _Msg(
                        tool_calls=[
                            make_fn_call("c1", "run_shell"),
                            make_fn_call("c2", "write_file"),
                        ]
                    ),
                    _Msg(tool_calls=[]),
                ]
            ),
        )
        run_agent("task")
    called = {c.args[0] for c in exec_mock.call_args_list}
    assert called == {"run_shell", "write_file"}


def test_ignores_non_function_tools(monkeypatch):
    exec_mock = MagicMock(return_value="ok")

    class _Custom:  # a non-function ("custom") tool call
        id = "call_custom"
        function = SimpleNamespace(name="custom_tool")

    with patch.object(agent, "execute_tool", exec_mock):
        _install_client(
            monkeypatch,
            _Queued([_Msg(tool_calls=[_Custom()]), _Msg(tool_calls=[])]),
        )
        run_agent("task")
    exec_mock.assert_not_called()


def test_runs_until_no_tool_call(monkeypatch, make_fn_call):
    exec_mock = MagicMock(return_value="ok")
    with patch.object(agent, "execute_tool", exec_mock):
        _install_client(
            monkeypatch,
            _Queued(
                [
                    _Msg(tool_calls=[make_fn_call("c1", "run_shell")]),
                    _Msg(tool_calls=[make_fn_call("c2", "read_file")]),
                    _Msg(tool_calls=[]),
                ]
            ),
        )
        run_agent("task")
    assert exec_mock.call_count == 2


def test_stops_after_max_steps(monkeypatch, make_fn_call):
    exec_mock = MagicMock(return_value="ok")
    with patch.object(agent, "execute_tool", exec_mock):
        _install_client(
            monkeypatch, _Always(_Msg(tool_calls=[make_fn_call("c1", "run_shell")]))
        )
        run_agent("task", max_steps=5)
    assert exec_mock.call_count == 5
