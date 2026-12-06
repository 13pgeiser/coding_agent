"""Tests for package configuration and the CLI entry point.

These never touch the network: ``test_main_builds_prompt_without_proxy`` stubs
``cli.run_agent`` so ``main()`` can be verified without a running LLM proxy.
"""

import pytest
from openai import OpenAI

import coding_agent
from coding_agent import cli, config


def test_api_key_is_set():
    assert config.API_KEY.strip()


def test_base_url():
    assert config.BASE_URL == "http://localhost:9931/v1"


def test_model():
    # ``config.py:MODEL`` may be None (auto-discovery) or a specific, non-empty
    # string (ask the proxy for that model).
    assert config.MODEL is None or config.MODEL.strip()


def test_client_is_openai_instance():
    assert isinstance(config.client, OpenAI)


def test_default_prompt_is_none():
    # ``None`` means the user types the prompt interactively at startup.
    assert cli.DEFAULT_PROMPT is None


def test_public_api_is_exported():
    for name in (
        "run_agent",
        "TOOLS",
        "execute_tool",
        "resolve_max_context",
        "MODEL",
        "client",
        "main",
    ):
        assert name in coding_agent.__all__
        assert hasattr(coding_agent, name)


def test_version_is_declared():
    assert coding_agent.__version__ == "0.1.0"


def _typed_input(monkeypatch, lines):
    """Patch ``builtins.input`` so each call returns the next typed line."""
    it = iter(lines)
    monkeypatch.setattr("builtins.input", lambda *a, **k: next(it, ""))


def _stub_run_agent(monkeypatch):
    captured = {}

    def fake_run_agent(prompt):
        captured["prompt"] = prompt

    monkeypatch.setattr(cli, "run_agent", fake_run_agent)
    return captured


def test_main_builds_prompt_without_proxy(monkeypatch):
    """``main()`` assembles the task prompt without needing a proxy."""
    captured = _stub_run_agent(monkeypatch)
    _typed_input(monkeypatch, ["Do the thing", ""])
    cli.main()

    prompt = captured["prompt"]
    assert "Do the thing" in prompt
    assert "The working directory is" in prompt
    assert "Read AGENTS.md if it exists." in prompt


def test_main_interactive_multiline_prompt(monkeypatch, capsys):
    """Several typed lines are joined with newlines; an empty line submits."""
    captured = _stub_run_agent(monkeypatch)
    _typed_input(monkeypatch, ["First line", "Second line", ""])
    cli.main()

    prompt = captured["prompt"]
    assert "First line\nSecond line" in prompt
    assert "Read AGENTS.md if it exists." in prompt
    assert "Type the prompt" in capsys.readouterr().out


def test_main_interactive_eof_without_prompt_exits(monkeypatch, capsys):
    """EOF (Ctrl-D) with no lines typed is a clean exit, not a crash."""
    _stub_run_agent(monkeypatch)

    def eof_input(*a, **k):
        raise EOFError

    monkeypatch.setattr("builtins.input", eof_input)
    with pytest.raises(SystemExit):
        cli.main()

    assert "No prompt provided" in capsys.readouterr().err


def test_main_interactive_eof_with_prompt(monkeypatch):
    """EOF after typed lines submits them (e.g. piped stdin)."""
    captured = _stub_run_agent(monkeypatch)

    lines = iter(["From a pipe"])

    def piped_input(*a, **k):
        try:
            return next(lines)
        except StopIteration as err:
            raise EOFError from err

    monkeypatch.setattr("builtins.input", piped_input)
    cli.main()

    assert "From a pipe" in captured["prompt"]


def test_read_interactive_prompt_strips_whitespace(monkeypatch):
    _typed_input(monkeypatch, ["  hello  ", ""])
    assert cli.read_interactive_prompt() == "hello"


def test_cli_reports_whether_it_runs_from_the_binary():
    """``main.py`` uses this to tell a compiled binary from ``python main.py``.

    From source the entry module *is* ``__main__``, so the check is false and the
    interpreter handling a released binary needs (see ``main.py``) never runs.
    """
    assert cli.is_binary() is False
