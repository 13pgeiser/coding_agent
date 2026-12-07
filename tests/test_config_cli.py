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
    captured = {"calls": []}

    def fake_run_agent(prompt, **kwargs):
        captured["prompt"] = prompt
        captured["calls"].append((prompt, kwargs))

    monkeypatch.setattr(cli, "run_agent", fake_run_agent)
    return captured


def test_main_builds_prompt_without_proxy(monkeypatch):
    """``main()`` assembles the task prompt without needing a proxy."""
    captured = _stub_run_agent(monkeypatch)
    # First line: no command; then the prompt lines; empty line submits.
    _typed_input(monkeypatch, ["", "Do the thing", ""])
    cli.main()

    prompt = captured["prompt"]
    assert "Do the thing" in prompt
    assert "The working directory is" in prompt
    assert "Read AGENTS.md if it exists." in prompt


def test_main_interactive_multiline_prompt(monkeypatch, capsys):
    """Several typed lines are joined with newlines; an empty line submits."""
    captured = _stub_run_agent(monkeypatch)
    _typed_input(monkeypatch, ["", "First line", "Second line", ""])
    cli.main()

    prompt = captured["prompt"]
    assert "First line\nSecond line" in prompt
    assert "Read AGENTS.md if it exists." in prompt
    out = capsys.readouterr().out
    assert "Type the prompt" in out
    assert "Commands: /exit" in out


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

    lines = iter(["", "From a pipe"])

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


def test_parse_command():
    assert cli.parse_command("/exit") == "/exit"
    assert cli.parse_command("/compact") == "/compact"
    assert cli.parse_command(" /RESUME ") == "/resume"
    assert cli.parse_command("/exit now") == "/exit"
    assert cli.parse_command("") is None
    assert cli.parse_command("do the thing") is None
    assert cli.parse_command("/foo") is None


def test_main_exit_command(monkeypatch, capsys):
    """``/exit`` quits without running the agent."""
    captured = _stub_run_agent(monkeypatch)
    _typed_input(monkeypatch, ["/exit"])
    cli.main()

    assert captured["calls"] == []
    assert "Exiting." in capsys.readouterr().out


def test_main_resume_command_without_checkpoint_asks_for_prompt(monkeypatch):
    """``/resume`` with no session.json falls through to the prompt."""
    captured = _stub_run_agent(monkeypatch)
    monkeypatch.setattr(cli.config, "SESSION_FILE", "no-such-session.json")
    _typed_input(monkeypatch, ["/resume", "", "typed later"])
    cli.main()

    assert "typed later" in captured["prompt"]


def test_main_resume_command_plays_session_json(monkeypatch, capsys):
    """``/resume`` runs the agent on the checkpointed conversation."""
    captured = _stub_run_agent(monkeypatch)
    monkeypatch.setattr(cli.config, "SESSION_FILE", "session.json")
    monkeypatch.setattr(
        cli.session,
        "checkpoint_state",
        lambda path, task: ("the old task", 4, 7),
    )
    _typed_input(monkeypatch, ["/resume"])
    cli.main()

    ((prompt, kwargs),) = captured["calls"]
    assert kwargs["resume"] is True
    assert "session.json" in capsys.readouterr().out
    assert prompt == ""


def test_main_compact_command_forces_compaction(monkeypatch):
    """``/compact`` runs the agent with ``force_compact=True``."""
    captured = _stub_run_agent(monkeypatch)
    monkeypatch.setattr(cli.config, "SESSION_FILE", "session.json")
    _typed_input(monkeypatch, ["/compact"])
    cli.main()

    ((_prompt, kwargs),) = captured["calls"]
    assert kwargs.get("force_compact") is True
    assert kwargs["resume"] is True


def test_cli_reports_whether_it_runs_from_the_binary(monkeypatch):
    """``main.py`` uses this to tell a compiled binary from ``python main.py``.

    The check is on ``sys.argv[0]`` -- the executable's own path, which is what
    Nuitka passes to the compiled entry point -- and not on ``__name__``: this
    module is imported under its own name, so the *entry* module is ``__main__``
    and the old ``__name__ == "__main__"`` test was false in the binary too,
    which made ``coding-agent -c ...`` start the agent instead of running the
    snippet (see ``tests/test_binary.py::test_binary_runs_python_snippets``).
    """
    monkeypatch.setattr(cli.sys, "argv", ["/tmp/main.py"])
    assert cli.is_binary() is False

    monkeypatch.setattr(cli.sys, "argv", ["/opt/bin/coding-agent"])
    assert cli.is_binary() is True
