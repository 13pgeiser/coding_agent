"""Tests for package configuration and the CLI entry point.

These never touch the network: ``test_main_builds_prompt_without_proxy`` stubs
``cli.run_agent`` so ``main()`` can be verified without a running LLM proxy.
"""

import pytest
from openai import OpenAI

import coding_agent
from coding_agent import cli, config


@pytest.fixture(autouse=True)
def clean_argv(monkeypatch):
    """Run every test as if the agent was started with no arguments.

    ``cli.main()`` parses ``sys.argv[1:]`` when called without an explicit
    ``argv`` (the real command line); under pytest that would be the test
    runner's own arguments (``pytest tests/... -q``), which the agent's parser
    rejects. Pin it to empty so ``main()`` behaves as it does for a real
    start with no ``--prompt``.
    """
    monkeypatch.setattr("sys.argv", ["main.py"])


@pytest.fixture(autouse=True)
def in_docker(monkeypatch):
    """Run every test as if the agent was started inside a Docker container.

    The sandbox check at the top of ``main()`` would otherwise print the red
    "Not in Docker" warning banner on whatever machine runs the suite (and the
    warning text would land in the captured console output the other tests
    assert on). The real ``cli.is_docker`` stays reachable (the docker tests
    exercise it directly) by pinning its two markers -- ``/.dockerenv`` and
    ``/proc/1/cgroup`` -- to "container" contents here.
    """
    _fake_docker_root(monkeypatch, dockerenv=True, cgroup="0::/docker/abc123\n")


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


def _interrupting_input(monkeypatch, lines, at):
    """Patch ``input`` so the call indexed ``at`` raises ``KeyboardInterrupt``.

    ``lines`` are the lines the other calls return (indexed over *all* calls,
    the interrupted one included); the interrupted call itself raises instead
    of returning, as Ctrl-C makes the real ``input()`` do.
    Returns the call counter so a test can assert how often ``input`` was asked.
    """
    it = iter(lines)
    calls = {"n": 0}

    def input_stub(*a, **k):
        i = calls["n"]
        calls["n"] += 1
        if i == at:
            raise KeyboardInterrupt
        return next(it)

    monkeypatch.setattr("builtins.input", input_stub)
    return calls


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


def test_unknown_command_detection():
    """A leading slash that names no command is a mistyped command."""
    assert cli.unknown_command("/quuit") == "/quuit"
    assert cli.unknown_command("/foo now") == "/foo"
    assert cli.unknown_command("  /EXIT2 ") == "/exit2"
    # Known commands are not unknown ...
    assert cli.unknown_command("/exit") is None
    # ... nor is prompt text, and a slash elsewhere in the line is fine.
    assert cli.unknown_command("") is None
    assert cli.unknown_command("do the thing") is None
    assert cli.unknown_command("add a / to the header") is None
    assert cli.unknown_command("a/b") is None


def test_main_unknown_command_is_reported_and_reasked(monkeypatch, capsys):
    """``/quuit`` prints an error and asks again -- it is never a prompt."""
    captured = _stub_run_agent(monkeypatch)
    _typed_input(monkeypatch, ["/quuit", "/help", "do the thing", ""])
    cli.main()

    # The mistyped commands were consumed by the error; only the prompt ran.
    assert "do the thing" in captured["prompt"]
    err = capsys.readouterr().err
    assert "Unknown command: /quuit" in err
    assert "Unknown command: /help" in err
    # The operator is told what the commands are ...
    assert "/exit" in err
    # ... and that the text was not sent to the agent as a prompt.
    assert "not" in err and "sent to the agent as a prompt" in err


def test_read_interactive_command_reports_unknown_command(monkeypatch):
    """``read_interactive_command`` re-asks instead of returning a typo."""
    _typed_input(monkeypatch, ["/quuit", "/exit"])
    assert cli.read_interactive_command() == ("/exit", "/exit")


def test_read_interactive_prompt_skips_unknown_command_lines(monkeypatch, capsys):
    """A mistyped command on a continuation line is not folded into the prompt."""
    _typed_input(monkeypatch, ["first", "/quuit", "second", ""])
    assert cli.read_interactive_prompt() == "first\nsecond"
    assert "Unknown command: /quuit" in capsys.readouterr().err


def test_read_followup_prompt_reports_unknown_command(monkeypatch, capsys):
    """At the follow-up prompt a mistyped command asks again, it is not text."""
    _typed_input(monkeypatch, ["/quuit", "refine it"])
    assert cli.read_followup_prompt("p") == "refine it"
    assert "Unknown command: /quuit" in capsys.readouterr().err


def test_read_followup_prompt_empty_line_still_ends_session(monkeypatch):
    """The typo check must not swallow the empty line that ends the session."""
    _typed_input(monkeypatch, [""])
    assert cli.read_followup_prompt("p") is None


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


def test_parse_args_prompt():
    """``--prompt=...`` (and ``--prompt ...``) pass the task directly."""
    assert cli.parse_args(["--prompt=do it"]).prompt == "do it"
    assert cli.parse_args(["--prompt", "do it"]).prompt == "do it"
    assert cli.parse_args([]).prompt is None


def test_parse_args_log_flag():
    """``--log`` explicitly enables the log.txt file logging."""
    assert cli.parse_args(["--log"]).log is True
    assert cli.parse_args([]).log is False


def test_main_log_flag_enables_logging(monkeypatch):
    """``main(["--log", ...])`` turns the file logging on before the run."""
    from coding_agent import logger

    captured = _stub_run_agent(monkeypatch)
    monkeypatch.setattr(logger, "install_excepthook", lambda: None)
    monkeypatch.setattr(logger, "log", lambda *a, **k: None)
    monkeypatch.setattr(logger, "setup_logging", lambda *a, **k: None)

    cli.main(["--log", "--prompt=do it"])

    assert logger.is_logging_enabled() is True
    logger.enable_logging(False)  # undo the global enable for later tests
    assert len(captured["calls"]) == 1


def test_main_without_log_flag_keeps_logging_disabled(monkeypatch):
    """Without ``--log`` the logger stays disabled: nothing is logged."""
    from coding_agent import logger

    monkeypatch.setattr(logger, "install_excepthook", lambda: None)
    monkeypatch.setattr(logger, "log", lambda *a, **k: None)
    monkeypatch.setattr(logger, "setup_logging", lambda *a, **k: None)
    _stub_run_agent(monkeypatch)
    cli.main(["--prompt=do it"])
    assert logger.is_logging_enabled() is False


def test_main_prompt_argument_runs_once_and_exits(monkeypatch, capsys):
    """``--prompt`` runs the agent on it and exits: no follow-up loop."""
    captured = _stub_run_agent(monkeypatch)
    # No stdin lines are provided at all: with ``--prompt`` nothing may be read.
    cli.main(["--prompt=do it"])

    prompt = captured["prompt"]
    assert prompt.startswith("do it")
    assert "The working directory is" in prompt
    assert "Read AGENTS.md if it exists." in prompt
    # Exactly one run, no follow-up question asked.
    assert len(captured["calls"]) == 1
    assert "Follow-up>" not in capsys.readouterr().out


def test_main_prompt_argument_empty_prompt_exits(monkeypatch):
    """``--prompt=""`` is an empty task: a clean exit, like an empty prompt."""
    captured = _stub_run_agent(monkeypatch)
    monkeypatch.setattr("builtins.input", lambda *a, **k: "")
    with pytest.raises(SystemExit):
        cli.main(["--prompt="])
    assert captured["calls"] == []


def _stub_answer_run_agent(monkeypatch):
    """Stub ``run_agent`` so it marks the run answered (``followups`` slot)."""
    captured = {"calls": []}

    def fake_run_agent(prompt, **kwargs):
        captured["calls"].append((prompt, kwargs))
        if kwargs.get("followups") is not None:
            kwargs["followups"].append("")

    monkeypatch.setattr(cli, "run_agent", fake_run_agent)
    return captured


def test_main_interactive_asks_for_followup(monkeypatch, capsys):
    """After an answer, a typed follow-up runs on top of the conversation."""
    captured = _stub_answer_run_agent(monkeypatch)
    _typed_input(monkeypatch, ["", "first prompt", "", "refine it", ""])
    cli.main()

    prompts = [prompt for prompt, _ in captured["calls"]]
    assert prompts[0].startswith("first prompt")
    # The follow-up is a second run, started from the answered conversation.
    assert prompts[1] == "refine it"
    assert "refine the request" in capsys.readouterr().out


def test_main_interactive_empty_followup_exits(monkeypatch, capsys):
    """An empty follow-up line (Enter / Ctrl-D) ends the session."""
    captured = _stub_answer_run_agent(monkeypatch)
    _typed_input(monkeypatch, ["", "first prompt", "", ""])
    cli.main()

    # One run only: the empty follow-up ends the loop.
    assert len(captured["calls"]) == 1
    assert "Exiting." in capsys.readouterr().out


def test_read_followup_prompt_eof_ends_session(monkeypatch):
    """Ctrl-D at the follow-up prompt is a clean end, not a crash."""

    def eof_input(*a, **k):
        raise EOFError

    monkeypatch.setattr("builtins.input", eof_input)
    assert cli.read_followup_prompt("do it") is None


def test_read_followup_prompt_commands(monkeypatch):
    """A command at the follow-up prompt is honoured like at startup."""
    _typed_input(monkeypatch, ["/exit", "/compact", "text"])
    assert cli.read_followup_prompt("p") is None  # /exit
    assert cli.read_followup_prompt("p") == "/compact"
    assert cli.read_followup_prompt("p") == "text"


def test_read_interactive_prompt_ctrl_c_brings_the_prompt_back(monkeypatch, capsys):
    """Ctrl-C discards the line being typed and asks for it again."""
    # The first line is typed, then the continuation is interrupted; the
    # corrected continuation follows. The typed line is kept (it was not the
    # one interrupted), so the prompt is both lines -- the interrupt only
    # costs the half-typed line being typed when it landed.
    calls = _interrupting_input(monkeypatch, ["first", "second", ""], 1)
    assert cli.read_interactive_prompt() == "first\nsecond"
    assert calls["n"] == 4  # Prompt>, "> ", interrupted "> ", final "> "
    out = capsys.readouterr().out
    assert "type the rest of the prompt" in out


def test_read_interactive_prompt_ctrl_c_keeps_earlier_lines(monkeypatch):
    """A Ctrl-C on a continuation line keeps the lines typed before it."""
    # First line typed, continuation line interrupted, third line typed.
    _interrupting_input(monkeypatch, ["first", "second", ""], 1)
    assert cli.read_interactive_prompt() == "first\nsecond"


def test_read_interactive_prompt_ctrl_c_on_empty_prompt_exits(monkeypatch, capsys):
    """Ctrl-C on an empty first prompt line quits, exactly as Ctrl-D does."""
    calls = _interrupting_input(monkeypatch, [], 0)
    with pytest.raises(SystemExit) as exc:
        cli.read_interactive_prompt()
    assert exc.value.code == 0
    assert calls["n"] == 1  # asked once, then quit -- no second prompt
    assert "Exiting." in capsys.readouterr().out


def test_read_followup_prompt_ctrl_c_brings_the_prompt_back(monkeypatch, capsys):
    """Ctrl-C at the follow-up prompt asks again; it never ends the session."""
    # Interrupted follow-up prompt, then the typed follow-up.
    calls = _interrupting_input(monkeypatch, ["refine it"], 0)
    assert cli.read_followup_prompt("do it") == "refine it"
    assert calls["n"] == 2  # Follow-up>, interrupted Follow-up>
    assert "ask for the follow-up again" in capsys.readouterr().out


def test_main_interactive_removes_kept_checkpoint_on_exit(monkeypatch, tmp_path):
    """Ending the session removes the checkpoint an answered run kept.

    A finished run with a follow-up slot keeps its checkpoint (the follow-up
    replays it); when the user ends the session with no follow-up, that
    checkpoint is no longer a resume point and is removed, so the next start
    begins fresh.
    """
    import os

    session_file = str(tmp_path / "session.json")
    captured = _stub_answer_run_agent(monkeypatch)
    monkeypatch.setattr(cli.config, "SESSION_FILE", session_file)
    # Leave a checkpoint behind, as an answered (kept) run would.
    with open(session_file, "w", encoding="utf-8") as handle:
        handle.write("{}")
    _typed_input(monkeypatch, ["", "first prompt", "", ""])
    cli.main()

    assert len(captured["calls"]) == 1
    assert not os.path.exists(session_file)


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


def test_base_url_env_override(monkeypatch):
    """``OPENAI_BASE_URL`` points the agent at another engine without an edit.

    A second server on another port must not need this file edited (and a
    compiled binary must not need this repository's source either): the SDK
    reads the same variable, so the agent honours it too.
    """
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:9932/v1")
    assert config._base_url_from_env() == "http://localhost:9932/v1"
    # The module-level constant is the import-time snapshot the client is built
    # from, so it keeps the configured address; the override is what a
    # re-imported module (or a fresh process) would use.
    assert config.BASE_URL


def test_base_url_ignores_a_blank_env_override(monkeypatch):
    # An empty variable is not a place to reach a proxy: fall back, don't break.
    monkeypatch.setenv("OPENAI_BASE_URL", "   ")
    assert config._base_url_from_env() == "http://localhost:9931/v1"


def _fake_docker_root(monkeypatch, dockerenv: bool, cgroup: str):
    """Serve the docker markers from fake contents: ``/.dockerenv`` + ``/proc``.

    ``open``/``os.path.exists`` are patched in ``builtins`` (``cli`` resolves
    both through it) so the check looks at the given contents instead of the
    machine running the tests.
    """
    import builtins
    import io

    real_open = io.open  # the real builtin, resolved here and *not* patchable

    def fake_exists(path):
        return str(path) == "/.dockerenv" and dockerenv

    def fake_open(path, *a, **k):
        if str(path) == "/proc/1/cgroup":
            return io.StringIO(cgroup)
        return real_open(path, *a, **k)

    monkeypatch.setattr(builtins, "open", fake_open)
    monkeypatch.setattr(cli.os.path, "exists", fake_exists)


def test_is_docker_detects_the_dockerenv_file(monkeypatch):
    _fake_docker_root(monkeypatch, dockerenv=True, cgroup="0::/\n")
    assert cli.is_docker() is True


def test_is_docker_detects_the_cgroup_marker(monkeypatch):
    # No ``/.dockerenv``, but the cgroup lines name Docker's own scope.
    _fake_docker_root(monkeypatch, dockerenv=False, cgroup="0::/docker/abc123\n")
    assert cli.is_docker() is True


def test_is_docker_false_outside_a_container(monkeypatch):
    _fake_docker_root(monkeypatch, dockerenv=False, cgroup="0::/init.scope\n")
    assert cli.is_docker() is False


def test_is_docker_never_raises_when_proc_is_missing(monkeypatch):
    """A machine without ``/proc`` (or an unreadable one) is a clean False."""
    import builtins

    def no_proc(path, *a, **k):
        raise OSError("no /proc here")

    monkeypatch.setattr(cli.os.path, "exists", lambda path: False)
    monkeypatch.setattr(builtins, "open", no_proc)
    assert cli.is_docker() is False


def test_warn_not_in_docker_prints_the_red_banner(monkeypatch, capsys):
    """Outside a container the start is greeted by the red warning banner."""
    monkeypatch.setattr(cli, "is_docker", lambda: False)
    cli._warn_not_in_docker()
    out = capsys.readouterr().out
    assert "WARNING: the coding agent is NOT running inside a Docker container." in out
    assert "Not in Docker" in out


def test_warn_not_in_docker_is_silent_inside_docker(monkeypatch, capsys):
    monkeypatch.setattr(cli, "is_docker", lambda: True)
    cli._warn_not_in_docker()
    assert capsys.readouterr().out == ""


def test_main_warns_when_not_in_docker(monkeypatch, capsys):
    """``main()`` runs the check at every start, before the first prompt."""
    captured = _stub_run_agent(monkeypatch)
    monkeypatch.setattr(cli, "is_docker", lambda: False)
    _typed_input(monkeypatch, ["/exit"])
    cli.main()

    out = capsys.readouterr().out
    assert "NOT running inside a Docker container" in out
    # The warning must not stop the session: /exit still works.
    assert captured["calls"] == []
    assert "Exiting." in out


def test_main_is_silent_inside_docker(monkeypatch, capsys):
    _stub_run_agent(monkeypatch)
    # The autouse ``in_docker`` fixture pins is_docker to True here.
    _typed_input(monkeypatch, ["/exit"])
    cli.main()

    assert "NOT running inside a Docker container" not in capsys.readouterr().out
