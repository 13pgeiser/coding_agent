"""Unit tests for the interactive driver (coding_agent/interactive.py).

These exercise the REPL loop and command handling with a stubbed ``run_agent``
and a monkeypatched ``input`` -- no live LLM proxy required.
"""

import os

from coding_agent import interactive as it_mod


class _Queue:
    """A one-shot queue of strings fed to a monkeypatched ``_read_line``.

    Returns each queued line in order, then ``""`` (simulating EOF / ctrl-d) so
    the loop can exit.
    """

    def __init__(self, lines):
        self._lines = iter(lines)

    def __call__(self, timeout):
        try:
            return next(self._lines)
        except StopIteration:
            return ""


def _feed_input(monkeypatch, lines):
    monkeypatch.setattr(it_mod, "_read_line", _Queue(lines))


def _force_tty(monkeypatch):
    """Pretend stdin is a terminal so the non-terminal guard doesn't fire."""
    monkeypatch.setattr(it_mod, "_is_interactive", lambda: True)


def _never(*args, **kwargs):  # a stub that fails loudly if actually invoked
    raise AssertionError("should not be called")


# --------------------------------------------------------------------------- #
# parse_command (pure)                                                         #
# --------------------------------------------------------------------------- #
def test_parse_command_returns_none_for_task():
    assert it_mod.parse_command("write a function") is None
    assert it_mod.parse_command("") is None
    # A slash inside the text is not a command.
    assert it_mod.parse_command("fix /foo in the code") is None


def test_parse_command_returns_name_and_args():
    assert it_mod.parse_command("/compact") == ("compact", [])
    assert it_mod.parse_command("/compact now") == ("compact", ["now"])
    # Name is lower-cased; args kept verbatim and split on whitespace.
    assert it_mod.parse_command("/Clear   a  b") == ("clear", ["a", "b"])


# --------------------------------------------------------------------------- #
# driver: command handling                                                       #
# --------------------------------------------------------------------------- #
def test_driver_runs_tasks_and_handles_commands(tmp_path, monkeypatch):
    path = str(tmp_path / "session.json")
    messages = [{"role": "system", "content": it_mod.SYSTEM_PROMPT}]
    seen_tasks = []

    def fake_run_agent(*args, **kwargs):
        seen_tasks.append(kwargs["initial_messages"][-1]["content"])

    monkeypatch.setattr(it_mod, "run_agent", fake_run_agent)
    monkeypatch.setattr(it_mod, "force_compaction", lambda messages, encoding=None: (1000, 400))
    _feed_input(monkeypatch, ["first task", "/compact", "/clear", "/quit"])

    it_mod._loop(it_mod._Driver(path, messages))

    assert seen_tasks == ["first task"]  # the task turn was fed to run_agent
    # /compact reported counts; /clear wiped history back to the system prompt.
    assert messages == [{"role": "system", "content": it_mod.SYSTEM_PROMPT}]


def test_driver_runs_init_prompt(tmp_path, monkeypatch):
    path = str(tmp_path / "session.json")
    messages = [{"role": "system", "content": it_mod.SYSTEM_PROMPT}]
    seen_tasks = []

    def fake_run_agent(*args, **kwargs):
        seen_tasks.append(kwargs["initial_messages"][-1]["content"])

    monkeypatch.setattr(it_mod, "run_agent", fake_run_agent)
    _feed_input(monkeypatch, ["/init", "/quit"])

    it_mod._loop(it_mod._Driver(path, messages))

    # /init ran INIT_PROMPT as a task and exited cleanly.
    assert seen_tasks == [it_mod.INIT_PROMPT]
    # The init turn is now the last user message in history.
    assert messages[-1] == {"role": "user", "content": it_mod.INIT_PROMPT}


def test_driver_quits_on_prompt_eof(tmp_path, monkeypatch):
    path = str(tmp_path / "session.json")
    messages = [{"role": "system", "content": it_mod.SYSTEM_PROMPT}]
    monkeypatch.setattr(it_mod, "run_agent", lambda **kwargs: None)
    _feed_input(monkeypatch, [])  # immediate EOF

    # Should not raise; the loop simply exits.
    it_mod._loop(it_mod._Driver(path, messages))


def test_do_clear_deletes_file_and_keeps_path(tmp_path, monkeypatch):
    from coding_agent.agent import save_session

    path = str(tmp_path / "session.json")
    save_session(path, "old", [{"role": "user", "content": "old"}])
    assert os.path.exists(path)

    driver = it_mod._Driver(path, [{"role": "user", "content": "old"}])
    driver._do_clear()

    # File deleted and history reset...
    assert not os.path.exists(path)
    assert driver.messages == [{"role": "system", "content": it_mod.SYSTEM_PROMPT}]
    # ...but the path is kept so later work re-creates it (stays resumable).
    assert driver.path == path


def test_work_after_clear_becomes_resumable(tmp_path, monkeypatch):
    from coding_agent.agent import load_session

    path = str(tmp_path / "session.json")
    driver = it_mod._Driver(path, [{"role": "system", "content": it_mod.SYSTEM_PROMPT}])
    monkeypatch.setattr(it_mod, "run_agent", lambda **kwargs: None)

    driver._do_clear()
    assert not os.path.exists(path)
    driver.messages.append({"role": "user", "content": "new task"})
    driver._run_task("new task")  # append + stubbed run_agent (path still set)
    driver._checkpoint()          # the exit safety-net save

    assert os.path.exists(path)  # new work re-created the session file
    payload = load_session(path)
    assert payload["messages"][-1]["content"] == "new task"


# --------------------------------------------------------------------------- #
# run_interactive: resume-always vs fresh                                      #
# --------------------------------------------------------------------------- #
def test_run_interactive_resumes_existing_session(tmp_path, monkeypatch):
    from coding_agent.agent import save_session

    path = str(tmp_path / "session.json")
    save_session(path, "resumable task", [{"role": "user", "content": "resumable task"}])

    seen = []
    monkeypatch.setattr(it_mod, "SESSION_PATH", path)
    monkeypatch.setattr(it_mod, "run_agent", lambda **kwargs: seen.append(list(kwargs["initial_messages"])))
    _force_tty(monkeypatch)
    _feed_input(monkeypatch, ["continue work"])

    it_mod.run_interactive()

    assert len(seen) == 1
    resumed = seen[0]
    # A resume directive is prepended (names the original task), the saved
    # history follows, and the new turn is appended last.
    assert resumed[0]["role"] == "system"
    assert resumed[0]["content"].startswith("<resume-session>")
    assert "resumable task" in resumed[0]["content"]
    assert resumed[1] == {"role": "user", "content": "resumable task"}  # resumed, not a fresh [system]
    assert resumed[-1] == {"role": "user", "content": "continue work"}  # new turn appended


def test_run_interactive_starts_fresh_without_session(monkeypatch):
    # No session on disk -> fresh start.
    monkeypatch.setattr(it_mod, "SESSION_PATH", None)
    seen = []
    monkeypatch.setattr(it_mod, "run_agent", lambda **kwargs: seen.append(list(kwargs["initial_messages"])))
    _force_tty(monkeypatch)
    _feed_input(monkeypatch, ["new task"])

    it_mod.run_interactive()

    assert len(seen) == 1
    first = seen[0]
    assert first[0] == {"role": "system", "content": it_mod.SYSTEM_PROMPT}
    assert first[-1] == {"role": "user", "content": "new task"}


# --------------------------------------------------------------------------- #
# non-terminal guard + idle timeout (the hang fixes)                          #
# --------------------------------------------------------------------------- #
def test_run_interactive_exits_when_not_a_terminal(monkeypatch):
    # A pipe / captured child can never answer a prompt, so the REPL must not
    # block on it: warn and exit instead.
    monkeypatch.setattr(it_mod, "_is_interactive", lambda: False)
    monkeypatch.setattr(it_mod, "SESSION_PATH", None)
    monkeypatch.setattr(it_mod, "run_agent", _never)

    with it_mod.console.capture() as cap:
        it_mod.run_interactive()

    assert "not a terminal" in cap.get()


def test_loop_exits_on_idle_timeout(tmp_path, monkeypatch):
    path = str(tmp_path / "session.json")
    messages = [{"role": "system", "content": it_mod.SYSTEM_PROMPT}]
    monkeypatch.setattr(it_mod, "run_agent", lambda **kwargs: None)
    monkeypatch.setattr(it_mod, "_read_line", lambda timeout: None)  # immediate idle
    driver = it_mod._Driver(path, messages)

    with it_mod.console.capture() as cap:
        it_mod._loop(driver)

    assert "idle" in cap.get()


def test_read_line_reads_a_line_then_eof():
    import os

    read_fd, write_fd = os.pipe()
    try:
        os.write(write_fd, b"hello\nworld\n")
        assert it_mod._read_line(1, fd=read_fd) == "hello"
        assert it_mod._read_line(1, fd=read_fd) == "world"
        # A second EOF (pipe closed) is surfaced as "" so the loop exits.
        os.close(write_fd)
        assert it_mod._read_line(1, fd=read_fd) == ""
    finally:
        os.close(read_fd)


# --------------------------------------------------------------------------- #
# main.py dispatch                                                             #
# --------------------------------------------------------------------------- #
def test_main_dispatches_demo_then_interactive(monkeypatch):
    import main as main_mod

    calls = []
    monkeypatch.setattr(main_mod, "run_demo", lambda: calls.append("demo"))
    monkeypatch.setattr(main_mod, "run_interactive", lambda: calls.append("interactive"))

    monkeypatch.setattr("sys.argv", ["main.py", "--demo"])
    main_mod.main()

    monkeypatch.setattr("sys.argv", ["main.py"])
    main_mod.main()

    assert calls == ["demo", "interactive"]
