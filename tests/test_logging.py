"""Unit tests for the append-only file logger (``coding_agent/logger.py``).

The logger appends everything the agent does -- including exceptions with
their full tracebacks -- to ``config.py:LOG_FILE`` (``log.txt``, gitignored).
These tests point the logger at ``tmp_path`` files so the suite never touches
the real log.
"""

import logging
import sys
from pathlib import Path

from coding_agent import config, logger


def _entries(path):
    return Path(path).read_text(encoding="utf-8")


def test_default_log_file_is_the_gitignored_one():
    assert config.LOG_FILE == "log.txt"


def test_setup_logging_appends_uncapped(tmp_path):
    log_file = tmp_path / "log.txt"
    logger.setup_logging(str(log_file))
    logger.log("hello log")
    logger.log("x" * 10_000)  # uncapped: no truncation
    text = _entries(log_file)
    assert "hello log" in text
    assert "x" * 10_000 in text  # appended in full (no cap)
    logger.log("third entry")
    assert _entries(log_file).count("hello log") == 1  # append, not overwrite


def test_setup_logging_is_idempotent_for_same_file(tmp_path):
    log_file = str(tmp_path / "log.txt")
    first = logger.setup_logging(log_file)
    second = logger.setup_logging(log_file)
    assert first is second
    file_handlers = [h for h in second.handlers if isinstance(h, logging.FileHandler)]
    assert len(file_handlers) == 1  # no duplicate handlers
    logger.log("once only")
    assert _entries(log_file).count("once only") == 1


def test_setup_logging_retargets_on_path_change(tmp_path):
    first_file = tmp_path / "a.txt"
    second_file = tmp_path / "b.txt"
    logger.setup_logging(str(first_file))
    logger.setup_logging(str(second_file))
    logger.log("only in b")
    assert not first_file.exists() or "only in b" not in _entries(first_file)
    assert "only in b" in _entries(second_file)


def test_log_exception_appends_full_traceback(tmp_path):
    log_file = tmp_path / "log.txt"
    logger.setup_logging(str(log_file))
    try:
        raise ValueError("boom")
    except ValueError as e:
        logger.log_exception("something failed", e)
    text = _entries(log_file)
    assert "something failed" in text
    assert "Traceback (most recent call last)" in text
    assert "ValueError: boom" in text


def test_log_without_exception_has_no_traceback(tmp_path):
    log_file = tmp_path / "log.txt"
    logger.setup_logging(str(log_file))
    logger.log_exception("no exception here", None)
    text = _entries(log_file)
    assert "no exception here" in text
    assert "Traceback" not in text


def test_levels_are_appended(tmp_path):
    log_file = tmp_path / "log.txt"
    logger.setup_logging(str(log_file))
    logger.log("an error", level=logging.ERROR)
    text = _entries(log_file)
    assert "ERROR" in text
    assert "an error" in text


def test_excepthook_logs_unhandled_exceptions(tmp_path):
    log_file = tmp_path / "log.txt"
    logger.setup_logging(str(log_file))
    original_hook = sys.excepthook
    try:
        logger.install_excepthook()
        try:
            raise RuntimeError("crash")
        except RuntimeError as e:
            sys.excepthook(type(e), e, e.__traceback__)
    finally:
        sys.excepthook = original_hook
    text = _entries(log_file)
    assert "RuntimeError: crash" in text
    assert "Traceback (most recent call last)" in text


def test_excepthook_notes_keyboard_interrupt(tmp_path):
    log_file = tmp_path / "log.txt"
    logger.setup_logging(str(log_file))
    original_hook = sys.excepthook
    try:
        logger.install_excepthook()
        sys.excepthook(KeyboardInterrupt, KeyboardInterrupt("quit"), None)
    finally:
        sys.excepthook = original_hook
    assert "KeyboardInterrupt" in _entries(log_file)
