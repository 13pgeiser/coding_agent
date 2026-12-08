"""Append-only file logging of everything the agent does.

Every event of interest is appended to ``config.py:LOG_FILE`` (``log.txt``),
which is gitignored and deliberately **uncapped and unrotated**: unlike the
console, the log never truncates anything, so a session can be replayed line
by line in a later debugging session. Events logged include:

* session start (working directory, full prompt) and session end/abort;
* proxy discovery (exposed models, resolved model, context window,
  reasoning support);
* every completion request and what the proxy reported (usage, fallbacks);
* the model's full reasoning and full content for every step (no line cap);
* every tool call (name + full arguments) and its full result (no cap);
* per-step context usage;
* every compaction decision and outcome, and every stop/abort reason.

Exceptions and crashes are appended too, with their full tracebacks, so
future improvements and debugging sessions can see exactly what went wrong:

* any exception a tool raises is logged (with its traceback) before it is
  normalized to an ``"Error executing {name}: ..."`` message;
* a failed compaction is logged with its traceback before the loop warns and
  continues;
* an exception that escapes ``run_agent`` is logged with its traceback before
  it is re-raised; and
* :func:`install_excepthook` wraps ``sys.excepthook`` so that *any* unhandled
  exception at the top level (a crash the loop could not catch) is appended to
  the log before the interpreter prints it and exits.

Backed by the standard library ``logging`` module: a single append-mode
``FileHandler`` on the process-level ``"coding_agent"`` logger.
"""

from __future__ import annotations

import logging
import os
import sys
import types

from .config import LOG_FILE

_LOGGER_NAME = "coding_agent"
_FORMAT = "%(asctime)s.%(msecs)03d %(levelname)-8s %(name)s: %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


# The file logging currently writes to (``None`` until first configured).
# No-argument calls keep writing to this file, so a re-target (e.g. to a test
# path) is sticky instead of silently falling back to ``config.py:LOG_FILE``.
_configured_path: str | None = None

# Whether file logging is enabled at all. It is *off* by default: the log file
# is only written when logging is explicitly enabled (the ``--log`` command-line
# flag, or an explicit :func:`enable_logging` call -- e.g. by the tests, which
# point the logger at a temp path with :func:`setup_logging`).
_enabled: bool = False


def enable_logging(enabled: bool = True) -> None:
    """Turn file logging on (or off). Disabled means ``log``/``log_exception``
    are no-ops and nothing is ever appended to ``log.txt``."""
    global _enabled
    _enabled = enabled


def is_logging_enabled() -> bool:
    """Whether file logging is currently enabled."""
    return _enabled


def setup_logging(log_file: str | None = None) -> logging.Logger:
    """Configure (or re-target) the file-backed agent logger and return it.

    ``log_file`` defaults to the currently configured file, or
    ``config.py:LOG_FILE`` when none is configured yet. Entries are appended
    (mode ``"a"``), never truncated. Calling this again with the same file is
    a no-op; calling it with a different file swaps the handler so logging
    continues to append to the new one (handy for tests).
    """
    global _configured_path
    if log_file is not None:
        _configured_path = os.path.abspath(log_file)
    elif _configured_path is None:
        _configured_path = os.path.abspath(LOG_FILE)
    # An explicit target means the caller wants logging (tests retarget to a
    # temp file); enable it so the log calls actually write.
    global _enabled
    _enabled = True
    path = _configured_path
    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    formatter = logging.Formatter(_FORMAT, datefmt=_DATE_FORMAT)
    for handler in list(logger.handlers):
        if isinstance(handler, logging.FileHandler):
            if os.path.abspath(handler.baseFilename) == path:
                return logger
            logger.removeHandler(handler)
            handler.close()
    file_handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def get_logger() -> logging.Logger:
    """Return the agent logger, configuring it on first use."""
    return setup_logging()


def log(message: str, level: int = logging.INFO) -> None:
    """Append ``message`` (uncapped) to the log at ``level``.

    A no-op while logging is disabled (the default until ``--log`` or
    :func:`enable_logging` turns it on).
    """
    if not _enabled:
        return
    setup_logging().log(level, message)


def log_exception(
    message: str,
    exception: BaseException | None = None,
    level: int = logging.ERROR,
) -> None:
    """Append ``message`` plus the full traceback of ``exception`` (if any)."""
    if not _enabled:
        return
    setup_logging().log(level, message, exc_info=exception)


def install_excepthook() -> None:
    """Wrap ``sys.excepthook`` so that unhandled exceptions are logged too.

    The wrapper appends the exception (with its full traceback; a
    ``KeyboardInterrupt`` is noted instead) to the log, then defers to the
    original hook so the usual behaviour (traceback to stderr, non-zero exit)
    is unchanged. Logging failures inside the hook are swallowed so that a
    logging problem can never mask the original crash.
    """
    original = sys.excepthook

    def hook(
        exc_type: type[BaseException],
        exc: BaseException,
        tb: types.TracebackType | None,
    ) -> None:
        try:
            if not _enabled:
                return
            if exc_type is KeyboardInterrupt:
                log("session interrupted by the user (KeyboardInterrupt)")
            else:
                setup_logging().log(
                    logging.CRITICAL,
                    f"unhandled exception: {exc!r}",
                    exc_info=(exc_type, exc, tb),
                )
        except Exception:  # noqa: BLE001, S110 - logging must never mask the crash
            pass
        original(exc_type, exc, tb)

    sys.excepthook = hook
