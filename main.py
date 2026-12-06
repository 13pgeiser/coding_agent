"""Repo entry point for the local LLM-driven coding agent.

All the logic lives in the ``coding_agent`` package; this module is a thin shim
that runs the agent on the default task -- and, when it has been compiled into a
binary by ``make release``, keeps that binary usable as an interpreter.
"""

import sys

from coding_agent import cli
from coding_agent.cli import main


def _run_as_interpreter(args):
    """Run the *compiled binary* as an interpreter (``coding-agent -c '...'``).

    Nuitka compiles this file into a standalone executable and runs the compiled
    entry point for *every* invocation, so a binary called with ``-c`` or a script
    name would otherwise start the agent again (Nuitka's deployment mode refuses
    those flags outright: a program that calls itself is how a fork bomb starts).
    Handling them here keeps the released binary usable as a Python --
    ``./dist/coding-agent -c 'print(1)'``, ``./dist/coding-agent script.py`` --
    which is also how ``tests/test_binary.py`` inspects a build. The code run is
    what the operator typed or the file they passed contains, so this is no
    broader than ``python -c`` / ``python file.py``.

    It is only reached for the compiled binary (``cli.is_binary()``), and never for
    an unknown flag: ``coding-agent --help`` is the agent's own business, so it
    must not be swallowed here.
    """
    if not args:
        return False
    target = args[0]
    try:
        if target == "-c" and len(args) > 1:
            code = compile(args[1], "<string>", "exec")
            filename = None
        elif target.endswith(".py"):
            with open(target, encoding="utf-8") as handle:
                code = compile(handle.read(), target, "exec")
            filename = target
        else:
            return False
    except (OSError, SyntaxError):
        return False
    exec(code, {"__name__": "__main__", "__file__": filename})  # noqa: S102
    return True


if __name__ == "__main__":
    if cli.is_binary() and _run_as_interpreter(sys.argv[1:]):
        sys.exit(0)
    main()
