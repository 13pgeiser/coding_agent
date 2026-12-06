"""The compiled one-file binary must be able to *run the agent*.

``make release`` builds ``dist/coding-agent`` with Nuitka (see ``Makefile`` and
the *Release build* section of ``AGENTS.md``), so what a deployment depends on is
checked here against a binary that has already been built:

* it starts and reports the empty prompt -- proof the entry point is in there;
* it runs a Python snippet (``coding-agent -c ...``), which is also how it is
  inspected: the ``coding_agent`` package is compiled *into* the binary, so the
  only thing outside it is this repository's source tree;
* it runs the whole agent against an OpenAI-compatible proxy -- discovery, the
  loop, the console, the checkpoint, the log;
* and a checkpoint left behind by a run that died mid-conversation is *resumed*:
  the saved turns are replayed and the run is finished.

Every test here is skipped when the binary has not been built, so the suite keeps
running on a machine that has never run ``make release``: a standalone build needs
a C toolchain and takes minutes, and what is checked is what the build produced.

The proxy is the one on ``config.BASE_URL`` (``http://localhost:9931/v1``): the
binary's address is a *compile-time* constant, so nothing inside it is patched and
its own discovery, error handling and resume path are what is under test. When
nothing listens there -- an ordinary machine, or this one with the proxy stopped --
the tests stand a minimal OpenAI-compatible stub up on that port themselves; when
something already is (a development box, where the agent really does run), they use
the real proxy as it is, since a stub cannot be told to write the checkpoint the
resume test needs.
"""

import json
import os
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from coding_agent import config

_REPO = Path(__file__).resolve().parents[1]
BINARY = _REPO / "dist" / "coding-agent"

needs_binary = pytest.mark.skipif(
    not BINARY.exists(),
    reason="no compiled binary; run `make release` to build dist/coding-agent",
)

# The answer the stub gives once a run is far enough along to be a real one.
_FINAL_ANSWER = "STUB-FINAL-ANSWER"

# --------------------------------------------------------------------------- #
# The proxy: the one on the agent's own address, or a stub standing in for it.
# --------------------------------------------------------------------------- #


def _configured_port():
    """The port of the agent's compiled-in ``BASE_URL``."""
    netloc = config.BASE_URL.split("//", 1)[1].split("/", 1)[0]
    return int(netloc.rsplit(":", 1)[1]) if ":" in netloc else 80


def _port_is_open(port):
    with socket.socket() as probe:
        probe.settimeout(0.5)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def _port_is_free(port):
    return not _port_is_open(port)


def _chat_completion(content):
    return {
        "id": "chatcmpl-stub",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": "stub-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


class _StubProxyHandler(BaseHTTPRequestHandler):
    """Answer ``/v1/models`` and ``/v1/chat/completions`` with canned replies."""

    def log_message(self, format, *args):
        """Keep the test output clean."""

    def _reply(self, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/v1/models"):
            self._reply(
                {
                    "object": "list",
                    "data": [
                        {"id": "stub-model", "object": "model", "context_window": 32768}
                    ],
                }
            )
        else:
            self._reply({"error": {"message": "not found"}})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        request = json.loads(self.rfile.read(length) or b"{}")
        messages = request.get("messages") or []
        # A *resumed* run is the interesting case: the binary has to hand the
        # saved conversation back, which shows up here as a conversation longer
        # than the head a fresh run starts with.
        if len(messages) > 3:
            self._reply(_chat_completion(_FINAL_ANSWER))
        else:
            self._reply(_chat_completion("stub answer"))


class _Proxy:
    """What a test learns from :class:`_proxy_on_configured_port`."""

    def __init__(self, stubbed):
        #: Whether the tests stood the stub up (``False``: a real proxy answered).
        self.stubbed = stubbed


class _proxy_on_configured_port:
    """Have the agent's own address served while the ``with`` body runs.

    ``port=None`` serves nothing at all -- the "no proxy" case the resume test
    needs in order to produce a checkpoint. When something is *already* listening
    on the port (a development box, where the agent really runs against a model)
    the stub is not started and the real proxy is used as it is: the binary's
    address is a compile-time constant, so this is the only way the tests can
    reach it.
    """

    def __init__(self, port=None):
        self._port = _configured_port() if port is None or port else port
        self._server = None
        self._thread = None
        self._stubbed = False

    def __enter__(self):
        self._stubbed = False
        if self._port is not None and _port_is_free(self._port):
            self._server = ThreadingHTTPServer(
                ("127.0.0.1", self._port), _StubProxyHandler
            )
            self._thread = threading.Thread(
                target=self._server.serve_forever, daemon=True
            )
            self._thread.start()
            self._stubbed = True
        return _Proxy(self._stubbed)

    def __exit__(self, *exc_info):
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=30)


# --------------------------------------------------------------------------- #
# Running the binary.
# --------------------------------------------------------------------------- #


def _run(args=(), *, stdin="", cwd=None, timeout=300):
    """Run the binary from ``cwd``, with nothing of this repo's environment in it."""
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    env["PYTHONPATH"] = ""
    return subprocess.run(
        [str(BINARY), *args],
        check=False,
        input=stdin,
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(cwd),
        env=env,
    )


def _import_script():
    """A snippet importing ``coding_agent`` from the source tree.

    The binary is built with ``--python-flag=no_site``, so it must never pick up
    the venv's ``site-packages``: it is told where the package lives and nothing
    else. That is also what makes this a test of the *deployment*: the executable
    plus a directory of source, and no Python environment in between.
    """
    return (
        "import sys;"
        f"sys.path.insert(0, {str(_REPO)!r});"
        "from coding_agent import count_tokens;"
        "print(count_tokens('the quick brown fox'))"
    )


@needs_binary
def test_binary_exists_and_is_executable():
    assert os.access(BINARY, os.X_OK)


@needs_binary
def test_binary_starts_and_rejects_an_empty_prompt():
    """The one-file binary carries its own interpreter: no venv, no ``main.py``."""
    result = _run(stdin="\n", cwd="/tmp")
    assert result.returncode == 1
    assert "No prompt provided" in result.stderr


@needs_binary
def test_binary_runs_python_snippets():
    """``coding-agent -c ...`` works, and the compiled package can be imported."""
    result = _run(["-c", _import_script()], cwd="/tmp")
    assert result.returncode == 0, result.stderr
    # A positive count means tiktoken found the BPE data file it loads at
    # *runtime*, which is the part a build can silently leave out.
    assert result.stdout.strip().isdigit()
    assert int(result.stdout) > 0


@needs_binary
def test_binary_runs_the_agent_against_a_proxy(tmp_path):
    """Discovery, the loop, the console, the checkpoint and the log."""
    with _proxy_on_configured_port() as proxy:
        result = _run(stdin="say hi\n\n", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip()
    if proxy.stubbed:
        # The stub's canned answer: proof the binary talked to *it*.
        assert _FINAL_ANSWER in result.stdout
    else:
        # A real model is behind the address; all that can be asserted is that a
        # run completed and produced an answer.
        assert "Answer" in result.stdout
    # A run that finished removes its checkpoint, so the next start is fresh.
    assert not (tmp_path / "session.json").exists()
    log = (tmp_path / "log.txt").read_text(encoding="utf-8")
    assert "session starting" in log


@pytest.mark.skipif(
    not _port_is_free(_configured_port()),
    reason="a real proxy is on the configured port; its runs do not fail",
)
@needs_binary
def test_binary_resumes_a_replayed_conversation(tmp_path):
    """A checkpoint from a run that died is replayed, and the run finished."""
    # The checkpoint is written by the binary itself: a run whose proxy is
    # unreachable leaves one behind, which is the whole resume contract.
    with _proxy_on_configured_port(port=None):
        broken = _run(stdin="say hi\n\n", cwd=tmp_path)
    assert broken.returncode != 0
    assert "Proxy not reachable" in broken.stdout + broken.stderr
    assert (tmp_path / "session.json").exists()

    # The same binary, now with the stub answering, resumes it.
    with _proxy_on_configured_port():
        result = _run(stdin="say hi\n\n", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "Resuming from" in result.stdout
    assert _FINAL_ANSWER in result.stdout
    assert not (tmp_path / "session.json").exists()
    log = (tmp_path / "log.txt").read_text(encoding="utf-8")
    # The log is the record that the saved steps really went back to the model.
    assert "session replay" in log


def test_nuitka_is_declared_as_a_dev_dependency():
    """``make release`` must not fail for someone who followed the docs."""
    lines = (_REPO / "requirements-dev.txt").read_text(encoding="utf-8").splitlines()
    packages = {
        line.split("==")[0].strip() for line in lines if line and line[0] != "#"
    }
    assert "nuitka" in packages
    # Nuitka's onefile mode rewrites the executable's RPATH with patchelf on Linux.
    assert "patchelf" in packages
