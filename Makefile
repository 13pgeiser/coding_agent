# Makefile for the local LLM-driven coding agent.
#
#   make          - bootstrap the venv (if needed) and run main.py
#   make run      - same as `make`
#   make lint     - lint/format-check the codebase with ruff (dev-only tooling)
#   make ty       - type-check the codebase with ty (dev-only tooling)
#   make check    - run lint, ty and the test suite together
#   make coverage - run the test suite with a coverage report
#   make release  - compile the single deployable binary (dist/coding-agent)
#   make install  - build the release binary and copy it into ~/bin/
#   make mrproper - remove the venv and all generated/build artifacts

PYTHON ?= python3
VENV := venv
NUITKA := ./$(VENV)/bin/nuitka
BIN_NAME := coding-agent
DIST_DIR := dist
PREFIX := $(HOME)/bin

.PHONY: run lint ty test coverage mrproper check release install

# The venv interpreter is the sentinel that tells Make the environment is set up.
# It has no prerequisites, so this recipe runs only when the venv is missing:
# the very first build (or after `make mrproper`) creates the venv and installs
# ALL requirements -- runtime via requirements.txt plus dev tooling via
# requirements-dev.txt (ruff, ty, pytest/pytest-cov for the test suite, Nuitka
# and patchelf for `make release`). Once the venv exists, no target ever
# reinstalls anything.
$(VENV)/bin/python:
	rm -rf $(VENV)
	$(PYTHON) -m venv $(VENV)
	./$(VENV)/bin/pip install -r requirements.txt
	./$(VENV)/bin/pip install -r requirements-dev.txt

# Run the agent. The venv is built on demand as a prerequisite above.
# ``--log`` explicitly enables the uncapped ``log.txt`` logging for the run.
run: $(VENV)/bin/python
	./$(VENV)/bin/python main.py --log

# Lint and format-check the codebase with ruff. Ruff is a dev-only dependency
# (see requirements-dev.txt); it is installed when the venv is created above.
lint: $(VENV)/bin/python
	./$(VENV)/bin/ruff check .
	./$(VENV)/bin/ruff format --check .

# Type-check the codebase with `ty` (Astral's type checker, also dev-only).
# `--python` points it at the venv so third-party imports (e.g. `openai`) resolve.
ty: $(VENV)/bin/python
	./$(VENV)/bin/ty check --python ./$(VENV)

# Run the test suite with pytest. The suite stubs the OpenAI client (and the
# agent's proxy) so it runs end-to-end with no local LLM server. The compiled
# binary tests (`tests/test_binary.py`) skip themselves until `make release` has
# produced dist/coding-agent, so this stays a fast, toolchain-free run.
test: $(VENV)/bin/python
	./$(VENV)/bin/python -m pytest

# Run the test suite with a per-line coverage report over the package.
coverage: $(VENV)/bin/python
	./$(VENV)/bin/python -m pytest --cov=coding_agent --cov-report=term-missing

# Run every quality check: ruff (lint + format), ty (type check), and pytest.
check: lint ty test

# Build the release artifact: ONE self-contained executable, dist/coding-agent.
#
# Everything the agent needs -- the CPython interpreter, the ``coding_agent``
# package, the OpenAI SDK, tiktoken (BPE file included), rich -- is compiled and
# packed into a single file, so deploying is copying that file to a machine that
# has neither Python nor this repository: no venv, no ``pip install``, no
# ``main.py``. Run it from the directory the agent should work in; it reads its
# configuration (``coding_agent/config.py``) and writes ``log.txt`` /
# ``session.json`` / ``handover.md`` relative to the *current* working directory,
# exactly like the source tree does.
#
#   make release        # build dist/coding-agent (takes a few minutes)
#   ./dist/coding-agent # run it; the prompt is typed interactively
#
# The flags, and why each one is there:
#   --mode=onefile        one self-extracting executable to deploy. On Linux it
#                         needs ``patchelf`` to rewrite the RPATH -- a system
#                         package works, and so does the pip one in
#                         requirements-dev.txt, which is why the venv's ``bin``
#                         is put first on PATH below.
#   --main=main.py        the entry point, given explicitly instead of as a
#                         positional argument: it is also what keeps the
#                         interpreter handling in ``main.py`` out of the way of a
#                         compiled binary (Nuitka compiles the entry point as an
#                         ordinary module, so ``__name__`` there is not
#                         ``__main__`` -- see ``cli.is_binary``).
#   --output-filename     a stable name to deploy instead of ``main.bin``.
#   --output-dir=dist     the artifact lands in ``dist/`` (gitignored).
#   --python-flag=no_site the binary runs wherever it was copied to, so the
#                         site-packages of whatever Python that machine happens to
#                         have must never be picked up.
#   --no-deployment-flag  Nuitka's deployment mode refuses ``-c``/``-m``
#                         invocations; this keeps them allowed (``main.py``
#                         handles them, and ``tests/test_binary.py`` inspects the
#                         build with them).
#   --include-package     modules the agent reaches *dynamically*, which Nuitka
#                         cannot see from the source: the OpenAI SDK resolves
#                         ``client.chat.completions`` through a lazy
#                         ``__getattr__``, and tiktoken loads its BPE data file at
#                         runtime and discovers its encoding plugins through the
#                         ``tiktoken_ext`` registry. Without these the binary
#                         builds, starts, prints its startup banner -- and then
#                         dies on the first completion with
#                         ``ModuleNotFoundError: No module named
#                         'openai.resources.chat.chat'``.
#   --nofollow-import-to   the *test code that ships with* the dependencies above.
#                         ``--include-package`` is blunt: it takes every submodule
#                         of a package, and several of those distributions carry
#                         their test suite inside it, so each one reached
#                         ``pytest`` or ``unittest`` -- which is what Nuitka's
#                         anti-bloat plugin warns about (compiling a test framework
#                         only to report it is exactly the bloat the plugin exists
#                         to prevent). A pattern matches a module *and everything
#                         below it*, so one ``sniffio._tests`` drops the whole of
#                         sniffio's test suite. These are the names Nuitka's own
#                         package configuration does not know (``regex``'s and
#                         ``certifi``'s tests are covered there; see
#                         docs/release.md).
#   --user-package-configuration-file
#                         the local package configuration: the same exclusion, in
#                         the format Nuitka ships for the packages it knows, as a
#                         second, independent guard (see
#                         ``nuitka-package.config.yml`` and docs/release.md).
release: $(VENV)/bin/python
	rm -rf $(DIST_DIR)
	PATH="$(abspath $(VENV)/bin):$(PATH)" \
	$(NUITKA) \
		--mode=onefile \
		--output-dir=$(DIST_DIR) \
		--output-filename=$(BIN_NAME) \
		--main=main.py \
		--python-flag=no_site \
		--no-deployment-flag=self-execution \
		--include-package=openai \
		--include-package=tiktoken \
		--include-package=tiktoken_ext \
		--include-package=rich \
		--include-package=pydantic \
		--include-package=pydantic_core \
		--include-package=typing_inspection \
		--include-package=certifi \
		--include-package=anyio \
		--include-package=sniffio \
		--include-package=httpcore2 \
		--include-package=httpx2 \
		--include-package=h11 \
		--include-package=idna \
		--include-package=urllib3 \
		--include-package=requests \
		--include-package=truststore \
		--include-package=coding_agent \
		--nofollow-import-to=anyio.pytest_plugin \
		--nofollow-import-to=sniffio._tests \
		--nofollow-import-to="*.tests" \
		--user-package-configuration-file=nuitka-package.config.yml
	# Nuitka leaves its build tree (C sources, objects, the packed blob -- a few
	# hundred MB for this agent) beside the artifact, so only the binary is kept.
	rm -rf $(DIST_DIR)/main.build $(DIST_DIR)/main.dist $(DIST_DIR)/main.onefile-build
	@echo "Built $(DIST_DIR)/$(BIN_NAME): copy that one file to the target machine."

# Install the agent: build the release binary (if needed) and copy it into
# ~/bin/ so it is on PATH and usable from anywhere.
#
#   make install   # builds dist/coding-agent, then installs it to ~/bin/coding-agent
#
# The binary is self-contained (see `release` above): ~/bin/coding-agent runs
# from whatever directory you invoke it in, with no venv and no repo needed.
install: release
	mkdir -p $(PREFIX)
	cp -f $(DIST_DIR)/$(BIN_NAME) $(PREFIX)/$(BIN_NAME)
	@echo "Installed $(PREFIX)/$(BIN_NAME)."

# Thorough cleanup: drop the virtualenv, the release build and every artifact.
mrproper:
	rm -rf $(VENV) $(DIST_DIR)
	find . -type d -name '__pycache__' -exec rm -rf {} +
	rm -rf .pytest_cache .coverage htmlcov *.egg-info *.pyc *.pyo
	rm -f log.txt
	rm -rf .ruff_cache
	rm -f handover.md
