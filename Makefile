# Makefile for the local LLM-driven coding agent.
#
#   make         - bootstrap the venv (if needed) and run main.py
#   make run     - same as `make`
#   make lint    - lint/format-check the codebase with ruff (dev-only tooling)
#   make ty      - type-check the codebase with ty (dev-only tooling)
#   make check   - run lint, ty and the test suite together
#   make coverage- run the test suite with a coverage report
#   make mrproper - remove the venv and all generated/build artifacts

PYTHON ?= python3
VENV := venv

.PHONY: run lint ty test coverage mrproper check

# The venv interpreter is the sentinel that tells Make the environment is set up.
# It has no prerequisites, so this recipe runs only when the venv is missing:
# the very first build (or after `make mrproper`) creates the venv and installs
# ALL requirements -- runtime via requirements.txt plus dev tooling via
# requirements-dev.txt (ruff, ty, and pytest/pytest-cov for the test suite). Once
# the venv exists, `make run`, `make lint`, `make ty`, `make test`, etc. never
# reinstall anything.
$(VENV)/bin/python:
	rm -rf $(VENV)
	$(PYTHON) -m venv $(VENV)
	./$(VENV)/bin/pip install -r requirements.txt
	./$(VENV)/bin/pip install -r requirements-dev.txt

# Run the agent. The venv is built on demand as a prerequisite above.
run: $(VENV)/bin/python
	./$(VENV)/bin/python main.py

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
# agent's proxy) so it runs end-to-end with no local LLM server.
test: $(VENV)/bin/python
	./$(VENV)/bin/python -m pytest

# Run the test suite with a per-line coverage report over the package.
coverage: $(VENV)/bin/python
	./$(VENV)/bin/python -m pytest --cov=coding_agent --cov-report=term-missing

# Run every quality check: ruff (lint + format), ty (type check), and pytest.
check: lint ty test

# Thorough cleanup: drop the virtualenv and every generated artifact.
mrproper:
	rm -rf $(VENV)
	find . -type d -name '__pycache__' -exec rm -rf {} +
	rm -rf .pytest_cache .coverage htmlcov *.egg-info *.pyc *.pyo
	rm -f log.txt
	rm -rf .ruff_cache
