# Makefile for the local LLM-driven coding agent.
#
#   make run      - bootstrap the venv (if needed) and run main.py
#   make lint     - lint/format-check the codebase with ruff (dev-only tooling)
#   make mrproper - remove the venv and all generated/build artifacts

PYTHON ?= python3
VENV := venv

.PHONY: run lint mrproper

# (Re)build the virtualenv whenever the requirements change. The venv
# interpreter itself is the sentinel that tells Make it is already set up.
$(VENV)/bin/python: requirements.txt
	rm -rf $(VENV)
	$(PYTHON) -m venv $(VENV)
	./$(VENV)/bin/pip install -r requirements.txt

# Run the agent. The venv is built on demand as a prerequisite above.
run: $(VENV)/bin/python
	./$(VENV)/bin/python main.py

# Lint and format-check the codebase with ruff. Ruff is a dev-only dependency
# (see requirements-dev.txt). `lint` first ensures the venv exists, then installs
# ruff from requirements-dev.txt (only if it is not already present).
lint: $(VENV)/bin/python $(VENV)/bin/ruff
	./$(VENV)/bin/ruff check .
	./$(VENV)/bin/ruff format --check .

# Install dev-only tooling (ruff, etc.).
$(VENV)/bin/ruff: requirements-dev.txt
	./$(VENV)/bin/pip install -r requirements-dev.txt

# Thorough cleanup: drop the virtualenv and every generated artifact.
mrproper:
	rm -rf $(VENV)
	find . -type d -name '__pycache__' -exec rm -rf {} +
	rm -rf .pytest_cache .coverage htmlcov *.egg-info *.pyc *.pyo
