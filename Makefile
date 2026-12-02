VENV := venv
PYTHON := $(VENV)/bin/python

# Default target: verify the codebase.
.DEFAULT_GOAL := check

.PHONY: help bootstrap check run test demo mrproper

## Print this help.
help:
	@echo "make check       bootstrap the venv (if needed), then format + lint + type-check"
	@echo "make run         bootstrap the venv (if needed), then run main.py"
	@echo "make demo        bootstrap the venv (if needed), then run the fib demo task"
	@echo "make test        bootstrap the venv (if needed), then run the unit tests"
	@echo "make mrproper    delete the venv and other temporary files"

# Create the venv and install dependencies on first run.
# No-op once the venv interpreter exists. Splits the runtime deps
# (requirements.txt) from the test/check dev tools (requirements-dev.txt).
bootstrap:
	@if [ ! -x "$(PYTHON)" ]; then \
		rm -rf $(VENV); \
		python3 -m venv $(VENV); \
		$(PYTHON) -m pip install -r requirements.txt; \
		$(PYTHON) -m pip install -r requirements-dev.txt; \
	fi

# Format + lint + type-check. shfmt/shellcheck are gone: there are no shell
# scripts left to format or lint, so Docker is no longer required.
check: bootstrap
	$(PYTHON) -m mdformat --number $(wildcard *.md)
	$(PYTHON) -m ruff format coding_agent tests
	$(PYTHON) -m ruff check coding_agent tests
	# ty resolves imports against the ambient environment, so point it at the venv.
	VIRTUAL_ENV=$(CURDIR)/$(VENV) $(PYTHON) -m ty check coding_agent tests

# Run the unit tests (no LLM proxy required).
test: bootstrap
	$(PYTHON) -m pytest tests

# Run the agent (interactive: resumes any existing session, then a REPL loop).
run: bootstrap
	$(PYTHON) main.py

# Run the fixed fib task once, fresh, and exit -- quick smoke test, no session.
demo: bootstrap
	$(PYTHON) main.py --demo

# Remove the venv and all temporary build/cache artifacts.
mrproper:
	rm -rf $(VENV) .ruff_cache .pytest_cache
	find . -type d -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true
	find . -name '*.bak' -type f -exec rm -f {} + 2>/dev/null || true
	rm -rf ./.venv
	rm -f fib.py test_fib.py
	rm -f .agent_scratchpad.md .agent_session.json
