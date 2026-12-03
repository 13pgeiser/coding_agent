# Makefile for the local LLM-driven coding agent.
#
#   make run      - bootstrap the venv (if needed) and run main.py
#   make mrproper - remove the venv and all generated/build artifacts

PYTHON ?= python3
VENV := venv

.PHONY: run mrproper

# (Re)build the virtualenv whenever the requirements change. The venv
# interpreter itself is the sentinel that tells Make it is already set up.
$(VENV)/bin/python: requirements.txt
	rm -rf $(VENV)
	$(PYTHON) -m venv $(VENV)
	./$(VENV)/bin/pip install -r requirements.txt

# Run the agent. The venv is built on demand as a prerequisite above.
run: $(VENV)/bin/python
	./$(VENV)/bin/python main.py

# Thorough cleanup: drop the virtualenv and every generated artifact.
mrproper:
	rm -rf $(VENV)
	find . -type d -name '__pycache__' -exec rm -rf {} +
	rm -rf .pytest_cache .coverage htmlcov *.egg-info *.pyc *.pyo
