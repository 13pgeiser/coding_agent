#!/bin/bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --- shell: format + lint --------------------------------------------------
FILES=()
for f in "$SCRIPT_DIR"/*.sh; do
  FILES+=("$f")
done

# --- markdown: format ------------------------------------------------------
MD_FILES=()
for f in "$SCRIPT_DIR"/*.md; do
  MD_FILES+=("$f")
done

# --- python: ensure ruff + ty are available --------------------------------
# requirements.txt pins ruff and ty. Bootstrap the venv here so `check.sh` works
# standalone; this mirrors the bootstrap in main.sh.
if [ ! -x ./venv/bin/python ]; then
  rm -rf venv
  python3 -m venv venv
  ./venv/bin/pip install -r "$SCRIPT_DIR/requirements.txt"
fi

exit_code=0

# 1. Format markdown (number ordered lists sequentially: 1., 2., 3.).
./venv/bin/python -m mdformat --number "${MD_FILES[@]}" || exit_code=$?
# 2. Format shell scripts (in place).
docker run --rm --user "$(id -u):$(id -g)" -v "$SCRIPT_DIR:$SCRIPT_DIR" --workdir "$SCRIPT_DIR" mvdan/shfmt -i 2 -w "${FILES[@]}" || exit_code=$?
# 3. Lint shell scripts.
docker run --rm -v "$SCRIPT_DIR:$SCRIPT_DIR" -w "$SCRIPT_DIR" koalaman/shellcheck "${FILES[@]}" || exit_code=$?
# 4. Format Python.
./venv/bin/python -m ruff format "$SCRIPT_DIR/coding_agent" || exit_code=$?
# 5. Lint Python.
./venv/bin/python -m ruff check "$SCRIPT_DIR/coding_agent" || exit_code=$?
# 6. Type-check Python.
./venv/bin/python -m ty check "$SCRIPT_DIR/coding_agent" || exit_code=$?

exit $exit_code
