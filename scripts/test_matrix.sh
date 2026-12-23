#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-.venv-torch/bin/python}"
PYTEST_BIN="${PYTEST_BIN:-.venv-torch/bin/pytest}"

# Include every marker once, including tests marked both slow and torch_runtime.
"$PYTHON_BIN" -c "import torch"
output="$("$PYTEST_BIN" tests -o addopts= --import-mode=importlib -q -rs --tb=short 2>&1)" || {
  echo "$output" >&2
  exit 1
}
echo "$output"
if grep '^SKIPPED' <<< "$output" | grep -v 'optuna missing' >&2; then
  echo "Unexpected skipped tests" >&2
  exit 1
fi
