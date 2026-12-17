#!/usr/bin/env bash
# Gesture Mech 2.0 - one-command setup (Linux / macOS)
# Creates a project-local virtualenv and installs pinned dependencies.
# Never installs anything globally.

set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR=".venv"

echo "== Gesture Mech 2.0 setup =="

# 1. Python version check (3.10 - 3.12 required; 3.12 recommended)
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "ERROR: python3 not found. Install Python 3.10+ and retry." >&2
    exit 1
fi
PY_VERSION=$("$PYTHON_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
PY_MAJOR=$("$PYTHON_BIN" -c 'import sys; print(sys.version_info.major)')
PY_MINOR=$("$PYTHON_BIN" -c 'import sys; print(sys.version_info.minor)')
if [ "$PY_MAJOR" -ne 3 ] || [ "$PY_MINOR" -lt 10 ] || [ "$PY_MINOR" -gt 12 ]; then
    echo "ERROR: Python 3.10-3.12 required, found $PY_VERSION." >&2
    echo "       MediaPipe 0.10.21 does not ship wheels for other versions." >&2
    exit 1
fi
echo "Python $PY_VERSION OK"

# 2. Virtual environment (local to the project)
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment in $VENV_DIR ..."
    "$PYTHON_BIN" -m venv "$VENV_DIR"
else
    echo "Virtual environment already exists."
fi

# 3. Dependencies
echo "Installing pinned dependencies ..."
"$VENV_DIR/bin/pip" install --upgrade pip >/dev/null
"$VENV_DIR/bin/pip" install -r requirements.txt

# 4. Environment sanity check
echo "Running system check ..."
"$VENV_DIR/bin/python" scripts/check_system.py

echo
echo "Setup complete. Start the app with:"
echo "  ./scripts/run.sh              # webcam mode"
echo "  ./scripts/run.sh --demo       # webcam-free demo mode"
