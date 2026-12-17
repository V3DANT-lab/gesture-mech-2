#!/usr/bin/env bash
# Gesture Mech 2.0 - launcher. Runs inside the project venv only.

set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -x ".venv/bin/python" ]; then
    echo "Virtual environment not found. Run ./scripts/setup.sh first." >&2
    exit 1
fi

exec .venv/bin/python main.py "$@"
