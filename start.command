#!/bin/bash
# Double-click this file (or run ./start.command) to start Derma.
cd "$(dirname "$0")" || exit 1
git pull -q 2>/dev/null

if [ ! -x venv/bin/python ]; then
  PY=""
  for v in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$v" >/dev/null && "$v" -c 'import sys; sys.exit(not (3,10) <= sys.version_info[:2] <= (3,13))'; then
      PY="$v"; break
    fi
  done
  if [ -z "$PY" ]; then
    echo "Python 3.10 to 3.13 is needed. Install it from https://www.python.org/downloads/ and try again."
    read -r -p "Press Enter to close." _; exit 1
  fi
  echo "First run: setting up (a few minutes)..."
  "$PY" -m venv venv || exit 1
fi

STAMP="$(shasum pyproject.toml 2>/dev/null || sha1sum pyproject.toml)"
if [ "$STAMP" != "$(cat venv/.installed 2>/dev/null)" ]; then
  venv/bin/python -m pip install -q --upgrade pip
  venv/bin/python -m pip install -q -e ".[yolo]" || { read -r -p "Install failed. Press Enter to close." _; exit 1; }
  echo "$STAMP" > venv/.installed
fi

exec venv/bin/derma-ui "$@"
