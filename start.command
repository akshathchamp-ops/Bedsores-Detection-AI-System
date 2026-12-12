#!/bin/bash
# Double-click this file (or run ./start.command) to start Derma.
cd "$(dirname "$0")" || exit 1
git pull -q 2>/dev/null

if [ ! -x venv/bin/python ]; then
  PY=""
  for v in python3.13 python3.12 python3.14 python3.15 python3.11 python3.10 \
           /Library/Frameworks/Python.framework/Versions/3.1*/bin/python3 \
           /opt/homebrew/bin/python3 /usr/local/bin/python3 python3; do
    if command -v "$v" >/dev/null 2>&1 && "$v" -c 'import sys; sys.exit(sys.version_info[:2] < (3,10))' 2>/dev/null; then
      PY="$v"; break
    fi
  done
  if [ -z "$PY" ]; then
    echo "Found: $(python3 --version 2>&1)"
    echo "Python 3.10 or newer is needed. Install it from https://www.python.org/downloads/ and try again."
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
