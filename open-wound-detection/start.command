#!/bin/bash
# Open Wound Detection: only a camera, no pressure mat.
# Double-click this file (or run: bash open-wound-detection/start.command) to start it.
cd "$(dirname "$0")/.." || exit 1
git pull -q 2>/dev/null

fail() { echo; echo "$1"; read -r -p "Press Enter to close." _; exit 1; }

# A setup that broke half way leaves a venv without pip: start again.
if [ -d venv ] && ! venv/bin/python -m pip --version >/dev/null 2>&1; then
  rm -rf venv
fi

if [ ! -d venv ]; then
  echo "First run: setting up (a few minutes)..."
  for v in python3.13 python3.12 python3.11 python3.10 python3.14 python3.15 \
           /Library/Frameworks/Python.framework/Versions/3.1*/bin/python3 \
           /opt/homebrew/bin/python3 /usr/local/bin/python3 python3; do
    command -v "$v" >/dev/null 2>&1 || continue
    "$v" -c 'import sys; sys.exit(sys.version_info[:2] < (3,10))' 2>/dev/null || continue
    # Normal way first.
    if "$v" -m venv venv >/dev/null 2>&1 && venv/bin/python -m pip --version >/dev/null 2>&1; then
      break
    fi
    rm -rf venv
    # Some Pythons (e.g. Homebrew) can't install pip into a venv: fetch it instead.
    if "$v" -m venv --without-pip venv >/dev/null 2>&1 \
       && curl -fsSL https://bootstrap.pypa.io/get-pip.py -o venv/get-pip.py \
       && venv/bin/python venv/get-pip.py -q >/dev/null 2>&1; then
      break
    fi
    rm -rf venv
  done
  [ -d venv ] || fail "Could not set up Python (found: $(python3 --version 2>&1)). Install Python 3.12 from https://www.python.org/downloads/ and try again."
fi

STAMP="$(shasum pyproject.toml 2>/dev/null || sha1sum pyproject.toml)"
if [ "$STAMP" != "$(cat venv/.installed 2>/dev/null)" ]; then
  venv/bin/python -m pip install -q --upgrade pip
  venv/bin/python -m pip install -q -e ".[yolo]" || fail "Install failed. Send a screenshot of this window."
  # animal joints: optional, animals are still found without them
  venv/bin/python -m pip install -q -e ".[yolo,animals]" || echo "Animal joints could not be installed; everything else works."
  # voice commands ("help" / "stop"): optional, Derma runs without them if this fails
  venv/bin/python -m pip install -q -e ".[yolo,voice]" || echo "Voice commands could not be installed; everything else works."
  echo "$STAMP" > venv/.installed
fi

echo
echo "Starting Open Wound Detection in your browser. Only the camera is used: no pressure mat needed."
echo "Show the wound to the camera in good light and press \"Check wound\"."
echo "Say \"help\" to call the nurse, \"stop\" to stop the alarm (allow Terminal to use the microphone)."
echo "Stop with Ctrl+C in this window."
echo
venv/bin/derma-ui --edition wound "$@" || fail "Open Wound Detection stopped with an error. Send a screenshot of this window."
