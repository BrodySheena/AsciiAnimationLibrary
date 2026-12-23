#!/bin/bash
cd "$(dirname "$0")" || exit 1
echo "=== Crimson Eye ==="
export PATH="$HOME/.local/bin:$PATH"

PY=""
for c in python3.12 python3.13 python3.11; do
  if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
done

if [ -n "$PY" ]; then
  echo "Using: $PY"
  [ -x .venv/bin/python ] || "$PY" -m venv .venv || { echo "venv failed."; read -n 1 -s -r -p "Press any key to close."; exit 1; }
  echo "Installing dependencies (first run only)..."
  ./.venv/bin/python -m pip install --quiet --upgrade pip
  ./.venv/bin/python -m pip install --quiet "mediapipe==0.10.21" opencv-python numpy || { echo "pip install failed."; read -n 1 -s -r -p "Press any key to close."; exit 1; }
  echo "Starting. Press q or Esc in the window to quit."
  ./.venv/bin/python crimson_eye.py
  echo; read -n 1 -s -r -p "Closed. Press any key."
  exit 0
fi

echo "Your only Python is 3.14, which MediaPipe does not support yet."
if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv (user-level tool, no admin password needed)..."
  curl -LsSf https://astral.sh/uv/install.sh | sh || { echo "Could not install uv."; read -n 1 -s -r -p "Press any key to close."; exit 1; }
  export PATH="$HOME/.local/bin:$PATH"
fi
command -v uv >/dev/null 2>&1 || { echo "uv not on PATH."; read -n 1 -s -r -p "Press any key to close."; exit 1; }

echo "Fetching Python 3.12 and the dependencies. First run takes a few minutes..."
uv run --python 3.12 --with "mediapipe==0.10.21" --with opencv-python --with numpy --with pyobjc-framework-AVFoundation crimson_eye.py
echo
read -n 1 -s -r -p "Closed. Press any key."
