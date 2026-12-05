#!/usr/bin/env bash
#installer for macos and linux: creates ./.venv with the pinned requirements
set -euo pipefail
cd "$(dirname "$0")"
usage() {
  echo "Usage: ./install.sh [--realdata] [--live]"
  echo "  --realdata  local dense retrieval (sentence-transformers, torch)"
  echo "  --live      live experiment extras (OS credential store)"
}
EXTRA=()
for arg in "$@"; do
  case "$arg" in
    --realdata) EXTRA+=("requirements/realdata.txt") ;;
    --live) EXTRA+=("requirements/live.txt") ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done
PY=""
for cand in python3.12 python3.11 python3.10 python3; do
  if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 12) else 1)' 2>/dev/null; then
    PY="$cand"; break
  fi
done
if [ -z "$PY" ]; then
  echo "Python 3.10, 3.11 or 3.12 not found. Install Python 3.12 from https://www.python.org/downloads/ and run ./install.sh again." >&2
  exit 1
fi
echo "Using $($PY -c 'import sys; print(sys.executable, sys.version.split()[0])')"
if [ -d .venv ]; then
  if ! ./.venv/bin/python -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 12) else 1)' 2>/dev/null; then
    echo "The existing .venv uses an unsupported or broken Python. Delete the .venv folder and run ./install.sh again." >&2
    exit 1
  fi
else
  "$PY" -m venv .venv
fi
./.venv/bin/python -m pip install --upgrade pip || echo "Warning: pip could not be upgraded; continuing with the installed pip."
./.venv/bin/python -m pip install -r requirements.txt
for req in "${EXTRA[@]+"${EXTRA[@]}"}"; do
  ./.venv/bin/python -m pip install -r "$req"
done
./.venv/bin/python -c 'import numpy, scipy, sklearn, matplotlib'
if ! ./.venv/bin/python -c 'import tkinter' 2>/dev/null; then
  echo "Note: tkinter not available; use ./launch.sh --cli (macOS: python.org installer; Debian/Ubuntu: python3-tk)."
fi
./.venv/bin/python run.py --check-environment --no-torch-probe || true
echo
echo "Installed. Start with:  ./launch.sh            (GUI)"
echo "                        ./launch.sh --cli      (text menu)"
echo "                        ./launch.sh --offline  (offline reproduction)"
