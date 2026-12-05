#!/usr/bin/env bash
#launcher for macos and linux; arguments go to run.py
set -euo pipefail
cd "$(dirname "$0")"
in_range() { "$1" -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 12) else 1)' 2>/dev/null; }
#core packages this python lacks; nothing is imported or installed
missing() {
  "$1" -c 'import importlib.util as u, sys; print(" ".join(m for m in sys.argv[1:] if u.find_spec(m) is None))' \
    numpy scipy sklearn yaml filelock 2>/dev/null || echo "unknown"
}
if [ -x .venv/bin/python ]; then
  if ! in_range ./.venv/bin/python; then
    echo "The .venv uses Python outside 3.10-3.12. Delete the .venv folder and run ./install.sh again." >&2
    exit 1
  fi
  gone="$(missing ./.venv/bin/python)"
  if [ -n "$gone" ]; then
    echo "The .venv lacks: $gone. Run ./install.sh again; experiments stay blocked until then." >&2
  fi
  exec ./.venv/bin/python run.py "$@"
fi
#no .venv: prefer a supported python that already has the core packages
first=""
for cand in python3.12 python3.11 python3.10 python3; do
  if command -v "$cand" >/dev/null 2>&1 && in_range "$cand"; then
    [ -z "$first" ] && first="$cand"
    if [ -z "$(missing "$cand")" ]; then
      exec "$cand" run.py "$@"
    fi
  fi
done
if [ -n "$first" ]; then
  echo "No .venv, and $(command -v "$first") lacks: $(missing "$first")." >&2
  echo "Run ./install.sh (add --realdata for SkillRet). Until then only checks such as ./launch.sh --check-environment work; experiments are blocked." >&2
  exec "$first" run.py "$@"
fi
echo "Python 3.10, 3.11 or 3.12 was not found; run ./install.sh first." >&2
exit 1
