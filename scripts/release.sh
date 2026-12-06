#!/usr/bin/env bash
# One-command / one-click release helper for GeoMatrix.
#
#   ./scripts/release.sh                           # interactive menu (also what a click runs)
#   ./scripts/release.sh check                     # run all checks + build, changes nothing
#   ./scripts/release.sh release 0.1.0 --dry-run   # preview version/changelog diff safely
#   ./scripts/release.sh release 0.1.0             # bump, tag, push -> GitHub Actions publishes to PyPI
#   ./scripts/release.sh install-launcher --desktop  # create a clickable Linux desktop icon
#
# It uses the project's virtual environment (.venv) if present. All logic lives in
# scripts/release.py; read docs/publishing.md before the first real release.
set -u
cd "$(dirname "$0")/.." || exit 1

PY=".venv/bin/python"
[ -x "$PY" ] || PY="python3"

"$PY" scripts/release.py "$@"
code=$?

# When started interactively by clicking a launcher or menu (no args) or on error,
# keep the terminal window open so the output can be read.
if [ -t 0 ] && [ "${RELEASE_NO_PAUSE:-0}" != "1" ] && { [ $# -eq 0 ] || [ "$code" -ne 0 ]; }; then
  echo
  read -r -p "Finished (exit code $code). Press Enter to close this window..." _
fi
exit $code
