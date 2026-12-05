#!/usr/bin/env bash
# Create/update the GitHub labels defined in .github/labels.yml.
# Requires the GitHub CLI (`gh`), authenticated, run from inside the repository.
set -euo pipefail

command -v gh >/dev/null || { echo "gh CLI not found: https://cli.github.com/" >&2; exit 1; }

python3 - <<'PY' | while IFS=$'\t' read -r name color desc; do
import re
for line in open(".github/labels.yml"):
    m = re.match(r'- \{name: "(.*?)", color: "(.*?)", description: "(.*?)"\}', line)
    if m:
        print("\t".join(m.groups()))
PY
  gh label create "$name" --color "$color" --description "$desc" --force
done
