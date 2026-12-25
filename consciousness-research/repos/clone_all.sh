#!/usr/bin/env bash
# Re-clone every repo in manifest.txt (shallow) into ${1:-../../../external-repos}/<owner>/<name>
set -euo pipefail
dest="${1:-$HOME/external-repos}"
grep -v '^#' "$(dirname "$0")/manifest.txt" | while read -r url commit; do
  owner=$(basename "$(dirname "$url")"); name=$(basename "$url")
  mkdir -p "$dest/$owner"
  [ -d "$dest/$owner/$name" ] || git clone -q --depth 1 "$url" "$dest/$owner/$name" || echo "FAILED $url"
done
