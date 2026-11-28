#!/bin/sh
# Restore the team's published measurements without replacing local results.
set -eu
cd "$(dirname "$0")/.."
revision=7b1ecbd98392b41f6653b99cbcdf732bec09bc23
upstream=https://github.com/sammarth-kapse/budget-beam.git
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
git init -q "$temp"
git -C "$temp" fetch --quiet --depth=1 "$upstream" "$revision"
git -C "$temp" archive --format=tar -o "$temp/results.tar" "$revision" results
mkdir -p results
tar -xf "$temp/results.tar" -C "$temp"
python3 - "$temp/results" <<'PY'
from pathlib import Path
from sys import argv
root = Path(argv[1])
written = skipped = 0
for item in root.rglob("*.json"):
    rel = item.relative_to(root)
    if rel.parts[0] in {"msmarco1m_cap256_oldkernel", "msmarco200k"}:
        continue
    dest = Path("results") / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with dest.open("xb") as output:
            output.write(item.read_bytes())
        written += 1
    except FileExistsError:
        skipped += 1
print(f"Restored {written} records. Kept {skipped} existing records.")
PY
