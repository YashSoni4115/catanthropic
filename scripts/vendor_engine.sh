#!/usr/bin/env bash
# Vendor the catanatron engine fork at the pinned commit into docker/vendor/ for the Docker build.
# Read-only on the fork: uses `git archive` (no checkout, no changes).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FORK="${CATANATRON_FORK:-$HOME/Desktop/catanatron-fork}"
COMMIT="${CATANATRON_COMMIT:-4732786}"
OUT="$ROOT/docker/vendor/catanatron"
rm -rf "$OUT"
mkdir -p "$OUT"
git -C "$FORK" archive --format=tar "$COMMIT" | tar -x -C "$OUT"
git -C "$FORK" rev-parse "$COMMIT" > "$OUT/.pinned_commit"
echo "Vendored $FORK@$(cat "$OUT/.pinned_commit") into $OUT"
