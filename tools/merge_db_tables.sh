#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 DEST_DB SOURCE_DB TABLE [TABLE ...]" >&2
  exit 1
fi

DEST_DB="$1"
SOURCE_DB="$2"
shift 2

if [[ ! -f "$DEST_DB" ]]; then
  echo "Error: destination DB not found: $DEST_DB" >&2
  exit 2
fi

if [[ ! -f "$SOURCE_DB" ]]; then
  echo "Error: source DB not found: $SOURCE_DB" >&2
  exit 2
fi

MERGE_SCRIPT="$(dirname "$0")/merge_db.py"

if [[ ! -f "$MERGE_SCRIPT" ]]; then
  echo "Error: merge script not found or not executable: $MERGE_SCRIPT" >&2
  exit 2
fi

for TABLE in "$@"; do
  echo "────────────────────────────────────────────"
  echo "Merging table: $TABLE"
  echo "  Source:      $SOURCE_DB"
  echo "  Destination: $DEST_DB"

  python3 "$MERGE_SCRIPT" "$DEST_DB" "$SOURCE_DB" "$TABLE"

  echo "✓ Finished table: $TABLE"
done

echo "────────────────────────────────────────────"
echo "All tables merged successfully."
