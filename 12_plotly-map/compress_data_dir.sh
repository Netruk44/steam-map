#!/usr/bin/env bash
set -euo pipefail

OUTPUT_FILE="data.tar.zstd"

if [[ -f "$OUTPUT_FILE" ]]; then
  echo "Removing old data file"
  rm "$OUTPUT_FILE"
fi

echo "Compressing data directories..."
tar --zstd -cf data.tar.zstd data/{1..9} data/filters
echo "All files compressed successfully."