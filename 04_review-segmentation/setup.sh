#!/bin/sh
set -eu
STAGE_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec python3 "$STAGE_DIR/../tools/setup_stage_environment.py" --stage 04_review-segmentation "$@"
