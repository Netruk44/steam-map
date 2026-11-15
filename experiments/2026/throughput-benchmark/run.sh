#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$task_root"
backend="${1:-}"
label="${2:-}"
if [[ ( "$backend" != mac && "$backend" != cuda ) || -z "$label" ]]; then
  echo 'Usage: bash run.sh mac|cuda LABEL [--limit N] [--repeats N] [--warmup N]' >&2; exit 2
fi
shift 2
case "$label" in
  *[!a-zA-Z0-9._-]*|.|..) echo 'Use a simple label containing letters, digits, dots, underscores or hyphens.' >&2; exit 2 ;;
esac
if [[ -e "outputs/$label" ]]; then echo 'Output label already exists; choose a new label.' >&2; exit 2; fi
mkdir -p "outputs/$label"
segment_backend=mlx
embed_device=mps
if [[ "$backend" == cuda ]]; then segment_backend=cuda; embed_device=cuda; fi
# Bash 3.2 treats an empty array as unset under nounset. Build complete,
# nonempty commands, then append optional arguments without empty arrays.
segment_command=(.venv-segment/bin/python -u benchmark.py segment --backend "$segment_backend"
  --output "outputs/$label/segmentation" --quantization "${SEGMENT_QUANTIZATION:-nf4}")
if [[ -n "${SEGMENT_MODEL:-}" ]]; then segment_command+=(--model "$SEGMENT_MODEL"); fi
if [[ "${REQUIRE_OPTIMIZED_KERNELS:-0}" == 1 ]]; then segment_command+=(--require-optimized-kernels); fi
"${segment_command[@]}" "$@"
# Separate processes guarantee that segmentation weights are unloaded first.
embed_command=(.venv-embed/bin/python -u benchmark.py embed --device "$embed_device"
  --output "outputs/$label/embedding" --batch-size "${EMBED_BATCH_SIZE:-1}"
  --dtype "${EMBED_DTYPE:-float32}")
if [[ -n "${EMBED_MODEL:-}" ]]; then embed_command+=(--model "$EMBED_MODEL"); fi
"${embed_command[@]}" "$@"
.venv-embed/bin/python compare.py "outputs/$label"
