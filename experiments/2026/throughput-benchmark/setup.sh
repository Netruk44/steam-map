#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$task_root"
backend="${1:-}"
if [[ "$backend" != mac && "$backend" != cuda ]]; then
  echo 'Usage: bash setup.sh mac|cuda' >&2
  exit 2
fi
command -v uv >/dev/null || { echo 'Install uv first: https://docs.astral.sh/uv/getting-started/installation/' >&2; exit 2; }
if [[ "$backend" == mac && "$(uname -sm)" != 'Darwin arm64' ]]; then
  echo 'mac requires Apple Silicon macOS.' >&2; exit 2
fi
if [[ "$backend" == cuda && "$(uname -sm)" != 'Linux x86_64' ]]; then
  echo 'cuda setup targets Linux x86_64.' >&2; exit 2
fi
uv venv --python 3.11 .venv-segment
uv venv --python 3.11 .venv-embed
if [[ "$backend" == cuda ]]; then
  # sm_120 Blackwell support; host NVIDIA driver must support this CUDA runtime.
  # Override only with an index that supplies the pinned PyTorch version.
  torch_index="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
  uv pip install --python .venv-segment/bin/python 'torch==2.8.0' --index-url "$torch_index"
  uv pip install --python .venv-embed/bin/python 'torch==2.8.0' --index-url "$torch_index"
else
  uv pip install --python .venv-embed/bin/python 'torch==2.8.0'
fi
uv pip install --python .venv-segment/bin/python -r "requirements-segment-${backend}.txt"
uv pip install --python .venv-embed/bin/python -r requirements-embed.txt
.venv-segment/bin/python benchmark.py verify
.venv-segment/bin/python benchmark.py doctor
.venv-embed/bin/python benchmark.py doctor
echo 'Environment setup complete. Download models separately as described in README.md.'
