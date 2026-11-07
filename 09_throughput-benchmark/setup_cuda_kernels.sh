#!/usr/bin/env bash
# Optional optimization of an existing CUDA segmentation environment only.
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$task_root"
if [[ "$(uname -sm)" != 'Linux x86_64' ]]; then
  echo 'This optional setup targets Linux x86_64 with NVIDIA CUDA.' >&2; exit 2
fi
command -v uv >/dev/null || { echo 'Install uv first.' >&2; exit 2; }
[[ -x .venv-segment/bin/python ]] || { echo 'Run bash setup.sh cuda first.' >&2; exit 2; }
command -v c++ >/dev/null || { echo 'A C++ compiler is required to build causal-conv1d.' >&2; exit 2; }
.venv-segment/bin/python - <<'PY'
import re, subprocess
from pathlib import Path
import torch
from torch.utils.cpp_extension import CUDA_HOME
if not torch.cuda.is_available():
    raise SystemExit('CUDA is not available in the segmentation environment.')
nvcc = Path(CUDA_HOME) / 'bin/nvcc' if CUDA_HOME else None
if nvcc is None or not nvcc.is_file():
    raise SystemExit('A CUDA development toolkit with nvcc is required for this installer. The PyTorch wheel supplies a runtime, not the compiler. Use a CUDA 12.8 devel image/toolkit for the pinned cu128 environment.')
text = subprocess.check_output([str(nvcc), '-V'], text=True)
match = re.search(r'release (\d+)\.(\d+)', text)
if match is None:
    raise SystemExit('Could not determine nvcc version: ' + text)
toolkit = tuple(map(int, match.groups()))
runtime = tuple(map(int, torch.version.cuda.split('.')[:2]))
if toolkit[0] != runtime[0]:
    target = '.'.join(map(str, runtime))
    raise SystemExit(f'CUDA toolkit {toolkit} does not match PyTorch CUDA major version {runtime}. '
                     f'If /usr/local/cuda-{target} is installed, rerun with '
                     f'CUDA_HOME=/usr/local/cuda-{target} PATH=/usr/local/cuda-{target}/bin:$PATH bash setup_cuda_kernels.sh. '
                     'Otherwise install the matching toolkit alongside the existing one; keep the working PyTorch environment.')
capability = torch.cuda.get_device_capability(0)
if capability >= (12, 0) and toolkit < (12, 8):
    raise SystemExit('This Blackwell GPU needs nvcc >=12.8 to compile native sm_120 kernels.')
print('GPU:', torch.cuda.get_device_name(0), 'capability:', capability)
print('PyTorch:', torch.__version__, 'CUDA runtime:', torch.version.cuda)
print('Compiler:', nvcc, '\n' + text)
PY
task_log_dir="outputs/kernel-setup-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$task_log_dir"
uv pip install --python .venv-segment/bin/python setuptools wheel packaging ninja
# Freeze the working stack, but permit replacing the incompatible FLA pair.
uv pip freeze --python .venv-segment/bin/python > "$task_log_dir/before.txt"
.venv-segment/bin/python - "$task_log_dir" <<'PY'
from pathlib import Path
import sys
from kernel_status import base_environment_constraints
directory = Path(sys.argv[1])
(directory / 'constraints.txt').write_text(base_environment_constraints((directory / 'before.txt').read_text()))
PY
uv pip install --python .venv-segment/bin/python -c "$task_log_dir/constraints.txt" \
  --reinstall-package flash-linear-attention --reinstall-package fla-core \
  'flash-linear-attention[cuda]==0.5.2' 'fla-core[cuda]==0.5.2'
# Test the actual imports before any convolution build or model-weight load;
# Transformers otherwise catches provider import errors and silently falls back.
.venv-segment/bin/python -c 'from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule; print("FLA imports OK")'
# The extension must build against the already-installed torch ABI/toolkit.
# If an upstream compatible wheel is unavailable, its build backend compiles it.
MAX_JOBS="${MAX_JOBS:-4}" uv pip install --python .venv-segment/bin/python \
  -c "$task_log_dir/constraints.txt" --no-build-isolation 'causal-conv1d==1.7.0'
uv pip check --python .venv-segment/bin/python
uv pip freeze --python .venv-segment/bin/python > "$task_log_dir/after.txt"
if ! .venv-segment/bin/python benchmark.py doctor --require-optimized-kernels > "$task_log_dir/doctor.json"; then
  cat "$task_log_dir/doctor.json"
  echo "Kernel preflight failed. Import diagnostics were saved in $task_log_dir/doctor.json" >&2
  exit 1
fi
cat "$task_log_dir/doctor.json"
echo "Kernel dispatch checks passed; environment records: $task_log_dir"
echo 'Next run a small model smoke test with REQUIRE_OPTIMIZED_KERNELS=1 before the full benchmark.'
