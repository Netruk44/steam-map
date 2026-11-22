
> [!IMPORTANT]
> This README was written entirely by AI. It has not been human-edited for readability.

# Review segmentation and page-embedding throughput benchmark

A portable fixed-workload benchmark for Apple Silicon/MLX and Linux x86-64/CUDA. Extract `dist/review-throughput-v1.tar.gz` on either machine; the extracted directory needs **no repository checkout, database, or access to this Mac**. Python environments and model weights are downloaded separately. It does not upload reviews to an inference service.

The package contains 512 ordinary review inputs, 32 separate stress inputs, 512 fixed snippet-page inputs, frozen prompts/one-shot example/constraints, the canonical segmentation tokenizer, and reference boundaries/page vectors. Source selection and hashes are in `data/source.json`. The ordinary panel is a uniform sample of the existing **63-game, 20,500-review bank**, not a representative sample of the entire Steam catalog. Stress selection never contributes to the default timing.

## Quick start: Apple Silicon

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) first. From this directory:

```sh
bash setup.sh mac
.venv-segment/bin/python benchmark.py download segmentation --backend mlx
.venv-embed/bin/python benchmark.py download embedding
bash run.sh mac mac-baseline
```

This creates two separate Python 3.11 environments, runs segmentation first, releases it by exiting that process, then runs embedding. Nothing requires both models resident simultaneously. Metal must be available to the terminal; a sandboxed coding agent may need elevation.

To reuse models already on this Mac without downloading again, use local directories. For example, from the repository root, the existing environments can also run the two stages directly:

```sh
06_review-segmentation/.venv-llm/bin/python -u 09_throughput-benchmark/benchmark.py segment \
  --backend mlx \
  --model 06_review-segmentation/checkpoints/llm/Qwen3.8-27B-4bit \
  --output 09_throughput-benchmark/outputs/mac-baseline/segmentation

02_embeddingdataset/.venv/bin/python -u 09_throughput-benchmark/benchmark.py embed \
  --device mps \
  --model ~/.cache/huggingface/hub/models--Qwen--Qwen3-Embedding-4B/snapshots/5cf2132abc99cad020ac570b19d031efec650f2b \
  --output 09_throughput-benchmark/outputs/mac-baseline/embedding
```

Or, with the package's environments, `SEGMENT_MODEL=/path/to/mlx/model EMBED_MODEL=/path/to/embedding/model bash run.sh mac mac-baseline`.

## Quick start: Linux x86-64 with NVIDIA CUDA

Use a host with an NVIDIA GPU and working NVIDIA driver (`nvidia-smi`). The CUDA 12.8 PyTorch wheel supplies its runtime; no toolkit build is part of this package. For an RTX 5090, the chosen wheel supports its Blackwell architecture. The setup's `doctor` command reports CUDA capability and exercises both a small GPU matrix multiplication and NF4 quantized layer before downloading model weights. It also checks that the segmentation model class imports. See [PyTorch installation](https://pytorch.org/get-started/locally/) and [bitsandbytes supported CUDA targets](https://huggingface.co/docs/bitsandbytes/v0.50.2/en/installation).

```sh
tar -xzf review-throughput-v1.tar.gz
cd review-throughput-v1
bash setup.sh cuda
.venv-segment/bin/python benchmark.py download segmentation --backend cuda
.venv-embed/bin/python benchmark.py download embedding
bash run.sh cuda rtx5090-baseline
```

Budget roughly **100 GB free disk and 64 GB host RAM** for installation, the upstream 27B checkpoint, embedding checkpoint, and loading overhead. These are practical allowances, not measured minimums. CUDA segmentation quantizes the upstream model to NF4 on load; downloading still retrieves the original checkpoint, approximately 54 GB. Inference uses explicit GPU placement, with **no automatic CPU offload**. Device memory requirements depend on prompt length and batch size; an OOM is reported as a failure rather than triggering fallback.

Model identities and revisions are pinned in `models.json`. The NVIDIA segmentation backend uses [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) with Transformers + bitsandbytes NF4; the Mac uses the existing MLX affine 4-bit conversion. Both use identical frozen prompt bytes/token IDs, one shot, non-thinking mode, punctuation/line candidates and ascending boundary-ID grammar. Both select only among valid tokens at every generation step. Original review text is sliced by source offsets and must reconstruct byte-for-byte.

These are **deployment-stack comparisons**, not hardware-only comparisons: quantization, kernels and prefill implementations differ. Boundary agreement against the existing MLX reference is reported. NF4 is a portable CUDA baseline, **not a claim about the maximum throughput attainable with vLLM/SGLang or specialized kernels**. No continuous batching, compiled graphs or server concurrency is included. This package measures the serial workload underlying the earlier estimates plus configurable embedding batches. Optimized serving should be a separately labeled follow-up using the same fixture.

## Optional optimized CUDA linear-attention kernels

The initial CUDA environment runs correctly with reference PyTorch implementations of Qwen's convolution and gated-delta operations, but those fallbacks can substantially understate GPU throughput. They affect both prompt processing (`causal_conv1d_fn`, `chunk_gated_delta_rule`) and cached decoding (`causal_conv1d_update`, `fused_recurrent_gated_delta_rule`). Keep an already-completed fallback run as a separate baseline, then test the optimized stack with the same inputs.

After updating package files on the remote host, stop any running benchmark before changing its environment. From the existing extracted directory:

```sh
bash setup_cuda_kernels.sh
REQUIRE_OPTIMIZED_KERNELS=1 bash run.sh cuda rtx5090-kernels-smoke --limit 8 --warmup 1
# After the smoke succeeds:
REQUIRE_OPTIMIZED_KERNELS=1 bash run.sh cuda rtx5090-kernels
```

The optional installer changes **only `.venv-segment`**, preserving the existing model downloads and embedding environment. It installs pinned `flash-linear-attention[cuda]==0.5.2`, `fla-core[cuda]==0.5.2` and `causal-conv1d==1.7.0`. The existing environment is frozen as resolver constraints except for the two FLA packages, which may be replaced together; PyTorch/Triton/Transformers/convolution constraints remain intact. It records before/after dependency versions under `outputs/kernel-setup-*`; a dependency conflict stops rather than upgrading the existing PyTorch/Transformers stack. It tests direct FLA kernel imports before any convolution build or model-weight load. See the [FLA installation guide](https://github.com/fla-org/flash-linear-attention/blob/v0.5.2/INSTALL.md) and [causal-conv1d build configuration](https://github.com/Dao-AILab/causal-conv1d/blob/v1.7.0/setup.py).

The original 0.6.0 pins were incompatible with the remote host: importing FLA's fused-cross-entropy module required `triton.experimental.gluon.language.extra`, absent from its Triton. Version 0.5.2's corresponding module uses the older Triton implementation and its declared CUDA requirements cover this stack. Actual optimized inference still needs the target-host smoke test. To repair an existing 0.6.0 installation without re-running compilation or extracting the new package:

```sh
uv pip install --python .venv-segment/bin/python --no-deps --reinstall \
  'fla-core==0.5.2' 'flash-linear-attention==0.5.2'
uv pip check --python .venv-segment/bin/python
.venv-segment/bin/python -c 'from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule; print("FLA imports OK")'
.venv-segment/bin/python benchmark.py doctor --require-optimized-kernels
```

This repair replaces only the matched FLA pair; other required dependencies are already present from the previous installation. After import/dispatch checks pass, run the bounded smoke command above in a fresh Python process. Do not re-run an old `setup_cuda_kernels.sh` that still pins 0.6.0. The updated doctor records direct provider-import errors and full tracebacks; it prints JSON before strict validation fails, and the updated setup prints/saves that report even on failure. A successful package-manager dependency check does not prove provider imports work.

This installer requires a **CUDA development toolkit with `nvcc` and a C++ compiler**, because causal-conv1d may need a source build. The PyTorch wheel provides its CUDA runtime, not these build tools. For the pinned cu128 environment, use a CUDA 12.8 development image/toolkit; native RTX 5090/sm_120 compilation requires nvcc >=12.8. The installer checks the toolkit and device before installation. A source build and first-use Triton compilation may take several minutes; do not interpret that setup time as steady-state inference speed. Compilation for previously unseen shapes can still occur after warmup and remains part of observed runtime.

If the image defaults to **nvcc 13.2**, select a side-by-side CUDA 12.8 toolkit for this build. The major-version mismatch also fails PyTorch's extension compiler checks, so bypassing our preflight does not fix it. If `/usr/local/cuda-12.8/bin/nvcc` exists, the current package already supports selecting it:

```sh
CUDA_HOME=/usr/local/cuda-12.8 PATH="/usr/local/cuda-12.8/bin:$PATH" \
  bash setup_cuda_kernels.sh
```

If absent, on **Ubuntu/Debian with NVIDIA's CUDA apt repository configured**, install `cuda-toolkit-12-8` using `apt-get update` and `apt-get install -y cuda-toolkit-12-8`, then run the command above. This versioned package installs development tools without driver packages and supports side-by-side toolkits. Repository configuration differs by distribution: see [NVIDIA's CUDA 12.8 installation guide](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-installation-guide-linux/index.html#meta-packages). This selects the compiler for setup without upgrading the benchmark's existing PyTorch/CUDA wheel or changing the global CUDA symlink. No package re-extraction, model download or benchmark-environment recreation is needed for this selection.

The following check runs in a fresh process without loading the 27B weights:

```sh
.venv-segment/bin/python benchmark.py doctor --require-optimized-kernels
```

It inspects the implementations actually selected by pinned Transformers' dispatch wrappers for all four operations, not just whether packages are installed. Reference or unknown dispatch fails strict mode. The existing doctor also exercises a small CUDA matrix multiplication/NF4 layer; dispatch inspection itself does **not** execute all four optimized kernels. The eight-review model smoke is therefore required before the full run. The strict benchmark flag checks dispatch again before loading model weights; `summary.json` records dispatch and package versions even for non-strict CUDA runs. Restart Python after installation so cached imports do not retain fallback functions. Normal package setup and Mac behavior remain unchanged.

The segmentation agreement column is the fraction of reviews with **exactly identical boundary lists** to the MLX reference, not semantic accuracy. For example, 0.80273 on 512 reviews means 411 exact matches and 101 differing lists; lossless source reconstruction is independently required. Optimized kernels can also change numerical results, so inspect their boundary agreement alongside throughput. Neither enabling these packages nor retaining the same prompts guarantees identical segmentation.

## Short smoke tests, repetitions and batching

`run.sh` defaults to 512 primary reviews and 512 pages, three warmup reviews/batches per stage, and one measured pass. Use a new label for every run; existing outputs are never overwritten. A tiny smoke first is useful on a rented host:

```sh
bash run.sh cuda rtx5090-smoke --limit 8 --warmup 1
bash run.sh cuda rtx5090-repeat --limit 512 --repeats 3
```

The default **float32, batch-one** embedding baseline matches the existing Mac embedding precision. Test CUDA half precision and larger batches as separate runs; page-vector agreement is reported against the existing float32 reference:

```sh
EMBED_DTYPE=float16 EMBED_BATCH_SIZE=8 bash run.sh cuda rtx5090-fp16-b8

# Or benchmark embedding alone, without repeating segmentation:
.venv-embed/bin/python -u benchmark.py embed --device cuda --dtype float16 \
  --batch-size 8 --repeats 3 --output outputs/rtx5090-embedding-fp16-b8
```

Run stress segmentation separately (32 reviews); never mix its rate with the ordinary panel:

```sh
.venv-segment/bin/python -u benchmark.py segment --backend cuda --panel stress \
  --output outputs/rtx5090-stress
# On the Mac, replace --backend cuda with --backend mlx.
```

For a larger-memory GPU, `segment --backend cuda --quantization none` tests bf16 weights. This is not suitable for a single 32 GB card. No short per-review timeout is imposed; the output budget is 16,384 tokens and is configurable through `--max-output-tokens`. Budget exhaustion is a failure, not an accepted partial segmentation. Ctrl+C retains partial timing and completed JSONL rows; runs are intentionally not resumed/cached, because cache hits would invalidate the throughput measurement. Failures stop by default; `--keep-going` records failures and continues, but still exits nonzero if any items fail.

## Results and comparison

Each stage writes `summary.json` and an append-only `items.jsonl`, with progress printed per review/batch. Embedding additionally saves its final-pass vectors in `vectors.npz`.

- Downloads are separate from all timings. Model loading/startup and warmup are reported separately and excluded from measured throughput. Segmentation's one-time lexical-table construction is also startup work.
- The main throughput is successful reviews/pages divided by **measured loop wall time**, including validation, logging and JSONL writes. Failed attempts consume wall time and never count as successes. Per-item/batch elapsed time, p50/p95, token rates and segmentation source-length bands are included.
- Segmentation records boundaries, source preservation, generated-token count, peak backend memory and agreement with the original segmentation. Embedding records minimum cosine against fixed reference page vectors, exact token counts, dtype, batch size and memory. GPU work is synchronized for timing.
- Package hashes, exact selected IDs, model config/tokenizer hashes, downloaded revision records, GPU identity and installed Python package versions are retained. Local model overrides record asset hashes/weight sizes; the runner does not assert that arbitrary override weights are verified against Hub hashes.
- Batched p50/p95 are amortized batch time per item, not independent request latency. Loop throughput is the main batching comparison. MPS uses the existing right-padding-to-128 and per-batch allocator cleanup; CUDA uses masked left padding and retains allocator cache.
- Fixed embedding pages are **independent of each machine's segmentation outputs**, so differing boundaries cannot silently change the embedding workload. This is a stage benchmark, not a fresh end-to-end segmentation → packing → embedding quality experiment.

Copy result directories back to one machine and run (standard library only):

```sh
python3 compare.py outputs/mac-baseline outputs/rtx5090-baseline
```

The comparison flags mismatched input selections/manifests/panels/repetition counts, reports failures, and only gives matched rate ratios for successful runs. Compare identical settings first, then optimized configurations separately. Do not extrapolate the 32-review stress panel to catalog runtime or assume the 63-game sample captures all catalog length/language effects.

## Package maintenance and checks

`python3 benchmark.py verify` checks shipped file hashes without model dependencies. Standard-library tests run with `python3 -m unittest discover -s tests -v`; the CUDA decode-loop test additionally needs PyTorch and runs on CPU. `setup.sh` does not run a model inference benchmark automatically.

`prepare_fixture.py` is a maintainer-only exporter requiring the original repository artifacts and NumPy. It is not needed after extracting the package. After changing package files, run `python3 package.py` to reseal hashes and rebuild the archive. Model weights, virtual environments, outputs and caches are excluded from the archive.

Development verification on October 30, 2026: eighteen tests passed, including cached constrained PyTorch decoding exercised on CPU, CUDA constructor/device-metadata compatibility using stubs, optional-kernel dispatch/strict startup/import diagnostics, safe FLA constraint replacement, and launcher execution under macOS Bash 3.2 with and without model-path overrides. All 544 portable-tokenizer prompts and token-ID hashes match the frozen references. Eight-review MLX inference matched all reference boundaries; eight-page MPS embedding matched reference vectors to numerical precision, both at batch one and batch four. The archive was extracted into a clean temporary directory and verified without the repository or database. The small inference samples validate functionality, not a stable performance estimate. CUDA package compilation and optimized inference still require execution on the target GPU; local Mac results and constructor/dispatch stubs do not certify CUDA compatibility or throughput.

The rebuilt archive fixes `segment_model[@]: unbound variable` on macOS's bundled Bash 3.2. From an existing extracted package directory, extract the rebuilt archive with `tar -xzf /path/to/review-throughput-v1.tar.gz --strip-components=1`; the archive contains no model, environment or output directories, so these are retained. Use a new output label when retrying, since the failed launcher may have created the previous label's directory.

It also fixes a CUDA startup failure after weight loading when the model has no `hf_device_map` attribute. That map is recorded only when available; actual named-parameter devices are checked directly against `cuda:0`, and buffer devices are recorded separately. CPU/meta/other-GPU parameters cause an explicit placement error. This correction changes startup validation and metadata only, with no model, input, decoding or precision changes. Re-extract the updated archive on the remote host and rerun with a new output label; existing downloaded weights and environments can be reused.
