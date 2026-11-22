
> [!IMPORTANT]
> This README was written entirely by AI. It has not been human-edited for readability.

# Frozen pipeline defaults

These are launch assets, not references to mutable experiment output directories. `snapshot.py` copies them and `../vendor/` into each dataset and records SHA-256 hashes. Cached model weights remain external.

| Asset | Origin / purpose |
| --- | --- |
| `moe-checkpoint.json` | MLX Qwen3.6-35B-A3B 4-bit, revision `38740b847e4cb78f352aba30aa41c76e08e6eb46`; recorded weight and tokenizer hashes |
| `27b-checkpoint.json` | MLX Qwen3.8-27B 4-bit, revision `10c35caafbb80f7dc6a7a432cdd11af10a6d4818` |
| `templates/`, `examples.json` | Current clarified non-thinking one-shot boundary-ID prompt, copied from the completed temperature study |
| `calibration.json` | Split-rate fit and all 416 training IDs/counts from the target-rate fallback study; the 128 retry-panel reviews were excluded |
| `embedding.json` | Tested review-only template and Qwen3-Embedding-4B recipe, revision `5cf2132abc99cad020ac570b19d031efec650f2b`, hard context 8,192 |
| `embedding-tokenizer/` | Cached tokenizer files at that revision, used to reproduce calibration length features in the segmentation environment |

The system prompt SHA-256 is `bc3848f747ec97c8adb5fa38c90070fb95a9560c2755ee0eac8aed7ffe712765`. The vendor engine/constraints/demonstration helpers, packer, target math and Qwen embedding wrapper retain their tested source implementations. `inference.py` adds the same allowed-logit temperature sampling used in the completed experiments, not top-p/top-k filters or repetition penalties.

Checkpoint records contain the existing machine's paths; `--checkpoint-dir` overrides their location while checking all pinned file hashes. Preparing this directory did not create environments, install dependencies or download weights. See the [pipeline README](../../../../docs/2026/cleanup/legacy-catalogue-commands.md) for commands and [target-rate findings](../../../../docs/2026/43_target-rate-fallback-findings.md) for the limits of the calibration.
