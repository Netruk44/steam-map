
> [!IMPORTANT]
> This README was written entirely by AI. It has not been human-edited for readability.

# Segment review source text

```sh
04_review-segmentation/.venv/bin/python 04_review-segmentation/run.py --db FILE --workers 2 --batch-size 2
04_review-segmentation/.venv/bin/python 04_review-segmentation/resolve.py --db FILE
04_review-segmentation/.venv/bin/python 04_review-segmentation/apply_overrides.py --db FILE --help
```

The selected non-thinking MoE backend retains grammar constraints, target-band
retries, source offsets and shared-weight batching. Resolution is the optional
serial 27B opinion. Results are checked against the exact current source version
before commit; interrupted runs keep committed attempts.

The environment is Python 3.12.15 on Apple Silicon with MLX 0.32.4 / mlx-lm 0.32.2.
CUDA segmentation is not implemented. The locally copied standalone Python under
`.python/` is an ignored interpreter cache, not a moved virtual environment.
Pinned checkpoints are cached in `.model-cache/llm/`; an explicit
`--checkpoint-dir DIRECTORY` overrides their location without changing identity.
Prepare a missing checkpoint explicitly with `tools/prepare_model.py --db FILE
--model moe|27b --checkpoint-dir DIRECTORY` in this environment. All recorded
checkpoint files are checksum-verified before inference.

## Setup and storage

Run from the repository root with this stage's own `.venv/bin/python`.
`setup.sh --python /path/to/compatible/python --online` recreates the pinned
package environment. Omit `--online` for cached-only installation; optional
`--cache-dir`/`--wheel-dir` select a prepared cache. Existing environments were
recreated at these final paths and their inventories were verified.

`--db FILE` is required. `--work-dir DIRECTORY` is optional, regenerable and bound
to the dataset UUID. It never supplies an implicit processing destination.
The protected `datasets/__source` archive is a read-only upstream for the separate
`tools/refresh_source.py` command. Normal stages do not import it automatically.
Use `python3 tools/status.py --db FILE` to inspect committed progress.
