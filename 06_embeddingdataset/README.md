# Embed available page inputs

```sh
06_embeddingdataset/.venv/bin/python 06_embeddingdataset/run.py --db FILE --batch-size 2 --memory-gib 24
```

The frozen Qwen3-Embedding-4B recipe uses float32 weights, last-real-token pooling,
unit vectors and the review-only template. Batched tokenization verifies packed
counts before inference. MPS defaults to an isolated recyclable worker with bounded
OOM recovery; worker/batch settings are execution metadata. Existing matching
vectors are reused and checksum-verified, without loading a model on no-work runs.

The local environment is Python 3.9.6, Torch 2.8.0 and Transformers 4.57.6. Download
missing pinned weights explicitly using this environment and `tools/prepare_model.py
--db FILE --model embedding`. Processing does not download models. The CLI exposes
MPS/CUDA/CPU, but the existing embedding recipe also pins its device. This cleanup
verified MPS only; switching a migrated recipe to CUDA is not asserted compatible.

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
