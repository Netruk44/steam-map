
> [!IMPORTANT]
> This README was written entirely by AI. It has not been human-edited for readability.

# Embed available page inputs

```sh
06_embeddingdataset/.venv/bin/python 06_embeddingdataset/embed_reviews.py --db FILE --batch-size 2 --memory-gib 24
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

## Store descriptions

The map exporter can also use store-only and combined store/review vectors.
Generate the store component with a separate incremental command in this environment:

```sh
06_embeddingdataset/.venv/bin/python 06_embeddingdataset/embed_store.py \
  --db FILE --batch-size 2 --memory-gib 24
```

This uses the same pinned Qwen3-Embedding-4B model/tokenizer/float32 encoder as review
pages, with the recorded template `\nGame Description:\n\n{content}`. It chooses the
first nonempty text from `detailed_description`, `about_the_game`, then
`short_description`, strips HTML/script/style markup, decodes entities and normalizes
whitespace. Titles, tags and other metadata are not added to the embedding text.
Only confirmed eligible games are processed; the existing explicit-content ban applies.

The command creates `rp_store_vectors` additively on its first run and records the
normalized source text, source/document/recipe hashes, token count and vector checksum.
Store vectors are separate from review pages, review profiles and their cache cleanup.
Historical legacy description embeddings are not adopted without current provenance.
New/changed descriptions are embedded; matching cached vectors are verified and reused
without loading weights. Missing descriptions are skipped. Inputs exceeding the pinned
8,192-token context are counted as `over_context` and skipped, without silent truncation.

Inference is bounded by batch and padded-token budgets, with MPS process isolation,
memory recycling and OOM recovery inherited from the page encoder. Completed batches
commit independently; source text and eligibility are checked again before commit so
a concurrent raw refresh cannot install a stale result. Routine progress JSON is
throttled, terminal status is always written, and tqdm uses `smoothing=0`.

No review segmentation, packing, embedding or pooling step must finish first.
Rerun the same command after source refreshes. Store vectors are also checked for
freshness by export, so stale inputs are omitted until regenerated. Then use stage
08's [settings-based exports](../08_map-export/README.md#reusable-embedding-settings).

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
