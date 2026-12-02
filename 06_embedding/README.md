
# Embedding

This stage takes text and runs it through the embedding model to produce
vectors to be used for downstream processing (e.g. the map).

Expect this stage to take approximately **3 weeks**.
- Processing time of this stage depends on the strength of the GPU used.
- This time estimate comes from a M5 Ultra Mac Studio 30 CPU Core/64 GPU Cores.
- You might expect a similar amount of time taken using an RTX 3090 (untested 
  and unverified).

## Setup

Follow the default setup guidance: run the provided setup shell script.

```sh
06_embedding/setup.sh --online
```

### Model Preparation

Use this to download the embedding model before running:

```sh
06_embedding/.venv/bin/python tools/prepare_model.py --db "$DB" --model embedding
```

## Running the Embedding

Embedding consists of two steps: store page embedding and review embedding.

### Store Page Embedding

```sh
06_embedding/.venv/bin/python 06_embedding/embed_store.py --db "$DB" \
  --batch-size 2 --max-batch-tokens 8192 --memory-gib 64 --worker-recycle-gib 32
```
> *(Arguments optimized for the M5 Ultra Studio)*

### Review Embedding

```sh
06_embedding/.venv/bin/python 06_embedding/embed_reviews.py --db "$DB" \
  --batch-size 2 --memory-gib 64 --worker-recycle-gib 32
```
> *(Arguments optimized for the M5 Ultra Studio)*

### Useful Arguments

Both stages use similar arguments, so this table works for either step.

|Argument | Purpose |
|---------|---------|
|`--device <mps/cuda/cpu>` | (Default: `mps`) Choose which device the embedding should be run on. |
|`--memory-gib <NUM>` | (Default: 72, `mps` only) Limits the amount of memory that can be allocated by PyTorch. Does not affect CPU/CUDA devices. |
|`--batch-size <1/2/4/8/16/32>` | (Default: 1) Maximum number of inputs per model call. Will be automatically reduced if a specific batch would exceed `--max-batch-tokens`. |
|`--max-batch-tokens <NUM>` | (Default: 8192) A soft limit on the number of tokens allowed in a batch sent to the device. If a batch would exceed this count, the batch size will be reduced down until it fits. A single review which exceeds this limit but fits into the model's context limit will be processed by itself. |
|`--lookahead <NUM>` | (Default: 128) How many inputs the runner considers at once when grouping text by similar lengths. Must be at least the batch size. |
|`--worker-recycle-gib <NUM>` | (Default: 32 or 75% of `--memory-gib`, whichever is lower, `isolated` inference process only) Restarts the embedding worker before its next batch if its reported driver memory reaches this threshold. |

#### Miscellaneous Arguments
|Argument | Purpose |
|---------|---------|
|`--inference-process <auto/isolated/in-process>`| (Default: `auto`, uses `isolated` for `mps` devices, and `in-process` for `cpu` and `cuda` devices) Determines where the model is run. `isolated` workers are eligible to be restarted (for memory leak related problems) |
|`--worker-max-batches <NUM>` | (Default: 2000) Restarts the worker after this many model calls. `0` disables the restart. |
|`--worker-timeout-seconds <NUM>` | (Default: 600) How long the main process waits for the isolated worker to initialize or respond to a batch. |
| `--work-dir <DIR>` | The working directory for processing. (Default: Next to the database in a hidden `.work` directory.) |

## Implementation Details

### Memory Leak
On an `mps` device, it was observed that memory usage was increasing over time
on a long embedding run. After a brief investigation, it didn't seem like there
were any stale references being retained which might be causing this issue.

To work around the problem, the `--worker-recycle-gib` and
`--worker-max-batches` arguments were added to automatically restart the `mps`
worker when the worker starts to use too much memory.

<!-- README review
- The appendix's whole-description path is legacy. The current embed_store.py
  requires packed store pages from stage 05, embeds them into the store-page
  vector cache, and stage 07 pools them. Oversized descriptions are split
  upstream. Stage 05 handles store-description selection and normalization.
  The two sources are independent, so the review branch can remain pending
  while the store branch runs.
- The batch-size list applies to reviews. Store embedding accepts positive
  integer batch sizes up to --lookahead. The token budget counts padded
  tokens, and the oversized-item rule applies to one context-valid page.
  Worker recycling and timeout controls apply to the isolated worker.
-->

<!-- TODO: Remove everything after this point -->
<!--
--------------
> [!IMPORTANT]
> This README was written entirely by AI. It has not been human-edited for readability.

# Embed available page inputs

```sh
06_embedding/.venv/bin/python 06_embedding/embed_reviews.py --db FILE --batch-size 2 --memory-gib 24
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
06_embedding/.venv/bin/python 06_embedding/embed_store.py \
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
Run `./06_embedding/setup.sh --online` to set up this stage.
For a new `.venv`, `uv` selects CPython 3.9.6 and downloads it if needed.
An existing `.venv` is reused. Omit `--online` for offline setup;
`--cache-dir` and `--wheel-dir` can point to prepared package caches.

`--db FILE` is required. `--work-dir DIRECTORY` is optional, regenerable and bound
to the dataset UUID. It never supplies an implicit processing destination.
The protected `datasets/__source` archive is a read-only upstream for the separate
`tools/refresh_source.py` command. Normal stages do not import it automatically.
Use `python3 tools/status.py --db FILE` to inspect committed progress.
-->