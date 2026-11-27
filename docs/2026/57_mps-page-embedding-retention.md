
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# MPS page embedding retention and worker recycling

Date: 2026-11-05

The first full-catalogue page embedding attempt stopped after **25,771 of 1,453,969 unique inputs**, about 78 minutes into the failing invocation. PyTorch reported **15.99 GiB live MPS allocations + 56.37 GiB other allocations** against the configured **72 GiB limit**, while requesting another 74 MiB in SDPA attention. All 25,771 committed vectors remain intact.

A bounded real-model reproduction confirms substantial driver-memory retention across varying padded lengths/batch shapes, despite cleanup after every forward. A restartable inference process now bounds accumulation without changing the embedding recipe or moving inference to CPU. The coordinator retains the SQLite connection, cached-vector audit and progress; only the inference process is replaced.

## Evidence

The failed run used float32 Qwen3-Embedding-4B, batch size two, a 4,096 padded-token batch budget, 128-input lookahead and the existing 128-token masked-right-padding buckets. The page bank includes valid inputs up to **8,093 tokens**; a 512-token soft packing target does not split oversized individual snippets. Consequently, the full dataset exercises many more inference shapes than the original four-short-page smoke check in [document 55](55_batched-page-embedding.md).

The supplied system histories show increasing wired/compressed memory followed by a large drop. This is consistent with process-retained memory, but those system-wide charts cannot independently assign bytes or phases to the embedding process.

`diagnose_page_memory.py` reads actual production pages/vectors without writing the source database, loads the cached float32 weights, and measures memory after the frozen wrapper's synchronization/cache cleanup. It alternates singleton and two-input calls across actual page-length buckets under a 40 GiB process cap, stopping when post-cleanup driver memory reaches 28 GiB:

| Point | Live tensor memory | Driver memory |
|---|---:|---:|
| Model loaded | 14.98 GiB | 15.99 GiB |
| First short input | 14.98 GiB | 16.00 GiB |
| After 12 short forwards, padded width 128 | 14.98 GiB | 16.01 GiB |
| After 39 forwards, padded widths through 1,792 | 14.98 GiB | 28.29 GiB |

The diagnostic stopped at its memory bound after about 20 seconds of inference. The nearly constant live-tensor footprint and growing driver allocation support backend-retained state associated with the wider shape set, rather than a growing collection of live embedding tensors. This identifies the allocation category and a reproducible trigger; it does not pinpoint the exact retaining object inside Apple's/PyTorch's backend.

PyTorch documents that [driver memory includes MPS/MPSGraph framework allocations](https://docs.pytorch.org/docs/2.8/generated/torch.mps.driver_allocated_memory.html), while [empty_cache releases unoccupied allocator-cache memory](https://docs.pytorch.org/docs/2.8/generated/torch.mps.empty_cache.html). Per-forward cleanup therefore need not eliminate all retained backend state. This extends the earlier [MPS memory investigation](12_mps-embedding-memory.md): 128-token bucketing reduces shape diversity but does not guarantee a bounded footprint across the catalogue's full shape range.

Raw reproduction: [shape-memory.jsonl](../../experiments/2026/pipeline-performance/outputs/embedding-memory-v1/shape-memory.jsonl).

## Runtime change

The MPS CLI now defaults to `--inference-process auto`, which selects a **single spawned inference worker**. CPU/CUDA keep the existing in-process default; `--inference-process isolated` explicitly selects isolation, and `in-process` retains the diagnostic/legacy path. Existing programmatic callers without this new option retain their in-process behavior.

The worker loads the same frozen tokenizer and model revision, float32 weights and explicit device placement. It uses the unchanged page encoder, masked right padding, last-real-token pooling, normalization, disabled KV caching and per-forward cleanup. Only CPU NumPy vectors and small status dictionaries cross the pipe. The worker never opens the production database or writes vectors.

The parent:

- Commits each fully validated vector batch using the existing transaction and checksums. Completed vectors are reused byte-for-byte on resume.
- Samples the worker's live/driver memory after every successful forward. At the soft driver threshold, it stops and joins the old worker **before** loading another copy of the weights. The next batch uses a new process. There is no overlap between model-bearing workers.
- Also recycles after a configurable number of completed forwards, default 2,000. `--worker-max-batches 0` disables this additional count limit.
- Retries an MPS out-of-memory batch **once** in a fresh process. If that also fails, or a different error occurs, it stops with earlier commits preserved. It does not treat process death, timeouts, GPU recovery errors or validation errors as successful inference.
- Verifies runtime provenance and padding policy again at every restart. The existing pinned semantic/runtime identities remain enforced; process settings and implementation hashes are separate execution history.

The default soft threshold is `min(32 GiB, 75% of --memory-gib)`. It can be set with `--worker-recycle-gib`; the first resume command below uses the more conservative **24 GiB threshold tested here**. A soft threshold is inspected after a forward, so an individual forward can exceed it. The existing hard process cap remains in effect and leaves room for transient attention workspaces. Watermarks are not disabled or raised as a workaround.

Worker initialization and each forward have a configurable 600-second timeout (`--worker-timeout-seconds`). Ctrl-C/errors close the worker. Lifecycle changes and failures append to `embedding-worker-events.jsonl`; ordinary batches do not append events. Failure events include input hashes/counts and the child traceback. The throttled `embedding-progress.json` also reports the last successful worker's memory, PID, generation and completed-forward count.

## Real-model validation

`verify_embedding_process.py` used read-only production sources and a **48 GiB hard cap / 24 GiB soft recycle threshold**. It performed **61 real forwards across 11 worker lifetimes**, spanning many length/batch shapes and the actual **8,093-token** maximum input. The longest input was repeated in a fresh worker.

- Ten memory-triggered recycling events completed; no OOM retry was needed in this real test.
- The first recycling boundary reduced per-process driver allocation from **25.60 GiB** to **15.99 GiB** in the freshly loaded worker. Subsequent workers likewise began at the same baseline.
- Maximum measured **post-cleanup** driver memory was **32.15 GiB**. This is a sampled value, not a transient peak or a claim that a 24 GiB soft threshold is a hard bound.
- Across 65 saved-reference/repeat/fixture comparisons, maximum component difference was **1.8012 × 10⁻⁶** and minimum cosine was **0.999999999727591**. Outputs remained finite and normalized.
- The actual coordinator resumed an isolated eight-input fixture seeded with an existing saved vector, crossing three worker lifetimes. The seeded vector's bytes were preserved and all eight outputs matched the source references closely. A cached-only invocation loaded no model worker.
- Production vector count remained **25,771 before and after**. No production embeddings, recipes or frozen assets were changed by validation.

The pipeline suite contains **89 passing tests**, including spawned CPU-only worker tests for count/memory recycling, unchanged IPC vectors, one bounded OOM retry, runtime-change rejection, process death, timeouts, and retention/resume of committed batches after a fatal worker error. Shared progress tests verify fresh terminal JSON on failure/interruption. Python 3.9 compilation checks also passed.

Artifacts: [validation](../../experiments/2026/pipeline-performance/outputs/embedding-memory-v1/recycled/validation.json), [memory samples](../../experiments/2026/pipeline-performance/outputs/embedding-memory-v1/recycled/recycled-memory.jsonl), [worker lifecycle](../../experiments/2026/pipeline-performance/outputs/embedding-memory-v1/recycled/shape-worker-events.jsonl).

This is a bounded correctness/memory-release validation, not a full-catalogue soak or a throughput benchmark. It demonstrates that process recycling releases the measured retained state, including after long inputs; the forthcoming production run will establish long-run behavior and reload overhead.

## Resume

```sh
REPO_DIR=/Users/danielperry/Developer/repos/steam-natural-search
"$REPO_DIR/02_embeddingdataset/.venv/bin/python" -u \
  "$REPO_DIR/13_review-pipeline/embed.py" \
  --run "$REPO_DIR/datasets/2026-mid-refresh/outputs/catalogue-v1" \
  --batch-size 2 --max-batch-tokens 4096 --lookahead 128 \
  --inference-process isolated --worker-recycle-gib 24
```

The coordinator audits and reuses existing vectors once; recycling does not restart that audit or reread the entire cache. Pages, masks, pooling, precision and game-profile weights retain the same policy. An updated execution record distinguishes the guarded run from its predecessor. The full production run was not restarted during this investigation.

Reproduce the bounded checks into a new verification output directory:

```sh
REPO_DIR=/Users/danielperry/Developer/repos/steam-natural-search
"$REPO_DIR/02_embeddingdataset/.venv/bin/python" -u \
  "$REPO_DIR/13_review-pipeline/diagnose_page_memory.py" \
  --run "$REPO_DIR/datasets/2026-mid-refresh/outputs/catalogue-v1"
"$REPO_DIR/02_embeddingdataset/.venv/bin/python" -u \
  "$REPO_DIR/13_review-pipeline/verify_embedding_process.py" \
  --run "$REPO_DIR/datasets/2026-mid-refresh/outputs/catalogue-v1" \
  --output "$REPO_DIR/13_review-pipeline/outputs/embedding-memory-recheck"
```
