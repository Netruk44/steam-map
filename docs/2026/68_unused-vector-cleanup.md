
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Automatic cleanup of unused page embeddings

Date: 2026-11-11

A read-only measurement of the mid-refresh catalogue found **646,512 unreferenced vectors**, containing **6,620,282,880 bytes / 6.17 GiB** of vector payload. Referenced vectors occupied 9.84 GiB. At that snapshot, 38.5% of cached embedding payload was unreferenced; packing was complete and embedding was running. Sizes exclude SQLite row/index/fragmentation overhead.

## Behavior

Normal `pack.py` now cleans unused vectors after successful packing, including an unchanged/no-work invocation. It preserves all cached vectors while preparing/committing pages, allowing identical rendered inputs to become referenced again before cleanup. Packing exceptions/interruption skip cleanup. `--keep-unused-vectors` disables automatic cleanup for a particular invocation.

A standalone model-free command is available:

```sh
02_embeddingdataset/.venv/bin/python -u 13_review-pipeline/prune_vectors.py \
  --run datasets/2026-mid-refresh/outputs/catalogue-v1
```

This removes vectors with **no current page reference**. It does not require embedding, segmentation, source import or all games to be complete. Raw sources, attempts/history, sanitized source versions, quarantine evidence, current pages and pooled profiles are untouched. Content-addressed vectors shared by multiple pages/games remain as long as any current page references them.

Candidate keys are found through the vector key index and page reference index before inspecting BLOB lengths. Python receives keys and byte counts, not embedding arrays. Candidate reads finish before a write transaction begins. Each transaction rechecks page references under `BEGIN IMMEDIATE`, deletes at most 500 candidates, records counts and commits; the standalone command supports another positive `--batch-size`. Therefore another process can reference a selected vector before cleanup's transaction, and that vector is preserved. Short batched transactions allow other stages to continue between batches.

There is a separate cleanup lock to prevent duplicate cleanup invocations. This does not take the embedding lock or load GPU weights. Concurrent embedding can insert a now-unreferenced in-flight result after cleanup has passed its key; a later cleanup handles it. Source edits/segmentation changes during or after cleanup can also create more unused vectors. This is bounded cleanup against available current data, not a promise that zero unused vectors remain under concurrent mutations.

Cleanup is deliberately based on current references, not speculation about future pages. A vector removed today that becomes useful after a future import or quarantine reversal must be regenerated. Use `--keep-unused-vectors` when retaining such potential reuse is preferable.

## Progress and disk storage

`tqdm(smoothing=0)` reports removed vectors. Durable `vector_cleanup_counts` and `status.py` expose deleted vector count, deleted payload bytes and committed batch count for the last invocation. `vector_cleanup-progress.json` uses the shared 60-second JSON throttle and always writes final completion/error/interruption status. Interrupted cleanup retains committed batches and can be rerun idempotently; failed transactions roll back the entire batch.

Deletion makes SQLite space available for later pages/vectors. **It does not compact the database file or run `VACUUM`.** Payload byte counts exclude structural overhead and do not claim an exact reduction in allocated disk space. WAL files can temporarily grow during deletion, particularly with concurrent readers.

## Validation and rollout

Six synthetic integration tests cover referenced/shared-input preservation, a reference inserted by another connection after candidate selection, interruption after a committed batch, rollback after a mid-batch injected failure, normal no-work packing without tokenizer loading, explicit cache retention, and no cleanup after failed packing. The existing repacking test now checks that still-referenced old vectors are reused byte-for-byte and unreferenced old vectors disappear. The map environment passed **147 discovered tests: 111 passed and 36 regex-dependent tests skipped**. The eight approved-input integration tests also passed in the embedding environment after this change; the unchanged Unicode audit/sanitizer suites passed in the preceding policy work.

No production vectors were deleted while developing or testing this feature. The currently running embedding process was left uninterrupted. The standalone command can clean the existing cache, and subsequent normal packing invocations clean automatically.
