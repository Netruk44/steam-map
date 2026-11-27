
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Length-grouped production page embedding

2026-11-03. Implements batching, amortized per-forward cleanup, and reduced CPU/storage overhead ahead of catalogue segmentation completion. **No uncontended throughput benchmark has been run.** The live segmentation workload remained running during the small correctness smoke check.

## Production changes

`13_review-pipeline/embed.py` now accepts:

| Option | Default | Behavior |
|---|---:|---|
| `--batch-size` | 1 | Maximum unique page inputs per forward; supports 1/2/4/8/16/32 |
| `--max-batch-tokens` | 8192 | Soft budget for batch size × padded sequence length |
| `--lookahead` | 128 | Number of pending unique inputs sorted by stored full-input token count |

One GPU submitter processes length-grouped batches. Indexed keyset queries stream unique missing document hashes into bounded windows; existing vectors are excluded in SQL. Identical rendered inputs are still embedded only once, while all page occurrences remain available for source-token-weighted pooling.

Long inputs reduce the batch size automatically. A single page above the soft batch budget runs alone if it fits the frozen model context; the budget does not authorize splitting or truncation. MPS still rounds physical sequence length to a masked 128-token bucket, capped at the frozen 8,192-token context. A non-divisible context limit is also capped correctly. CPU/CUDA retain their existing padding side and do not use the MPS padding multiple.

The new `page_embedding.py` execution adapter calls the tokenizer **once per batch**, using stored input lengths to select padding. Before forwarding, it verifies fresh attention-mask token counts against every packed input count and checks the resulting tensor shape. Truncation is explicitly disabled. The tokenizer's original padding side is restored even on errors.

The adapter calls the **frozen wrapper's existing forward helper**, retaining inference mode, `use_cache=False`, last-real-token pooling, normalization and compact CPU tensor outputs. MPS input tensors are released before the frozen synchronized allocator/garbage-collection cleanup. Cleanup remains once per forward, so batching amortizes it across multiple pages. Cleanup is not disabled or made less frequent per forward.

Float32 weights are loaded explicitly and checked. CPU tensors become NumPy arrays directly; the old vector-to-Python-list-to-NumPy round trip is removed. The complete matrix is checked for row membership, dimensions, finite values and nonzero finite norms before any vector in that batch is written.

Each completed batch is one transaction, including initial dimension metadata and all vector inserts/checksums. An interrupted inference or write does not partially commit the batch; earlier completed batches remain durable. Resume may regenerate an uncommitted batch. Existing used vectors receive a streaming checksum/dimension audit; unreferenced vectors remain cached for future reuse. A fully cached invocation performs this audit without model/device initialization.

## Recipe and resume behavior

The model revision, tokenizer, template, page membership, source weights, pooling, normalization and float32 precision remain the frozen recipe. **No frozen assets or wrapper files were edited.** Batch size, lookahead and padded-token budget can change on resume. `embedding_execution_history` records those settings, dtype and adapter/runner hashes; `status.py` now exposes the last embedding execution alongside segmentation/resolution history. The existing embedding runtime/device/recipe pins remain enforced.

Progress uses `tqdm(smoothing=0)`, advances only after a batch commits, and records actual batch size and padded-token count in the small embedding progress file. There is still only one writing stage allowed per working dataset. The live catalogue cannot be embedded while its segmentation writer holds that dataset lock; tests use separate fixture databases.

After segmentation and packing have completed, a conservative initial invocation is:

```sh
REPO_DIR=/Users/danielperry/Developer/repos/steam-natural-search
"$REPO_DIR/02_embeddingdataset/.venv/bin/python" -u \
  "$REPO_DIR/13_review-pipeline/embed.py" \
  --run "$REPO_DIR/datasets/2026-mid-refresh/outputs/catalogue-v1" \
  --batch-size 2 --max-batch-tokens 4096 --lookahead 128
```

This is a conservative starting configuration, **not a measured optimum**. Defaults remain batch one for compatibility. Choose the final settings after a matched throughput and memory-stability test with segmentation stopped/completed. The first benchmark should keep float32 and existing safeguards, then vary batch size and budget. Reduced precision and less frequent allocator cleanup remain separate future experiments.

## Verification

**69 pipeline tests pass.** New coverage includes exact deduplication, multiple bounded lookahead windows, sorted batches and token budgets, long-page singleton handling, changed batch size on resume, interruption during inference, invalid output matrices, a mid-insert SQL failure with atomic dimension rollback, cache checksum rejection, context checks, single tokenization, stale stored token counts, padding-side restoration, failed-forward cleanup and capped non-divisible padding.

`verify_embedding_batches.py` performed a deliberately small MPS correctness check:

- Four unique synthetic documents, five page occurrences including a duplicate. Actual full-input lengths: **8, 23, 40 and 22 tokens**.
- Batch sizes one/two, at most **256 padded tokens per forward**, and a **24 GiB per-process MPS allocation cap**.
- The actual cached Qwen3-Embedding-4B float32 weights were loaded once. The test reused that loaded model when exercising the production runner, avoiding a second model allocation.
- Four singleton adapter outputs match the frozen wrapper **exactly**.
- The resumed batch run preserves a preloaded reference vector byte-for-byte. Maximum component difference for all saved vectors versus reference: **2.5332×10⁻⁷**; minimum float64-renormalized cosine: **0.999999999995**.
- Six new adapter forwards use six tokenizer calls and zero extra per-input `encode` calls. A stale packed-token-count check rejects input before forwarding; cached-only resume loads no model.
- The source segmentation status is **running both before and after**. No production pipeline rows or frozen assets were changed.

See [smoke validation](../../experiments/2026/pipeline-performance/outputs/embedding-batch-smoke-v1/validation.json). The recorded post-cleanup allocation is approximately 16.0 GiB of MPS driver memory for this test process; it is not a system-wide or long-run peak measurement. Timings printed by progress bars are affected by concurrent segmentation and are **not performance results**. This short test does not establish sustained memory behavior across the full page-length distribution.

Reproduce the same small correctness check with a fresh output directory:

```sh
02_embeddingdataset/.venv/bin/python -u 13_review-pipeline/verify_embedding_batches.py \
  --source-run datasets/2026-mid-refresh/outputs/catalogue-v1 \
  --output 13_review-pipeline/outputs/my-embedding-batch-smoke
```

The command reads the source dataset only to obtain frozen assets and stage status. Synthetic pages, vectors and execution records live in its new output directory. Existing environments and cached checkpoints are used; no dependencies or models were installed/downloaded.
