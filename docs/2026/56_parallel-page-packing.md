
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Parallel page packing

Date: 2026-11-04

Eight CPU game workers with 128-text tokenizer batches reduced the matched confirmation-panel packing time from a median **11.75 seconds to 3.96 seconds (2.97×)**. All modes produced exactly identical page rows and game summaries, including token counts, source membership, source offsets, page numbering, bodies and rendered-input hashes. No embedding weights or GPU work are involved.

The subsequent production run showed a larger improvement: user-observed progress increased from approximately **49 to 471 games/second**, or **9.61×**, and the resumed packing run completed in approximately **five minutes**. See the production observation below for scope.

Before production resumed, its **10,103 completed games / 239,266 pages / 2,438,498 snippets** were unchanged by the optimization tests; benchmark sources were opened read-only, and writes went to isolated fixture databases. The resume command was:

```sh
REPO_DIR=/Users/danielperry/Developer/repos/steam-natural-search
"$REPO_DIR/02_embeddingdataset/.venv/bin/python" -u \
  "$REPO_DIR/13_review-pipeline/pack.py" \
  --run "$REPO_DIR/datasets/2026-mid-refresh/outputs/catalogue-v1" \
  --workers 8 --token-batch-size 128
```

This preserves the existing seed-zero shuffle and 512-token target. Already packed games are skipped. Worker and tokenizer batch settings are execution choices, independent of the pinned recipe, and can change on resume.

## What changed

- Tokenize bounded batches of snippets without special tokens, then batches of complete rendered pages with special tokens. Padding and truncation remain disabled. `--token-batch-size 1` retains individual tokenizer calls; the default is 128 texts.
- Prepare games in a pool of 1–8 threads. Each thread owns a private cloned tokenizer and lock. Each task opens its own read-only SQLite connection and closes it after reading one game's selected source texts/spans. Only the coordinator writes to SQLite. No model weights are copied or loaded.
- Keep at most `workers` submitted tasks. The coordinator validates and commits each complete game, then submits replacement work. Preparation/commit failures and interrupts stop further commits and drain running CPU tasks. Earlier committed games are retained; unfinished games are retried on resume.
- Replace per-page insert calls with `executemany` inside the existing per-game transaction. Durability remains WAL plus `synchronous=FULL`; a game summary and all of its pages commit together.
- Record worker/batch settings and implementation hashes in `packing_execution_history`, surfaced by `status.py`. `packing_execution_totals` records work counts and summed component durations for the last successful invocation. Overlapping worker durations must not be interpreted as stage wall time.

The frozen tokenizer, source offsets, shuffle algorithm, separator, source-token page budget and hard 8,192-token input check are unchanged. Oversized individual snippets remain intact; context violations still block packing. Unresolved reviews retain their valid selected source partitions.

## Measurements

The initial screen used 148 games / 18,104 reviews and two passes. Four and eight workers both took about 1.95 seconds, versus 3.88 seconds for the original. Because that small panel did not separate four/eight workers, a larger confirmation used **642 games / 53,581 reviews / 135,450 snippets / 12,348 pages**, with three passes per mode.

Confirmation membership combines 64 uniformly selected games from each of six review-count groups (1–9, 10–24, 25–49, 50–99, 100–199, 200+), 256 uniformly selected catalogue games, and the four largest games, deduplicated. Seed: 20261104. Selection reads raw review counts; extraction includes only primary, nonquarantined review versions. This is a mixed size panel, not a uniformly sampled estimate of catalogue throughput.

| Configuration | Median seconds | Range, seconds | Speedup vs original | Maximum process RSS |
|---|---:|---:|---:|---:|
| Original scalar packer | 11.75 | 11.50–12.25 | 1.00× | 0.44 GiB |
| Batched tokenizer, 1 worker | 10.32 | 10.26–10.55 | 1.14× | 0.45 GiB |
| Batched tokenizer, 2 workers | 7.74 | 7.37–7.87 | 1.52× | 0.51 GiB |
| Batched tokenizer, 4 workers | 4.88 | 4.87–4.88 | 2.41× | 0.63 GiB |
| Batched tokenizer, 8 workers | 3.96 | 3.91–4.02 | 2.97× | 0.85 GiB |

Every mode runs in a fresh Python process and isolated database with WAL/FULL durability, using the same cached frozen tokenizer. Timing includes the game-list query, private tokenizer cloning, worker startup, source reads, preparation, validation and per-game commits. It excludes process/import startup, initial tokenizer loading and the production entry point's corpus-wide precondition/signature checks. Tokenizer warmup precedes each measurement; execution order is reversed for the second pass. File caches are not flushed.

RSS is the process high-water mark, including CPU library/tokenizer initialization. It is neither GPU memory nor a full-catalogue memory-peak guarantee. Eight workers were faster than four on the larger panel; counts above eight and other tokenizer batch sizes were not investigated. Game-size mix, database size, cache state and startup work can change the production speedup relative to this panel.

Artifacts: [screening results](../../experiments/2026/pipeline-performance/outputs/packing-optimization-v1/results.json), [confirmation results](../../experiments/2026/pipeline-performance/outputs/packing-optimization-v1/confirmation/results.json), [frozen membership](../../experiments/2026/pipeline-performance/outputs/packing-optimization-v1/confirmation/membership.json), [equivalence verification](../../experiments/2026/pipeline-performance/outputs/packing-optimization-v1/confirmation/verification.json).

## Production observation

After resuming `datasets/2026-mid-refresh/outputs/catalogue-v1`, the user reported:

| Observation | Value |
|---|---:|
| Original packing progress rate | Approximately 49 games/s |
| Optimized packing progress rate | Approximately 471 games/s |
| Observed rate ratio | `471 / 49 = 9.61×` (about 10×) |
| Resumed run completion time | Approximately 5 minutes |

The progress bar advances once per game, so these rates describe games rather than reviews, snippets or pages. The five-minute duration applies to the resumed run, which reused already packed games; it is not a measured clean-start duration for the complete catalogue.

These are user-reported production observations, separate from the controlled matched-panel measurements above. The before/after progress rates cover different portions of the catalogue and do not isolate individual optimization contributions. They establish the practical improvement for this run without implying that all datasets will achieve the same ratio. The earlier illustrative estimate of approximately 20 minutes from the bounded panel was conservative relative to the reported five-minute completion.

## Correctness and resume checks

The pipeline suite now contains **75 passing tests**. New cases cover scalar/batched/parallel equivalence on Unicode and repeated sources, distinct worker tokenizer/lock state, chunk boundaries and special-token policy, committed-game retention across interruption and changed execution settings, worker validation failures, context limits, and rollback after an injected mid-game SQLite insert failure.

Real-source comparisons hash every column of all sorted `pages` and `packed_games` rows. All 25 runs across the screen/confirmation agree within their matched panel. Separately, the actual `pack.run` entry point resumed an isolated 148-game dataset with 147 games already packed, regenerated the omitted largest game with eight workers, and recovered the exact original page/membership hash. A cached-only rerun with different settings preserved it again. [Entry-point validation](../../experiments/2026/pipeline-performance/outputs/packing-optimization-v1/entrypoint-resume/verification.json).

During the isolated optimization tests, no dependencies were installed, frozen assets changed, production games repacked, or embeddings generated. The subsequent production resume completed packing as reported above. The original packer is retained with the experiment's implementation snapshots. Reproduce into a new output directory after saving that original file:

```sh
REPO_DIR=/Users/danielperry/Developer/repos/steam-natural-search
RESULT_DIR="$REPO_DIR/13_review-pipeline/outputs/packing-optimization-recheck"
mkdir -p "$RESULT_DIR/implementation"
cp "$REPO_DIR/13_review-pipeline/outputs/packing-optimization-v1/implementation/pack-original.py" \
  "$RESULT_DIR/implementation/pack-original.py"
"$REPO_DIR/02_embeddingdataset/.venv/bin/python" -u \
  "$REPO_DIR/13_review-pipeline/benchmark_packing.py" \
  --source-run "$REPO_DIR/datasets/2026-mid-refresh/outputs/catalogue-v1" \
  --output "$RESULT_DIR" --prepare --per-group 64 --uniform-games 256 --repeats 3
```

The copied panel and its persisted segmentations fix exact membership for all modes in that invocation. A future preparation against a changed source dataset defines a new panel.
