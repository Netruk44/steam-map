
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Segmentation batch throughput and retry scheduling

The bounded tests show that batching is useful, especially when similarly sized prompts share a batch. It also changes some segmentation decisions. The user accepted these minor differences around uncertain boundaries on 2026-10-31 in exchange for the runtime improvement. Length-grouped size-8 batching with inline retries is an accepted optimization candidate. The code remains a benchmark adapter pending production integration; the production `segment.py --execution prefix-retry` decoder is unchanged. See the consolidated [optimization report and next investigations](46_segmentation-optimization-report.md).

## Setup and evidence

All comparisons use the same [88 frozen source reviews](../../experiments/2026/pipeline-performance/outputs/throughput-cache-v1/panel.json): 64 uniformly sampled completed reviews, 12 long diagnostics and 12 retry/unresolved diagnostics. The sampled completed population is an early ID-ordered part of the working catalogue. Diagnostic sources remain separate from the primary throughput estimate.

The model, quantization, prompt, examples, candidate boundaries, per-review seeds, temperature-zero default, T=0.7 retries and target-rate selection are unchanged. Benchmarks hold the dataset's writer lock, validate source hashes, and leave attempts/selections read-only. Every produced partition conserves the original source bytes. All progress bars use `smoothing=0`. Matched passes reverse variant order and report warm throughput, excluding model loading and warmup.

- [Source-order comparison](../../experiments/2026/pipeline-performance/outputs/throughput-batches-v1/benchmark/index.html), with batch sizes 1/2/4/8 and immediate/deferred retries.
- [Length-ordered comparison](../../experiments/2026/pipeline-performance/outputs/throughput-batches-v1/ordered/index.html).
- [Separate-prefill comparison](../../experiments/2026/pipeline-performance/outputs/throughput-batches-v1/sequential-prefill/index.html).
- [Independent PRNG validation](../../experiments/2026/pipeline-performance/outputs/throughput-batches-v1/rng-validation.json).
- [Two-review numerical diagnostic](../../experiments/2026/pipeline-performance/outputs/throughput-batches-v1/numerics.json).

The HTML reports contain expandable source sections for changed partitions, with no annotation forms or external dependencies. Raw trials, manifests, summaries and implementation snapshots are retained beside each report.

## Throughput

Rates below combine both matched passes using total source reviews divided by total elapsed time. Long/retry rows do not contribute to the uniform estimate.

| Execution / scheduling | Uniform reviews/s | Long diagnostics/s | Retry diagnostics/s |
| --- | ---: | ---: | ---: |
| Cached single-review control, source-order experiment | 7.04 | 1.14 | 2.49 |
| Batch 1, inline retries | 7.06 | 1.15 | 2.47 |
| Batch 2, source order, inline | 7.95 | 1.63 | 3.51 |
| Batch 4, source order, inline | 8.71 | 1.72 | 4.04 |
| Batch 8, source order, inline | 8.23 | 1.73 | 4.30 |
| Batch 4, source order, deferred | 8.54 | 1.72 | 2.74 |
| Batch 8, source order, deferred | 8.05 | 1.72 | 2.73 |
| Cached control, length-order experiment | 6.99 | 1.15 | 2.48 |
| Batch 2, length ordered, inline | 9.78 | 1.90 | 3.60 |
| Batch 4, length ordered, inline | 11.80 | 2.04 | 4.44 |
| **Batch 8, length ordered, inline** | **12.57** | **2.05** | **5.09** |
| Cached control, separate-prefill experiment | 7.10 | 1.16 | 2.45 |
| Batch 4 decoding, separate per-review prefill, length ordered | 9.36 | 1.50 | 4.20 |
| Batch 8 decoding, separate per-review prefill, length ordered | 10.80 | 1.50 | 4.84 |

Length ordering sorts by the actual marked/chat prompt's token count within each bounded panel group (64 or 12 reviews), with ID ties. The current experiment uses a finite lookahead, not a global sort of millions of reviews. The longest padded prompt controls a batch's prefill work, so mixing very different lengths wastes computation. Sorting keeps that waste smaller. Batch size 8 is about **1.80×** its matched 6.99-review/s cached control; throughput in a live corpus will depend on source lengths and retry frequency.

## Retries

Different per-review temperatures are supported. Each job holds its own grammar, temperature and PRNG key. Explicit keys reproduce MLX's existing implicit stream by retaining split key 0 and using split key 1 for the draw. Greedy and forced-token steps do not consume random draws. A CPU-only check reproduced four independent implicit streams across 48 steps each, with interleaved/reversed job order and skipped draws.

Two schedules were tested:

1. **Inline:** generate a greedy review batch, collect its flagged reviews, then run both agreed retries in bounded job batches. Prepared review prompts remain available in a bounded cache.
2. **Deferred:** finish the bounded group's greedy pass, then batch the pending retry jobs. Review prompts evicted from the bounded cache are recomputed from the shared prefix.

Deferring to the end was slower in this sample, particularly for retry diagnostics. Per-review sampling support removes the need to defer solely because of different temperatures. A future compromise could collect a bounded queue of flagged reviews while retaining only their prepared prompt states. That policy has not been benchmarked here. A whole-catalogue deferred pass would additionally require durable pending-retry state and packing guards until retries finish; the benchmark does not silently enable that production workflow.

## Output reproducibility and numerical differences

Batch size 1 matches the cached decoder exactly. Larger batches produce different floating-point results and some different partitions, even at temperature zero. Each tested configuration repeated its own outputs exactly in both matched passes.

For the **length-ordered batch-8** uniform panel, 59/64 greedy partitions and 57/64 final decisions match the cached control. Both controls and this batch configuration leave one uniform review unresolved. These counts describe agreement, not semantic correctness.

Preparing each review prompt with the original single-review arithmetic and batching only decoding improves agreement: batch 4 matches 61/64 final uniform partitions at 9.36 reviews/s; batch 8 matches 59/64 at 10.80 reviews/s. Its matched control is 7.10 reviews/s. The remaining differences show that separate prefill alone does not restore single-review output identity. All reported configurations reproduce their own raw outputs and decisions exactly across both passes, including every long/retry diagnostic.

A two-review diagnostic teacher-forced identical token histories while independently changing prompt prefill and decoding between single-review and batch execution. All 512 cached prefix tokens' attention keys/values remained exact, and per-review cache offsets agreed. Allowed-logit differences reached roughly 0.5–0.8; changed choices in this probe occurred at zero or 0.125 top-score margins in the control. Separate prefill reduced some changes. This supports a numerical explanation for these cases; it is a bounded diagnostic, not a proof of correctness of every padded input.

Representative ordinary changes include splitting the short Eternal Journey review between its playtime explanation and its game opinion, splitting the short Hellish Quart review between its verdict and its volume-slider complaint, and moving one DIRT 5 boundary within a controller complaint/request. The reports show the exact source sections. They offer concrete examples for chat discussion rather than treating the cached partition as a human-labelled reference.

**Accepted trade-off:** exact agreement with the single-review decoder is no longer a rollout requirement for this batching direction. Continue recording execution parameters and numerical differences. Exact source-byte conservation, valid unique candidate IDs, per-review random streams and the agreed retry-selection policy remain required.

## Memory and processing state

The size-8 adapter retains one common prefix and at most eight prepared prompt snapshots, never completed generated states. Native MLX-LM cache merging, padding, extraction and filtering handle both attention and recurrent layers.

Three full-panel size-8/deferred traversals ended with exactly **21,140,797,714 live MLX bytes** each, retaining 729,190,400 logical prompt-cache bytes and reproducing every result of the first traversal. That is zero growth across these passes. Logical snapshot bytes can differ from live allocation because array views may retain larger buffers. A bounded check does not establish multi-day leak freedom.

No production attempts or selections were written. The original single-review worker remains stopped. No environment, package, checkpoint, embedding template or primary dataset membership was changed.

All **32 synthetic pipeline tests pass**, including retry scheduling and independent PRNG bookkeeping. Source/attempt/selection counts are unchanged across all three GPU benchmark suites. The existing source recipe still matches a `segment.py --execution prefix-retry` resume; production batch activation has not been added as part of this comparison.

## Reproduce

Use the existing segmentation environment and cached checkpoint, with Metal available and other GPU inference stopped:

```sh
DATASET_DIR=datasets/2026-mid-refresh/outputs/catalogue-v1
PANEL=13_review-pipeline/outputs/throughput-cache-v1/panel.json
OUTPUT=13_review-pipeline/outputs/my-batch-benchmark

06_review-segmentation/.venv-llm/bin/python -u 13_review-pipeline/benchmark_batches.py \
  --run "$DATASET_DIR" --panel "$PANEL" --output "$OUTPUT" \
  --batch-sizes 2 4 8 --schedules inline deferred --repeats 2 --soak-passes 3

06_review-segmentation/.venv-llm/bin/python 13_review-pipeline/summarize_batches.py \
  --benchmark "$OUTPUT" --panel "$PANEL"
```

Use a different new output directory for `--order length --schedules inline`. To isolate decode batching, also pass `--prefill sequential`. The fixed semantic recipe is not repinned by these tools. Production segmentation continues to use the existing `segment.py --execution prefix-retry` command; this experiment adds no automatic production batch switch.
