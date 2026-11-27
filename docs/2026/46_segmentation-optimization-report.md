
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Segmentation optimization report

**Subsequent worker experiment:** [two threads sharing one evaluated model](48_shared-weight-worker-experiment.md) improve the tuned batch-8 path by a further 16.2% in the bounded comparison, with unchanged observed outputs. Production integration remains separate.

**Follow-up completed:** [continuous batching, prefill tuning and Metal profiling](47_continuous-batching-and-prefill-findings.md). On the larger matched panel, continuous scheduling ties an equally tuned static batch-8 path; the simpler static path with 1,024-token prefill and asynchronous dispatch is the next production candidate. The investigations below are the hypotheses that motivated those tests, not additional established gains.

## Accepted direction

On 2026-10-31, the user accepted the minor segmentation differences observed with length-grouped batching, including changes near tied or uncertain decisions, in exchange for nearly halving runtime compared with cached single-review generation. Exact single-review/batch parity is not a further approval gate. Preserve raw text, source-byte coverage, valid candidate boundaries, independent review seeds, the existing temperature/retry policy and execution provenance.

This accepts the tested execution direction. It is not a finding that a changed partition is semantically better or worse. Checkpoint/model/prompt identities remain unchanged. Production integration is separate from the completed bounded benchmarks; the full-catalogue worker has not been restarted by these tools.

## Measured improvements

| Execution | Uniform reviews/s | Evidence |
| --- | ---: | --- |
| Original sequential decoder | 3.90 | [Prefix-cache trials](../../experiments/2026/pipeline-performance/outputs/throughput-cache-v1/benchmark/manifest.json) |
| Shared prefix and immediate retry-prompt cache | 7.14 | Same source panel; exact outputs in cache comparison |
| Length-grouped batches of 8, inline retries | 12.57 | [Batch trials](../../experiments/2026/pipeline-performance/outputs/throughput-batches-v1/ordered/manifest.json); matched cached control 6.99 |

The final batching comparison is **12.57 / 6.99 ≈ 1.80×** the throughput, or **6.99 / 12.57 ≈ 55.6%** of the runtime (about 44.4% saved). The original-to-final bounded rates imply roughly 3.2× throughput overall, measured in separate suites with the same frozen source panel. These are warm, bounded measurements from completed sources, with long/retry diagnostics kept separate from the 64-review uniform sample. They are not a full-catalogue runtime guarantee.

The batch-8 comparison retained 57/64 final ordinary partitions exactly; changed cases and repeated-run behavior are documented in [the batching findings](45_segmentation-batch-throughput.md). The cache-only optimization matched its control exactly. The tested batching configurations reproduced their own outputs exactly across repeated passes.

The user reports GPU utilization increasing from roughly 80% to 85%, and CPU utilization from roughly 2% to 10%. These are user-observed system metrics, not counters captured by the benchmark. Utilization percentages do not directly measure remaining throughput potential: they do not distinguish memory traffic, compute throughput, useful token work, padding, host waits, or uneven work across CPU cores. A GPU can be busy processing padding or using a kernel limited by a resource other than arithmetic. Low aggregate CPU usage can also conceal a busy Python/scheduling thread.

## New evidence: decoder batch fill

A [read-only audit](../../experiments/2026/pipeline-performance/outputs/throughput-batches-v1/decoder-slot-audit.json) reconstructs active decoder slots from the first length-ordered size-8 uniform trial. It uses actual generated-token lengths, including both temperature retries when triggered.

| Phase | Model jobs | Nonempty batches | Mean jobs at start | Used token slots / possible size-8 slots | Fill |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greedy | 53 | 7 | 7.57 | 496 / 720 | 68.9% |
| Retries | 6 | 3 | 2.00 | 98 / 520 | 18.8% |

The other 11 ordinary reviews had no candidate boundaries and required no model generation. Greedy batches usually start nearly full, then shrink as short outputs finish. Retry batches start small. Even relative to their initial sizes, fill falls to 70.9% for greedy and 75.4% for retries as jobs finish at different times.

These are **token-slot accounting figures**, not hardware occupancy, wall-time weights or predicted speedups. They exclude prompt processing. Replacing a smaller matrix operation with a larger one also has a cost, so recovering every hypothetical slot would not automatically yield the reciprocal of these percentages as a speedup. The evidence nevertheless identifies a scheduling opportunity that aggregate CPU/GPU utilization cannot show.

The `audit_batch_slots.py` tool reproduces these counts without weights or GPU access. Three unit tests cover uneven output lengths, no-model sources and inline/deferred retry accounting. The full synthetic pipeline suite passes 35 tests.

## Prioritized investigations

### 1. Refill decoder slots as reviews finish

The current adapter finishes a fixed review batch before starting another. Test continuous batching: retain the live per-review cache and grammar states, retire completed reviews, and insert prepared jobs into freed slots. Keep input preparation length-grouped with a bounded lookahead rather than globally sorting millions of sources. MLX-LM's installed batch generator supplies cache merge/filter/extend and separate prefill/completion capacities; our boundary constraints and per-job sampling need to remain attached to the correct source throughout those transitions.

Measure average active decoder jobs, prefill padding, reviews/s and source coverage. Compare the same sources at fixed maximum concurrency 8 and 16. Preserve immediate durable attempts and safe interruption/resume when integrating into the full pipeline; a benchmark that returns a whole batch at once does not yet establish those production properties.

### 2. Keep a small pending-retry queue with its prompt states

The tested whole-panel deferred pass was slower because prompt cache entries were evicted and recomputed. Instead, retain prepared states only for flagged reviews and collect retry jobs across a few greedy batches, flushing when the queue fills or reaches a bounded age/size. Greedy and retry jobs can have separate temperatures and independent keys while sharing GPU batches.

Bound both pending jobs and retained states. This should improve the observed two-job retry batches without paying the full deferred-pass prompt cost. It is an untested design, not a measured gain. A separate whole-catalogue retry pass remains possible but would need durable pending status and an explicit dependency before packing.

### 3. Test larger batches with a total token budget

Try 16, then potentially 32, while bounding total prefill tokens and keeping long reviews in smaller batches. Tune prefill concurrency separately from decode concurrency: increasing both together can turn padding/activation work into the limiting factor. The current benchmark supports up to 16; 32 requires extending its bounded adapter and validation.

The machine has 96 GB of unified memory shared by CPU and GPU. Use that capacity for useful concurrent work and bounded caches; do not move inference to CPU as a response to an assumed separate GPU-memory pool. Evaluate actual live allocation, sustained rates and long-run stability.

### 4. Overlap CPU preparation with GPU work; reduce forced waits

Profile and then test a bounded preparation queue for candidate positions, prompt rendering, tokenization and reusable grammar masks. Start GPU work early enough for those host tasks to overlap it. MLX offers [asynchronous evaluation](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.async_eval.html); the current adapter largely builds work and then waits on an explicit evaluation each decode step.

The current code also materializes prepared snapshots separately for every review. Test collecting those snapshots and evaluating them together, and inspect whether snapshot extraction/copying itself is costly. Avoid assuming unused aggregate CPU cores imply a Python loop can scale linearly across them.

### 5. Measure allocator cleanup and cache-copy costs

The adapter clears the MLX allocator cache on the first decode step and again at the end of every batch, in addition to prompt-processing cleanup. Benchmark less frequent cleanup and allocator-cache limits while preserving bounded references to live model states. This may reduce allocation/dispatch overhead, but must be checked over substantially more than a few traversals. Do not confuse live tensor retention with the reusable allocator cache.

### 6. Optimize measured Python/graph overhead

If profiling makes them material, cache exact grammar transition/allowed-token tables using `(candidate_count, grammar_state)` keys, and test [compilation](https://ml-explore.github.io/mlx/build/html/usage/compile.html) of stable sampling/masking operations. Preserve token ordering and finite-logit checks. Variable batch sizes and grammar shapes can create many compiled variants; compilation overhead must be included when judging the result. The earlier standalone grammar replay was only about 1–2 ms per model call, so this is lower priority than the measured batch-fill opportunity.

## Measurement plan

Use short phase-level CPU profiles and an MLX [Metal capture](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.metal.start_capture.html) to distinguish host gaps, repeated allocation, small dispatches and expensive model kernels. Record prompt-cache lookup/copy, prefill, snapshot extraction, grammar preparation, decoding, cache filtering and cleanup separately. GPU evaluation is asynchronous, so a blocking call's wall time may include previously queued work; a CPU profile alone must not be labelled GPU kernel time.

Run throughput measurements without intrusive tracing after identifying candidate changes. Keep a current length-grouped batch-8 control, matched source membership, ordinary/long/retry groups, reversed repeat order and sustained allocation checks. Report reviews/s, useful versus padded prompt tokens, active decoder slots, retry batch fill, changed partitions, validity failures and interruption behavior. Continue recording numerical changes; bitwise agreement with the original single-review decoder is no longer required for accepted batching optimizations.

For the next bounded experiment, prioritize **continuous decoder refill plus a retained-state retry queue**, with **size 16** as a simpler comparison. This targets observed unused decoder slots rather than attempting to maximize a system utilization percentage.
