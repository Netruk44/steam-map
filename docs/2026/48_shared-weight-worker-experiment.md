
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Shared-weight segmentation worker experiment

**Later tuning:** the [worker/batch search](50_worker-and-batch-tuning.md) extends the worker range through eight and recommends five workers × batch four on a catalogue-wide sample. The two-worker results below remain the earlier control study.

**Profiling follow-up:** [matched one-/two-worker Metal traces](49_multi-worker-metal-trace.md) measure CPU activity and device encoder coverage, including the multi-worker process-attribution limitation.

## Outcome

Two submitting threads, each running a batch of eight reviews, are worth integrating into the main runner. On the matched ordinary sample they reach **19.78 reviews/s**, compared with **17.01** for the already tuned single-worker batch-8 control: **16.2% more throughput / 14.0% less runtime**. Both repeated passes produce exactly the control's raw responses, retry choices and final partitions.

The model is loaded once. Its evaluated parameter arrays occupy **18.17 GiB**, shared by both workers. The matched two-worker comparison peaks at **27.47 GiB of active MLX allocation**, versus **25.15 GiB** for one worker. It does not require two independent model loads or an assumed memory-compression saving.

This is a bounded benchmark on 2026-10-31, not production integration. The main catalogue segmentation process remains paused. No production attempts or selections were changed.

## Matched controls and results

The existing 280-review panel contains **256 uniformly sampled completed reviews**, with **12 long reviews and 12 retry cases kept as separate diagnostics**. Every configuration sees the same sources, model, prompt, candidate boundaries, target-rate selection rule and seeds. Each configuration is warmed, measured twice, and visited in reverse order on the second pass. Loading and warmup are excluded.

All configurations use 1,024-token prefill chunks, asynchronous forward evaluation, grouped snapshot evaluation, and the existing inline gated temperature retries. Actual marked/chat prompt lengths are sorted within 128-review windows. Whole batches are assigned round-robin to workers: at the same per-worker batch width, threaded and serial configurations retain identical batch membership. The primary 256-review group divides evenly; twelve-review diagnostic groups can have an uneven worker tail.

| Workers × batch size | Uniform reviews/s | Long diagnostics/s | Retry diagnostics/s | Peak active MLX GiB |
| --- | ---: | ---: | ---: | ---: |
| 1 × 4, main thread | 15.19 | 2.34 | 3.87 | 22.09 |
| 1 × 8, main thread | 17.01 | 2.37 | 4.60 | 25.15 |
| 1 × 8, background thread | 17.00 | 2.38 | 4.64 | 25.15 |
| 2 × 4 | 18.54 | 2.80 | 4.55 | 24.35 |
| 1 × 16, main thread | 13.62 | 2.18 | 3.25 | 31.25 |
| **2 × 8** | **19.78** | **2.72** | **5.81** | **27.47** |

Rates are total source reviews divided by combined elapsed wall time across both passes, rather than the sum of independent worker rates. Sources needing no model generation still count. The measured path includes normal rendering, inference, retries and selection, but excludes production SQLite commits and the additional independent result replay.

The ordinary two-worker batch-8 passes measure **19.76 and 19.79 reviews/s**; the main-thread batch-8 passes measure **17.12 and 16.90**. Moving a single worker to a background thread has essentially no effect. Two workers at batch size four improve on a single batch of eight at the same maximum of eight concurrent sources. Two workers at batch size eight also substantially outperform one batch of sixteen. Concurrency helps in this implementation; simply increasing batch width does not.

The primary calculation is:

```text
throughput multiplier = 19.7753 / 17.0129 = 1.1624
runtime fraction      = 17.0129 / 19.7753 = 0.8603
runtime saved         = 1 - 0.8603       = 13.97%
```

These rates come from an early completed, ID-ordered portion of the catalogue. The diagnostic groups are deliberately difficult and small. Neither their rates nor the ordinary rate is a full-catalogue runtime guarantee. No new Metal trace was captured; improved elapsed throughput does not establish that every earlier GPU gap disappeared or that hardware occupancy reached 100%.

## Worker isolation

`benchmark_workers.py` evaluates the shared model parameters before launching workers. Each worker gets a private engine adapter and a deep-copied tokenizer. Existing instance-bound generation methods are removed from the shallow engine copy so that a copied method cannot continue referring to the original engine. The underlying evaluated model object is explicitly checked to be shared.

Each worker owns its prompt bank, attention/recurrent caches, grammar states and explicit per-review PRNG keys. A Metal stream is created and used in its owning thread through MLX's thread-local stream API. Setup and JIT warmup are serialized; measured inference is concurrent. Workers synchronize before handing results back, and private state is released at teardown. The coordinating thread handles benchmark files and the read-only production connection. No worker writes SQLite.

The test uses the existing environments and cached weights. No packages, models or system settings were installed or changed.

## Output checks and allocation

Independent replay validates **3,360 decisions and 3,296 model attempts** in the main comparison: source checksums, canonical candidate IDs, exact UTF-8 reconstruction, temperatures, per-review seeds, retry membership and final selection. All tested modes reproduce their own outputs across both passes.

Both the background single-worker batch-8 control and two-worker batch-8 configuration match the main-thread batch-8 control on **all 560 review executions**, including all attempts and final decisions. Two-worker batch-4 matches serial batch-4 exactly too. Changing batch width still changes some partitions relative to batch-8, consistent with earlier accepted batching findings. Agreement is an execution check, not a human quality score.

The shared weight allocation is measured from loaded parameter arrays, rather than inferred from the larger checkpoint files. Active MLX peaks include worker states and temporary tensors but exclude unused allocator-cache buffers and other process/system allocations. Sampled system-wide wired RAM peaks at **31.54 GiB** during the matched two-worker batch-8 trials. Wired measurements are sampled every 0.5 seconds and can miss shorter spikes; they must not be added to MLX allocation or treated as per-process memory. Process RSS is also recorded and does not necessarily include every Metal allocation. No memory-compression benefit is assumed or measured.

A separate persistent-worker check repeats all 280 sources three times with the same two workers and cache banks. Those traversals use one combined ordering rather than the three separately timed cohorts, so their rates are not another ordinary-sample estimate. All three produce identical attempts and decisions. End-of-pass active allocation stays around **20.524 GiB**, varying by **256 KiB** from the first to third pass; the logical retained prompt-bank sizes are unchanged. Peaks remain around **27.3 GiB**, and allocation returns to **18.17 GiB** after worker teardown. This rules out large retained-review-state growth in the bounded check, not a multi-day leak.

The synthetic suite passes **44 tests**, including worker engine isolation, exact batch sharding and wired-memory units. Production counts remain **149,462 attempts and 133,514 selections**, and the frozen semantic recipe is unchanged.

## Production integration still needed

The recommended candidate is **two workers × batch size eight**, retaining one shared evaluated model. Integrating it requires a bounded coordinator/worker queue, one SQLite writer, durable completed-attempt commits, preservation of previously saved attempts, and graceful interruption/draining behavior. Missing or edited sources must continue to follow the existing refresh/resume rules. Worker failures must propagate without losing another worker's already completed work.

Keep a single-worker execution option and record worker count, batch width, prefill settings and implementation identities as execution provenance. This experiment preserves all observed outputs at batch width eight, but it does not establish universal numerical identity across all possible future sources or workloads. A longer bounded endurance check and production interruption/resume tests belong with integration. The benchmark intentionally collects this small panel in CPU memory and is not itself a streaming catalogue runner.

## Evidence and reproduction

- [Standalone throughput, memory and source comparison](../../experiments/2026/pipeline-performance/outputs/throughput-workers-v1/index.html).
- [Matched-trial manifest](../../experiments/2026/pipeline-performance/outputs/throughput-workers-v1/manifest.json) and [summary](../../experiments/2026/pipeline-performance/outputs/throughput-workers-v1/summary.json).
- [Persistent-worker allocation check](../../experiments/2026/pipeline-performance/outputs/throughput-worker-cache-v1/manifest.json).
- [Final validation](../../experiments/2026/pipeline-performance/outputs/throughput-workers-v1/validation.json).

The output directories retain exact implementation copies, source-panel identities, raw attempts and decisions, per-worker timing, MLX allocation peaks, and sampled RSS/system wired memory.

```sh
DATASET_DIR=datasets/2026-mid-refresh/outputs/catalogue-v1
PANEL=13_review-pipeline/outputs/throughput-validation-panel-v1/panel.json

06_review-segmentation/.venv-llm/bin/python -u 13_review-pipeline/benchmark_workers.py \
  --run "$DATASET_DIR" --panel "$PANEL" \
  --output 13_review-pipeline/outputs/my-worker-comparison --repeats 2

06_review-segmentation/.venv-llm/bin/python 13_review-pipeline/summarize_workers.py \
  --benchmark 13_review-pipeline/outputs/my-worker-comparison --panel "$PANEL"

06_review-segmentation/.venv-llm/bin/python -u 13_review-pipeline/check_worker_cache.py \
  --run "$DATASET_DIR" --panel "$PANEL" \
  --output 13_review-pipeline/outputs/my-worker-cache-check --mode dual8 --passes 3
```

Stop competing inference before benchmarking. These commands require access to Metal and new output directories. They do not resume the production run.
