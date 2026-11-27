
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Worker count and batch size tuning

## Recommendation

Use **five workers with a batch size of four per worker** as the next production integration candidate for the current local segmentation model. Five and seven workers have effectively tied performance on the catalogue-wide sample; five uses fewer workers and less peak allocation. Six and eight workers do not improve on five.

The final matched five-worker comparison averages **23.54 reviews/s**, versus **19.05 reviews/s** for the two-worker batch-8 control. This is about **23.6% more throughput / 19.1% less runtime**. Five workers share one evaluated model. Peak active MLX allocation is **26.3 GiB including the persistent-worker check**, rather than five copies of the weights.

This is the best practical configuration within the search performed, not a universal hardware optimum. It applies to the frozen Qwen3.6-35B-A3B 4-bit model, prompts, grammar, retry policy, MLX implementation and bounded ordering used here. The production runner remains paused and unchanged; these adapters are not yet integrated into its durable processing path.

## Search design

The study used three disjoint source panels:

1. **Screen:** the existing 256 uniformly sampled completed reviews. All combinations of **1/2/3/4 workers × batch sizes 1/2/4/8/16** were measured. The initial controls were followed by a fixed shuffled configuration order. These twenty cells are a single-pass screen.
2. **Held-out completed-review validation:** **512 ordinary reviews plus separate groups of 12 long and 12 retry diagnostics**, excluding the original panel. Six competitive/control configurations were measured twice, reversing order on the second pass. Stress cases did not contribute to ordinary-profile throughput.
3. **Catalogue-wide confirmation:** **512 uniformly sampled primary reviews**, excluding both previous panels. Sampling covered **5,731,928 primary reviews**, rather than just completed sources. The sample contains **502 previously pending reviews and ten already accepted reviews**. This panel was frozen before the broader confirmation runs.

The catalogue-wide sample changed the preferred batch width slightly. Batch-8 with three workers led the completed-review panels, while batch-4 performed better on the broader catalogue sample. That finding prompted a direct batch-4 comparison, followed by six/eight-worker checks and a five/seven-worker refinement around the observed peak. In total, **24 distinct worker/batch configurations** were tested across the study. Workers five through eight were refined at batch size four; their other batch widths were not exhaustively swept.

The ID sampler selects uniform positions in a complete ID-ordered primary-review scan, with seed 3 and exact prior-panel exclusions. It fetches only selected review bodies. It does not require existing segmentation, load weights, filter by length/language, or write production results. Existing explicit quarantines remain excluded from the primary population.

All configurations use one shared evaluated model with private worker tokenizers, caches, streams, grammar and PRNG state. The tested prefill chunk size remains 1,024, with asynchronous forward evaluation, grouped snapshots, 128-review bounded length ordering and inline gated retries. Temperature/seed policy and source membership remain matched. Source rendering, inference and retry selection are timed; model loading, warmup, independent replay and production SQLite commits are excluded.

## Results

The completed-review screen found a local peak at three workers × batch 8:

| Workers | Batch 1 | Batch 2 | Batch 4 | Batch 8 | Batch 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 8.49 | 11.91 | 15.16 | 17.38 | 13.31 |
| 2 | 11.32 | 15.29 | 18.44 | 20.15 | 14.76 |
| 3 | 12.84 | 17.07 | 20.73 | 21.74 | 16.35 |
| 4 | 13.34 | 16.99 | 19.99 | 21.00 | 15.58 |

Values are ordinary reviews/s. In the disjoint completed-review validation, three workers × batch 8 again led at **20.56/s**, followed by four × eight at 19.82/s and three × four at 19.77/s. The two-worker batch-8 control measured 18.62/s. Three × four was somewhat faster on the separate long diagnostics (4.29/s versus 4.05/s for three × eight).

The catalogue-wide results are more relevant to the remaining full-catalogue work:

| Workers × batch | Combined raw reviews/s | Same-pass control speedup | Peak active MLX GiB |
| --- | ---: | ---: | ---: |
| 2 × 8 control | 19.31 | 1.000× | 26.72 |
| 3 × 4 | 22.57 | 1.163× | 24.46 |
| 4 × 4 | 22.90 | 1.173× | 24.69 |
| **5 × 4** | **23.54** | **1.236×** | **26.11** |
| 6 × 4 | 23.26 | 1.217× | 26.18 |
| 7 × 4 | 23.49 | 1.233× | 27.73 |
| 8 × 4 | 22.80 | 1.190× | 27.86 |
| 3 × 8 | 22.10 | 1.131× | 27.40 |
| 4 × 8 | 21.01 | 1.075× | 28.75 |

![Catalogue-wide matched-control speedups](../../experiments/2026/pipeline-performance/outputs/throughput-worker-grid-report-v1/catalogue.png)

Raw rates combine total reviews/elapsed seconds across each configuration's recorded repeats. Configurations have different numbers of repeated control runs. There was timing drift during the longer sessions, so ranking uses the **geometric mean of candidate rate / two-worker control rate from the same stage and repeat**, with reversed-order passes. This reduces session-wide drift without proving immunity to within-pass drift, background activity or source-sampling variation. Plotted ranges show observed extrema, not confidence intervals.

The recommendation rule is the **fewest workers within 1% of the fastest control-normalized rate**, with peak allocation as a secondary tie-break. Five workers qualify and seven offer no meaningful additional gain. The last direct comparison makes the arithmetic explicit:

```text
two-worker control, paired final stage: 19.0516 reviews/s
five workers × batch four:              23.5410 reviews/s

throughput multiplier = 23.5410 / 19.0516 = 1.2356
runtime fraction      = 19.0516 / 23.5410 = 0.8093
runtime saved         = 1 - 0.8093       = 19.07%
```

These are benchmark adapter measurements. Production commits, sustained source variation and a streaming coordinator can change realized rates. The full result is a broad plateau around five to seven workers, not a reason to keep increasing workers until a system utilization meter reaches 100%.

## Generated work and segmentation differences

Changing batch width changes some floating-point decisions, as accepted in the [optimization report](46_segmentation-optimization-report.md). The worker/batch search reports end-to-end policy performance, including consequent changes in generated JSON tokens and retry work.

On each catalogue-wide traversal, batch-8 makes **453 model attempts and generates 4,988 tokens**; batch-4 makes **443 attempts and generates 4,385 tokens**. Thus the overall gain over two-worker batch-8 includes different generated work. Within batch-4, the tested three-through-eight-worker configurations produce identical raw outputs and decisions on this sample; that worker-only comparison keeps generated work fixed.

Compared with the two-worker batch-8 control, the selected batch-4 configuration changes **54 of 512 final partitions**. Selection/flag metadata differs on 57 reviews. Of the changed partitions, 17 move boundaries without changing the cut count; the largest count change is four extra cuts. These are agreement measurements, not human quality scores. No semantic-quality advantage is claimed. Four-worker batch-8 also changes two partitions in this broader sample, so fixed batch width is not a universal bitwise-parity guarantee.

All source-preservation, canonical candidate-ID, temperature, per-review seed and retry-selection checks pass. Source evidence is retained in the report and [catalogue difference JSON](../../experiments/2026/pipeline-performance/outputs/throughput-worker-grid-report-v1/catalogue-boundary-differences.json), without annotation forms.

## Allocation and repeatability

The selected five-worker configuration was exercised over **three additional traversals of the same catalogue sample with persistent worker/cache state**. Every raw output and decision repeats exactly. End-of-pass active MLX allocations were:

```text
22,262,331,666 bytes
22,262,266,130 bytes
22,262,331,666 bytes
```

That is approximately **20.73 GiB**, with 64 KiB variation and no upward retained-state trend in this bounded check. Peak allocation across the three traversals was **26.29 GiB**. After worker teardown it returned to **18.17 GiB**, approximately the shared loaded parameter allocation. This is a bounded stability result, not a multi-day leak test. MLX active allocation excludes unused allocator-cache buffers and is distinct from process RSS and system-wide wired memory. No compression saving is assumed.

The full replay verified **28,448 review decisions and 25,363 model attempts** across screening, validation, catalogue refinements and the persistent-state check. All tested configurations reproduce their own outputs across repeated passes. The synthetic suite passes **51 tests**. Production remains at **149,462 attempts and 133,514 selections**, with the original recipe and `interrupted` segmentation status unchanged. The 502 pending sources benchmarked here remain pending in the production pipeline.

## Integration and reproduction

The next runner integration should expose configurable worker count and batch size, using **5 and 4** as the tested default candidate. It still needs a bounded streaming work queue, one durable SQLite writer, saved-attempt reuse and graceful interruption/resume behavior. Source refresh/invalidation rules must remain intact. A production integration endurance check is still required; no full-catalogue process was resumed by this study.

- [Standalone report, charts and source evidence](../../experiments/2026/pipeline-performance/outputs/throughput-worker-grid-report-v1/index.html).
- [Replay and recommendation validation](../../experiments/2026/pipeline-performance/outputs/throughput-worker-grid-report-v1/validation.json).
- [Screening manifest](../../experiments/2026/pipeline-performance/outputs/throughput-worker-grid-v1/manifest.json).
- [Held-out validation](../../experiments/2026/pipeline-performance/outputs/throughput-worker-grid-validation-v1/manifest.json).
- Catalogue-wide [confirmation](../../experiments/2026/pipeline-performance/outputs/throughput-worker-catalogue-confirmation-v1/manifest.json), [batch-4 refinement](../../experiments/2026/pipeline-performance/outputs/throughput-worker-catalogue-refinement-v1/manifest.json), [six/eight-worker check](../../experiments/2026/pipeline-performance/outputs/throughput-worker-catalogue-scaling-v1/manifest.json), and [five/seven-worker refinement](../../experiments/2026/pipeline-performance/outputs/throughput-worker-catalogue-neighborhood-v1/manifest.json).
- [Persistent-worker cache check](../../experiments/2026/pipeline-performance/outputs/throughput-worker-grid-cache-v1/manifest.json).

`benchmark_worker_grid.py` supports explicit configurations such as `5x4` without modifying the original benchmark adapter. `prepare_catalogue_worker_panel.py` creates a uniform pending-or-completed primary-review panel. Existing cached models and environments are used throughout; no packages or environments were installed.

```sh
DATASET_DIR=datasets/2026-mid-refresh/outputs/catalogue-v1
PANEL=13_review-pipeline/outputs/throughput-worker-catalogue-panel-v1/panel.json

06_review-segmentation/.venv-llm/bin/python -u 13_review-pipeline/benchmark_worker_grid.py run \
  --run "$DATASET_DIR" --panel "$PANEL" \
  --output 13_review-pipeline/outputs/my-worker-comparison \
  --modes 2x8 5x4 6x4 7x4 8x4 --groups uniform --repeats 2

06_review-segmentation/.venv-llm/bin/python -u 13_review-pipeline/check_worker_grid_cache.py \
  --run "$DATASET_DIR" --panel "$PANEL" \
  --output 13_review-pipeline/outputs/my-worker-cache-check --mode 5x4 --passes 3
```

Stop competing inference and use new output directories. These are benchmark commands; they do not change production worker settings or resume segmentation.

The follow-up [five-worker, batch-four Metal recording](51_five-worker-metal-counters.md) adds CPU/submission/ownership evidence. Requested occupancy and bandwidth counters returned no samples, despite confirmed enabled settings.
