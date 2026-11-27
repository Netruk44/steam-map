
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Metal trace comparison: one and two workers

**Scaling follow-up:** the subsequent [worker/batch search](50_worker-and-batch-tuning.md) measures a throughput plateau around five to seven workers at batch size four, with five as the integration candidate.

## Findings

Two workers increase measured host activity and reduce gaps in **all-device GPU encoder coverage**, while remaining a small part of machine-wide CPU capacity. The change is modest enough to be hard to distinguish in a system utilization overview.

| Measurement | One worker × batch 8 | Two workers × batch 8 |
| --- | ---: | ---: |
| All-device active encoder span coverage | 78.64% | 84.77% |
| Process CPU core equivalents | 0.846 | 1.165 |
| CPU equivalents divided over 30 logical CPUs | 2.82% | 3.88% |
| Four measured traversals, total seconds | 17.256 | 15.238 |
| Profiled eligible reviews/s | 14.84 | 16.80 |
| Device gaps, total seconds | 3.685 | 2.321 |
| Device gaps of at least 1 ms, total seconds | 2.565 | 1.359 |
| Device gaps of at least 5 ms, total seconds | 0.890 | 0.307 |

The profiling workload finishes **11.7% sooner / 13.2% more reviews per second** with two workers. Device gap time falls by **37.0%**. This supports the scheduling benefit observed in the [untraced worker benchmark](48_shared-weight-worker-experiment.md), which remains the appropriate source of the earlier **16.2% throughput improvement** estimate. The two experiments use different source populations and tracing itself can perturb execution.

![Matched encoder coverage and CPU activity](../../experiments/2026/pipeline-performance/outputs/throughput-worker-traces-v1/comparison.png)

## Important attribution limitation

Filtering the trace solely by the Python process produces a misleading comparison: identified-target encoder coverage falls from **78.61% to 69.56%**, despite faster execution. The dual-worker XML export contains **10,992 active GPU intervals whose process field is an empty `<sentinel/>`**, compared with two in the single-worker export. Nearly all these dual-worker intervals are on channels labelled Compute. Their overlapping-span union is **4.216 seconds**.

These rows must not silently disappear from the analysis or be assigned to Python without evidence. The report therefore distinguishes:

| Coverage interpretation | One worker | Two workers |
| --- | ---: | ---: |
| Identified Python target only | 78.61% | 69.56% |
| Target plus every unattributed interval | 78.61% | 84.34% |
| All device intervals, including known other processes | 78.64% | 84.77% |

The middle row is an envelope if the unattributed intervals belong to the workload, not proof of ownership. The final row is device-wide activity and includes the compositor and other processes. Known-other work adds little additional span coverage outside the target-plus-unattributed union, but this does not establish the owner of unattributed work. The cause of missing process correlation has not been established; it is not evidence that model computation was omitted.

There was no explicit dropped-event warning in either recording's issue store; each had the same generic `Data stream: Time Mapping` entry also present in the earlier recording. Absence of a warning does not establish perfect correlation. This limitation is retained in the exported JSON and HTML, rather than hidden behind a single utilization percentage.

## CPU and scheduling observations

Process CPU use comes from resource-usage user-plus-system CPU seconds divided by measured wall time. It includes the Python workers and native MLX/runtime threads. One core fully occupied is 1.0, or 100% in a process-style CPU display. Dividing over 30 logical CPUs explains why a rise from 0.85 to 1.16 cores only moves a whole-machine average by about one percentage point. This arithmetic does not imply equal performance from heterogeneous CPU cores.

Workers are named **`seg-1w-0`**, **`seg-2w-0`** and **`seg-2w-1`** in Instruments. Timer-running samples show activity on both dual-worker submitting threads, alongside native runtime threads. These samples locate activity but are not CPU-utilization percentages. Reported CPU-to-GPU interval latency falls from a median **0.971 ms to 0.423 ms** for correlated intervals; it includes queueing, and the missing dual-worker correlation means it must not be interpreted as a clean command-encoding comparison.

More encoder intervals overlap in the dual-worker recording. Their display nesting depths are not shader counts or physical GPU occupancy. Combined with improved throughput, the data is consistent with changed submission/scheduling overlap; it does not identify one kernel or prove a precise decomposition of the speedup.

## What this says about additional workers

The captures support two workers as useful, but do not determine the optimal worker count. They do **not** show shader-core occupancy, arithmetic saturation or memory-bandwidth utilization: both captures have **Shader Timeline disabled and Counter Set unset**. Active encoder spans include stalls inside encoders. The remaining 15.2% between device encoder spans is consequently not a reliable forecast of another 15.2% speedup, nor does the low aggregate CPU percentage imply near-linear scaling to many workers.

The next scaling check should be a bounded **1/2/3/4-worker untraced throughput sweep** with the same source bank, batch width, validity checks and memory measurements. Use the point where throughput stops improving to select concurrency. GPU performance counters/shader profiling would be needed to distinguish a compute, bandwidth or synchronization limit at that point. No three-/four-worker result is claimed by this experiment.

[Apple's Metal performance analysis guidance](https://developer.apple.com/documentation/xcode/analyzing-the-performance-of-your-metal-app/) distinguishes CPU–GPU scheduling from shader utilization and performance-limiter counters.

## Workload and validity

`profile_workers.py` samples **64 eligible ordinary sources** from the existing frozen 280-review panel, using seed 5, requiring at least one candidate boundary and fewer than 4,000 source characters. It orders by actual marked/chat prompt tokens and ID. It uses the same batch width eight and whole-batch round-robin assignment as the worker benchmark. No-candidate reviews are deliberately excluded, so these rates are not catalogue estimates.

Each capture loads the model once, uses shared evaluated weights with private worker tokenizers/caches/streams, and performs a complete warmup traversal in each worker before measuring four traversals. Setup and warmup are serialized. Result JSON writes and independent replay happen after the measurement window. Worker caches persist across measured traversals. There is no memory-sampling subprocess in the measured profiling path.

Both configurations perform **76 model attempts per traversal**. Across all eight measured traversals, **512 review decisions and 608 model attempts** preserve source bytes, candidate IDs, temperatures, seeds and retry selection. Every raw output and final partition matches the single-worker control. Per-source prompt tokens, generated tokens, cache-hit type, reused prompt tokens and actual batch/model job counts match too: the two-worker result is not explained by processing fewer reviews or having more prompt-cache hits.

`compare_worker_traces.py` clips all overlapping intervals to each recorded measured-pass window, unions spans rather than adding overlapping lane durations, separates attribution categories, and filters target CPU samples. CPU seconds are measured independently of sampling. Raw captures and table exports are retained. The plotting tool uses the existing `05_review-aggregation/.venv-analysis` environment; no dependencies were installed.

The complete synthetic suite passes **46 tests**. Production still has **149,462 attempts and 133,514 selections**; its recipe is unchanged and segmentation remains interrupted. No full-catalogue work was resumed.

Instruments took several minutes to finalize each recording after the target exited. A diagnostic sample of `xctrace` during the first finalization reported a large transient footprint peak. This is a tooling/postprocessing observation, not a model-memory estimate. Loading, saving and finalization are outside the analyzed measurement windows. The recordings occupy roughly **684 MiB and 773 MiB** on disk.

## Open the results

- [HTML comparison](../../experiments/2026/pipeline-performance/outputs/throughput-worker-traces-v1/index.html).
- [Single-worker Instruments recording](../../experiments/2026/pipeline-performance/outputs/throughput-worker-traces-v1/single/metal-system.trace).
- [Two-worker Instruments recording](../../experiments/2026/pipeline-performance/outputs/throughput-worker-traces-v1/dual/metal-system.trace).
- [Raw comparison JSON](../../experiments/2026/pipeline-performance/outputs/throughput-worker-traces-v1/comparison.json).
- [Validation and capture provenance](../../experiments/2026/pipeline-performance/outputs/throughput-worker-traces-v1/validation.json).

Each capture's `workload/workload.json` records exact source membership, worker names/IDs, pass timestamps and implementation hashes. Use those pass timestamps relative to the recording's start when zooming in Instruments; the beginning of a recording includes loading/warmup CPU activity.
