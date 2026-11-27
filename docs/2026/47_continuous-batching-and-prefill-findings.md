
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Continuous batching, prefill tuning and Metal profiling

**Later follow-up:** the [two-worker experiment](48_shared-weight-worker-experiment.md) tests independent threaded submission with one shared model. The continuous runs below used one host submitting thread.

## Outcome

Continuous batching works with independent review grammars, temperatures, seeds and a bounded retained-state retry queue. It does not deliver a reliable additional gain over equally tuned static batches on the larger panel. **The simpler next production candidate is static batch-8 with 1,024-token prefill chunks, asynchronous forward dispatch and grouped snapshot evaluation.**

The final matched comparison measures **17.13 ordinary reviews/s**, compared with **15.91** for the accepted static batch-8 control: approximately **7.7% more throughput / 7.1% less runtime**. Tuned continuous batching measures 17.05 reviews/s, effectively tied. Minor numerical/partition differences remain the accepted trade-off recorded in the [optimization report](46_segmentation-optimization-report.md).

## Experiments and source matching

Initial screening reused the original 88-review panel: 64 uniformly sampled completed sources plus separate groups of 12 long and 12 retry diagnostics. Continuous refill, eager refill, concurrency 16, grouped cache snapshots, asynchronous dispatch and 512/1,024-token prefill chunks were tested with reversed-order repeats.

Small-panel results were encouraging: the best combined continuous configuration reached about 17.1 reviews/s against a 13.4 static control. A second, independently sampled [280-review panel](../../experiments/2026/pipeline-performance/outputs/throughput-validation-panel-v1/panel.json) then supplied **256 uniform reviews plus 12 long and 12 retry diagnostics**. The larger matched trials moderated the apparent gain. They also exposed that prefill tuning, rather than continuous scheduling alone, was responsible for most of the improvement.

All source membership is fixed across methods within a suite. Ordering sorts actual marked/chat prompt token lengths within **128-review windows**, with ID ties; continuous runs may refill across window boundaries. Sources requiring no model inference still count as reviews. No full-corpus inference was started. The sampled completed population remains an early ID-ordered portion of the catalogue, so absolute rates need not match the rest of the dataset.

## Final ablation on the larger panel

These rates combine two reversed-order passes by total reviews / total elapsed wall time. Long/retry diagnostics are separate from the primary estimate. Warmup and model loading are excluded; source rendering, inference, validation and retry selection are included. These benchmark adapters do not include production SQLite commits.

| Execution | Uniform reviews/s | Long diagnostics/s | Retry diagnostics/s |
| --- | ---: | ---: | ---: |
| Accepted static batch-8, prefill 256 | 15.91 | 2.09 | 4.18 |
| Static batch-8, prefill 1,024 | 16.59 | 2.32 | 4.47 |
| **Static batch-8, prefill 1,024 + async + grouped snapshots** | **17.13** | **2.41** | **4.68** |
| Continuous concurrency 16, prefill 1,024 + async | 17.05 | 2.46 | 4.86 |

In the preceding larger-panel suite, untuned continuous concurrency 16 measured 15.53 reviews/s against a 15.92 static control. The initial screen also found that eager one-slot refills caused more prefill events and overhead, and static batch size 16 was slower than batch size 8. Higher concurrency and fuller batches are not sufficient performance criteria by themselves.

The asynchronous/grouped static row changes two low-level execution choices together; it does not isolate their individual gains. End-to-end rates also include numerical changes in generated tokens/retry triggers. They are practical pipeline comparisons, not pure kernel-throughput measurements.

Evidence:

- [Initial continuous screen](../../experiments/2026/pipeline-performance/outputs/throughput-continuous-v1/index.html).
- [Larger prefill-chunk screen](../../experiments/2026/pipeline-performance/outputs/throughput-prefill-v1/index.html) on the original panel.
- [Larger-panel validation](../../experiments/2026/pipeline-performance/outputs/throughput-continuous-validation-v1/index.html).
- [Final static-versus-continuous ablation and source sections](../../experiments/2026/pipeline-performance/outputs/throughput-prefill-ablation-v1/index.html).

Each directory retains a manifest, exact implementation files, raw attempts/decisions, timings and summary JSON. HTML source comparisons require no annotation forms or external resources.

## Scheduler implementation and bounds

`continuous_inference.py` maintains per-job grammar and PRNG state while filtering completed cache rows and extending the live hybrid attention/recurrent cache with prepared replacements. It keeps each source's own prefill snapshot; generated continuation states are never reused as prompt snapshots. New inputs and retries can share a live decoder pool without sharing random streams.

The scheduler retains at most **twice the maximum concurrency in live source snapshots**, including queued retries. It waits for a retry queue threshold, a bounded age of 16 decode steps, source exhaustion or queue pressure, then flushes jobs. Both agreed retry seeds are completed before selecting a final partition. It always uses the existing target-rate rule and actual observed offsets. No-candidate reviews bypass the model, and their source hashes are checked too.

This is a benchmark adapter, not a replacement for the durable production stage. Production integration would still need to checkpoint emitted attempts/selections, handle errors/interruption and source refreshes, and expose progress without collecting the entire corpus in memory. The simpler tuned static candidate should be integrated first rather than assuming scheduler complexity is justified by these results.

## What the phase timers showed

On the original ordinary panel, a representative continuous run spent about **2.5 of 4.5 seconds in prefill**, versus roughly 0.13 seconds in grammar calculations and 0.04 seconds in snapshot extraction/evaluation. That motivated the larger prefill-chunk experiment. Cache merging was small in this measurement.

These are host wall timers, not exclusive GPU kernel times. Asynchronous dispatch shifts waiting into the submission call: in one 1,024-token run, roughly 1.25 seconds appeared in `async_submit_wall`, while the later explicit evaluation timer became much smaller. The throughput comparison, not a disappearing wait counter, establishes the improvement.

## Instruments / Metal trace

A targeted **Metal System Trace** was captured using the installed Xcode's `xctrace`, with `DEVELOPER_DIR` scoped to those commands. The global developer-tools selection was not changed. The profile launched only the bounded workload; exported analysis is filtered to its Python PID.

The workload used 32 eligible ordinary sources, one warmup traversal and four measured traversals. This deliberately omits no-candidate sources and is a profiling workload, not another corpus-rate estimate. Model loading and warmup are excluded from the analyzed steady-state time window using recorded wall timestamps.

- [Open the Instruments recording](../../experiments/2026/pipeline-performance/outputs/throughput-instruments-v1/metal-system.trace).
- [Filtered analysis](../../experiments/2026/pipeline-performance/outputs/throughput-instruments-v1/analysis.json).
- [Workload, measurement timestamps and execution configuration](../../experiments/2026/pipeline-performance/outputs/throughput-instruments-v1/workload/workload.json).

During the **10.436-second measured window**, the target had **28,128 active compute-encoder intervals**. Their overlapping-span union covers **8.340 seconds (79.9%)**, leaving **2.096 seconds** between target encoder spans. Median gaps are about 0.8 microseconds, but the 95th percentile is about 398 microseconds. Median reported CPU-to-GPU interval latency is about 1.07 ms; it includes queueing and must not be read as CPU preparation time.

Encoder span coverage includes stalls inside an encoder and does not measure shader/SM occupancy, arithmetic saturation or memory-bandwidth saturation. The standard recording had **Shader Timeline disabled** and generic command labels, so it does **not** establish which individual matmul/GDN kernel dominates. A future counter/shader-timeline profile is required for those claims.

CPU samples show activity in the main Python thread and several worker threads. Exported raw stacks were not attributed to individual Python functions; sample counts are not aggregate machine CPU utilization. The profile supports investigating submission/synchronization gaps, but does not identify every gap as avoidable Python overhead.

### Screenshot follow-up: host bursts and a threading hypothesis

The user's zoomed Instruments screenshots show periods of high main-thread CPU activity coincident with missing compute work, including the region around trace time 15.2–15.55 seconds. This is inside the analyzed steady-state window, which starts at **12.595 seconds** and ends at 23.032 seconds. The heavy earlier startup activity is outside that window.

A [follow-up sample/interval comparison](../../experiments/2026/pipeline-performance/outputs/throughput-instruments-v1/threading-observation.json) finds 1,388 main-thread running samples during the 2.096 seconds of encoder gaps, versus 2,452 during the 8.340 seconds of active encoder spans. That is approximately **662 versus 294 running samples per second**, a 2.25× density ratio. Within 15.300–15.350 seconds, target encoder span coverage was 57.8% with 36 main-thread running samples; within 15.450–15.500 seconds, coverage was 99.9% with nine such samples. This is temporal evidence consistent with intermittent host-limited execution, not proof that all gaps have one cause or are recoverable.

The green Metal track named “Main Thread” identifies the submission thread. Its command activity is separate from the blue CPU-usage track. CPU time in the Python process can be Python bytecode, native MLX graph/evaluation work or Metal-driver command encoding. The screenshots alone cannot attribute it to Python grammar processing.

First-launch Xcode/Instruments setup performed later while opening the saved trace cannot retroactively affect its events. If setup/background tasks overlapped recording, they could compete for resources. The recorded workload exited normally and its measured traversals were consistent (2.600–2.618 seconds), but consistency does not rule out constant background interference. A fresh warmed control after setup should accompany the next benchmark.

**Threaded submission was untested in this suite.** Continuous batching in this report still had one host submitting thread; its results do not answer whether independent host submitters can overlap command encoding and GPU execution. The subsequent [worker comparison](48_shared-weight-worker-experiment.md) addresses that question.

A focused next experiment would compare one submitting worker at batch size 8 with two workers at batch size 4 (eight total concurrent reviews), then two workers at batch size 8. Include sequential batch-4 and batch-16 controls to distinguish batch-width effects from concurrent submission. Share only fully evaluated immutable model weights if supported by the tested runtime; give each worker its own adapter, prefill/continuation caches, grammar and explicit random keys. Create/use streams in their owning worker threads. MLX 0.32.4 provides [thread-local streams](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.new_thread_local_stream.html), and the installed MLX-LM uses them for generation.

Simply placing the current generator in a thread pool is insufficient: its adapter contains mutable prompt banks and changes its engine's generation function. Pure Python grammar loops also remain constrained by the CPython 3.12 [GIL](https://docs.python.org/3.12/library/threading.html); threads can help native work when the GIL is released, but cannot be assumed to parallelize all host work. Keep persistence on one coordinator and verify thread ownership, per-review seed behavior, source coverage, allocation and repeatability in a small runtime test before a longer comparison. A CPU-preparation/GPU-execution pipeline is another candidate, but it only hides preparation work; it does not by itself parallelize Metal command encoding.

## Validity and sustained allocation

Every generated partition is checked against known unique candidate IDs and exact UTF-8 source-byte conservation. In the final larger-panel comparison, tuned static batching retains **245/256 final ordinary partitions exactly** relative to the accepted static control; tuned continuous retains 229/256. The static changes include cut-count changes, not only movements of an existing boundary; source evidence is retained. These are agreement counts, not human quality scores.

All tested configurations reproduce their own raw outputs and decisions across matched passes. Altering batch composition or execution parameters can still change floating-point results and token decisions, as already accepted. The frozen checkpoint, templates, seeds and retry policy are unchanged.

Three full 280-review traversals of tuned static batching ended at exactly **20,869,150,986 live MLX bytes** each, with no output differences across traversals. The tuned continuous variant ended at **19,583,662,346 bytes** each, also with no growth or output differences. Continuous execution releases prepared states when reviews finish, while static execution retains its bounded last-prompt bank. These checks establish bounded-run stability, not multi-day leak freedom.

The full synthetic suite passes **41 tests**: it includes queue pressure and retry age, out-of-order completions, retry bookkeeping, source hash checks, bounded lookahead membership and overlapping trace interval accounting. Production attempt/selection counts and the original source recipe remain unchanged.

## Next useful work

1. Integrate the tuned static configuration into the durable pipeline with explicit execution provenance and interruption/resume checks. Continuous scheduling remains available for later comparison, but its extra complexity has not earned a practical advantage here.
2. Investigate reducing per-token GPU submissions and host readbacks. One bounded experiment is **prefilling the known canonical JSON response prefix** instead of spending generation steps emitting fixed schema syntax. This changes tokenization/execution context and must be measured with the same source-validity checks and accepted numerical-variation reporting; no speedup has been measured yet.
3. If further kernel tuning is desired, collect shader timeline/hardware counters for the remaining prefill/decode workload. The current trace cannot distinguish memory-bandwidth limits from arithmetic or specific kernel inefficiencies.

Larger batches, more CPU workers and whole-catalogue deferred retries are not supported as next defaults by these measurements.

## Reproduce

All tools use existing cached weights/environments and leave pipeline attempts/selections read-only. Stop competing GPU inference first.

```sh
DATASET_DIR=datasets/2026-mid-refresh/outputs/catalogue-v1
PANEL=13_review-pipeline/outputs/throughput-validation-panel-v1/panel.json

06_review-segmentation/.venv-llm/bin/python -u 13_review-pipeline/benchmark_continuous.py \
  --run "$DATASET_DIR" --panel "$PANEL" \
  --output 13_review-pipeline/outputs/my-continuous-comparison \
  --variants static8 static8_1024 static8_async1024 async1024 \
  --repeats 2 --soak-passes 3 --soak-variant static8_async1024 --lookahead 128

06_review-segmentation/.venv-llm/bin/python 13_review-pipeline/summarize_batches.py \
  --benchmark 13_review-pipeline/outputs/my-continuous-comparison \
  --panel "$PANEL" --control static8
```

`profile_segmentation.py` is the small launchable Instruments workload. The collected trace's XML table of contents, target-filtered GPU/CPU exports and `analyze_metal_trace.py` provide a reproducible summary. The full catalogue remains stopped; these experiments do not resume it automatically.
