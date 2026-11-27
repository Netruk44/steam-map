
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Five-worker, batch-four Metal capture

2026-10-31. Follow-up to the [worker/batch tuning study](50_worker-and-batch-tuning.md).

The **five shared-weight workers × batch size four** recording is complete. It contains CPU, command-submission, GPU-interval and process-ownership evidence. **Occupancy, bandwidth, performance-limiter and runtime shader samples are absent**, despite enabling their recording options. These metrics cannot be inferred from encoder intervals.

- [Instruments recording](../../experiments/2026/pipeline-performance/outputs/throughput-five-worker-counters-v1/metal-system.trace).
- [Standalone analysis](../../experiments/2026/pipeline-performance/outputs/throughput-five-worker-counters-v1/index.html), [results JSON](../../experiments/2026/pipeline-performance/outputs/throughput-five-worker-counters-v1/analysis.json), and [recorded settings/schema inventory](../../experiments/2026/pipeline-performance/outputs/throughput-five-worker-counters-v1/toc.xml).
- [Reusable template](../../experiments/2026/pipeline-performance/outputs/throughput-five-worker-counters-v1/MLX%20GPU%20Counters.tracetemplate).

## Workload and recording

`profile_workers.py` now accepts `--batch-size` and one through eight workers; its previous batch-size-eight default is preserved. Threads `seg-5w-0` through `seg-5w-4` share one evaluated model, with private tokenizers, generation state, caches, streams and per-review random state.

Forty real reviews were sampled with seed 5 from the existing catalogue panel's uniform group, requiring fewer than 4,000 characters and at least one legal boundary candidate. Reviews are ordered by actual prompt length and assigned in intact batches. Each worker warms its entire traversal, including retry paths, before two measured traversals. This small profiling population differs from the 512-review throughput comparison; use the earlier untraced study for worker selection.

Instruments 27.2 recorded PID 44109 from **15:39:26.996 to 15:39:53.803 EDT**, ending normally with exit status zero. The saved recording is approximately 868 MB. Its table of contents confirms:

| Option | Setting |
|---|---|
| GPU counter set | Performance Limiters |
| Shader timeline | Enabled |
| Induced GPU performance state | Default |
| Time Profiler waiting threads | Enabled |
| Time Profiler kernel callstacks | Enabled |

The custom Metal System Trace template retains GPU, driver, application, resource, display and thermal instruments. System-wide developer-tool selection was not changed.

## Available evidence

| Export | Rows across the entire recording |
|---|---:|
| GPU intervals | 293,592 |
| GPU submission/command-buffer mapping | 367,742 |
| Metal driver intervals | 261,077 |
| Metal application intervals | 119,798 |
| CPU samples, including additional collection kinds | 21,056 |
| Compiled shader metadata, all processes | 3,494 |

There are **267 target-process shader metadata names**, including quantized matrix operations, RMS normalization, attention and gated-delta kernels. Names retain pipeline identifiers; this is not a count of distinct mathematical operations. Compiled metadata provides neither execution counts nor runtime costs. See the [shader inventory](../../experiments/2026/pipeline-performance/outputs/throughput-five-worker-counters-v1/shader-inventory.json).

The measured windows contain 3,067 timer-fired CPU rows and 9,162 additional `LPET` rows, all labeled `Running`; 10,531 contain kernel-stack addresses. Collection kinds are retained separately. These exports contain raw backtrace addresses, not symbolicated function names; sample counts are not converted into waiting durations or function costs. Measured process resource-usage deltas average approximately **2.56 CPU cores traced versus 2.12 untraced**.

### Ownership reconstruction

Exact submission-ID joins recover **7,776 additional Python GPU intervals**, leaving **97 unresolved** in the measured windows. Assignment requires exactly one positive PID across all mapping records for the ID; 707 ambiguous IDs across the whole recording are never resolved by picking an arbitrary row.

The join agrees with **all 88,319 originally owned measured intervals with a unique mapping**, with zero contradictions. Derived attribution is separate from the unchanged raw trace.

| Union of active encoder intervals within measured windows | Fraction of elapsed time |
|---|---:|
| Python, original owner labels | 54.59% |
| Python, including recovered ownership | 78.62% |
| All device processes | 80.80% |

These unions include stalls inside encoders and can overlap across categories. They measure neither shader occupancy nor bandwidth. Instrumentation and population differ from previous traces. In particular, the original target-only number substantially undercounts Python's work.

## Hardware counters returned no samples

Every GPU counter information/value/profile/interval export and runtime shader sample/interval export contains **zero rows across the entire recording**. An explicit export using the recorded counter-profile/device attributes also returned zero. Instruments' native **GPU Counters** view displays **No Results**, confirming this is not just an XML filter mistake.

First-launch setup checking returned success. The public Metal API identified the same GPU registry ID as the capture but exposed only the `timestamp` set and `GPUTimestamp`. Stage-boundary counter sampling reports supported; dispatch-boundary sampling reports false. See [capabilities](../../experiments/2026/pipeline-performance/outputs/throughput-five-worker-counters-v1/metal-capabilities.json) and its retained Swift probe. This public API result **does not establish that Instruments' private profiling mechanisms or the hardware cannot support other counters**. The reason Instruments collected none remains undetermined.

Apple documents [occupancy](https://developer.apple.com/documentation/xcode/finding-your-metal-apps-gpu-occupancy), [bandwidth measurements](https://developer.apple.com/documentation/xcode/measuring-the-gpus-use-of-memory-bandwidth), and [public counter availability](https://developer.apple.com/documentation/metal/confirming-which-counters-and-counter-sets-a-gpu-supports) separately. This recording supports scheduling/ownership analysis but cannot distinguish bandwidth limitation from low shader occupancy.

## Overhead and validation

An untraced control used the exact same sources and configuration:

| Measured time | Traced | Untraced |
|---|---:|---:|
| Pass 1 | 3.123 s | 2.523 s |
| Pass 2 | 3.156 s | 2.541 s |
| Total | 6.279 s | 5.064 s |

`6.279461 / 5.064175 = 1.239977`: enhanced recording adds approximately **24% elapsed time** in this small control. Individual recording-option overheads were not isolated. This is not a corpus throughput estimate.

Raw outputs and selected partitions match across all four traversals. Independent source/span/seed/selection replay validates **160 decisions and 184 model attempts**. All **52 tests pass**, including the ambiguous-owner regression test.

Production remains interrupted at **149,462 attempts and 133,514 selections**. No production attempts or selections were written and the full run was not resumed. Frozen model, prompts, sampling policy and quarantine remain intact. No dependencies were installed.

## Reproduction

Stop competing inference and choose fresh output paths. `xctrace` requires profiling-service and Metal access. The template and exact implementation copies are retained beside the capture.

```sh
REPO_DIR="$PWD"
CAPTURE_DIR="$REPO_DIR/13_review-pipeline/outputs/my-five-worker-trace"
mkdir -p "$CAPTURE_DIR"
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer xcrun xctrace record \
  --template "$REPO_DIR/13_review-pipeline/outputs/throughput-five-worker-counters-v1/MLX GPU Counters.tracetemplate" \
  --output "$CAPTURE_DIR/metal-system.trace" --time-limit 180s \
  --target-stdout "$CAPTURE_DIR/workload.stdout" --launch -- \
  "$REPO_DIR/06_review-segmentation/.venv-llm/bin/python" -u \
  "$REPO_DIR/13_review-pipeline/profile_workers.py" \
  --run "$REPO_DIR/datasets/2026-mid-refresh/outputs/catalogue-v1" \
  --panel "$REPO_DIR/13_review-pipeline/outputs/throughput-worker-catalogue-panel-v1/panel.json" \
  --output "$CAPTURE_DIR/workload" --workers 5 --batch-size 4 --limit 40 --repeats 2
```

`analyze_counter_capture.py` replays the saved XML export bundle and traced/untraced workload records. It checks recorded settings, validates source-preserving decisions and assigns only uniquely mapped owners. It does not run inference or collect new counters.
