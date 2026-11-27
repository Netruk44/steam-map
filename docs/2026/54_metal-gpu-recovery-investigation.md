
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Metal firmware lockup during production segmentation

2026-11-02. Investigation of the 5-worker × batch-four run that stopped at 3,842,950 / 5,731,928 primary reviews after approximately 47 hours.

The event was a **GPU firmware lockup followed by recovery**, not a Python parsing exception. The exact underlying kernel or driver defect is not identified. Our concurrent submission pattern remains a plausible contributor; the final `InnocentVictim` traceback does not establish which workload caused the reset.

## Local evidence

macOS wrote `/Library/Logs/DiagnosticReports/gpuEvent-python3.12-2026-11-02-150402.ips` at **15:04:02 EST**. Its analysis records `restart_reason=4`, `restart_reason_desc="firmware-detected lockup"`, `signature=579` and `guilty_dm=3`. The small report names Python but contains no shader name or useful register dump. A [preserved copy](../../experiments/2026/pipeline-performance/outputs/gpu-recovery-investigation-v1/gpu-event.ips) is retained with the investigation.

The working database has **12 failed reviews**, all without a committed attempt: four report `Caused GPU Hang`, and eight report collateral `InnocentVictim` discard errors. They contain 1,537–4,806 characters; they are not the explicitly quarantined Unicode/context-risk sources. Error records and source hashes are preserved in [original failures](../../experiments/2026/pipeline-performance/outputs/gpu-recovery-investigation-v1/original-failures.json). The error surfaced at `mx.async_eval`, which can observe failure of earlier asynchronous GPU work; that Python line alone does not locate the bad GPU operation.

No out-of-memory error is recorded here. There is no basis to attribute this event specifically to text length, thermal throttling, a hardware defect, or lack of separate GPU memory.

## Closely matching upstream report

[oMLX issue #4224](https://github.com/jundot/omlx/issues/4224) reports the same firmware reason, signature and data-master value, alongside Hang and InnocentVictim errors during multi-engine execution. That was an M3 Ultra workload, so it is supporting evidence rather than proof about this M5 Ultra.

The merged [oMLX fix #4637](https://github.com/jundot/omlx/pull/4637) keeps private worker streams but shares their underlying Metal command queue. Its reported A/B eliminated resets during a bounded test on MLX 0.32.4. It requires a native extension accessing private MLX fields; this is not an available Python configuration switch. A short successful test is not a guarantee of long-run stability.

Our installed version is also MLX **0.32.4**, with mlx-lm **0.32.2**. [MLX's versioned backend source](https://github.com/ml-explore/mlx/blob/v0.32.4/mlx/backend/metal/device.cpp#L304) creates a command queue for each command encoder. Our production factory makes a separate thread-local stream for each worker. That connection makes multi-queue submission a useful hypothesis to test. Sharing one stream object across concurrent Python threads is not the same change: the installed API documents thread-unsafe streams as requiring the caller to avoid races. The proposed workaround would require separate correctness, throughput and endurance checks.

The display-interactivity watchdog workaround discussed in [MLX #3267](https://github.com/ml-explore/mlx/issues/3267) concerns a different error (`ImpactingInteractivity`). The local report identifies a firmware lockup, so no watchdog environment variables were changed.

## Bounded replay

A fresh process replayed the exact 12 affected sources plus eight accepted controls. The source panel was identical across one-worker/batch-four and five-worker/batch-four variants, repeated in reverse order on the second pass. Each variant used the original frozen model, prompts, constrained decoder and retry policy.

All four traversals completed: **80 review decisions and 88 model attempts** passed source-span, seed and selection replay checks. The 12 affected sources completed with both worker counts, with no unresolved decisions in this panel. See [panel](../../experiments/2026/pipeline-performance/outputs/gpu-recovery-investigation-v1/panel.json), [replay manifest](../../experiments/2026/pipeline-performance/outputs/gpu-recovery-investigation-v1/replay/manifest.json), and [summary](../../experiments/2026/pipeline-performance/outputs/gpu-recovery-investigation-v1/replay/summary.json).

This does not reproduce the 47-hour history and cannot prove multi-worker execution safe or establish the root cause. The error is not immediately repeatable on these reviews. Rates from this deliberately selected diagnostic panel should not be treated as catalogue throughput estimates.

## Runner correction

The old runtime-error path marked every affected review as failed, or retained its greedy result as a final unresolved selection if a retry failed. For a discarded command buffer, that converts an execution failure into a review-level outcome.

The production coordinator now distinguishes Metal command-buffer execution errors from ordinary input/decoding errors:

- Stop dispatch and terminate the stage after draining current calls; no in-process retry with potentially affected GPU caches.
- Keep affected unfinished reviews pending, retaining committed greedy/retry attempts for fresh-process resume. Do not create a failed or unresolved selection solely because a command was discarded.
- Append source IDs/hashes, attempt names, temperatures, seeds, worker identity and errors to `segmentation-device-errors.jsonl`. Raw review text is not copied into that log.
- Preserve existing handling for ordinary bad-input errors and other runtime failures. Previously stored failure rows are not silently deleted or rewritten.

**62 tests pass**, including injected Hang/InnocentVictim errors during greedy and retry calls, checking no false selections, preserved attempts, diagnostics and resume. This tests coordinator recovery semantics; it does not simulate or fix a real firmware reset.

## Practical next steps

For this occurrence, restart in a **fresh process** with the same command plus `--retry-errors`. That includes the 12 existing failed rows as well as all remaining pending reviews, while preserving earlier completed work:

```sh
REPO_DIR=/Users/danielperry/Developer/repos/steam-natural-search
"$REPO_DIR/06_review-segmentation/.venv-llm/bin/python" -u \
  "$REPO_DIR/13_review-pipeline/segment.py" \
  --run "$REPO_DIR/datasets/2026-mid-refresh/outputs/catalogue-v1" \
  --workers 5 --batch-size 4 --retry-errors
```

An optional supervisor that restarts a fresh process only for identified device failures, with a delay and strict retry cap, would reduce unattended downtime. It is not implemented here, and should stop rather than loop indefinitely on repeated failures. A conservative diagnostic alternative is one worker, which removes concurrent worker queues; it is not a guarantee against every GPU failure.

The most targeted prevention experiment is the shared-command-queue approach above, retaining private streams. It should remain an opt-in experiment until validated over substantial running time. No libraries, OS settings, driver variables or native extensions were changed in this investigation. The software/model recipe remains pinned.

The production sidecar is unchanged at **4,296,352 attempts and 3,842,950 selections**, with segmentation status still **failed**. It was not resumed, and its 12 existing failure records remain intact.
