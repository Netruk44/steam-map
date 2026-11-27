
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Production segmentation with shared-weight workers

2026-10-31. Integrates the accepted [worker/batch configuration](50_worker-and-batch-tuning.md), retaining constrained decoding after the [readback ablation](52_constrained-decoding-throughput-ablation.md).

`13_review-pipeline/segment.py` now supports **`--workers 5 --batch-size 4`** on the existing working dataset. The full catalogue was not resumed during implementation.

```sh
06_review-segmentation/.venv-llm/bin/python -u 13_review-pipeline/segment.py \
  --run datasets/2026-mid-refresh/outputs/catalogue-v1 \
  --workers 5 --batch-size 4
```

To import source updates before resuming, add `--db datasets/2026-mid-refresh`. The existing source-sync/version-invalidation rules apply. Worker and batch counts can change between invocations without changing the frozen model, prompts, target-rate policy, temperatures, retry seeds or packing settings. Saved attempts and completed selections are reused.

## Execution and durability

- One evaluated model is shared by persistent submitting threads. Each thread owns its tokenizer, Metal stream, grammar state, PRNGs, prefix cache and bounded review-prompt cache. Model weights are not independently loaded per worker.
- A 128-source window is ordered by actual marked-prompt length, then dispatched as bounded batches to available workers. There is at most one generation call in flight per worker. Each worker stays with its source batch through missing retries, preserving prompt-cache locality; it then takes another batch. All reviews are streamed from indexed keyset queries rather than loaded into memory.
- The main thread is the only SQLite reader/writer. Successful returned attempts commit individually **before** another generation call is dispatched to that worker. Partial saved greedy/retry attempts from earlier invocations are not overwritten or regenerated.
- Retry gating, both fixed T=0.7 seeds, closest-target selection, in-band replacement requirement and unresolved fallback remain the existing policy. No-candidate reviews retain their explicit whole-review derivation without model inference. Quarantined sources stay excluded.
- Ctrl-C stops new dispatch, waits for active bounded GPU calls, commits their returned attempts, and leaves the stage interrupted. A review whose remaining retries were not dispatched stays pending; its committed attempts are reused on resume. Already finished reviews retain their selections. The original SIGINT handler is restored on exit. A force-killed process retains earlier committed results but may lose its current unreturned GPU calls.
- An ordinary batch input error is retried as individual calls to isolate the bad source. Failed greedy inference is retained as failed; a failed retry retains the valid greedy partition as unresolved. Runtime/allocator errors stop dispatch and drain other active calls before failing the stage.
- Execution settings and implementation hashes are recorded separately in `segmentation_execution_history`, exposed by `status.py`, and attached to new model attempts. The pinned original sampler identity remains unchanged. `segmentation-progress.json` also reports worker and batch counts; tqdm uses smoothing zero.

Counts default to **one worker × one review**, preserving the existing serial CLI behavior. Either count above one selects the tested common-prefix/retry-cache batch decoder (1,024-token batched prefill, asynchronous forward submission and grouped cache snapshot evaluation). `--execution baseline|prefix|prefix-retry` selects the serial decoder only; no extra execution flag is needed for worker mode. Supported counts are one through eight workers and batch sizes 1/2/4/8/16.

The optional `resolve.py` 27B pass stays serial and rejects non-default worker/batch arguments. Full `--save-traces` output is supported for new worker-generated attempts, retaining native prompt text/token IDs, generated token steps, allowed-token counts, small allowed-logit lists and source spans. As before, trace storage is part of the frozen recipe and cannot be enabled midway through a dataset pinned without it.

Changing batch size can change minor numerical decisions and resulting partitions, as accepted in the experiments. The runner does not redo already completed reviews to homogenize their execution configuration. This is a static batched decoder with multiple submitters; it does not adopt the experimental unconstrained decoder or continuous refill implementation.

## Validation

**60 tests pass.** New tests use real SQLite with injected GPU calls to check serial-equivalent decisions, worker thread ownership, same-worker retries, saved-attempt reuse after changing counts, interruption after greedy and retry calls, actual SIGINT handling, ordinary bad-review isolation, runtime-failure fallback, failed-review retry, semantic-pin compatibility, initialization failure, no-candidate bypass and exact membership across multiple 128-source windows.

The real-model CLI check used an isolated sidecar with **146 primary reviews plus one explicitly quarantined source**, combining the uniform panel with long/retry diagnostics. It preloaded a prior completed selection and partial old attempts, sent SIGINT to the actual 5×4 CLI after attempts were committed, and resumed the same command. Results:

- **43 saved attempts** at interruption remained byte-for-byte unchanged after resume, including three preloaded attempts.
- **105 reviews** were still pending after interruption; the resumed run completed all 146 primary reviews: **141 accepted and five unresolved**.
- Independent replay checked **170 attempts**, legal candidate IDs, exact source coverage, per-review seeds/temperatures and complete target-selection decisions.
- The previously completed selection was unchanged; the quarantined source acquired no attempts.
- A completed rerun with different counts (3×2) exited without loading weights or generating more results.
- The production sidecar stayed interrupted at **149,462 attempts and 133,514 selections**.

See [real CLI validation](../../experiments/2026/pipeline-performance/outputs/production-workers-smoke-v1/validation.json), [interruption log](../../experiments/2026/pipeline-performance/outputs/production-workers-smoke-v1/interrupted.log), and [resume log](../../experiments/2026/pipeline-performance/outputs/production-workers-smoke-v1/resumed.log). The deliberately raised `KeyboardInterrupt` traceback in the interruption log is expected.

An additional four-review real-model check with full tracing enabled validated eight attempts, including native prompt hashes, prompt-token hashes, generated-step counts and source offsets; see [trace validation](../../experiments/2026/pipeline-performance/outputs/production-workers-smoke-v1/trace-validation.json).

`verify_worker_runner.py` reproduces the main bounded integration check using retained experiment panels and a fresh output directory. It never runs the production source directory through segmentation. The test is a functional interruption/resume check, not a new catalogue throughput estimate; initialization and short-run tails affect its timings. No environments, dependencies or model downloads were added.
