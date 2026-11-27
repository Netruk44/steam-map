
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Full-review checkpoint bottleneck and incremental resume

The all-review run's low aggregate CPU use hid a single-core serialization bottleneck. A bounded live diagnosis found the segmenter using approximately 99% of one CPU core while rewriting an ever-growing results file after every review. Model execution itself remained at essentially the pilot's speed: about 0.77 seconds per fresh review.

Isolated serialization measurements using copies of real saved records were:

| Completed reviews | Pretty aggregate size | Serialization time |
| --- | ---: | ---: |
| 1,000 | 18.2 MB | 0.14 s |
| 3,137 | 55.4 MB | 0.46 s |
| 13,666 | 260.2 MB | 2.11 s |

The per-review full-file rewrite makes cumulative checkpoint work quadratic in review count. CPU serialization, Unicode conversion and file writing separate the GPU calls. A two-second native stack sample showed Python iteration, integer formatting, Unicode escaping and joining consistent with this code path. The pilot runtime extrapolation did flag non-linear checkpoint overhead, but the larger launch still used the original writer; it should have been replaced before scaling.

## Storage-only fix

`incremental_checkpoints.py` appends one compact, checksummed row for each new review. The existing individual result file is still written immediately. A compact aggregate snapshot remains available for downstream tools, with a cadence of 100 reviews or 60 seconds, plus forced snapshots on completion and graceful interruption. Appending does not traverse prior review records.

On an isolated copy containing 13,818 existing reviews, append time averaged **0.066 ms per new review** over fifty additions. The final compact snapshot took **0.543 seconds** and occupied 116.2 MB. This measures checkpoint work, not an end-to-end throughput guarantee or GPU-utilization target.

`run_incremental_segments.py` imports the existing frozen segmenter and substitutes its storage function. Model loading, greedy decoding, candidate grammar, templates, source membership and generation settings remain unchanged. Original inference files are not edited. The original aggregate and exact writer source copies are retained, with hashes and provenance in `checkpoint_io`. The wrapper refuses overlapping segmenters and uses an exclusive writer lock.

Recovery replays committed rows and rejects source-order changes, gaps, checksum failures and conflicting duplicate history. Identical duplicate committed rows are idempotent. An unfinished final line is archived and truncated; completed corrupt lines are rejected. Interrupted appends roll back before a final snapshot is written.

## Applied migration

The user approved a graceful stop/resume. The original segmenter and controller exited, saving **13,871 completed reviews**. The replacement controller PID is recorded in `12_plotly-map/outputs/bounded-map-all.pid`. The run resumes segmentation and then embeds the remaining inputs; it does not start map analysis or ongoing monitoring.

The saved completed prefix was compared exactly against the historical checkpoint, together with the complete inference identity and all frozen-file hashes. New journal entries were checked for source order and checksums. Seven checkpoint tests cover periodic/final snapshots, process-interruption recovery, torn lines, duplicate replay, corrupted/gapped history, elapsed-time flushing and interrupted appends. The existing frozen inference implementation remains the authoritative model code.

See the [resume documentation](../../12_plotly-map/README.md#incremental-checkpoints-for-large-resumptions). During inference, `progress.json` and `results.journal.jsonl` advance immediately; aggregate `results.json` can lag by the snapshot interval. At completion the aggregate is fully materialized for the unchanged embedding collector.
