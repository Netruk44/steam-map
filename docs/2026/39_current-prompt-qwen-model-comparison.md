
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Current-prompt Qwen model comparison

The requested comparison is complete: **Qwen3.5-9B** and **Qwen3.6-35B-A3B MoE**, both without thinking, against the saved **Qwen3.8-27B MLX** reference. The MoE is the stronger candidate to investigate next: its primary run is approximately **3× faster than 27B**, with fragmentation diagnostics much closer to 27B than to 9B. It still has meaningful over- and under-segmentation failures. The updated prompt does not resolve the 9B model's recurring extreme fragmentation.

[Open the three-column split-location report](../../experiments/2026/segmentation-models/outputs/current-prompt-models-v1/report/index.html) · [Metrics and provenance](../../experiments/2026/segmentation-models/outputs/current-prompt-models-v1/report/metrics.json) · [Source/prompt audit](../../experiments/2026/segmentation-models/outputs/current-prompt-models-v1/report/verification.json) · [Viewer Unicode/coverage audit](../../experiments/2026/segmentation-models/outputs/current-prompt-models-v1/report/viewer-verification.json).

Date: October 30, 2026. All new inference ran locally on the M5 Ultra, sequentially, using existing MLX/Python dependencies. The RTX 5090 was not needed for this comparison. No embeddings, database records or existing map profiles were changed.

## Frozen comparison

The panel is the same **512 ordinary reviews** used by the throughput benchmark, plus its **32 separately selected long/Unicode stress reviews**. Primary membership is uniformly drawn from the existing 63-game/20,500-review bank; it is not a representative sample of the full catalog. Stress cases remain separate in every summary. Historical examples can overlap prompt-development cases, so this is a paired practical comparison, not an untouched accuracy benchmark.

The system prompt is the current clarified version (`bc3848f747ec97c8adb5fa38c90070fb95a9560c2755ee0eac8aed7ffe712765`), rather than the old system instructions used by the earlier 9B experiments. All models receive the same semantic messages and one synthetic example, punctuation/line candidate positions, greedy boundary-ID decoding, seed 0, thinking disabled, 131,072-token context allowance, 16,384-token output budget and 256-token prefill steps. The existing source-preserving grammar and generation engine are frozen without inference changes.

Each model uses its own native tokenizer/chat template. Native serialization and token counts can differ even though the instructions, example and review content are identical. The audit independently re-renders each native prompt and verifies its token stream, rather than forcing 27B serialization onto the other checkpoints. All conditions use pinned MLX 4-bit conversions. Model version, total size, architecture and native formatting change together; this does not isolate the effect of MoE architecture alone.

| Model | Pinned MLX revision | New inference |
| --- | --- | --- |
| Qwen3.5-9B | `8b2b98c00a6b4d291155e4890773ca8f769aee53` | 544 reviews |
| Qwen3.8-27B reference | `10c35caafbb80f7dc6a7a432cdd11af10a6d4818` | Existing matching partitions reused |
| Qwen3.6-35B-A3B | `38740b847e4cb78f352aba30aa41c76e08e6eb46` | 544 reviews |

The [MoE model](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) has about 35B total parameters and 3B activated; the [MLX conversion](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit) is approximately 20.4 GB. Its files were downloaded at the pinned revision and checked against published LFS hashes. The existing 9B files were rechecked before loading. All new results completed without failures. The 27B comparison is the local MLX result, not the CUDA/NF4 variant.

## Primary results: 512 ordinary reviews

| Model | Total sections | Reviews left whole | Median section characters | Near-all-candidate reviews | Many-short-section reviews | Time for primary loop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 9B | 2,476 | 110 | 54 | 34 | 46 | 143.8 s |
| 27B reference | 1,357 | 261 | 102 | 0 | 4 | 376.6 s |
| 35B-A3B MoE | 1,270 | 279 | 105 | 2 | 5 | 127.9 s |

The 9B loop is approximately **2.62×** the throughput of 27B; the MoE loop approximately **2.94×**. These are useful observed replacement costs, not a controlled hardware benchmark. New-model loops persist full trace files and perform additional audits; the 27B timing comes from the existing matched 512-review benchmark with lighter logging. Loading and three warmups are excluded. Primary mean recorded case times are **0.279 / 0.735 / 0.248 seconds** for 9B / 27B / MoE. Stress reference timing comes from the historical full-bank run and is not presented as a matched throughput claim.

Diagnostic thresholds were saved before inference:

- Near-all candidates: select at least 90% of available positions, where at least ten exist.
- Many short sections: at least three sections shorter than 40 trimmed characters, making up at least half the review's sections.
- Relative count flag: at least six sections and at least three times the 27B count.
- Under-splitting candidate: leave a review whole where 27B has at least four sections.

These flags identify inspection cases, not automatic semantic errors. In particular, a higher section count can correct a reference under-split. Many legitimately short source reviews also have short sections, so the count of all short sections is not an error rate.

## Separate stress results: 32 reviews

| Model | Total sections | Reviews left whole | Median section characters | Near-all-candidate reviews | Many-short-section reviews |
| --- | ---: | ---: | ---: | ---: | ---: |
| 9B | 1,128 | 4 | 48 | 7 | 5 |
| 27B reference | 264 | 18 | 215 | 0 | 0 |
| 35B-A3B MoE | 391 | 10 | 185 | 0 | 0 |

The MoE's aggregate stress diagnostics are considerably less fragmented than 9B's, but do not rule out isolated long-review failures. It has eight relative-count flags on stress reviews; some represent useful extra coverage and others excessive splitting. More sections alone cannot distinguish them.

## Split-location agreement

| Pair | Exact primary review partitions | Primary boundary-offset F1 agreement | Exact stress partitions |
| --- | ---: | ---: | ---: |
| 9B vs 27B | 161/512 (31.4%) | 49.8% | 6/32 |
| MoE vs 27B | 299/512 (58.4%) | 66.7% | 10/32 |
| 9B vs MoE | 158/512 (30.9%) | 47.0% | 5/32 |

The three constructions produce meaningfully different boundaries. Neither exact partition equality nor matching-offset F1 is semantic accuracy: the 27B reference is not ground truth, and all models can make different reasonable cuts. The viewer shows all three partitions and a shared original-source marker view at exact Unicode code-point offsets.

## Representative findings

**9B retains the earlier failure mode.** On [long No Place Like Home](../../experiments/2026/segmentation-models/outputs/current-prompt-models-v1/report/index.html#case-1472660-125504572), counts are **171 / 13 / 15** for 9B / 27B / MoE. The 9B cuts include standalone series names and dependent clauses, rather than independently understandable assessments. The MoE stays near the reference's broader groupings. On [long Graveyard Keeper](../../experiments/2026/segmentation-models/outputs/current-prompt-models-v1/report/index.html#case-599140-197267325), counts are **192 / 11 / 14**; the 9B even splits the opening heading into fragments such as its first adjective. These are substantial fragmentation failures, not merely alternative paragraph groupings.

**More MoE sections can be useful.** On [another Graveyard Keeper review](../../experiments/2026/segmentation-models/outputs/current-prompt-models-v1/report/index.html#case-599140-204065975), counts are **130 / 1 / 19**. The source discusses inventory restrictions, dungeon progression, vendor tiers, quests, fishing and other distinct subjects. The MoE groups those assessments while 27B leaves the entire 6,393-character review whole. The 9B produces dependent fragments such as a standalone transition phrase. The MoE's relative-count flag here is not evidence that its 19-section partition is worse than the whole-review reference.

**MoE can still over-split.** [Beat Saber](../../experiments/2026/segmentation-models/outputs/current-prompt-models-v1/report/index.html#case-620980-188155109) gives **20 / 6 / 20** sections. The MoE separates a price assumption from the sentence it qualifies and breaks a frequency expression into dependent pieces. This is one of its two primary near-all-candidate cases. [Watch_Dogs 2](../../experiments/2026/segmentation-models/outputs/current-prompt-models-v1/report/index.html#case-447040-193663867), **14 / 8 / 13**, similarly separates qualifiers and linked praise. On [long My Time at Portia](../../experiments/2026/segmentation-models/outputs/current-prompt-models-v1/report/index.html#case-666140-45314390), **40 / 1 / 116**, MoE is substantially more fragmented than either alternative, including splitting a short playtime statement from its continuation. Its low short-section fraction does not automatically catch this context loss.

**MoE can also under-split.** It leaves [a Watch_Dogs 2 aspect checklist](../../experiments/2026/segmentation-models/outputs/current-prompt-models-v1/report/index.html#case-447040-183603716) whole while both other models make 13 groups. It also leaves [a Bartender VR Simulator review](../../experiments/2026/segmentation-models/outputs/current-prompt-models-v1/report/index.html#case-704300-138437117) whole despite separate compatibility and play-space comments. There are eight primary whole-versus-split flags. Some other 27B/9B partitions are themselves too fine, so these require contextual inspection rather than accepting the reference count automatically.

## Interpretation and next use

The 9B result does not support replacing 27B with that checkpoint under the current prompt: severe fragmentation remains common. The MoE merits further use as a candidate because it combines a large observed speedup with far fewer extreme fragmentation cases and useful corrections to some 27B whole-review outputs. It should not yet be described as a universally better segmentation policy or silently adopted as the production default.

The next representation check, if pursued, should use a sufficiently populated matched game/review bank and compare the resulting snippet pages/game vectors with the 27B control. A small subset of substantive cases can be discussed through chat; no per-point annotation exercise is necessary. No additional embedding or map experiment was launched here. A later CUDA throughput test can be prepared after deciding whether these MoE partitions are useful; there was no need to retain the rented GPU idle for this local study.

## Reproduction and verification

Experiment output: `06_review-segmentation/outputs/current-prompt-models-v1`. `plan.json` records input hashes, checkpoint pins, thresholds and frozen inference code. Each model stores an exclusive run identity, per-review atomic result files and a small incremental index, allowing compatible interrupted runs to resume. Three warmups are excluded from primary time. Completed benchmark/reference sources remain unchanged.

Preparation uses a new output directory. New inference needs Metal access:

```sh
06_review-segmentation/.venv-llm/bin/python 06_review-segmentation/compare_current_models.py prepare --base PATH
06_review-segmentation/.venv-llm/bin/python -u 06_review-segmentation/compare_current_models.py execute --base PATH
06_review-segmentation/.venv-llm/bin/python 06_review-segmentation/report_current_models.py --base PATH
```

The audit checked **1,632 native prompts/token streams and lossless partitions**, including reference reuse. It re-rendered prompts with thinking disabled, checked each model's own tokenization, decoded generated JSON traces, replayed candidate IDs, validated UTF-8/source spans and required complete matched membership. The exact inline report JSON round-tripped successfully, including reviews containing HTML-like text.

The viewer verification rendered all **1,632 model/review combinations** in a mocked DOM, checking visible source reconstruction, exact code-point slicing including Unicode art, shared markers, empty filters, role/sort/flag controls and navigation. JavaScript syntax passed. This is programmatic verification, not browser visual inspection. The report is self-contained, uses no fetch requests or external assets, and provides no annotation forms.
