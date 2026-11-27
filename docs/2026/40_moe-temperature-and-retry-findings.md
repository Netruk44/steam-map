
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# MoE low temperatures and bounded retry selection

Low temperatures sometimes produce a better alternative, but **agreement and a median section count do not reliably identify that alternative**. Several known failures are extremely stable. The planned guarded retry policies are cheap on this bank, yet their selected changes are limited and remain imperfect. Keep the greedy default for now; retain sampled alternatives as inspection and stability diagnostics.

[Open the split-location comparison](../../experiments/2026/segmentation-models/outputs/moe-temperature-v1/report/index.html) · [Metrics](../../experiments/2026/segmentation-models/outputs/moe-temperature-v1/report/metrics.json) · [Source/prompt audit](../../experiments/2026/segmentation-models/outputs/moe-temperature-v1/report/verification.json) · [Viewer audit](../../experiments/2026/segmentation-models/outputs/moe-temperature-v1/report/viewer-verification.json).

Date: October 30, 2026. This follows the [current-prompt three-model comparison](39_current-prompt-qwen-model-comparison.md). No segmentation defaults, embeddings, database records or map profiles were changed. Analysis uses the completed local run; no additional inference or cloud GPU is needed.

## Frozen experiment

Qwen3.6-35B-A3B, pinned MLX 4-bit revision `38740b847e4cb78f352aba30aa41c76e08e6eb46`, ran with thinking disabled and the same one-shot prompt, source, tokenizer, native chat template and boundary-ID grammar as its earlier greedy run. The system prompt SHA-256 is `bc3848f747ec97c8adb5fa38c90070fb95a9560c2755ee0eac8aed7ffe712765`.

The 128-review panel contains **18 targeted primary cases**, **78 ordinary controls** and **32 separate stress cases**. Targets include all previously flagged MoE primary cases and every case caught by the source-only runtime trigger below. Controls are selected deterministically from unflagged primary reviews, equally split between 39 whole-review and 39 split outputs. This enriched panel is useful for failure inspection, not a population estimate of segmentation quality.

Every review received a fresh greedy control and three seeds at each of **T=0.1, 0.2 and 0.3**: **1,280 new outputs**, all complete and source preserving. All 128 fresh greedy outputs reproduce the earlier boundary lists **and generated token streams exactly**. A repeated positive-temperature probe also reproduces its token stream and response.

Positive-temperature sampling uses categorical probabilities from allowed logits divided by temperature, after applying the source-preserving grammar. There is no top-p, top-k or repetition penalty. Forced tokens consume no RNG. The per-review seed is derived from the base seed and case ID, so execution order does not change it. Seeds are independent within each temperature but paired across temperatures: the nine sampled conditions are not nine independent draws.

The ten condition loops total approximately **583.5 seconds**, excluding checkpoint startup and the repeated-seed probe. Context/output limits remain 131,072/16,384 tokens with 256-token prefill steps and the frozen 72-GiB MLX allocation cap.

## How much changes?

These counts measure exact boundary-list changes, not semantic errors or improvements. “Any change” is the union across the three seeds at that temperature.

| Group | Temperature | Changed versus greedy, seeds 0 / 1 / 2 | Any change | All three seeds agree |
| --- | ---: | ---: | ---: | ---: |
| Targeted primary, 18 | 0.1 | 2 / 2 / 1 | 4 | 14 |
| Targeted primary, 18 | 0.2 | 5 / 3 / 5 | 9 | 9 |
| Targeted primary, 18 | 0.3 | 5 / 5 / 8 | 12 | 6 |
| Ordinary controls, 78 | 0.1 | 13 / 9 / 12 | 16 | 65 |
| Ordinary controls, 78 | 0.2 | 18 / 12 / 13 | 24 | 57 |
| Ordinary controls, 78 | 0.3 | 22 / 14 / 15 | 30 | 49 |
| Separate stress, 32 | 0.1 | 7 / 10 / 7 | 12 | 20 |
| Separate stress, 32 | 0.2 | 11 / 13 / 9 | 16 | 16 |
| Separate stress, 32 | 0.3 | 13 / 14 / 11 | 19 | 13 |

Higher temperature exposes more alternatives, including changes to ordinary controls. That does not establish a generally better temperature. Some changes correct fragmentation; others introduce it.

## Representative cases

The section counts below are seed 0 / 1 / 2. The viewer exposes their actual split locations and the saved 27B comparison as context, not ground truth.

| Review | Greedy | T=0.1 | T=0.2 | T=0.3 |
| --- | ---: | ---: | ---: | ---: |
| Beat Saber `188155109` | 20 | 20 / 11 / 20 | 20 / 11 / 5 | 20 / 11 / 5 |
| Watch_Dogs 2 `193663867` | 13 | 5 / 7 / 13 | 5 / 7 / 13 | 5 / 7 / 13 |
| Bartender VR `138437117` | 1 | 1 / 1 / 1 | 1 / 1 / 1 | 1 / 1 / 1 |
| Watch_Dogs 2 checklist `183603716` | 1 | 1 / 1 / 1 | 1 / 1 / 1 | 1 / 13 / 1 |
| Portia stress `45314390` | 116 | 116 / 116 / 116 | 116 / 116 / 116 | 26 / 116 / 116 |

**Partial repair can still lose context.** [Watch_Dogs 2](../../experiments/2026/segmentation-models/outputs/moe-temperature-v1/report/index.html#case-447040-193663867) has a greedy 13-section partition that separates “although it doesn't carry that potential to the end,” from its conclusion, and splits a list of voice acting, writing and facial movements. The five- and seven-section alternatives keep those phrases together. The planned medoid/count-median policy selects seven sections, but still ends a section with “but the most important of them all,” before starting the mission-design assessment. It also separates the final “but overall” qualification from the optimization comment. Fewer cuts help here without fully solving the problem.

**Flags can disappear after a very small change.** On [Counter-Strike 2 `199958693`](../../experiments/2026/segmentation-models/outputs/moe-temperature-v1/report/index.html#case-730-199958693), four sections become three. The last two fragments join into “dont waste your time, the dark side will take over...”, while “Shit game,” remains separate. This clears the many-short-sections threshold, but is weak evidence of a useful semantic repair.

**Stable under-splits remain.** [Bartender VR](../../experiments/2026/segmentation-models/outputs/moe-temperature-v1/report/index.html#case-704300-138437117) stays whole in all nine samples despite distinct learning, headset compatibility and play-space assessments. On the [Watch_Dogs checklist](../../experiments/2026/segmentation-models/outputs/moe-temperature-v1/report/index.html#case-447040-183603716), only T=0.3 seed 1 produces the natural 13 heading groups. The other eight outputs stay whole. Consensus would reject this useful alternative.

**Stable over-splits remain too.** [Portia](../../experiments/2026/segmentation-models/outputs/moe-temperature-v1/report/index.html#case-666140-45314390) repeats the exact same 116-section partition in eight of nine samples, including the dependent playtime continuation identified earlier. T=0.3 seed 0 produces 26 broader groups, keeping commissions, resource gathering and combat discussions together. It is still imperfect, including a standalone “Tl:dr :” section. The current runtime trigger misses the 116-section failure entirely: neither near-all boundary density nor the fraction of short sections crosses its threshold. A median/majority selector would also favor the repeated 116-section result if all samples were available.

**Early stopping can preserve a bad output.** [Beat Saber](../../experiments/2026/segmentation-models/outputs/moe-temperature-v1/report/index.html#case-620980-188155109) produces the same 20-section fragmentation at seed 0 for all three temperatures. The planned retry protocols therefore stop at their first agreement with greedy. Other seeds produce 11 or five sections, but choosing those seeds after seeing this case would not validate a general policy.

**Sampling can introduce fragmentation.** [Roots of Pacha `182022186`](../../experiments/2026/segmentation-models/outputs/moe-temperature-v1/report/index.html#case-1245560-182022186), an ordinary control, changes from five to ten sections at T=0.2 seed 0. It creates fragments such as “the control,” and “my char etc overall great game”. The other two T=0.2 seeds retain the greedy partition. This is one concrete reason to avoid replacing greedy with a blanket low-temperature run.

## Retry policy replay

The frozen guarded trigger uses only source text and the model's own greedy output:

- No boundaries, with at least eight available candidates and at least 240 source characters.
- At least ten candidates, with at least 90% selected.
- At least three sections shorter than 40 trimmed characters, making up at least half the sections.

It catches **11 of the full 512 primary reviews**. All 11 were included in this experiment, so replay over the full primary bank is exact; the other 501 outputs stay unchanged. The targeted panel can include reference-relative flags for inspection, but the runtime policy never consults 27B.

The two protocols were frozen before inference: retry at T=0.2 seed 0, then seed 1 if needed; or T=0.1 seed 0, then T=0.3 seed 1. Stop if the first retry exactly agrees with greedy. Otherwise select from greedy and both retries, preserving an actual observed partition:

- **Medoid:** smallest summed Jaccard distance between boundary sets.
- **Count median:** closest to the median number of boundaries, breaking ties by medoid distance.
- **Exact majority:** choose a repeated partition; retain greedy when all disagree.

Duplicate samples keep their voting weight. Unresolved ties favor greedy. No offsets are averaged and no hybrid segmentation is constructed.

| Frozen protocol | Selector | Extra calls | Changed reviews / 512 | Flags remaining / 11 | Added recorded case time |
| --- | --- | ---: | ---: | ---: | ---: |
| T=0.2, seeds 0 then 1 | Medoid or count median | 15 | 2 | 9 | 4.56 s |
| T=0.2, seeds 0 then 1 | Exact majority | 15 | 0 | 11 | 4.56 s |
| T=0.1 seed 0, then T=0.3 seed 1 | Medoid or count median | 12 | 1 | 10 | 3.73 s |
| T=0.1 seed 0, then T=0.3 seed 1 | Exact majority | 12 | 0 | 11 | 3.73 s |

The two changed outputs in the first protocol are Watch_Dogs 2 and Counter-Strike 2, discussed above. Flag removal is not two confirmed quality repairs. The mixed-temperature protocol only changes Watch_Dogs 2. In the separate 32-review stress set, both protocols make five extra calls and change no outputs.

For the T=0.2 policy, call overhead is **15 / 512 = 2.93%**. Saved inference-time overhead is **4.5626 / 126.9512 = 3.59%**, relative to summed primary greedy case time. These are replayed case times, excluding model loading, process startup and production orchestration. They are not a separately measured end-to-end production run.

A literal “empty boundary list or near-all” trigger would catch **281 / 512 = 54.9%** of primary reviews: 279 whole reviews plus two near-all cases. One or two retries would add **281–562 calls**, or **54.9–109.8%**. Zero boundaries means one intact source section, and is often valid. The bounded panel does not cover all 281, so only these call-count bounds—not their selection outcomes—are established.

As secondary sensitivity analysis, every same-temperature unordered pair of the three seeds was replayed, rather than reporting a favorable pair alone. Medoid/count-median selections change **0–3 of 512** reviews and clear **0–2** flags depending on the pair; exact-majority selections change **0–2** and clear **0–1**. Extra calls range from 12 to 16. These exploratory results show seed sensitivity, not a validated best-seed choice.

## Decision and verification

Keep temperature zero as the default. Low-temperature retries are useful for exposing candidate partitions and locating instability; they do not reliably detect or repair stable semantic errors. A count median is especially weak as a quality criterion because both whole-review under-splits and severe fragmentation can dominate the repeated outputs. The next useful selection improvement would need to assess whether passages preserve their dependent context and distinct subjects, rather than infer quality from agreement alone. This experiment does not establish a preferred nonzero temperature or require another broad inference run.

`plan.json` freezes membership, templates, code hashes, settings, seeds, triggers and selector protocols. The analysis audits 1,280 new and 128 saved baseline outputs, reconstructs native prompts and token IDs, verifies generated constrained traces, checks exact source spans and matches fresh greedy token streams. The inline HTML JSON round-trips exactly. Six focused tests cover trigger thresholds, early stopping, repeated votes, selection of an observed partition and per-review seed derivation.

The offline report uses local JavaScript without fetch requests. Programmatic viewer verification checks **6,912 rendered comparison cards**, all 128 case links, Unicode code-point offsets, source coverage, filters and navigation. This is a mocked-DOM audit, not browser visual inspection. No annotation forms are required.

To rebuild the analysis from saved outputs, from the repository root:

```sh
06_review-segmentation/.venv-llm/bin/python 06_review-segmentation/analyze_moe_temperatures.py
06_review-segmentation/.venv-llm/bin/python -m unittest discover -s 06_review-segmentation/tests -p test_moe_temperature_math.py -v
```

The viewer audit is exported as `verifyViewer(source, payload)` by `06_review-segmentation/verify_moe_temperature_viewer.mjs`, using Node's built-in `vm`. Its saved verification records hashes of the viewer, data and verifier. Raw generated conditions and frozen inputs are retained unchanged under `06_review-segmentation/outputs/moe-temperature-v1`.
