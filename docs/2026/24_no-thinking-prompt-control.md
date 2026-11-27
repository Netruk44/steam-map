
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Revision 2 prompts with thinking disabled

Date: 2026-10-28. This completes the matched control proposed in [the thinking comparison](23_thinking-prompt-revisions.md): the same Qwen3.8-27B checkpoint, all 30 original reviews, one-shot demonstrations, revision 2 prompts, copy/ID boundary constraints, greedy final decoding, 131,072-token context budget, 16,384-token ID budget and 48 GiB MLX limit, with thinking disabled. The installed environments and weights were reused. No database records or embeddings were changed.

Both methods completed all 30 reviews. All **60 new outputs** preserve the original source exactly. The current `llm-section-system.txt`, `llm-section-copy.txt` and unchanged ID template match the saved revision 2 thinking templates byte for byte. Generation used the unchanged historical no-thinking runner, which explicitly supplies `enable_thinking=False` to the native chat template. It does not generate a reasoning phase.

[Open the matched comparison](../../experiments/2026/segmentation-models/outputs/llm-thinking-v1/no-thinking-control/index.html). The four default columns show copy without/with thinking, followed by IDs without/with thinking. All 28 comparable conditions remain selectable, including the earlier local/cloud and BERT/BART outputs. The earlier 26-condition report is retained unchanged.

## Results

| Method | Thinking sections / whole reviews | No-thinking sections / whole reviews | Identical partitions | Thinking / no-thinking case minutes |
| --- | ---: | ---: | ---: | ---: |
| Copy | 148 / 9 | 105 / 16 | 12/30 | 38.5 / 5.9 |
| IDs | 158 / 7 | 275 / 11 | 16/30 | 43.9 / 0.83 |

Agreement is identical with exact offsets and with boundary-whitespace differences ignored in this matched pair. Without thinking, copy produces fewer sections on 16 reviews and more on two. IDs produce more on seven, fewer on six, and a different partition with the same count on one.

Recorded case time totals **6.8 minutes**, compared with **82.4 minutes** for revision 2 thinking: approximately 6.5 times less time for copying and 52.6 times less for IDs. These observations exclude loading/checkpoint verification and are not controlled throughput benchmarks. Copying must still emit every source token; IDs emit only the selected boundary list. The long Unicode Satisfactory source takes about 104 seconds to copy and 4.3 seconds for IDs, with one section in both.

The ID total of 275 is dominated by one failure: the long Loddlenaut review goes from 14 sections with thinking to **115 without**, selecting **114 of 115 candidate boundaries**. Fragments include `For one, ` and individual clauses separated from their context. This one review contributes 101 of the net 117 additional sections. Across the other 29 reviews, the totals are 144 with thinking and 160 without. The higher total therefore does not imply broadly more useful aspect separation. IDs also leave more reviews whole while fragmenting this long review more heavily.

## Representative differences

| Review | Copy: thinking → disabled | IDs: thinking → disabled |
| --- | ---: | ---: |
| Dyson Sphere Program, pros/cons | 9 → 4 | 9 → 9 |
| Loddlenaut, mixed bullet review | 10 → 6 | 11 → 10 |
| Loddlenaut, long markup review | 8 → 3 | 14 → 115 |
| GlitchSPANKR, pros/cons | 9 → 5 | 5 → 13 |
| No Place Like Home, long review | 16 → 14 | 17 → 21 |
| Factorio, checklist | 13 → 1 | 14 → 13 |

**[Long Loddlenaut](../../experiments/2026/segmentation-models/outputs/llm-thinking-v1/no-thinking-control/index.html#case-1644940-150560089)** is the clearest reason to retain thinking as a candidate. The no-thinking ID arm nearly selects every available boundary, while copying groups the review into only three broad sections. This repeats the earlier sensitivity of the two output protocols to opposite extremes. Revision 2's clearer instructions alone do not resolve it.

**[Dyson Sphere Program](../../experiments/2026/segmentation-models/outputs/llm-thinking-v1/no-thinking-control/index.html#case-1366540-172016042)** keeps the useful nine-part ID output without thinking, but copying reverts to four broad groups: introduction, pros, cons and overall. The thinking copy improvement on this case survives the matched-prompt comparison.

**[GlitchSPANKR](../../experiments/2026/segmentation-models/outputs/llm-thinking-v1/no-thinking-control/index.html#case-2727660-209178336)** remains inconsistent. Without thinking, copying bundles pros and cons; IDs make 13 sections, including standalone headings. Thinking improves copying to nine aspect sections, but its five-section ID result remains too coarse for individual aspects. Neither reasoning mode reliably fixes list handling across both protocols.

**[Stardew art](../../experiments/2026/segmentation-models/outputs/llm-thinking-v1/no-thinking-control/index.html#case-413150-151079559)** remains whole in both methods. No-thinking baselines already handled it, so this case establishes that revision 2 avoids the thinking failure, not that reasoning improves the partition.

## Interpretation

The matched control shows that enabling thinking materially changes segmentation under the revision 2 prompts. It supports a practical benefit on some of the difficult cases inspected, particularly the long markup review and copying of aspect lists. It does not establish a general semantic-accuracy improvement: there are still inconsistent list decisions, the panel was used while revising the prompts, and downstream embeddings/retrieval have not been evaluated.

For context, the original-prompt one-shot no-thinking run produced 92 copy sections and 162 ID sections. Revision 2 without thinking produces 105 and 275. Its extra 114 ID sections on long Loddlenaut account for slightly more than the entire net increase of 113 over that earlier ID run. Aggregate counts alone would obscure this failure.

Retain revision 2 thinking as the local candidate for difficult reviews and keep no-thinking IDs as a much cheaper baseline. The outstanding design question is still whether to split each independent list item while retaining introductions, qualifications and headings with substantive text. Representative cases can be discussed through chat; no per-review scoring task is required. No further inference runs were started after this control.

## Artifacts and replay

The new run is in `06_review-segmentation/outputs/llm-thinking-v1/qwen38-27b/1-shot-revised2-no-thinking/`. Its results retain the complete templates, demonstrations, prompts, token actions, final sections, checkpoint hashes and implementation snapshots. The report checks all 60 new prompts and final source/token traces, replays the 60 reference thinking traces, verifies matched controls including allowed boundary spaces, and checks the earlier comparison's pinned inputs and report assets. It does not rerun inference or independently recompute logits.

From `06_review-segmentation`, use new output directories:

```sh
.venv-llm/bin/python -u llm_segment_reviews.py \
  --panel cohorts/real-reviews-30.json \
  --output outputs/my-revision2-no-thinking \
  --checkpoint-record llm-checkpoint-qwen38-27b.json \
  --shots 1 --methods copy ids --candidate-policy punctuation-lines \
  --max-context 131072 --max-id-tokens 16384 --memory-gib 48

.venv-llm/bin/python report_no_thinking_control.py \
  --input outputs/my-revision2-no-thinking/results.json \
  --output outputs/my-no-thinking-control-report
.venv-llm/bin/python report_no_thinking_control.py \
  --verify outputs/my-no-thinking-control-report
.venv-bert-edu/bin/python -W error -m unittest discover -s tests
```

The control report depends on the existing audited thinking comparison. Both report generations retain the original sources and failures; neither changes historical results. The suite has **63 passing tests**, including checks that reject changed prompts, checkpoints, final implementations, candidate spaces or thinking flags being presented as a matched control. Report interaction checks use an offline mocked DOM; no visual browser inspection is claimed.
