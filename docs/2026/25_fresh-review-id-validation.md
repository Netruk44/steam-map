
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Fresh-review validation of the current ID segmentation prompt

Date: 2026-10-28. This experiment tests the user's clarified system prompt on 30 fresh reviews, using Qwen3.8-27B **thinking IDs as the local quality candidate** and **no-thinking IDs as the cheap baseline**. The prompt asks for independently understandable assessments of different subjects, preserving linked causes, consequences, comparisons and qualifications. Shared sentiment alone is explicitly not a reason to combine sections.

Both conditions are complete. All **60 outputs** passed source, prompt and token-trace audits. [Open the two-column comparison](../../experiments/2026/segmentation-models/outputs/id-validation-v1/report/index.html), showing thinking as the quality candidate and no-thinking as the cheap comparison. No embeddings or database records were changed.

The clarified prompt produces useful behavior on fresh reviews, but this is **not blanket confirmation of semantic quality**. Thinking preserves some linked assessments that the cheap arm fragments and separates subjects that it bundles. It also breaks some explicit references and splits a connected personal narrative into independent-looking pieces. Keep the two roles as experimental candidates; review the substantive cases below through chat before promoting either to a general policy.

## Results

| Condition | Accepted | Sections | Reviews whole | Median section characters | Recorded case time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Thinking IDs: local quality candidate | 30/30 | 191 | 6 | 183 | 78.1 minutes |
| No-thinking IDs: cheap comparison | 30/30 | 161 | 10 | 167 | 40.0 seconds |

The partitions match on **10/30 reviews**, including six where both keep the review whole. Exact-offset agreement and agreement ignoring boundary whitespace are identical here. Thinking has more sections on 14 reviews and fewer on six. Section counts and agreement are diagnostics, not correctness scores.

Neither condition triggers the near-all-candidates diagnostic (at least 90% of at least ten candidate positions). The earlier extreme ID fragmentation does not recur on this panel; the changed prompt and changed reviews are confounded relative to that earlier run, so this does not prove the prompt fixed it generally. Thinking has 15 sections shorter than 40 trimmed characters and the cheap comparison has 13. Small fragments alone also do not establish an error: a short independent assessment can be valid.

| Stratum | Reviews | Thinking sections | Cheap sections | Identical partitions |
| --- | ---: | ---: | ---: | ---: |
| Per-game random and long draws | 24 | 144 | 134 | 8/24 |
| Seeded feature cases | 6 | 47 | 27 | 2/6 |

The six feature cases contribute 20 of the net 30 additional thinking sections. The main count increase is therefore concentrated in this deliberately selected stratum rather than spread evenly over the random/long draws.

Thinking generates **215,967 reasoning tokens**, with a median of 3,551 per review and a maximum of 34,954. Its median recorded review time is 74.6 seconds; the two slowest reviews take about 13 minutes each. Total recorded case time is about **117 times** the cheap arm. These are observations from sequential local runs, excluding model loading/checkpoint verification, not controlled throughput estimates. All reviews close reasoning naturally within the generous budgets; none were forced closed, retried, truncated or dropped.

## Frozen validation panel

[The frozen cohort](../../experiments/2026/segmentation-models/outputs/id-validation-v1/cohort.json) contains 30 reviews from the same 12 games as the previous panel. It excludes all previous review IDs and reviews with text equal to a previous selection after trimming outer whitespace. Text duplication within the new set is also excluded, as are the four synthetic demonstration texts. Inference receives full, untouched original text; trimming is only a selection check.

Selection is frozen before inference with seed **43**:

- One uniform random review per game, excluding previous selections: 12 reviews.
- One uniform review with at least 300 saved Qwen content tokens per game: 12 reviews.
- Six seeded feature cases: non-prose, BBCode list, line-based list, contrast-bearing assessment, multiple paragraphs and at least 1,000 saved content tokens. These draws prefer games not yet used for a feature case. Scarce feature strata are reserved before the per-game draws.

The six feature cases span six games. The selection recipe, eligible-pool counts and hashes, exact original-source snapshot, exclusion panel and text hashes are retained. The report replays selection from the original snapshot. The 24 per-game draws and six feature cases are summarized separately; these features are not semantic quality labels.

This tests new reviews **within existing games**. It does not test unseen games or provide an unbiased population estimate over Steam. Unlike the previous hand-picked stress references, none of the 30 reviews were selected by inspecting their new inference results.

## Matched conditions

The current system, copy and ID templates, synthetic examples, checkpoint record and generation implementations were copied to `outputs/id-validation-v1/frozen-inputs/` before either condition ran. Both runners execute those copies. Later edits to working templates cannot change the second arm. Only IDs are generated; the unused copy template is retained for complete configuration provenance.

Both conditions use:

- The existing `mlx-community/Qwen3.8-27B-4bit` checkpoint and installed MLX environment.
- The same first synthetic example (one-shot), source text and `punctuation-lines` candidate boundaries.
- The same hard final JSON constraint: known, ascending, unique boundary IDs; sections reconstructed directly from original offsets.
- Greedy final decoding, seed 0, 131,072-token context budget, 16,384 final ID tokens and 48 GiB MLX memory limit.

Thinking retains native default reasoning effort, greedy reasoning, **65,536 reasoning tokens** and **3,600 seconds per review**. It must close reasoning naturally before the native bridge and final constraint. No reasoning sampler change, forced closure, context truncation, semantic fallback, prompt revision or output-based retry is introduced. Failures are retained and excluded from accepted partition statistics rather than repaired or hidden. Full context reservations and lossless source tokenization were checked with the actual tokenizer before inference.

The no-thinking condition runs first, then thinking, without overlapping GPU processes. Timings exclude checkpoint verification/model loading and are observational rather than controlled throughput measurements.

## Completed cases for discussion

The cases below were selected for discussion after inspecting their outputs; they are qualitative examples, not semantic accuracy labels. The full frozen panel is inspectable in the report.

**[GlitchSPANKR, review 209776033](../../experiments/2026/segmentation-models/outputs/id-validation-v1/report/index.html#case-2727660-209776033):** thinking makes six sections versus 13 without thinking. The cheap arm detaches `PLAY THIS!` from the recommendation it supports, splits a music assessment from its example, and breaks an extended criticism into the problem, effect and proposed fixes. Thinking keeps those relationships together, including the complete critique of the introduction/hub-world presentation. This is a useful fresh example of the desired linked-assessment behavior. It still separates a subplot recommendation ending in “both” from the earlier humor comparison that supplies that reference.

**[Loddlenaut, review 150269127](../../experiments/2026/segmentation-models/outputs/id-validation-v1/report/index.html#case-1644940-150269127):** thinking makes 12 sections versus five without. It separates subjects such as exploration, music, recontamination, pet care, travel and the empty ocean instead of putting the entire positive list and entire negative list into broad groups. However, it separates “Loddlenaut is everything but that” from the preceding underwater-game comparison. The global qualification on the negative list—these are desired additions that are acceptable to lack—also remains attached only to its first item after splitting. Independent subjects and shared qualifying context can conflict under a strict partition where text occurs once. This remains a case for deciding how much context the future embedding input must carry.

**[Dyson Sphere Program, review 205844391](../../experiments/2026/segmentation-models/outputs/id-validation-v1/report/index.html#case-1366540-205844391):** the cheap arm leaves all 7,584 characters whole despite save compatibility, a recommendation, historical trivia, QoL requests and later personal reflections. Thinking produces 13 sections after **34,850 reasoning tokens and about 13 minutes**. It separates several major topic changes and keeps the linked save/achievement/metadata complaint together. It still puts all QoL requests into one 1,987-character section and separates their introductory assessment from the list that begins “Some basic ones.” That is useful separation with remaining coarse grouping and dependent context, at substantial cost.

**[Satisfactory, review 151689289](../../experiments/2026/segmentation-models/outputs/id-validation-v1/report/index.html#case-526870-151689289):** thinking makes nine sections versus one without. This is a connected personal narrative about the game's effect on the reviewer, including the surrounding biographical and recovery context. Thinking turns several parts of that narrative into separate sections that are not independently assessments of the game. Keeping it whole is arguably better aligned with preserving linked causes and consequences. Finer segmentation is not automatically the desired result.

**[Counter-Strike: Source, review 151319083](../../experiments/2026/segmentation-models/outputs/id-validation-v1/report/index.html#case-240-151319083):** both methods keep the previously unseen Unicode cat drawing whole. Thinking takes 310 reasoning tokens. The non-prose handling carries over beyond the original Stardew art example.

The next useful discussion is about linked context: when an entire story should remain one assessment, and how a shared qualification or introduction should travel with independently split list items. This fresh panel provides concrete counterexamples for that discussion without requiring scores for every boundary. No additional prompt, sampler, effort-level or model experiments were launched after this matched run.

## Artifacts and reproduction

[The experiment plan](../../experiments/2026/segmentation-models/outputs/id-validation-v1/plan.json) records the exact commands, frozen file hashes and tokenizer preflight. Both conditions save original prompts, source identity, final token traces, ID answers and reconstructed sections. The thinking run also saves checkpointed reasoning traces and its live progress file.

From `06_review-segmentation`, choose a new directory to freeze and run another experiment using the then-current templates:

```sh
.venv-llm/bin/python run_id_validation.py prepare --output outputs/my-id-validation --seed 43
.venv-llm/bin/python -u run_id_validation.py run --output outputs/my-id-validation
.venv-llm/bin/python report_id_validation.py --base outputs/my-id-validation --output outputs/my-id-validation/report
.venv-llm/bin/python report_id_validation.py --verify outputs/my-id-validation/report
.venv-bert-edu/bin/python -W error -m unittest discover -s tests
```

To continue this exact prepared experiment, use `run --output outputs/id-validation-v1`. Completed conditions are skipped. The thinking runner preserves completed/failed arms and archives an interrupted trace before restarting that unfinished review. The no-thinking runner cannot resume an interrupted partial run. Full generation inputs are frozen; do not edit its `frozen-inputs` files. The optional `watch_thinking_reviews.py --run outputs/id-validation-v1/thinking --from-now` viewer can display saved reasoning checkpoints in another terminal without additional inference.

The report checks original source identity, deterministic disjoint selection, frozen generation inputs, matched final decoder/candidate spaces, completed native prompts, exact ID-to-source reconstruction and natural reasoning closure. It retains failures with their cost and excludes them from common-accepted agreement denominators. Candidate-saturation flags (at least 90% of at least ten candidate positions) are diagnostics, not semantic scores. Review substantive cases through chat; no per-review annotation form is required.

The complete report re-export and audit passed, along with **68 tests**. Optional `--node /path/to/node` on the verification command exercises every review selector and initial/hashchange fragment, checking source conservation in all 60 condition displays with an offline mocked DOM. No visual browser QA or independent recomputation of model logits is claimed. [Verification results](../../experiments/2026/segmentation-models/outputs/id-validation-v1/report/verification.json) retain the report manifest hash and checks performed.
