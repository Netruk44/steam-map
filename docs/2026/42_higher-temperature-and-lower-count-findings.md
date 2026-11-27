
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Higher temperatures and minimum-count retry selection

The higher-temperature experiment is complete. **Targeted retries can expose much less fragmented alternatives, and choosing the lowest count can recover improvements that median/medoid selection rejects.** The clearest example is Portia: 116 sections become 26, while both central selectors keep 116. Unconditionally taking the lowest count also selects a whole-review under-split for Watch_Dogs 2, so count alone still cannot identify the best partition.

[Open the combined comparison](../../experiments/2026/segmentation-models/outputs/moe-temperature-v2/report/index.html) · [Metrics and policy details](../../experiments/2026/segmentation-models/outputs/moe-temperature-v2/report/metrics.json) · [Source/prompt audit](../../experiments/2026/segmentation-models/outputs/moe-temperature-v2/report/verification.json) · [Viewer audit](../../experiments/2026/segmentation-models/outputs/moe-temperature-v2/report/viewer-verification.json).

This follows the [low-temperature findings](40_moe-temperature-and-retry-findings.md) and [higher-temperature protocol](41_higher-temperature-moe-protocol.md). All results use the same pinned Qwen3.6-35B-A3B MLX 4-bit checkpoint, thinking disabled, the same one-shot instructions and native prompt bytes, and the source-preserving boundary-ID grammar. Temperature is the only generation change. This does not test the full model-card combination of temperature, filters and penalties.

## Completion and comparison

All **1,280 new outputs** completed and passed source/prompt/trace audits. The report also re-audits all **1,280 earlier outputs** and 128 saved baseline outputs. Both fresh greedy controls reproduce the original token streams exactly: **256 exact control replays**. The ten new condition loops total **577.9 seconds**, close to the earlier 583.5 seconds, excluding initialization and the repeated-seed probe.

The report combines T=0.1, 0.2, 0.3, 0.5, 0.7 and 1.0, with seeds 0/1/2 at each. Seeds are paired across temperatures; these are not 18 independent draws. Membership remains 18 targeted primary cases, 78 stratified ordinary controls and 32 separately selected stress cases. This is an enriched inspection panel, not a catalog-wide quality estimate. The 27B comparison is context, not ground truth.

| Group | Temperature | Changed versus greedy, seeds 0 / 1 / 2 | Any seed changes | All three seeds agree |
| --- | ---: | ---: | ---: | ---: |
| Targeted primary, 18 | 0.5 | 7 / 7 / 8 | 14 | 4 |
| Targeted primary, 18 | 0.7 | 11 / 8 / 10 | 16 | 2 |
| Targeted primary, 18 | 1.0 | 12 / 10 / 14 | 16 | 2 |
| Ordinary controls, 78 | 0.5 | 26 / 26 / 23 | 38 | 42 |
| Ordinary controls, 78 | 0.7 | 33 / 31 / 32 | 43 | 37 |
| Ordinary controls, 78 | 1.0 | 37 / 33 / 35 | 44 | 35 |
| Separate stress, 32 | 0.5 | 15 / 18 / 13 | 20 | 12 |
| Separate stress, 32 | 0.7 | 15 / 19 / 15 | 20 | 12 |
| Separate stress, 32 | 1.0 | 20 / 23 / 19 | 25 | 7 |

Higher temperatures substantially increase variation. Changed partitions are neither automatically improvements nor automatically regressions. Ordinary control variation is a reason to prefer testing a conditional fallback over replacing all greedy outputs.

## Substantive alternatives

Counts are seed 0 / 1 / 2, with actual boundaries available in the viewer.

| Review | Greedy | T=0.5 | T=0.7 | T=1.0 |
| --- | ---: | ---: | ---: | ---: |
| Beat Saber `188155109` | 20 | 20 / 7 / 4 | 3 / 7 / 4 | 3 / 9 / 5 |
| Watch_Dogs 2 `193663867` | 13 | 7 / 3 / 13 | 1 / 3 / 12 | 1 / 3 / 5 |
| Bartender VR `138437117` | 1 | 1 / 1 / 1 | 1 / 1 / 4 | 1 / 1 / 11 |
| Watch_Dogs checklist `183603716` | 1 | 1 / 13 / 1 | 1 / 13 / 1 | 1 / 13 / 13 |
| Portia stress `45314390` | 116 | 26 / 116 / 116 | 26 / 116 / 116 | 17 / 116 / 19 |
| Graveyard Keeper `204065975` | 19 | 19 / 19 / 18 | 17 / 19 / 18 | 17 / 15 / 27 |

**Portia is the clearest argument for the proposed selector.** On [review `45314390`](../../experiments/2026/segmentation-models/outputs/moe-temperature-v2/report/index.html#case-666140-45314390), greedy fragments a coherent long narrative into 116 pieces. T=0.7 seed 0 gives 26 broader groups, keeping commissions, resource gathering and combat explanations together. Seed 1 repeats the original 116-section partition. Given the same pool of 116 / 26 / 116, median, medoid and exact majority all select 116; minimum count selects 26. The latter is substantially less fragmented, though imperfect: it still isolates “Tl:dr :”.

**Beat Saber also benefits from fewer cuts.** On [review `188155109`](../../experiments/2026/segmentation-models/outputs/moe-temperature-v2/report/index.html#case-620980-188155109), T=0.7 gives 3 / 7 / 4 sections. The three-section result keeps the VR price assumption, arcade discovery and playing-frequency narrative intact. Seven sections are more granular but still isolate a continuation beginning “and when lying in bed”. Minimum count is a plausible context-preserving alternative here; its large middle section is not evidence of perfect topic separation.

**Watch_Dogs 2 demonstrates the opposite risk.** On [review `193663867`](../../experiments/2026/segmentation-models/outputs/moe-temperature-v2/report/index.html#case-447040-193663867), the same T=0.7 pair yields 1 / 3 sections against greedy's 13. The minimum selects one whole section, merging distinct world, presentation, parkour, mission-design and optimization comments. The three-section alternative also groups several topics together and retains a detached final “but overall” qualification. A lower count solves fragmentation by sacrificing some of the segmentation objective; it is not automatically the preferable output.

**Under-splits sometimes change, but the over-split rule will not catch them.** The [Watch_Dogs checklist](../../experiments/2026/segmentation-models/outputs/moe-temperature-v2/report/index.html#case-447040-183603716) now produces its 13 natural heading groups in four of nine higher-temperature outputs. [Bartender VR](../../experiments/2026/segmentation-models/outputs/moe-temperature-v2/report/index.html#case-704300-138437117) gives four sections at T=0.7 seed 2, but eleven at T=1.0 seed 2. A policy triggered only by excessive splitting intentionally leaves these greedy whole-review outputs unchanged. Under-splitting needs a separate decision rule.

**T=1.0 can introduce extreme fragmentation.** [Factorio stress review `149637017`](../../experiments/2026/segmentation-models/outputs/moe-temperature-v2/report/index.html#case-427520-149637017) changes from one whole section to **346 sections**, selecting all 345 candidates at seed 1. Another Counter-Strike 2 stress review changes from one to 21 sections, selecting all 20 candidates at seed 0. These are valid source-preserving outputs, but show that higher temperature is not inherently a quality improvement. Factorio explains much of the 719-section total for the stress group at T=1.0 seed 1.

## Replay of “always choose the lower count”

The new rule is **exploratory**, proposed after the completed runs. It is kept separate from frozen generation and the previously planned median/medoid policies. No new inference is required to replay it.

The main illustrative trigger is either:

- Select at least 90% of candidate boundaries, with at least ten candidates available; or
- Produce at least 20 sections, an additional absolute-count screen for long-review failures.

This catches **two primary cases** (Beat Saber and Watch_Dogs 2), and **four stress cases** (Portia, Cities: Skylines II, No Place Like Home and Roots of Pacha). All six have saved retries, so their replay is complete. Both the percentage and absolute thresholds are heuristics, not calibrated error detectors.

For each triggered review, try one or two retries, always spending the stated budget—even if the first agrees with greedy. Select the actual partition with the lowest count among greedy and those retries; ties retain greedy, or the first lower-count retry. A count increase cannot replace the baseline. This preserves all original text and never averages offsets.

We use the already-frozen higher-temperature pairs: T=0.7 seeds 0/1, or T=0.5 seed 0 followed by T=1.0 seed 1. To distinguish the selector from the change in early stopping, median/medoid/majority controls also use **exactly the same two retries and trigger**.

| Triggered case | Greedy | Minimum, T=0.7 pair | Median, same pool | Medoid, same pool | Minimum, mixed pair |
| --- | ---: | ---: | ---: | ---: | ---: |
| Beat Saber | 20 | 3 | 7 | 7 | 9 |
| Watch_Dogs 2 | 13 | 1 | 3 | 13 | 3 |
| Portia stress | 116 | 26 | 116 | 116 | 26 |
| Cities: Skylines II stress | 22 | 17 | 22 | 22 | 17 |
| No Place Like Home stress | 20 | 18 | 19 | 19 | 19 |
| Roots of Pacha stress | 31 | 22 | 30 | 30 | 17 |

The three other long-review count reductions are not equivalent to the clear Portia repair. Cities: Skylines II has a long account of publisher policy and release experience; NPLH has paired Spanish/English subject paragraphs; Roots of Pacha has explicit topic headings. Twenty or more sections can be appropriate for such texts. The selected Roots partition also retains a dependent opening cut. Their smaller counts should not be reported as three confirmed improvements.

| Policy | Primary changed / 512 | Primary extra calls | Stress changed / 32 | Stress extra calls |
| --- | ---: | ---: | ---: | ---: |
| Minimum, one T=0.7 retry | 2 | 2 | 3 | 4 |
| Minimum, two T=0.7 retries | 2 | 4 | 4 | 8 |
| Minimum, one mixed retry | 1 | 2 | 2 | 4 |
| Minimum, two mixed retries | 2 | 4 | 4 | 8 |

Two T=0.7 retries add **4 / 512 = 0.78%** calls and **1.1424 / 126.9512 = 0.90%** saved case time on the full primary bank. They select the whole-review Watch_Dogs output. The mixed pair adds 1.62 saved primary seconds and selects three Watch_Dogs sections instead. On the enriched stress bank, two retries add eight calls and about 14.4 seconds; its prevalence and cost should not be extrapolated to ordinary reviews or the full catalog. Times exclude loading and orchestration.

The mixed pair also demonstrates why stopping on first agreement can defeat this strategy: Beat Saber's first retry repeats 20 sections, but the second gives nine. A fixed two-retry budget reaches that alternative. Two retries can also increase the chance of finding an excessively coarse answer, which minimum selection would favor.

## Trigger sensitivity and limits

Percentage means **selected boundary positions / available candidate positions**, not percentage of words or sentences. The denominator depends on the frozen punctuation/line candidate policy.

Portia has **115 / 231 = 49.8%** boundary density. A 50%, 70% or 90% density-only threshold misses it. Adding an absolute threshold of 20 catches four stress reviews; raising that threshold to 50 catches only Portia in this bank. The latter is a more conservative inspection candidate, not a threshold validated by this single success. A high count is not unexpected merely because the source is long.

At 50% density the full primary bank has seven triggers, but only five were sampled here; at 70% it has three, with only two sampled. At 90% both triggers are covered. `threshold_sensitivity` records uncovered IDs and labels incomplete replay explicitly. Their retry outcomes and semantic effects are unknown; we do not treat them as unchanged or extrapolate from covered cases.

## Interpretation

The user's minimum-count alternative is worth retaining as a **targeted fragmentation fallback candidate**. It addresses the repeated-bad-partition problem that defeats central selection, and Portia supplies a substantive example. The current evidence does not support unconditionally selecting the smallest count as a general segmentation quality rule.

A practical refinement to investigate is rejecting a retry that collapses a clearly multi-topic review into one whole section, then considering the lowest remaining count. That would avoid the observed Watch_Dogs collapse, but is a new hypothesis rather than a validated result: two or three sections can still merge distinct topics, and excluding one-section outputs can reject legitimate coherent narratives. Source-aware coherence/coverage checks remain preferable to treating counts as truth.

Keep greedy as the main baseline, preserve useful sampled alternatives, and evaluate any conditional fallback on matched downstream pages/retrieval before promoting it. No production defaults, embeddings, database records or map profiles were changed, and no additional model run was started during analysis.

## Reproduction and verification

From the repository root, rebuild from saved outputs:

```sh
06_review-segmentation/.venv-llm/bin/python 06_review-segmentation/analyze_moe_temperatures.py --base 06_review-segmentation/outputs/moe-temperature-v2
06_review-segmentation/.venv-llm/bin/python -m unittest discover -s 06_review-segmentation/tests -p 'test_moe*math.py' -v
```

The analyzer verifies parent identities, unchanged frozen files, source membership, generated traces, sampling seeds, native prompt token IDs and greedy controls before combining the runs. Exploratory rule code is separate in `moe_lower_count_math.py`; its hash is recorded in the audit. All frozen inference files and generated conditions remain unchanged.

Ten focused tests pass, including retry continuation after first agreement, whole-review selection, stable ties, same-pool medoid comparison and trigger thresholds. The viewer audit checks **14,208 rendered cards across 37 views**, Unicode code-point boundaries, complete source reconstruction, all case links, filters and navigation. Inline report JSON round-trips correctly. This is programmatic verification, not browser visual inspection. The report runs offline with local JavaScript and has no annotation forms.
