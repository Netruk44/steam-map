
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Target-rate fallback selection

The proposed target-rate policy is a promising replacement for blindly choosing the smallest count. In a replay of saved outputs it selects **seven sections for Beat Saber, three for Watch_Dogs 2, 26 for Portia, and 13 heading groups for the Watch_Dogs checklist**. It can address both over- and under-splitting while keeping temperature zero as the main result. These choices are useful examples, not a measured semantic accuracy score.

[Open the comparison](../../experiments/2026/segmentation-models/outputs/moe-target-fallback-v1/report/index.html) · [Metrics](../../experiments/2026/segmentation-models/outputs/moe-target-fallback-v1/report/metrics.json) · [Calibration membership](../../experiments/2026/segmentation-models/outputs/moe-target-fallback-v1/calibration.json) · [Replay audit](../../experiments/2026/segmentation-models/outputs/moe-target-fallback-v1/report/verification.json) · [Viewer audit](../../experiments/2026/segmentation-models/outputs/moe-target-fallback-v1/report/viewer-verification.json).

This is an offline follow-up to the [higher-temperature/minimum-count experiment](42_higher-temperature-and-lower-count-findings.md). It uses saved T=0.7 seeds 0/1 as bounded retries, with no additional inference, packages, embeddings or database writes. Frozen generation results and production defaults remain unchanged. Target fitting, tolerances and the acceptance gate are exploratory analysis choices made after earlier cases had been inspected.

## Calibration without using each case's reference answer

Fit targets on the **416 primary reviews outside the entire 128-review retry panel**. All 96 evaluation primary IDs and 32 stress IDs are excluded. There are 323 training reviews with candidate boundaries; the other 93 cannot express a split percentage and are excluded from fraction averages. They remain in the recorded membership.

For review i, define the split rate as `selected boundaries / available candidate boundaries`. A whole review has zero boundaries and one section. A review with K boundaries has K+1 sections. Candidates use the same punctuation/line policy as the completed experiments.

The global target is the equal-review mean of the 27B model's training split rates, **21.6243%**. The pooled ratio of total boundaries to total candidates is a separate diagnostic, 22.0088%; it is not the fitted target. No evaluation review's own 27B partition is used to choose its target.

| Target | Training reviews | With candidates | Mean split rate |
| --- | ---: | ---: | ---: |
| Global | 416 | 323 | 21.6% |
| Fewer than 32 source tokens | 188 | 107 | 8.6% |
| 32–127 tokens | 155 | 144 | 29.1% |
| 128–511 tokens | 63 | 62 | 27.5% |
| 512+ tokens | 10 | 10 | 16.6% |

Length bins use existing frozen content-token counts. A fixed fraction already predicts more boundaries when more candidates exist; the length model additionally changes the fraction. The long bin has only ten training reviews. Training spans 1–1,430 source tokens, while 24/32 stress cases lie outside that range. The length model is therefore a simple coarse prior, not an established predictor for long reviews. Neither model has demonstrated a general semantic advantage over the other.

“Held out” here means excluded from target fitting. These are the already inspected temperature-experiment cases, not a fresh untouched quality benchmark. The 27B outputs supply a prior and can themselves be wrong; they are not semantic ground truth.

## Fallback rule tested

For a new source with M candidates and target rate p:

1. Generate greedily at temperature zero. Expected cuts E = p × M.
2. Keep the result if `|actual cuts − E| ≤ max(2, 0.75 × E)`.
3. Otherwise try one or two T=0.7 retries, seeds 0 then 1. The two-retry version continues even after first agreement.
4. Select the actual observed partition closest to E, including the original. Equal-distance ties retain the original, then the earlier retry.

Within one source M is constant, so minimizing cut-count error and split-percentage error select the same run. No offsets are averaged or new boundaries synthesized. The two-cut floor avoids forcing changes in tiny reviews; the 75% relative tolerance is a broad exploratory band rather than a demand to hit an exact count. Reviews with no candidate boundaries naturally stay whole.

An additional **gated** variant only replaces greedy if the closest result falls inside the band. If all attempts remain outside it, preserve greedy and mark the case unresolved. This distinguishes finding an acceptable alternative from merely finding a less-distant one. The ungated implementation directly tests the user's closest-target suggestion; both variants are available in the viewer.

## Representative selections

All target columns below use two retries. The global and length-conditioned variants make the same selections on these examples; the gated variants keep these choices too.

| Review | Greedy sections | Minimum-count policy | Global target, sections | Length target, sections | Closest-target selection |
| --- | ---: | ---: | ---: | ---: | ---: |
| Beat Saber `188155109` | 20 | 3 | 5.1 | 6.2 | **7** |
| Watch_Dogs 2 `193663867` | 13 | 1 | 3.8 | 4.6 | **3** |
| Portia stress `45314390` | 116 | 26 | 51.0 | 39.5 | **26** |
| Watch_Dogs checklist `183603716` | 1 | Not triggered | 21.3 | 26.8 | **13** |
| Portal 2 `187583908` | 1 | Not triggered | 3.8 | 4.8 | **5** |
| Bartender VR `138437117` | 1 | Not triggered | 3.4 | 4.2 | **1, unresolved** |

**The policy avoids the Watch_Dogs collapse.** Instead of the one-section minimum, it chooses three. That preserves some subject separation, but the three-section output is still coarse and retains the detached final “but overall” qualification. A better count does not fix every boundary.

**It keeps Portia's substantial improvement.** Both priors reject the original 116-section fragmentation and select the coherent 26-section alternative. The target does not require 39 or 51 sections exactly. This partition still contains the standalone “Tl:dr :” fragment noted earlier.

**It can recover under-splits.** The checklist switches from one section to its 13 heading groups. Portal 2 switches from a whole review to five assessments covering general praise, mechanics, level design, writing and co-op. The target itself is not an oracle: the checklist's expected 21–27 sections is more granular than its 13 natural headings.

**A target cannot manufacture an alternative.** Both saved Bartender retries remain whole, so it stays unresolved despite an expectation around three or four sections. Another saved seed produces four sections, but selecting that seed after seeing this review would not validate the fixed two-retry protocol.

**The acceptance gate matters for a legitimate checklist.** Counter-Strike `199733773` has seven explicit ratings plus an introductory paragraph. Greedy gives eight sections. The global target expects about four; its retries give one and eight. Ungated closest-target selection picks one, which is still outside the band. The gated version preserves eight and marks the case unresolved. The length-conditioned target also retains eight. This demonstrates that a count prior can flag a sensible output and that “closest” need not mean “acceptable”.

**A whole section can also be appropriate.** The 100-character Counter-Strike 2 complaint `199958693` has four fragmented greedy sections. The short-text target expects about 1.3 sections and selects one whole section within its band. A blanket rule forbidding whole-review outputs would reject that reasonable consolidation.

## Evaluation and unresolved cases

The primary evaluation contains 18 deliberately targeted cases plus 78 ordinary controls; their counts are kept separate. They are not a uniform prevalence sample.

| Evaluation group | Target, two retries | Triggered | Changed, closest-only | Changed, gated | Still outside band |
| --- | --- | ---: | ---: | ---: | ---: |
| Targeted primary, 18 | Global | 8 | 7 | 5 | 3 |
| Targeted primary, 18 | Length | 10 | 8 | 7 | 3 |
| Ordinary controls, 78 | Global | 5 | 4 | 3 | 2 |
| Ordinary controls, 78 | Length | 5 | 2 | 2 | 3 |
| Separate stress, 32 | Global | 8 | 2 | 1 | 7 |
| Separate stress, 32 | Length | 7 | 2 | 1 | 6 |

Gating does not change retry cost or the number of unresolved cases; it changes whether a still-outlying alternative replaces the baseline. Changed counts and reductions in target error are not semantic repair rates. The stress result is particularly limited: only Portia has a changed, in-band result in either gated policy. Most other triggered stress cases supply no sufficiently close alternative.

Across the 96 held-out primary reviews, one versus two retries gives:

| Target | Retry budget | Calls | Changed, closest-only | Still outside band | Recorded extra case time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Global | 1 | 13 | 8 | 9 | See metrics |
| Global | 2 | 26 | 11 | 5 | 7.67 s |
| Length | 1 | 15 | 8 | 9 | See metrics |
| Length | 2 | 30 | 10 | 6 | 8.78 s |

These costs come from an enriched evaluation panel. A separate trigger-only calculation on all 512 primary reviews finds **29 global-target triggers** and **27 length-target triggers**, requiring **58 or 54 calls** with two retries: **11.3% or 10.5% extra calls** relative to 512 greedy generations. Those full-bank counts include fitting reviews and are deployment estimates, not held-out quality results. Only 13/29 and 15/27 have saved retries, respectively; outcomes for the missing 16 or 12 cases are unknown. No full-bank outcome or runtime is claimed.

Sensitivity replays at relative tolerances 50%, 75% and 90% are saved without choosing the most favorable setting. At 50%, global/length targets trigger 16/16 held-out primary reviews and 20/14 stress cases; at 90%, they trigger 13/10 primary and 6/6 stress cases. The two-cut floor remains fixed. Counts and unresolved statuses change materially, reinforcing that the band needs calibration rather than treating 75% as established.

## Next candidate

Keep temperature zero as the default, use the target as an expected range, and bound retries. The **gated closest-target rule** is a useful next candidate because it handles both directions and can decline to replace the original when the attempts remain implausible. There is no need to ban all whole-review outputs or always favor fewer sections.

The simple global rate already makes the main desired choices. Length conditioning gives a more appropriate prior for tiny reviews, but long-bin sparsity and format-specific failures argue against claiming it is universally better. Before production use, freeze the target and tolerance, test on fresh reviews spanning prose, checklists and unusual formats, and review downstream passage/page behavior. No per-point annotation exercise is required.

## Reproduction and verification

```sh
06_review-segmentation/.venv-llm/bin/python 06_review-segmentation/analyze_target_fallback.py
06_review-segmentation/.venv-llm/bin/python -m unittest discover -s 06_review-segmentation/tests -p 'test_moe*math.py' -v
```

The analyzer checks the completed experiment's frozen input hashes and audited payload identity, calibration/evaluation separation, exact source text, candidate counts and valid source offsets. `calibration.json` records all fitting IDs and teacher counts. The replay audit links the upstream prompt/trace audit and records hashes of inputs, fitting data, implementation and policy math. Original experiment artifacts are retained unchanged.

All 15 policy tests pass, including equal-review versus pooled means, undefined zero-candidate fractions, length bins, continued retries after agreement, stable ties, short-review consolidation and unresolved-result gating. The report's inline JSON round-trips exactly. The viewer audit checks **16,512 rendered cards across 43 views**, Unicode offsets, source reconstruction, filters, case links and navigation. This is mocked-DOM verification, not browser visual inspection. The offline report includes existing temperature/minimum-count comparisons alongside the new targets, without annotation forms.
