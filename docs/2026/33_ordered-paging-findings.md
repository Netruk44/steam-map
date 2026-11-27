
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Ordered paging: completed comparison

[Open the packing comparison](../../experiments/2026/ordered-review-paging/outputs/ordered-pages-v1/report/packing-comparison.html) · [Inspect pages and all rankings](../../experiments/2026/ordered-review-paging/outputs/ordered-pages-v1/report/index.html) · [Verification](../../experiments/2026/ordered-review-paging/outputs/ordered-pages-v1/report/verification.json).

The queued pipeline completed successfully on October 30, 2026, at **2:33 p.m. Eastern**. All 2,713 page inputs are embedded. Analysis and verification completed automatically afterward, including 252 game/order source-coverage replays and independent pooling/token checks. The present follow-up adds a cached comparison of PCA-versus-shuffle effects against variation between the three shuffled packings. No new embeddings or maps were generated.

**The initial result supports investigating paging further, but does not establish a preference for PCA ordering.** Several previously inspected neighborhoods look more focused under both PCA and shuffled pages. Ordering has a measurable additional effect, while the largest visible changes accompany paging itself and, in some cases, source-token weighting.

## Keep the two effects separate

All arms use the same **63 games, 3,137 reviews and 8,880 snippets** from the fifty-review pilot. This is not the 20,500-review bank behind map v2. Sources, snippets, template, embedding model and 512-token soft target remain matched. Nine oversized snippets are intact singletons in every arm. The three shuffled packings use the same sources and vary only packing; these are not independent source-sampling replicates.

| Original-space top-five agreement | Token-weighted pages | Approximate review-mass pages |
| --- | ---: | ---: |
| PCA versus a shuffle, mean across three seeds | 81.6% | 71.4% |
| Between shuffled packings, mean across three pairs | 90.2% | 86.7% |

With the primary token weighting, switching to PCA changes about **18.4%** of neighbors, versus **9.8%** when switching shuffle seeds. Thus the ordering effect exceeds the observed packing variation on this bank. Three shuffles are a descriptive control, not a statistical significance test or a broad estimate of packing uncertainty. More movement does not imply better neighbors.

PCA pages are somewhat closer to their matching unpaged controls:

| Profile agreement with matching unpaged weighting | PCA | Shuffle range |
| --- | ---: | ---: |
| Top-five overlap, token weights | 71.1% | 67.0–69.2% |
| Mean same-game profile cosine, token weights | 0.9115 | 0.8861–0.8881 |
| Top-five overlap, approximate review mass | 66.0% | 61.0–64.4% |
| Mean same-game profile cosine, approximate review mass | 0.8716 | 0.8186–0.8226 |

This establishes a geometric difference, not semantic superiority. Equal-review whole vectors, normalized-within-review section means, raw snippet-token means, and approximate review-mass pages answer different weighting questions and should not be treated as interchangeable controls. Scalar page weights cannot undo mixed-source joint encoding.

## Representative neighborhoods

These are exploratory case interpretations, not an independently labeled relevance benchmark.

- **Stardew Valley:** equal-review whole profiles put Sun Haven, Satisfactory, Stanley Parable, PowerWash Simulator and Day of Defeat: Source in the top five. PCA pages instead give Sun Haven, Roots of Pacha, Portia, NPLH and Loddlenaut. All three shuffled page profiles also concentrate on farming/cleanup games: Sun Haven, Roots of Pacha, NPLH, Portia and Graveyard Keeper. Most of this promising change is shared by both page orders. The unpaged snippet-token control has its own odd top five, so token weighting alone does not reproduce the paged result.
- **Satisfactory:** equal-review whole profiles include Stardew and PowerWash Simulator. Both PCA and shuffled token-weighted pages yield five factory/logistics games. The unpaged snippet-token control also gives five factory games, showing that source weighting already explains part of this change. PCA puts shapez 2 first and Factorio second; all three shuffles keep Factorio first. There is no clear ordering winner from this case.
- **Dungeon Brewmaster:** PCA pages recover Startenders, Bartender VR Simulator, Cooking Simulator VR, Job Simulator and Accounting+. Every shuffled packing replaces Accounting+ with NPLH in fifth. This is one useful example in PCA's favor, rather than a general result. The reciprocal NPLH-to-Dungeon relation remains around ranks 8–11 across token-paged profiles.
- **NPLH:** Fresh Start, Graveyard Keeper and Portia remain the stable first three in every page order. PCA adds Coral Island and Loddlenaut; shuffled tails mix Coral Island, Roots of Pacha and Island Saver. These small differences need more than rank counts to select a winner.
- **CSS:** all four page orders recover the same five Source shooters.
- **DSP:** all orders remain factory-focused. PCA replaces Factorio in the top five with shapez 2; shuffles retain Factorio. More changes are not automatically improvements.
- **GTA V Enhanced:** all page orders give the same five candidates, reordered: GTA V, Watch Dogs 2, Saints Row: The Third, CS2 and Cities: Skylines II. The CS2 relationship persists.

The Stardew/Satisfactory pair weakens under paging: Satisfactory moves from second for Stardew under whole/section equal-review means to sixth with PCA pages and sixth–eighth with shuffles. The matched unpaged token control already moves it to twenty-first, so a claim that ordering alone fixes this relationship would be incorrect.

## What the actual pages show

PCA grouping increases old-vector cross-review page coherence from **0.528–0.530 to 0.572**, measured in the same embeddings used to select the axis. The median absolute correlation of PCA coordinate with snippet token length is **0.555**. These remain in-sample diagnostics, not an independent topic assessment.

The inspected first/middle/last pages show meaningful separation, but often along informativeness/length as well as content:

- Stardew's first ordered page contains snippets from **37 distinct reviews**, beginning with “good”, “Good”, “just good”, “It's perfect.” and “great game”. Later pages include farming, seasons, NPCs and comparisons with other farm sims. Its score/length correlation is **+0.701**.
- Satisfactory's first ordered page contains **30 reviews**, starting with generic praise. Its final page includes factories, landscape, production lines and infrastructure from six reviews. Its score/length correlation is **+0.667**.
- Dungeon Brewmaster starts with VR/tavern/potion descriptions, while its final page has nineteen reviews' recommendation, refund and abandonment material, including a literal period. Its correlation is **−0.545**; the axis sign is conventional.
- NPLH's first page includes general recommendation fragments; middle/later pages discuss trash, quests, farms and vacuuming. Its correlation is **+0.618**.

Grouping generic material together can be useful without implying that one PCA axis recovers a set of distinct gameplay topics. Ordering also determines which game-specific sentences surround short generic comments inside a jointly encoded page. That contextual mechanism is plausible from the examples, but it has not been isolated experimentally.

## Absolute cosine changes substantially under joint encoding

| Game profile | Mean cosine across all 1,953 pairs |
| --- | ---: |
| Whole-review equal mean | 0.8682 |
| Section equal-review mean | 0.9272 |
| Unpaged snippet-token mean | 0.8809 |
| PCA pages, token weights | 0.6904 |
| Shuffled pages, token weights | 0.6206–0.6262 |

Unlike the previous simple section reconstruction, paging reduces the cohort's high common cosine background. This is a numerical observation, not proof that lower cosine is more correct. PCA pages retain a higher shared background than shuffled pages; that too supplies no independent quality ordering.

## What remains worth checking

No additional generation is needed to inspect this run. The current evidence warrants discussing the page examples and recurring game relationships before scaling. The initial report already exposes all twelve constructions and example pages for every game; the companion comparison presents the selected cases and separates order effects from between-shuffle variation.

If we continue with an ordering experiment, a **token-length-sorted control** would help isolate how much of the PCA result comes from length/informativeness. Only then would a nonlinear one-dimensional ordering be an informative extension. Another immediate full-source run would also change source sampling and page count, so it would answer a different question. No further model runs or production changes were started by this analysis.

The companion artifacts are produced with:

```sh
# From the repository root; uses only completed cached results:
12_plotly-map/.venv-map/bin/python 07_review-paging/compare_packings.py
```

The original verified report, frozen implementation and generated vectors are unchanged. The companion manifest pins its source verification, original metrics/profiles, implementation and new files separately.
