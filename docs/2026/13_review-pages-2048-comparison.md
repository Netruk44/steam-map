
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# 2,048-token review pages versus 512-token pages

Analysis date: October 24, 2026, America/New_York. Follows the [512-token experiment](11_review-pages-512-comparison.md) and [MPS memory diagnosis](12_mps-embedding-memory.md).

Open the [combined HTML comparison](../../experiments/2026/review-clustering/outputs/20261024T001105Z-16894afa/experiments/review-page-size-comparison/index.html) or [all-target page evidence viewer](../../experiments/2026/review-clustering/outputs/20261024T001105Z-16894afa/experiments/review-page-size-comparison/evidence.html). The viewer starts with the new 2,048-token arm and can switch among all six target/seed variants plus individual reviews. All pages remain inspectable when there are too few units for a cluster proposal.

**Finding:** the completed 2,048-token run does not strengthen the case for larger pages as a topic-clustering representation on this panel. It compresses each game into substantially fewer mixed-topic units, produces less reproducible four-cluster partitions and repeatedly isolates tiny or unusual-text groups. Game-level pooled vectors remain fairly consistent across packing seeds, but less consistent than 512-token pages. Their downstream recommendation quality remains unmeasured.

## Verified scope and execution-policy audit

All **36 game/seed batches are complete**, preserving the same **12 games and 3,383 original review IDs/texts** in each packing. The effective template remains `\nGame Review:\n\n{content}`. There is no interpolated game metadata. Model revision, tokenizer rules, context, software versions, source snapshots and preparation implementation match the earlier review-only/512-token experiment.

| Packing seed | Completed 2,048-token recipe | Pages |
| --- | --- | ---: |
| 0 | `f76edfce73f5048cbb82a7a4074d1f279da5812795507ed2aaec134747d8202a` | 203 |
| 1 | `e618d938820fea8632530bead33db000dd11dbde32e02373b5707baa2ab767cd` | 205 |
| 2 | `cdd760d35b3d6f107d11b1f10d4756d8492098762002b23b231e48a58b2e2f9a` | 202 |

The execution policy differs from the earlier controls: masked right padding to 128-token tensor buckets, disabled embedding KV caching and per-forward MPS cleanup are now recorded. The wrapper implementation fingerprint also differs. These outputs are therefore **explicitly audited execution variants**, not identical generation provenance or an undisclosed pure page-size ablation.

The interrupted original 2,048-token run provides an unusually useful control: 22 completed batches across eight games contain **273 exact matching pages**. The audit verifies both sets of source snapshots, complete coverage, rendered texts, spans, token counts, identities, vector checksums and dimensions. Only then does it compare vectors:

- Minimum cosine across the 273 matching inputs: **0.9999999999910074**.
- Largest raw float32 vector-component difference: **4.172325134277344×10⁻⁷**.
- All **22 comparable proposed partitions** replayed with identical k-means settings have **ARI 1** between old/new exact-input vectors.

Fourteen new batches have no completed old counterpart; they are not assigned fabricated parity scores. The evidence makes a material execution-policy effect unlikely on the measured overlap, while preserving the distinction in provenance. It is not a proof of globally bitwise-identical outputs or semantic quality.

The audit is [saved separately](../../experiments/2026/review-clustering/outputs/20261024T001105Z-16894afa/experiments/review-pages-2048/execution-audit.json). Default generation matching remains strict. An explicit `--execution-reference-recipe` option enables this narrow comparison only when template, non-execution model metadata, preparation and page target/seed match, the recorded MPS policy is recognized, and every available old complete batch passes the exact-input parity thresholds. Every changed seed needs at least one complete reference batch. Other model/revision/tokenizer/software changes remain errors.

## Page size and sample reduction

| Target/seed | Pages across panel | Median source-text tokens | Median reviews/page | One-review pages |
| --- | ---: | ---: | ---: | ---: |
| 512 / 0 | 875 | 463 | 3 | 31.8% |
| 512 / 1 | 867 | 466 | 3 | 30.6% |
| 512 / 2 | 872 | 466 | 3 | 29.2% |
| 2,048 / 0 | 203 | 1,956 | 16 | 1.5% |
| 2,048 / 1 | 205 | 1,951 | 14 | 2.4% |
| 2,048 / 2 | 202 | 1,958 | 15 | 1.0% |

Maximum full-input lengths are 2,108/2,119/2,111 tokens, including heading and separators, within the 4,096-token model context. The page target excludes those framing tokens. All original source characters are retained once in each packing. Summed span-token mass is 364,566 per 2,048-token seed versus 364,646 per 512-token seed; the 80-token difference (about 0.022%) reflects tokenization at changed split boundaries, not omitted reviews.

| Game | Original reviews | 512-token pages, range across seeds | 2,048-token pages, range across seeds |
| --- | ---: | ---: | ---: |
| Counter-Strike: Source | 600 | 89–90 | 20–21 |
| Shufflepuck Cantina Deluxe | 100 | 38–40 | 9 |
| Stardew Valley | 100 | 12 | 3 |
| Factorio | 600 | 140–142 | 32–34 |
| Satisfactory | 100 | 27–29 | 6–8 |
| Dungeon Brewmaster | 92 | 23–24 | 5–6 |
| So, uh... a spaceship crashed in my yard. | 102 | 13–14 | 3 |
| Dyson Sphere Program | 593 | 130–134 | 29–30 |
| No Place Like Home | 285 | 146–152 | 35–37 |
| Loddlenaut | 105 | 33–36 | 8 |
| GlitchSPANKR | 206 | 33–35 | 8 |
| GTA V Enhanced | 500 | 173–177 | 40–41 |

Under the predeclared requirement of at least three units per requested group, k=4 needs twelve pages. Only **five games** qualify at 2,048 tokens: Counter-Strike: Source, Factorio, Dyson Sphere Program, No Place Like Home and GTA V Enhanced. The other seven are preserved as unclustered evidence, rather than forced into unsupported proposals. At k=2, nine games qualify in every seed; Dungeon Brewmaster additionally qualifies in seeds 0/1 but not seed 2.

## Matched clustering comparisons

Spherical k-means settings are unchanged: k=2/k=4, best of ten restarts (seeds 0–9), maximum 200 iterations, minimum three units per retained group and minimum cosine silhouette 0.05. Each page is one clustering unit; text-token weights apply to game pooling, not fitting. All proposed partitions are diagnosed before fallback. The gates are heuristics, not semantic ground truth.

The following rows use the **same five eligible games across all seven variants**, so they do not substitute the earlier 12-game medians:

| k=4 diagnostic, median across matched games | Individual reviews | 512 seed 0 | 512 seed 1 | 512 seed 2 | 2,048 seed 0 | 2,048 seed 1 | 2,048 seed 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Adjusted cluster/log-token association | 0.284 | 0.057 | 0.067 | 0.036 | 0.022 | -0.013 | 0.095 |
| Adjusted cluster/log-character association | 0.302 | 0.060 | 0.082 | 0.058 | 0.039 | 0.263 | 0.181 |
| Independent-refit median ARI | 0.908 | 0.574 | 0.525 | 0.376 | 0.162 | 0.148 | 0.288 |
| 80%-unit-subsample median ARI | 0.779 | 0.472 | 0.432 | 0.386 | 0.242 | 0.351 | 0.088 |

Both page targets reduce median token-length separation versus individual reviews, but 2,048 has no consistent additional advantage across seeds or character-length diagnostics. The finite-sample-adjusted association can be negative; this is retained rather than clipped. Length association measures scalar length variance, not embedding variance or semantic accuracy.

The 2,048-token k=4 partitions are less reproducible in independent refits on these same five games. Three independent best-of-ten refits and five 80% unit subsamples follow the earlier protocol. This does not isolate representation quality from reduced sample size: subsampling a page also removes a different amount/mix of source text than subsampling a review or a smaller page.

**None of the 15 eligible 2,048-token k=4 game/seed proposals passes the current gates.** Thirteen have a group smaller than three pages; the other two are Factorio proposals with silhouettes 0.046 and 0.049, below the 0.05 threshold. Small shifts around a heuristic cutoff are not a semantic verdict, but they do not establish a stronger clustering representation. At 512 tokens, 6/7/5 of 12 proposals pass by seed. At 2,048, k=2 passes 5/6/4 proposals out of 10/10/9 attempted games.

There are **no games** where all seven k=4 variants have at least three members in every proposed group. The fully matched k=4 length-only prediction row is therefore undefined. The report does not fabricate an accuracy or silently compare different measurable cohorts.

## Final short pages can dominate a length statistic

Counter-Strike: Source seed 0 illustrates the remaining packing artifact. Its final 2,048-target page has only **174 review-text tokens**, about **0.45%** of the game's span-token mass, and four source reviews. The k=4 proposal isolates it as a singleton. Full-data adjusted token-length association is **0.961**.

Keeping the original assignments but excluding that page from the length statistic reduces association to **0.0055**; the singleton group disappears, leaving three represented groups. Seed 2 has a 502-token final page in a singleton; its corresponding statistic changes from **0.871 to 0.0569**. Seed 1's final page has 1,462 tokens and belongs to a larger group; its association is already low.

This is a diagnostic, not a new complete-data method. Removing a page omits original review text, and refitting was not performed for this check. All actual clustering and pooled vectors retain the final page. Its text-token weight limits its direct pooling influence, while unweighted clustering still gives it one observation. A larger target does not guarantee that every page is similarly sized or similarly structured. The combined report records the same fixed-label final-page diagnostic for every available target/game/seed/cut.

## Evidence and source influence

Selected central, random, boundary and nearest-page evidence remains available in full. Examples suggest more mixing rather than cleaner common-opinion themes:

- **Counter-Strike: Source:** a central 2,048-token page can contain dozens of reviews mixing server complaints, nostalgia, CS2 comparisons, hardware performance and generic approval. Some tiny groups isolate short final pages or idiosyncratic text rather than shared gameplay topics.
- **Factorio:** the seed-0 counts are 24/5/1/3 pages; the singleton contains a large repeated “factory must grow” source plus another review. Other groups combine addiction jokes, automation praise and expansion discussion. Seeds 1/2 have sufficient group sizes but weak separation under the existing heuristic.
- **Satisfactory:** the game now has only 6–8 pages. In seed 0, the k=2 proposal has four mixed pages versus two pages entirely from the same Unicode-heavy original review, `153423546`. The larger group includes all 100 source IDs because the remaining fragment of that review is mixed with others. Source-ID counts can overlap across page clusters. In seed 1, a one-page cooking recipe is the smaller group, while the other seven pages mix the remaining material. Uniform token targets do not remove unusual-source influence.
- **GTA V Enhanced:** sampled pages mix migration, missing-chat, launcher, performance and general praise. Copied policy complaints and checklist formatting remain conspicuous in small groups. The seed-0 k=4 counts are 10/2/25/3; seed 1 gives 20/5/14/2, and seed 2 gives 28/6/5/2.

These are interpretations of selected exported examples, not exhaustive semantic annotations. The source-review/token-share display prevents several fragments from one review being read as several independent opinions. No cleaning, deduplication, source influence caps or review removal was applied. The six original review-pair checks are not rescored through page coassignment: packing reviews together gives them one vector by construction.

## Pooled game-vector comparisons

All 12 games remain in pooling and panel-neighbor comparisons, regardless of cluster eligibility. Both targets use the same explicit source-text-token weighting, with equal-review and text-weighted individual controls. Joint embedding is nonlinear; token weighting is a verbosity control, not an algebraic equivalent.

| Comparison | Median same-game cosine, range across seeds/pairs |
| --- | ---: |
| 512 pages vs equal-review individual control | 0.928–0.929 |
| 2,048 pages vs equal-review individual control | 0.895–0.899 |
| 512 pages vs text-weighted individual control | about 0.985 |
| 2,048 pages vs text-weighted individual control | about 0.957–0.958 |
| 512 pages across packing-seed pairs | 0.998930–0.999013 |
| 2,048 pages across packing-seed pairs | 0.992860–0.994178 |
| 512 vs 2,048, same packing-seed number | 0.978559–0.979935 |

The new pooled vectors are fairly packing-stable, but less so than 512-token pages; the worst same-game cosine between 2,048-token seeds is 0.97953. Mean panel top-3 neighbor overlap across 2,048-token seed pairs is 88.9–91.7%, versus 88.9–97.2% at 512. Comparing targets with the same seed gives 80.6%, 83.3% and 94.4% top-3 overlap. Different page boundaries mean matching seed numbers do not identify matching page inputs.

Larger pages move game directions further from both individual controls. That establishes a representation change, not better recommendations. These rankings have only 11 available neighbors for each game; they cannot validate a catalog-wide retrieval result. Full rankings and every pairwise method comparison are retained in the HTML/JSON.

For source-topic membership across targets, the analysis uses fractional span-token allocations and label-matched shared source mass, not page-index ARI. The source-review IDs remain aligned while page membership changes. These overlaps are descriptive, unadjusted for chance and do not reconstruct individual-review embeddings.

## Implication and implementation

Increasing to 2,048 tokens smooths much of the input-length distribution, but on this panel it sacrifices clustering observations and mixes more subjects without a consistent semantic or stability gain. The comparison supports keeping aggregation and topic discovery as separate decisions. The current evidence does not justify increasing the page target further as a topic-clustering remedy. Stable pooled directions still need a broader frozen game-candidate evaluation against both individual controls before choosing a default aggregation policy.

The updated `analyze_review_pages.py` preserves strict default matching while exposing the explicit execution-reference audit. `compare_review_page_targets.py` combines completed targets, validates exact frozen sources/shared individual controls and analysis settings, compares matched measurable game sets, exports all panel game-vector rankings, and creates a combined viewer. The viewer now shows page bodies and nearest pages even when a cut has no supported proposal. All original and earlier result files remain available; only this turn's preliminary reports were rebuilt during implementation.

All **109 analysis tests passed**, including execution-reference rejection for unrelated model changes, exact-input/vector parity failure cases, read-only audited exports, cross-target frozen-source/control checks and inspectable evidence for insufficient page counts. DOM checks exercised all game/variant/cut selections in both new viewers, including cases without proposals. The scientific comparison figure was visually inspected. Output/input checksums and local links were verified. No new embedding inference, database writes, dependency installation or full-catalog processing was performed for this comparison.
