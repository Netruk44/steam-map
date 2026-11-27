
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# The Stanley Parable / Ultra Deluxe: review and map diagnosis

The embeddings recognize this pair as close. The current map substantially distorts that relationship. Ultra Deluxe also has a measurable repetition-weighting problem; this is stronger evidence than merely observing short reviews.

Analyzed 2026-11-07, using the currently exported **82,881-game** bank, seeds 0/1/2. No production database, profiles, map, or inference process was changed. This is a read-only analysis of existing vectors; no new embeddings were generated.

## Original-space similarity versus the map

The pair's cosine is **0.865057**. Ultra Deluxe is the original's **#4** neighbor; the original is Ultra Deluxe's **#1**, ahead of its next neighbor at 0.805703. These ranks were computed exactly over the exported eligible game population, independently of UMAP.

| Direction | Original-space rank | Map seed 0 rank | Map seed 1 rank | Map seed 2 rank |
|---|---:|---:|---:|---:|
| Original → Ultra Deluxe | 4 | 12,637 | 7,555 | 7,869 |
| Ultra Deluxe → Original | 1 | 10,047 | 6,539 | 6,935 |

Map ranks count Euclidean distance in each displayed projection; they are not similarity scores. Ultra Deluxe retains **0/10** of its original-space top ten among its displayed ten nearest neighbors, for every seed. The original retains 5/10, 4/10, and 3/10. For example, Ultra Deluxe's closest map point in seed 0 is *encrypt.*, which is only its #1,948 original-space neighbor (cosine 0.7191).

This establishes projection distortion at this location, not that the encoder regards the two games as unrelated. We did not reconstruct UMAP's approximate neighbor graph or measure its search recall, so this analysis does not distinguish approximate-neighbor errors from the projection's optimization and competing graph relationships. Repeated seeds alone do not establish faithful neighborhood preservation.

## Coverage and review content

| Measure | Original | Ultra Deluxe |
|---|---:|---:|
| Imported reviews | 541 | 132 |
| Reviews represented by ≥1 embedded snippet | 378 | 100 |
| Pooled pages / packed pages | 38 / 58 | 13 / 22 |
| Embedded source tokens / packed source tokens | 19,184 / 29,073 | 7,059 / 15,470 |
| Median review characters | 82 | 66.5 |
| Reviews ≤40 characters | 25.9% | 35.6% |
| Reviews ≤100 characters | 56.4% | 65.2% |

These are the imported local reviews, not all Steam reviews. Both profiles are incomplete. The current available page means match the exported vectors to numerical precision, so a stale pooled profile does not explain this particular observation.

Short text alone does not establish low quality. The stronger evidence is three specific reviews in Ultra Deluxe, each occupying an entire page:

| Review ID | Content | Page number (zero based) | Tokens | Current token weight |
|---|---|---:|---:|---:|
| 171037458 | Repeats “the end is never…” | 3 | 1,694 | 24.00% |
| 170561128 | Repeats the same phrase in capitals | 9 | 1,276 | 18.08% |
| 171508803 | Repeats “bucket is life, bucket is love” | 1 | 870 | 12.32% |
| **Total** | **Three reviews** | | **3,840** | **54.40%** |

The weights are coefficients in the pre-normalization weighted vector sum, not percentages of semantic influence or variance explained. The two “end” reviews were accepted with no split; the bucket review is unresolved and uses the whole review. Repetition lacks meaningful internal boundaries, so rerunning segmentation alone is not an obvious remedy.

The original also has an 8,000-character “end is never” review (201529089), but its 1,883-token page accounts for only **9.82%** of current weight. Removing it alone actually *decreases* the pair cosine to **0.822560**: shared repetitive text currently helps connect the two profiles as well as obscuring descriptive content.

The 512-token page target is soft. An individual unsplit section can exceed it and receive its full source-token weight. That lets these long repetitive sources outweigh many short substantive reviews despite segmentation and paging.

As a descriptive check, reviews with ≥500 characters and compressed UTF-8 size <10% of their original size account for:

- Original: 2 reviews, 2,293 tokens: **11.95%** of currently embedded weight and **7.89%** of all packed source tokens.
- Ultra Deluxe: 11 reviews, 11,110 tokens: **63.93%** of currently embedded weight and **71.82%** of all packed source tokens.

This compression rule is an evidence aid, not a production quality filter. The accompanying evidence shows every flagged source. Several large repetitive Ultra Deluxe pages are still unembedded, so completing the current bank will not necessarily dilute this issue.

## Existing-vector sensitivity checks

| Construction | Pair cosine | Original → Ultra Deluxe rank | Ultra Deluxe → Original rank |
|---|---:|---:|---:|
| Current source-token page weights | 0.865057 | 4 | 1 |
| Equal weight per existing page | 0.897981 | 3 | 1 |
| Cap each page's weight at 512 tokens | 0.883746 | 4 | 1 |
| Remove Ultra Deluxe's three isolated repetition pages | 0.917236 | 1 | 1 |
| Also remove the original's largest repetition page | 0.908397 | 1 | 1 |

These are counterfactual pooled vectors, compared against unchanged exported profiles for every other game. Both members of the pair use the listed construction. No new map was fitted, no source was re-embedded, and no production filtering or weighting policy was changed. The three Ultra Deluxe removals isolate whole single-review pages, so they do not remove unrelated snippets from mixed pages. Other per-review removal diagnostics in the JSON may remove mixed pages and must not be interpreted as isolating one review.

These checks support a material review-composition effect. They do not prove that a global cap/filter improves other games or repairs the projected placement. Equal-page weighting also changes the influence of short final pages and is not equivalent to equal-review pooling.

## What this suggests next

Use this pair as a regression case for two separate bounded checks: repetition-aware source weighting before packing/pooling, and faithful map neighborhoods against exact original-space neighbors. Evaluate both together with other representative games before changing the catalogue policy. Splitting repeated phrases into more sections supplies no new semantic information and, with source-token weighting, retains their disproportionate total weight.

No blanket removal of jokes or short reviews follows from this result. Some jokes carry highly game-specific information. The concrete failure here is repeated tokens being treated as additional evidence, plus an already-close pair losing its neighborhood relationship in the projection.

## Artifacts and checks

- `13_review-pipeline/outputs/stanley-comparison-v1/evidence.html`: self-contained tables, review evidence, and full source text behind expandable entries.
- `analysis.json`: exact ranks, per-seed map neighbors, page membership and text, per-page leave-out checks, source weights, sensitivity results, and export identity/checksums.
- The exported bank has 82,881 finite 2,560-dimensional vectors. Its SHA-256 matches `export.json`. Pair ranks and cosine were checked independently using elementwise dot products. Pooled page token totals and current-to-export profile agreement were verified.
- The page bootstrap in the JSON is descriptive only: source reviews can span multiple pages, so it is **not** a whole-review resampling experiment or a confidence interval for representation quality.
