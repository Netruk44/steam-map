
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Spherical mixture weighting on the frozen pilot

Experiment date: October 24, 2026. After inspecting the [12-game objective and reliability panel](05_spherical-kmeans-panel-results.md), the user judged spherical k-means sufficient to try mixture weighting. This advances to the weighting experiment suggested in [the path-forward analysis](04_local-clustering-path-forward.md), using the existing frozen pilot.

Open the [anchor neighborhood report](../../experiments/2026/review-clustering/outputs/20261024T001105Z-16894afa/experiments/spherical-mixtures/neighbors/index.html) or the [whole-cohort impact summary](../../experiments/2026/review-clustering/outputs/20261024T001105Z-16894afa/experiments/spherical-mixtures/impact/index.html). The neighbor report initially compares k=4, alpha=0.75 (Method 3) with equal-review pooling (Method 8). “Reveal method names” identifies all variants; change filters avoid reviewing unchanged lists. No forms are required.

Spherical clustering substantially reduces ordinary-mean fallbacks, but moderate frequency tempering still makes small changes to game neighborhoods. This resolves the earlier question of whether widespread fallback was hiding the effect: the effect remains modest even among queries with retained subdivisions. Movement alone does not establish improved retrieval quality.

## Fixed inputs and settings

- Same 1,208 games, 176,219 reviews, frozen review IDs and original embeddings as the earlier full-cohort experiments; all games remain candidates.
- k=2 and k=4; ten uniform distinct-review initializations, seeds 0–9; 200-iteration limit; highest converged spherical objective. Invalid starts are discarded without balancing or dropping reviews.
- Alpha=1 arithmetic control, alpha=0.75 primary experiment, alpha=0.5 sensitivity check. No alpha=0 variant or parameter tuning against neighbor results.
- Existing retention settings unchanged: minimum 50 reviews, minimum three reviews per cluster, minimum cosine silhouette 0.05. Unsupported subdivisions use one raw mean. These are mechanical gates, not semantic validation or a new stability policy.
- Normalized review vectors for assignment; **raw arithmetic cluster means** for `normalize(sum(count**alpha * raw_mean))`. All reviews, including duplicates, retain their original frequency.
- No description blend, centering, dimensionality reduction, new embedding model or embedding recipe. The frozen extraction does not include descriptions.

Run directory: `05_review-aggregation/outputs/20261024T001105Z-16894afa/experiments/spherical-mixtures`. Original average-linkage and panel runs remain unchanged. This is the existing pilot, not a catalog rollout.

## Retention and arithmetic controls

| Requested k | Retained subdivisions | Mean fallbacks | Fallback reasons |
| --- | ---: | ---: | --- |
| 2 | 1,048 | 160 | 150 sparse; 10 small-cluster |
| 4 | 847 | 361 | 150 sparse; 199 small-cluster; 12 weak separation |

For context, the original average-linkage run retained 138 k=2 and one k=4 subdivisions under these same gates. The 150 sparse games stay at the mean for every method. Among 59 anchors, 58 retain k=2 subdivisions and 49 retain k=4.

Both saved alpha=1 game-vector matrices exactly match the cached float32 equal-review baseline; maximum absolute reconstruction error is zero for both proposed and retained partitions. Their neighborhoods are unchanged at every query. All 12 panel games reproduce their earlier proposed memberships exactly at both k values.

Of 21,160 spherical starts, 21,159 converged and one encountered an empty cluster. Every attempted game/cut had a converged result; the invalid start was discarded. These checks support reproducibility and arithmetic, not semantic correctness.

## Top-10 neighborhood changes

Every query and candidate uses the method being compared. Exact float64 cosine ranks exclude self and break computed score ties by ascending app ID. Changes are relative to equal-review pooling.

| k | Alpha | Changed membership, all 1,208 queries | Changed membership, retained-subdivision queries | Mean overlap, retained-subdivision queries | Changed membership, 59 anchors | Anchors with 2+ additions |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.75 | 184 | 159 / 1,048 | 98.47% | 11 | 0 |
| 2 | 0.5 | 391 | 338 / 1,048 | 96.64% | 19 | 1 |
| 4 | 0.75 | 239 | 173 / 847 | 97.93% | 12 | 0 |
| 4 | 0.5 | 469 | 336 / 847 | 95.74% | 20 | 2 |

The primary k=4 variant changes membership for 12 anchors, with one addition each. It changes membership or ordering for 38 anchors. At alpha=0.5, 20 anchors change membership and 49 change membership or ordering. Across the whole cohort, k=4 alpha=0.75 has only two queries with two additions; alpha=0.5 has 29 queries with two or more, with a maximum of three additions.

Even among the 847 games retaining four clusters, mean cosine to the equal-review vector is 0.999872 at alpha=0.75 and 0.999403 at alpha=0.5. Broad retention therefore does not turn these settings into large vector perturbations.

## Top-20 neighborhood changes

| k | Alpha | Changed membership, all queries | Changed membership, retained-subdivision queries | Mean overlap, retained-subdivision queries | Changed membership, anchors | Anchors with 2+ additions |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.75 | 339 | 296 / 1,048 | 98.52% | 15 / 59 | 0 |
| 2 | 0.5 | 632 | 543 / 1,048 | 96.97% | 31 / 59 | 5 |
| 4 | 0.75 | 440 | 330 / 847 | 97.90% | 24 / 59 | 0 |
| 4 | 0.5 | 734 | 539 / 847 | 95.99% | 39 / 59 | 7 |

Fallback queries can still have changed neighborhoods: their own vectors remain identical while other candidate vectors move. For example, k=4 alpha=0.75 changes top-10 membership for 66 of 361 fallback queries, including 31 sparse games. This is why retention and vector movement are reported separately from neighbor movement. Group summaries retain overlaps rather than double-counting them in the unique full-cohort total.

## Concrete inspection cases

- **GTA V Enhanced, k=4 alpha=0.75:** Call of Duty: Black Ops enters at rank 10, replacing Sleeping Dogs. The first nine positions are unchanged. The recognizable migration cluster increases its nominal count-coefficient share from 11.4% to 14.1%; at alpha=0.5 it reaches 17.3%. These are coefficient shares before centroid norms/directions and final vector normalization, not probabilities or measured topic contributions.
- **XCOM 2, k=4 alpha=0.5:** Hearts of Iron IV and Star Wolves 2 enter at ranks 9 and 10, replacing Shadowrun: Hong Kong and Zafehouse Diaries 2. This is one of the two anchors with two top-10 additions.
- **Cities: Skylines, k=4 alpha=0.5:** Tropico 6 and CivCity: Rome replace Anno 2205 and SimCasino. Cities itself uses the one-cluster fallback; these two additions arise from changes to candidate vectors. This is the other anchor with two additions.
- **Palworld, k=2 alpha=0.5:** Scrapnaut and Frozen Flame replace Cozy Island and Factorio at the edge of the top 10.

These are reproducible examples to inspect, not labeled improvements. The evidence report includes the underlying review excerpts and retained/fallback cluster summaries.

## Implementation and validation

The existing `cluster.py` already supports the requested weighting grid. The new `mixture_impact.py` consumes completed baseline/mixture caches, validates frozen cohorts, vector hashes and cluster memberships, and computes exact top-10/top-20 neighborhoods for all queries without opening SQLite or reclustering. It exports self-contained HTML, full metrics JSON, per-game CSV and a provenance manifest. Scopes include all games, retained subdivisions, fallbacks, and each frozen group with retention subsets. Empty scopes have null averages; alpha=1 and fallback-vector checks fail explicitly on drift.

The anchor evidence exporter reads review text from the historical embedding database in read-only mode. Text identity at original embedding time remains unverified, as in prior reports.

All **77 Python tests passed** with warnings treated as errors. New tests check bounded-memory top-k parity with the full ranker, ties, small cohorts, fallback query changes caused by candidate movement, subgroup denominators, empty scopes, and end-to-end cache-only exports. The generated eight-method, 59-anchor report passed the Node DOM behavior checks for filters, method selection, top-k, evidence, reveal and optional judgment export. This is script-behavior verification, not a browser visual check.

The next useful decision is whether these specific replacements improve the intended relationships. The experiment demonstrates substantially more retained partitions and measurable but modest weighting effects; it does not select a winning k/alpha or establish that every retained partition is semantically useful.

Follow-up: the user requested reinspection before catalog processing. The [cluster-length audit](07_cluster-length-audit.md) finds a strong length/style association across the pilot, including within recommended reviews. This limits interpretation of the mixtures as topic-frequency weighting and motivates investigating the representation before scaling.
