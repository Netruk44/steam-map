
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Review length is a major organizing signal in the spherical clusters

Audit date: October 24, 2026. The user observed that short positive and negative comments share clusters, particularly with k=4, and asked to inspect this before processing the full catalog. This audit uses the completed [spherical mixture pilot](06_spherical-mixture-weighting.md); no embeddings, memberships, gates or mixture vectors were changed.

**Finding:** the concern is substantially supported. Across the pilot, clusters strongly separate review lengths, including among recommended reviews alone. More clusters generally strengthen that association. Content and sentiment structure coexist with this length/style structure; the measurements do not establish that length is the sole or causal determinant. GTA V is an unusually favorable example compared with most pilot games.

Open the [length diagnostic report](../../experiments/2026/review-clustering/outputs/20261024T001105Z-16894afa/experiments/spherical-mixtures/length-audit/index.html). It includes cohort measurements, plots of every review in 14 evidence cases, k=2/k=4 cluster length distributions, and labeled review excerpts. No forms are required. The companion PNGs must stay beside the HTML.

## Scope and measurements

The audit reads all 1,208 frozen games and 176,219 review texts. There are 1,058 games with attempted spherical proposals at both k=2 and k=4. Retained subsets contain 1,048 k=2 and 847 k=4 partitions. Sparse/not-attempted cases remain in the exported game records but do not dilute the association summaries. Proposed and retained cases are distinguished explicitly.

All frozen reviews have matching stored text; 213 are empty after stripping whitespace. Text length is the number of Unicode characters after stripping leading/trailing whitespace. Length measures are not tokenizer counts. Excluding reviews with at most 30 characters is a separate sensitivity check.

The numerical measures are:

1. **Cluster/length association:** one-way eta squared of `log1p(characters)` grouped by cluster. This is the fraction of variance in **log review length** separated by the cluster groups, not the fraction of embedding variance or the fraction of clustering explained by length. The finite-sample adjustment subtracts the uniformly permuted-label expectation `(k−1)/(n−1)` and rescales by the remaining range. Negative adjusted values remain negative. This compensates for some automatic increase from using more groups; it is not a permutation test, semantic score or causal estimate.
2. **Length-only prediction of fixed memberships:** three stratified folds within each game. For each held-out review, predict the cluster with the closest training-cluster median log length. No words, embeddings, recommendations or game identifiers enter this predictor. Balanced accuracy averages recall equally over clusters; chance is 1/k. A cluster needs at least three text-available reviews for this check. Reviews are held out from the length-to-label fit; the reference spherical memberships were originally fitted on all reviews. This does not measure generalization of the clustering algorithm to unseen games or reviews.
3. **Sensitivity checks:** rank-transformed length, recommended reviews only, English-tagged reviews only, and removal of reviews with at most 30 characters. The recommendation label describes the whole review and is not a gold semantic label. Almost all reviews are already tagged English in the source metadata (176,218 English, one German); that language restriction provides little independent control and is not automatic language identification.
4. **Existing embedding geometry in the evidence cases:** correlation of character count with the first centered principal component of the cached unit review vectors. PCA is a measurement only; transformed vectors were not used for assignments or game aggregation.

Games receive equal weight in cohort summaries. The original 12-game panel was retained for evidence inspection, with Cities: Skylines and XCOM 2 added as familiar anchors before this audit's cohort measurements. No broad annotation or automatic topic-quality classification was performed.

## Cohort results

| Measure, median across games | k=2 retained partitions | k=4 retained partitions |
| --- | ---: | ---: |
| Games | 1,048 | 847 |
| Adjusted log-length association | 0.372 | 0.503 |
| Recommended-only adjusted association | 0.346 across 1,044 games | 0.487 across 846 games |
| Rank-length adjusted association | 0.403 | 0.548 |
| Association after removing ≤30-character reviews | 0.404 | 0.543 |
| Length-only held-out balanced accuracy | 83.9% | 56.8% |
| Chance balanced accuracy | 50% | 25% |

The association persists among recommended reviews, and excluding very short/blank reviews strengthens it rather than removing it. This makes a simple short-praise versus long-complaint explanation inadequate. It still does not distinguish length itself from related differences in specificity, subject matter, formatting or writing style.

Across all 1,058 matched proposals, the median adjusted association rises from 0.371 at k=2 to 0.491 at k=4. It is larger at k=4 for **951/1,058 games (89.9%)**, after the group-count adjustment. Among the 846 games retaining both cuts, it rises for 778 (92.0%). Raw prediction accuracies across k are not directly comparable because the number of target classes differs.

This pattern is also present in the randomly selected main group, not only familiar anchors: median adjusted association is 0.369 at k=2 and 0.490 at k=4 across its 1,000 games. The favorable GTA example therefore should not stand in for the pilot as a whole.

## Evidence cases

Cluster IDs below follow the saved canonical membership labels, displayed as C1–C4. Length medians are full-review character counts, not excerpt lengths. These are proposed partitions; Satisfactory's k=4 proposal falls back because it contains a singleton.

| Game | k=4 median characters, C1 / C2 / C3 / C4 | Adjusted length association | Recommended-only association |
| --- | --- | ---: | ---: |
| Stardew Valley | 34 / 331 / 40 / 340 | 0.572 | 0.573 |
| Satisfactory | 55.5 / 292 / 662.5 / 2,594 | 0.448 | 0.437 |
| No Place Like Home | 366 / 1,241 / 3,528 / 115 | 0.527 | 0.534 |
| GlitchSPANKR | 725 / 76.5 / 459 / 317 | 0.552 | 0.563 |
| GTA V Enhanced | 213 / 438 / 389.5 / 383 | 0.061 | 0.073 |

**No Place Like Home** has short opposing opinions in C4:

| Review ID | Full short text | Characters | Stored recommendation |
| --- | --- | ---: | --- |
| 170415963 | It's fun | 8 | Recommended |
| 191609224 | boring | 6 | Not recommended |
| 151260123 | Too repetitive | 14 | Not recommended |

Its other clusters have medians of 366, 1,241 and 3,528 characters. The report includes shortest positive/negative examples, near-median and longest reviews, a seeded random member, and a centroid-nearest member from each group. Selection roles are explicit; the examples are not a random semantic accuracy study.

**Stardew Valley** shows another issue: C1, C2 and C4 are all 100% recommended in the frozen sample, yet C1's median is 34 characters versus 331 and 340. Its three-review C3 contains negative/joking recommendations. The length structure is therefore not simply positive versus negative classification. The two similarly long positive groups also show that the partition contains additional structure beyond a single length axis.

**GTA V** is a counterexample to a universal length-only interpretation. Its four length distributions overlap substantially, and its length-only predictor reaches 33.4% balanced accuracy versus 25% chance. Previously inspected migration, text-chat, upgrade and technical-problem groups remain plausible subjects. Their existence does not negate the widespread style effect in other games.

## Literal opposite phrases

A deliberately narrow exact-phrase lexicon was used to find generic positive and negative comments, independently of the recommendation field. Examples include “good game”, “loved it”, “bad game”, “boring” and “trash”, with case/punctuation normalization. It does not classify arbitrary review text or infer aspect sentiment.

Among 74 attempted games containing both phrase types:

- At k=2, 73 games have at least one positive/negative phrase pair in the same cluster; 461 of 490 such review pairs coassign.
- At k=4, 64 games have at least one such pair; 417 of 490 pairs coassign.
- Restricting k=4 to retained partitions leaves 63 games, of which 54 have coassignment; 387 of 459 pairs coassign.

These pairs share reviews, reflect original duplicate frequency and are not independent observations. Phrase polarity can conflict with intended sentiment or recommendation, particularly for jokes. The lexicon selects a small, nonrepresentative subset of reviews; the results are evidence of the reported behavior, not a semantic error rate.

Opposite opinions sharing a cluster are not automatically wrong for a subject-based representation: two people can discuss the same subject and disagree. Generic comments also contain little subject information. The stronger concern here is the broad separation by amount/style of writing, including within positive reviews, alongside evidence that longer generic descriptions can form their own groups.

## The signal is already present in vector directions

The spherical assignment inputs are already unit-normalized, so this is not merely longer reviews having larger vector norms. Length is associated with directions in the cached embedding space. Absolute Spearman correlations between character count and the first centered embedding PC include:

| Game | Absolute length–PC1 correlation | PC1 share of centered embedding variance |
| --- | ---: | ---: |
| GlitchSPANKR | 0.922 | 10.5% |
| No Place Like Home | 0.862 | 17.7% |
| Shufflepuck Cantina Deluxe | 0.854 | 18.6% |
| Satisfactory | 0.831 | 13.4% |
| Stardew Valley | 0.773 | 17.2% |
| GTA V Enhanced | 0.458 | 8.7% |

These are 14 selected inspection cases, not catalog-wide PCA measurements. The PC calculation uses the cached float32 review vectors normalized again; assignments remain the original cached assignments. Correlation does not identify why the embedding directions carry this signal. In particular, it does not establish a prefix/metadata cause or justify removing a component indiscriminately.

## Implication for the experiment

The pilot supports investigating the input/representation before spending time on catalog-wide mixture weighting. Spherical k-means improved several outlier-dominated average-linkage proposals, but it also follows a strong nuisance or style direction. Count tempering can consequently change the relative influence of writing styles instead of recurring subjects.

A bounded same-model input ablation, as proposed in [the path-forward analysis](04_local-clustering-path-forward.md), is more diagnostic than choosing a new alpha: compare the current input recipe, minimal game context, and review text only on the same short/long, same-subject/opposing-opinion panel. The current recipe needs to be identified and reproduced for that comparison; historical embedding provenance remains incomplete. Chunking, prefix, model revision and review text must be recorded rather than assumed. Length-matched semantic checks can also test whether useful subjects survive within comparable length bands. None of those follow-up interventions was performed in this audit.

Do not treat balancing clusters, normalizing already unit vectors, removing a principal component, or splitting reviews into spans as established fixes. A useful partition can legitimately contain different opinions. The next check should establish subject agreement across lengths and separate subject from opinion before selecting another aggregation policy.

## Artifacts and verification

`cluster_length_analysis.py` validates the complete run, frozen cohort checksum, cut-cache checksums, IDs, labels and counts; it checks selected review-vector caches for the PCA measurements. It reads the historical database in one read-only transaction, records source identity, and creates a new output directory. No new clustering, embedding model, dependency installation or catalog processing occurred.

Exports are `index.html`, `metrics.json`, `game-length-summary.csv`, two scientific PNG figures and a manifest with implementation/source/output hashes. All 81 Python tests passed with warnings treated as errors. New checks cover variance accounting, label invariance, constant/missing inputs, deterministic held-out prediction, no-signal prediction, phrase matching, recommendation conditioning, read-only end-to-end export, safe HTML text, output preservation and tampered cut rejection. Figures were visually inspected; browser visual layout was not tested. Source text identity at original embedding time remains unverified.

Follow-up: [the completed no-store-description experiment](08_no-store-description-comparison.md) compares regenerated embeddings on the original 12-game panel. Review neighborhoods change substantially, while length association weakens unevenly and remains strong in several cases. It does not isolate the store description from other historical-generation differences.
