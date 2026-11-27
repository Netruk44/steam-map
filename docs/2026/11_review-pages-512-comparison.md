
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Seeded 512-token review pages

Analysis date: October 24, 2026. Follows the [review-only individual-review comparison](10_review-only-embedding-comparison.md) and the [page experiment design](04_local-clustering-path-forward.md).

Follow-up: the [completed 2,048-token comparison](13_review-pages-2048-comparison.md) now adds all three larger-page seeds, exact-input execution-policy parity evidence, and a combined target viewer. The results below remain the 512-token experiment.

Open the [numerical HTML report](../../experiments/2026/review-clustering/outputs/20261024T001105Z-16894afa/experiments/review-pages-512/index.html) and the [page evidence viewer](../../experiments/2026/review-clustering/outputs/20261024T001105Z-16894afa/experiments/review-pages-512/evidence.html). The viewer can switch among individual reviews and all three packing seeds. It exposes full selected page contents, original review IDs/source spans, nearest pages, random/boundary evidence, all-unit assignments, distinct source-review counts and dominant source token shares. No assessment forms are required.

**Finding:** paging strongly reduces the measured length association and gives pooled game vectors that are consistent across packing seeds. It does **not** establish a better topic-clustering representation. Page clusters are less stable in independent fits, often combine several subjects, and can isolate formatting or repeated text. Token-weighted individual review vectors are an important control: pooled page vectors are much closer to that control than to an equal-review mean. These results separate a potentially useful game-aggregation representation from an unproven topic-discovery representation.

## Verified generation and units

All three experiments are complete for the same **12 games and 3,383 frozen original reviews**, with identical raw source snapshots, recorded model/revision, tokenizer, software versions, input-preparation implementation and review-only template as recipe `40bb9355ce83b714139b226dedef14f70f30517677275c9d8dcb1735134495b5`.

| Packing seed | Page recipe | Completed games | Pages |
| --- | --- | ---: | ---: |
| 0 | `fbaa5bcd7c9169204fd349601067d89b1b5bef3cde39cf67c931f266b0516737` | 12 | 875 |
| 1 | `ac312a32b987aed05b081fe7ba859fd82a627bf45679c593a15ceaa0c36b36ce` | 12 | 867 |
| 2 | `a71cc85d93999fadbd5032291af89f0ca6a18d1de4e27593413e1347809c59ff` | 12 | 872 |

The saved template remains `\nGame Review:\n\n{content}`. The model is `Qwen/Qwen3-Embedding-4B`, revision `5cf2132abc99cad020ac570b19d031efec650f2b`, with 2,560 dimensions and 4,096-token context. There is no document instruction or interpolated game metadata. The only generation configuration differences from the individual control are grouped-page mode, the 512-token target and the packing seed. Packing seeds 0/1/2 determine review order and membership; they are distinct from spherical k-means restart seeds 0–9.

The new verifier checks every rendered document against its recorded template and raw review spans; exact frozen membership and source snapshots; complete nonoverlapping character coverage; recipe/batch/input identities; vector checksums, dimensions, finite/nonzero directions; recorded token arithmetic, page target and context limit; and current evidence text against generation. It rejects missing/ambiguous batches instead of choosing a recent version. It reads the database without writing or performing new inference. Counts are saved generator/tokenizer records verified for identity and arithmetic, rather than independently retokenized by this analysis.

Pages are a distinct unit throughout. The individual-review importer continues to reject grouped pages. The new analysis exports its own page JSON/vector caches and source cohort, rather than substituting page indices for original review IDs in a native review extraction. Split reviews may occur in multiple pages, but their source characters are neither lost nor repeated within a packing.

## Actual page sizes

| Packing seed | Review-text tokens: p25 / median / p75 | Median source reviews per page | One-review pages | Below 256 text tokens | Maximum full input tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 368 / 463 / 497 | 3 | 31.8% | 9.9% | 539 |
| 1 | 379 / 466 / 497 | 3 | 30.6% | 10.0% | 542 |
| 2 | 367 / 466 / 499 | 3 | 29.2% | 11.5% | 543 |

The target is the sum of source-span review-text tokens; it excludes the heading and review separators. Full inputs can therefore exceed 512 tokens while staying well below the model context. Whole-review boundaries and final short pages explain underfilled pages. The short final page remains and receives its actual text weight. Source review counts include a long review fragment as one review in that page; the same review can appear again in another page.

The individual baseline has 3,383 review units. It pools the two original embedding chunks of Satisfactory review `153423546` back into one normalized review vector, as in the previous analysis. The page arms have only 12–177 units per game, depending on game and seed. Stardew has 12 pages in every packing; that is a small sample for four-way clustering.

## Length effects and cluster reliability

All units use unweighted spherical k-means with ten restarts, seeds 0–9, maximum 200 iterations and k=2/k=4. Page clustering does not apply the old 50-review threshold to page counts: every game/cut with at least 3k units is attempted. Minimum three units per retained group and cosine silhouette at least 0.05 remain exploratory gates, not semantic validation. Proposed partitions are measured before fallback.

Each row below uses the same games across the individual control and every packing. Values are medians across games. The token metric is new; the character metric matches the earlier review-only baseline and counts trimmed source characters, excluding page separators and prefix.

| Diagnostic | Individual reviews | Seed 0 pages | Seed 1 pages | Seed 2 pages | Games |
| --- | ---: | ---: | ---: | ---: | ---: |
| k=2 adjusted cluster/log-token association | 0.290 | 0.006 | 0.009 | 0.012 | 12 |
| k=4 adjusted cluster/log-token association | 0.331 | 0.066 | 0.079 | 0.069 | 12 |
| k=2 adjusted cluster/log-character association | 0.295 | 0.042 | 0.026 | 0.028 | 12 |
| k=4 adjusted cluster/log-character association | 0.347 | 0.202 | 0.084 | 0.096 | 12 |
| k=2 token-length-only balanced accuracy | 76.6% | 57.5% | 57.2% | 60.4% | 11 |
| k=4 token-length-only balanced accuracy | 43.0% | 32.8% | 35.8% | 39.5% | 5 |

The prediction rows exclude any game with fewer than three units in a group in any variant. Thus the k=4 predictor has only five common games: Counter-Strike: Source, Factorio, Dyson Sphere Program, No Place Like Home and GTA V Enhanced. Its baseline must not be replaced with the previous report's median over a different set of games. Prediction is three-fold held-out nearest cluster median length, with chance 50%/25% for k=2/k=4. Association concerns scalar length variance, not semantic quality or embedding variance. The finite-sample adjustment can be negative when observed separation is below the permuted-label expectation; those values are preserved.

This is strong descriptive evidence that length separates the page partitions less. It is not a matched review-level semantic accuracy experiment: page and review units differ, page counts are smaller and text mixing is part of the treatment. Some individual games remain sensitive: Stardew's k=4 adjusted token association is -0.218, 0.836 and -0.228 across packing seeds on only 12 pages.

Original fits were followed by three independent best-of-ten refits and five independent 80% unit subsamples, using the same seed derivation as the earlier protocol. Refit ARI compares the same fixed units within one packing; it never compares page indices across different packings.

| Median across games | Individual reviews | Seed 0 pages | Seed 1 pages | Seed 2 pages |
| --- | ---: | ---: | ---: | ---: |
| k=2 independent-refit median ARI | 0.973 | 0.699 | 0.777 | 0.861 |
| k=4 independent-refit median ARI | 0.624 | 0.473 | 0.332 | 0.376 |
| k=4 80%-subsample median ARI | 0.590 | 0.345 | 0.367 | 0.312 |
| k=4 proposals passing unit gates | 12/12 | 6/12 | 7/12 | 5/12 |
| Median largest k=4 group share | 36.1% | 43.5% | 46.3% | 45.5% |

Page partitions are less reproducible and have larger dominant groups in the median game. This does not isolate a representation-quality effect from reduced unit count. Subsampling pages also drops a different amount/mix of original text than subsampling reviews; those perturbations are not equivalent. A gate based on three pages can be passed by several fragments of one original review, which is why source counts are now explicit in the evidence viewer.

## Game-vector aggregation and packing sensitivity

Three aggregation policies are compared without description mixing:

1. **Individual equal review:** normalize the mean of normalized per-review vectors. Reviews get equal weight regardless of length.
2. **Individual text weighted:** weight those same per-review vectors by each original review's recorded content-only token count, then normalize. This is the verbosity control, requiring no new embedding generation.
3. **Page text weighted:** weight normalized page vectors by the sum of their source-span content tokens, then normalize. Prefix/separator tokens do not contribute. Splitting can change BPE boundaries slightly, so summed span-token totals need not exactly equal whole-review token totals.

| Comparison | Median same-game cosine across 12 games | Mean top-3 game-neighbor overlap |
| --- | ---: | ---: |
| Equal individual vs text-weighted individual | 0.969 | 77.8% |
| Equal individual vs page seed 0 | 0.928 | 55.6% |
| Equal individual vs page seed 1 | 0.929 | 66.7% |
| Equal individual vs page seed 2 | 0.929 | 63.9% |
| Text-weighted individual vs page seed 0 | 0.985 | 66.7% |
| Text-weighted individual vs page seed 1 | 0.985 | 75.0% |
| Text-weighted individual vs page seed 2 | 0.985 | 72.2% |
| Page seed 0 vs seed 1 | 0.998930 | 88.9% |
| Page seed 0 vs seed 2 | 0.998942 | 91.7% |
| Page seed 1 vs seed 2 | 0.999013 | 97.2% |

The minimum same-game cosine across every pair of page seeds is 0.99256. Pooled page directions are very consistent despite different page membership. This is useful evidence about aggregation stability, not topic or recommendation quality: random mixed pages can consistently approximate each game's overall text distribution.

Pooled pages are much closer to the **text-weighted individual control** than to the equal-review control. Thus changes against an equal-review mean must be assessed alongside the greater influence of verbose reviews. Cosine distances do not support assigning a precise fraction of the change to weighting, and joint embedding is not algebraically equivalent to averaging review embeddings. Panel neighbors still change against the token-weighted control.

Only these 12 games are candidates, with self excluded and app-ID tie breaking. Full panel rankings are in the HTML report. No catalog-wide recommendation evaluation or correctness labels are implied by stable top-3 neighbors.

## What the page evidence shows

These observations come from exported central/random/boundary pages, not exhaustive semantic annotation:

- **Counter-Strike: Source:** many mixed pages combine nostalgia, generic praise, CS2 comparisons and server discussion. A group of checklist-format reviews persists across seeds. Similar token counts do not remove formatting-driven similarities.
- **Factorio:** a repeated “factory must grow” group is conspicuous, alongside mixed praise/addiction/expansion pages. Its k=4 repeated-text group contains 18, 18 and 14 pages across seeds, drawing from 27, 25 and 8 distinct original reviews respectively. Several long repeated-text reviews produce multiple fragments; one source can provide about 21–23% of that group's text. This is recognizable repetition, not automatically a distinct gameplay opinion.
- **GTA V Enhanced:** sampled pages combine migration, missing chat, Linux/anticheat, graphics and general praise. Some groups emphasize copied privacy-policy complaints or checklist formatting. Paging frequently mixes subjects that the individual-review representation could keep separate. That is an expected tradeoff of packing without inferred topics.
- **Satisfactory:** source review `153423546`, the same context-limited review noted earlier, contains **4,751 of 11,747 whole-review text tokens (40.4%)** in the frozen game sample. In seed 0, ten pages in one proposed group come entirely from this one Unicode-heavy review. Seed 1 similarly has nine pages in a single-source group; seed 2's related group mixes eleven pages from four source reviews, with the dominant review contributing 88.6% of group tokens. Other unusual long reviews include a recipe and a personal narrative. These are source-data/style effects that uniform page size alone cannot fix.

Satisfactory illustrates why ten page vectors must not be read as ten independent opinions. Token weighting deliberately gives long text substantial influence; whether that is desirable is a separate evaluation choice from page size. No source reviews were removed, deduplicated or filtered during this analysis.

## Comparing memberships across packing seeds

Pages differ across seeds, so ARI on their row indices would be invalid. The analysis instead allocates each original source review fractionally across the page clusters containing its spans, according to span-token mass. Labels are matched to maximize shared source-review membership mass. Every positive-token source review gets equal weight in this descriptive comparison; zero-token sources are excluded. This is not an inferred individual-review embedding or an accuracy benchmark, and the overlap is not chance-adjusted.

Taking each game's mean overlap over its three packing-seed pairs and then the median across games gives 0.683 at k=2 and 0.455 at k=4. The detailed source-allocation overlaps are in the report. They do not establish stable topics: a large generic mixture can be stable too, and formatting/repeated text can recur in every packing.

The original six semantic review pairs are **not** rescored by page coassignment or page-neighbor ranks. Two reviews packed together share a vector by construction; that cannot establish semantic agreement between them.

## Implication and validation

The experiment meets the input-length smoothing objective. It provides a packing-stable candidate for **game-level text aggregation**, with an essential token-weighted individual control. It does not provide evidence to prefer page clustering for **discovering commonly shared opinions**: groups remain sensitive, mixed, and sometimes driven by prolific or unusual sources.

Before increasing the target or adopting this representation, inspect the saved evidence and decide which outcome matters. For aggregate game vectors, a broader frozen candidate panel should compare pages against both individual controls. For topic discovery, source/style concentration and reviews expressing several subjects need attention; simply making pages larger may blur them further. Cleaning, deduplication or source influence caps would be separate controlled experiments, not silent changes to this frozen comparison.

The reusable entry point is `05_review-aggregation/analyze_review_pages.py`; `review_pages.py` handles strict page verification and text-weighted pooling. The HTML viewer is self-contained and embeds safely escaped JSON. It exposes full original page bodies and spans, including central, random, boundary, low-margin and nearest-page evidence. Full-page caches, unit vectors, fitted assignments, trial metadata, pooled vectors and rankings are retained with checksums.

All **104 analysis tests passed** with warnings treated as errors. New tests cover source gaps/overlaps, rendered-input corruption even with consistent identities, token-weight corruption, snapshot/model/template/preparation drift, ambiguous batches, vector corruption/dimensions, read-only behavior, split-review coverage, actual short-page weight, source allocation label matching, and a multi-page group from one original review. A DOM harness checked all **96 game/variant/cut cases**, including evidence, source counts, nearest units and all-unit inspection. The scientific figure was visually inspected; no browser visual QA is claimed. Recorded output/source-code hashes and local report links were checked. No dependencies were installed and no embedding inference or database writes were performed.
