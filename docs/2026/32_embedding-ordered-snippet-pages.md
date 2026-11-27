
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Ordering snippets before paging

The next experiment revisits paging by changing which review snippets are encoded together. Instead of randomly mixing unrelated snippets into roughly equal-sized pages, it projects each game's existing unit snippet embeddings onto one PCA axis and sorts along that axis before packing. The approved first source bank is the matched **50-review-per-game pilot across all 63 games**: 3,137 reviews and 8,880 non-thinking snippets, rather than the full stored population.

Implementation: [07_review-paging](../../experiments/2026/ordered-review-paging/README.md). First output: `07_review-paging/outputs/ordered-pages-v1`. The embedding stage was launched October 30, 2026; the controller queues original-space analysis, an offline report and verification after it completes. Preparation findings below are not fresh-vector results.

**Completed follow-up:** embedding, analysis and verification finished successfully. See [the ordered-paging findings](33_ordered-paging-findings.md) and [the packing comparison](../../experiments/2026/ordered-review-paging/outputs/ordered-pages-v1/report/packing-comparison.html). The preparation numbers below remain the original pre-inference diagnostics.

## Frozen comparison

- **PCA1 ordering**, separately within each game. Centered full-SVD PCA on unit snippet vectors, one observation per source occurrence. Canonical sign and source-ID tie breaks make the order reproducible. Record explained variance and association with snippet token length.
- **Three shuffled orders**, seeds 0/1/2, with identical source snippets, model, heading, token target and packer.
- **512 source-token soft target**, excluding separators and prefix. Oversize semantic snippets remain intact as standalone pages; no new boundaries, text changes, truncation, deduplication or review filters are introduced. Every source character is covered exactly once per arm, even though siblings can be reordered across pages.
- **Same cached Qwen3-Embedding-4B recipe**, common 8,192-token context, no game/store/tag context, source IDs only in provenance. Retokenize actual rendered pages before generation. Keep input/vector caches outside the dataset database.

[PCA maximizes variance along its first axis](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html); it is not a guarantee of semantic neighborhoods in one dimension. This is a simple deterministic ordering baseline. A nonlinear ordering remains a later possibility rather than adding several ordering algorithms and token targets in the initial run.

The ordering fits unweighted snippet observations, so longer source reviews can influence its axis through multiple snippets. This is explicit and distinct from the source-mass pooling sensitivity control below. A linear axis could also concentrate by length, sentiment, style or generic language. Those are measured/inspected rather than assumed away.

## Controls and inspection

The primary pooling comparison weights fresh page vectors by source-token mass, comparing PCA pages with each random packing. Include an unpaged snippet-token mean to avoid confusing a source-weighting change with the effect of joint encoding.

A separately labeled sensitivity arm assigns each review total input mass one, distributes it across snippets by token fraction and sums the fractions into page weights. This cannot recover per-review contributions after mixed-source joint encoding and is called `review_mass_approx`. Its corresponding unpaged snippet-review-mass control is distinct from the earlier section reconstruction, which additionally normalizes each review before pooling. Whole-review equal means and normalized-within-review section equal means remain references. There are twelve game-profile constructions in total.

Measure original-space top-five/top-ten neighbors before considering maps, plus agreement between ordered and randomly paged constructions. Cross-review page coherence in the old vectors is an in-sample packing diagnostic, not an independent semantic evaluation. Sibling snippets from one review do not contribute to that coherence statistic. The report exposes first/middle/last pages and the extrema of page coherence for every game/order, with exact review IDs, offsets and complete snippet text. No annotation forms are introduced.

Source mass remains matched across orders, including Unicode, boilerplate and other stress sources. Page count/fill can differ slightly because of greedy packing. Three random packings measure packing sensitivity, not source-sampling uncertainty. Resampling source reviews after joint encoding would require rebuilding/re-embedding their mixed pages; pages cannot be treated as independent reviews.

## Preparation findings and execution

| Ordering | Pages | Oversize singleton pages | Mean game cross-review page cosine |
| --- | ---: | ---: | ---: |
| PCA1 | 686 | 9 | 0.5718 |
| Shuffle 0 | 686 | 9 | 0.5300 |
| Shuffle 1 | 684 | 9 | 0.5279 |
| Shuffle 2 | 687 | 9 | 0.5286 |

The median absolute correlation between PCA coordinate and snippet token length is **0.555**. Ordering makes the old-vector pages less mixed on that metric, but length remains a plausible part of the axis. These numbers do not establish that ordered-page embeddings improve game relationships or make meaningful topic pages.

There are **2,713 distinct page inputs**, including **48 exact compatible cached inputs**; 2,665 need fresh embeddings. The maximum rendered input is **1,840 tokens**. Source text mass totals 316,450 snippet tokens per arm, excluding framing. Pages and orderings are frozen before inference. The cached model runs on MPS in the existing embedding environment; CPU PCA/analysis uses the existing map environment. No packages or venvs were created.

The model's existing checkpoint/cache implementation is reused: individual vector writes, small progress records and resumable compatible inputs, rather than serializing the complete growing result after every document. A detached controller adopts the initial running embedding stage, then performs analysis/reporting/verification automatically. Status and logs are in the run directory; the [README](../../experiments/2026/ordered-review-paging/README.md) gives monitoring and resume commands. Future runs can use the same pipeline directly.

All six tests pass, including a temporary synthetic end-to-end preparation/report fixture. The real-data audit after generation checks all 252 game/order combinations for exact source coverage and deterministic replay, vector identities, actual input token counts, matched pooling, saved rankings and report hashes. The outcome about whether ordered pages are useful remains pending the fresh-vector comparison.
