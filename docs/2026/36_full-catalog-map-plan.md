
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Full-catalog snippet-page map: scope and cost

Read-only preflight on October 30, 2026. This is a plan and an empirical extrapolation, not a generation run.

Update: the subsequent [matched cross-host benchmark analysis](38_cross-host-throughput-findings.md) projects about **45.8 days on the Mac versus 35.9 days on one optimized RTX 5090** for the two serial inference stages from scratch, under the same catalog/page assumptions. These replace the earlier rate-based arithmetic below for the tested configurations; the scope and scaling caveats still apply.

## Proposed construction

Use the frozen non-thinking Qwen3.8-27B boundary-ID segmentation, preserving every source character through stored spans. Assemble intact snippets into pages with a soft target of 512 source-content tokens; retain oversize snippets intact and record them. Embed original review text with the existing minimal `Game Review` heading using the pinned Qwen3-Embedding-4B recipe, then pool normalized page vectors by source-token weight and normalize the game vector.

Deterministically shuffled snippet order is the simplest scale-out candidate. PCA ordering and length-suppressed ordering have not established a consistent semantic advantage. Shuffling permits segmentation → page assembly → page embedding **without first embedding every individual snippet**. Thinking, mixture clustering and length correction are not prerequisites.

The combined recipe is promising, but the existing comparisons do not independently prove that each component causes a universal relevance improvement. Keep the earlier maps available as comparisons. Games without eligible review text need an explicit omission policy; description-only fallback, if wanted, should be a separately labeled representation.

## Source inventory

Source: `datasets/qwen3-4b/embedded.db`, opened through SQLite URI `mode=ro` with `query_only=ON`. Counts below select `appdetails.type='game'` and exclude content descriptors 3 and 4, matching the existing embedding exclusion policy.

| Scope | Games with stored reviews | Stored review rows |
| --- | ---: | ---: |
| All eligible database games | 96,453 | 4,896,384 |
| Intersection with existing `data_4b_separate_reviews.json` map | 94,725 | 4,865,017 |
| Eligible catalog, at most 50 reviews per game | 96,453 | 2,128,260 |
| Already processed full bounded bank | 63 | 20,500 |

The full eligible source contains 2,531,176,226 characters, including 4,798 NULL/SQLite-trim-empty review rows; the longest stored review is 8,000 characters. These are preliminary source counts, before Unicode-whitespace checks, tokenizer/context eligibility, exact cache matching and final coverage accounting. They represent reviews stored locally, not all reviews available on Steam. Catalog games without stored reviews are outside these counts.

## Processing and implementation still required

1. Freeze eligible game/review membership and text hashes; record coverage exclusions and input-token preflight. Reuse completed segmentation only when source text and frozen inference recipe match.
2. Adapt the bounded drivers to stream the catalog, store durable per-review/per-game progress, and resume without repeatedly serializing a catalog-wide JSON snapshot. Preserve prompt/model/tokenizer fingerprints and lossless source spans.
3. Segment missing reviews, pack snippets per game, embed new pages, and compute token-weighted game profiles. Legacy review vectors cannot replace embeddings of the new page text.
4. Export a full map using vector-based approximate nearest neighbors and UMAP. Do not scale the bounded dense pairwise-distance implementation to the catalog: a 96,453-square float64 matrix alone is 74.4 GB, before other arrays and model/runtime memory. The game vectors themselves are about 0.99 GB in float32. CPU and GPU share the machine's 96 GB memory pool.
5. Package a new viewer dataset alongside existing maps; check original-space neighborhoods and map neighbor retention, with a bounded multi-seed audit. PCA reduction, if used by the existing exporter, needs its own neighbor-preservation check.

## Measured timing and extrapolation

- Fresh segmentation in the completed full bounded run: 17,363 reviews, 13,209.85 summed model seconds, or about **0.761 seconds/review**. This excludes startup and checkpoint/orchestration overhead. The previous checkpoint serialization bottleneck should not be used as the expected inference cost.
- Most recent 512-token-page embedding run: **2,009 fresh distinct inputs in 599.2 seconds wall time**, about 0.298 seconds/input including that run's overhead.
- Full bounded bank: **1,943,001 snippet tokens from 8,377,346 source characters**. Repacking its existing sections with the frozen shuffle-0 policy gives **4,008 pages**, including 79 oversize singleton pages. This is a text-only preparation calculation; no embeddings were generated.

Applying the measured segmentation average to the catalog, subtracting the existing 20,500-review bank, gives **42.9 days of model time**. A 50-review cap is still **18.7 model-days before cache credit**. These are simple projections, not completion guarantees: catalog source texts average more characters than the bounded bank, and the length/language distributions differ.

Applying the bounded bank's snippet-token/character ratio and token/page ratio to the catalog suggests roughly **587 million snippet tokens and 1.21 million pages**. At the measured page embedding rate this is **4.2 days**. This estimate has lower confidence: catalog tokenization, short-game page tails, snippet lengths, deduplication, packing and oversize pages can all alter the result. A tokenizer/packing preflight will tighten it.

A reasonable provisional planning allowance for the full-catalog run is **roughly 6–9 weeks at current serial inference throughput**, plus pipeline preparation, with the possibility of exceeding that range if catalog length effects or orchestration dominate. Page embedding is likely several days; segmentation is the principal cost. Catalog UMAP/export runtime is not benchmarked and should be budgeted separately rather than extrapolated from 63-point fits.

For just the existing **63 games with all 20,500 stored eligible reviews**, segmentation is already complete. Their 4,008 shuffled pages project to about **20 minutes of page embedding**; allow approximately **30–60 minutes for embedding, analysis, export and checks**, excluding any new implementation work.

Before committing to the catalog run, make the scalable runner concrete and benchmark a frozen representative 5,000–10,000-review panel spanning source lengths and game sizes. Measure throughput, checkpoint/storage behavior and any batching optimization without changing segmentation semantics. At the current average this is approximately 1–2 hours of segmentation; a deliberately stratified panel may take longer. Do not assume an optimization speedup until measured.
