
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Fifty-review profiles and passage retrieval

The previous experiment used only two or three sources per game. This follow-up freezes 600 primary reviews, 50 for each of the same twelve games, and keeps 44 deliberately selected sources outside game profiles. It compares matched whole reviews and cheap sections, with thinking reserved for eighteen sources selected before inference.

[Open the standalone report](../../experiments/2026/segmentation-models/outputs/profile-stability-v1/report/index.html). It includes game rankings at 10/25/50, sampling variation, source contributions for every game pair, shared passage probes, and individual cheap/thinking passage queries. No annotations or forms are required.

## Frozen sources and controls

Selection uses seed 44 and the existing `review-only/extraction/generation-sources.json` snapshot. Sampling is uniform over available nonempty review IDs for each game after explicit diagnostic exclusions. This population was already limited by earlier dataset collection; it is not a uniform sample of all Steam reviews. Identical text with different review IDs remains in the population and retains its frequency. Every method uses the exact same selected source IDs.

All twelve games have at least fifty eligible sources; none is short of the target. The report records available, nonempty, eligible and selected counts. Previous deliberate long/stress cases and the two named weak-match sources are diagnostics. After primary membership is fixed, six fresh difficult sources are selected from the leftovers. Ordinary reviews that happen to be long or unusual are not filtered out of the primary draw.

The eighteen thinking sources comprise one fresh ordinary primary review per game plus six fresh held-out difficult reviews: non-prose, BBCode/list, line list, linked assessment, multiple paragraphs, and very long prose. Their IDs and strata were fixed before running. Thinking is not presented as a complete 600-review game profile.

Both segmentation arms use the frozen current system prompt, one demonstration, punctuation/line candidate positions, greedy decoding and Qwen3.8-27B 4-bit. Thinking has 65,536 reasoning tokens, 16,384 final tokens, a 3,600-second per-review deadline, and natural reasoning closure. The runner saves each completed or failed review and can resume without repeating recorded cases; failures are retained, not repaired or replaced with whole-review partitions.

Embedding uses the cached, pinned Qwen3-Embedding-4B and the historical review-only input:

```text

Game Review:

{content}
```

There is no store description, title, community tag or source ID in the embedded document. All new controls and sections use a common 8,192-token maximum; inputs are counted and rejected rather than truncated. This accommodates a deliberately retained Unicode diagnostic exceeding the previous experiment's 4,096-token maximum. Embeddings are regenerated under this common execution policy; the earlier report's vectors are not silently mixed in. Identical rendered inputs share computation while preserving every source occurrence and its weight.

Subject queries use a separate, recorded `Instruct: …\nQuery:…` recipe and the same model. Fifteen queries—three each for inventory, travel, controls, performance and automation—were fixed before inference. They are exploratory probes, not relevance labels.

## Main constructions and resampling

1. **Whole-review mean:** unit whole-review vectors, equally pooled per review and normalized.
2. **Section mean:** token-weighted unit sections within each review; normalize each reconstructed review; then pool equally per review and normalize.
3. **Whole-review alignment:** each review has mass `1/N`; exact optimal transport maximizes cosine subject to both game marginals.
4. **Section alignment:** each review retains mass `1/N`, divided among its sections by source-content tokens; both marginals remain fixed.

Flat section means and symmetric MaxSim are full-50 diagnostics only. Whole-review mean/alignment/MaxSim provide the corresponding unsplit controls. Alignment and centroid scores have different meanings and must not be interpreted on one shared quality scale.

The initial order defines nested canonical samples of 10, 25 and 50. There are twelve repeated matched nested without-replacement draws at 10 and 25; there is no fabricated variation from drawing all fifty without replacement. Twelve matched bootstrap paths at 10/25/50 sample whole reviews with replacement, taking nested prefixes within each path. Repeated review IDs multiply that review's entire section bundle. Bootstrap variation is conditional on this particular fifty-source bank, not independent fresh draws from the original review population.

For each draw, the analysis records all pair scores, ranks, distinct-source counts, and centroid vectors. Comparisons report paired method effects within the same draw and source variation between adjacent cyclic draws of the unsplit control. Those twelve source comparisons are dependent descriptive contrasts, not formal independent tests. No significance or semantic quality claim follows from their empirical ranges.

## What the larger bank changes

At full fifty, DSP's first two neighbors remain **Factorio, then Satisfactory** under all four constructions. No Place Like Home ranks:

| Scoring family | Whole reviews | Cheap sections |
| --- | --- | --- |
| Equal-review means | 6th, 0.8609 | 5th, 0.9303 |
| Balanced alignment | 7th, 0.5464 | 8th, 0.5955 |

The centroid increase does not establish a more appropriate match. High-contribution DSP/NPLH whole-review matches include shared generic relaxation/praise: DSP review `203062761` describes relaxing construction, paired with NPLH review `183444501`, “Both Relaxing and Rewarding. A fun little game.” Their individual cosine is 0.7954. This is a visible broad overlap, not an explanation of every change in the earlier tiny panel. The report also exposes weak alignments, such as praise for an early-access game's potential paired with frustration that another game's ending feels unfinished.

A separate [check of the historical three-review DSP/NPLH profiles](../../experiments/2026/segmentation-models/outputs/profile-stability-v1/analysis/historical-dsp-check.json) uses the previous report’s cached vectors and its original 4,096-token recipe. All nine cross-review similarities rise after token-weighted section reconstruction in either mode: by 0.102–0.330 with thinking and 0.069–0.233 without thinking. The increase is diffuse across these pairs, rather than being explained by the named Factorio pairing. This historical diagnostic is kept separate from the new 8,192-token matched experiment; it does not isolate a single semantic cause for the geometric change.

At full fifty, the two mean constructions share 85% of their top-five neighbor sets on average; the alignment constructions share 95%. Top-one changes remain in a few cases. They include NPLH moving from Loddlenaut to Dungeon Brewmaster under section alignment. This deserves text inspection rather than treating the added movement as progress.

Across matched bootstrap draws at fifty, splitting replaces 16.2% of top-five neighbors with means, versus 12.9% from changing the unsplit source draw. Alignment's corresponding figures are 11.1% and 10.6%. At ten, alignment's method effect is 11.7%, while source variation is 23.5%. Some method differences persist, but many ranking changes are comparable to or smaller than sampling variation.

More sources generally help stability. Relative to each method's fixed full-fifty reference, bootstrap top-five overlap rises from 83.6% to 90.7% for whole means, and from 75.0% to 89.7% for section means, between ten and fifty. At fifty, top-one still changes in 13.2% of whole-mean bootstrap anchor profiles and 22.2% of section-mean profiles. Neither fifty reviews nor source balancing guarantees stable or semantically preferable neighbors.

## Passage evidence for discussion

The inventory and travel probes retrieve multiple independent Loddlenaut sources describing related restrictions. Examples include `150659596` on the inability to upgrade inventory, `152422863` on repeated inventory trips, and `152647875` on fast travel being unlocked only after cleaning an area. These are easier to inspect as passages than as one game centroid.

The controls probe retrieves concrete NPLH complaints (`171573694`, `184429395`) but also the isolated Dungeon Brewmaster passage “The controls.” The negative performance probe retrieves an NPLH loading-screen bullet as well as a qualified passage saying loading is slow but not too bad (`205656514`). Automation retrieves Factorio production/logistics praise and DSP review `201458262` about the satisfaction of getting automation right. Retrieval can surface subjects without preserving the requested problem or polarity reliably; inspect the text and qualifications.

Each result list returns at most one best passage per distinct review ID. Fixed queries compare whole and cheap primary banks; the bounded subset compares whole/cheap/thinking with identical membership. Individual cheap/thinking passages also act as queries against the same primary bank, excluding the entire query review and every sibling section. Query text may differ between modes, so those comparisons complement, rather than replace, the shared-query controls. Aggregation cannot hide these individual passage results.

The known factory-addiction/motion-sickness example is **Factorio `211006656` / NPLH `209778886`**, not DSP. Both remain outside the primary bank and have their own whole/section cross-cosine display. DSP/NPLH is inspected independently. In the primary construction, one review has nominal mass at most 2%; this limits direct leverage but does not make a mismatched review harmless or remove geometric effects of normalization.

## Bounded thinking results

All eighteen thinking cases completed with exact source coverage. They produce 81 passages versus 54 from cheap segmentation; eleven reviews have identical boundaries, including the long GTA V review that took 29,633 reasoning tokens and 10.8 minutes to reproduce the cheap partition. The ordinary twelve reviews produce 31 passages in either mode, despite four changed partitions. Counts conceal both helpful merges and finer splits.

Recorded case time is 29.96 minutes with 83,030 reasoning tokens, versus 19.17 seconds for cheap segmentation on the same eighteen sources (about 94×). This includes prompt and decoding work, excluding model loading. Cheap segmentation of all 644 sources takes 9.13 minutes. The cache holds 2,476 distinct vectors after the thinking pass, 38 more than the first whole/cheap/query pass. All eighteen sources are available in matched retrieval; there are no failed or substituted partitions.

Three representative contrasts are worth discussing:

- **NPLH `163891854`: useful recovery from a whole review.** Cheap leaves this long BBCode review whole; thinking produces 21 passages. The inventory probe's best bounded hit becomes the explicit inventory/storage complaint (cosine 0.5172, versus 0.3488 for that whole review). It describes stacks of ten, small chests, accumulated supplies and undeletable crates. The passage is independently understandable and retains the causal explanation. This is a concrete example of useful localization, not a measured corpus-wide relevance gain. [Open the source](../../experiments/2026/segmentation-models/outputs/profile-stability-v1/report/index.html#source-1472660-163891854).
- **Satisfactory `150398190`: useful context-preserving merge.** Cheap separates the upgrade-8 performance failure from “So if you have an older PC…”; thinking joins the warning to its cause. Both share the earlier praise as a separate passage. This is the kind of linked assessment the prompt asks to preserve. [Open the passage comparison](../../experiments/2026/segmentation-models/outputs/profile-stability-v1/report/index.html#thinking-526870-150398190).
- **DSP `152493463`: finer subjects, weaker fragments too.** Thinking separates the positive bullet list into individual assessments. That exposes the explicit performance statement, but also produces “Fly through space!” and “Everything works in a simple to set up manner.” The negative performance query ranks the no-slowdown statement third within the bounded thinking bank: topic similarity does not enforce complaint polarity. The travel complaint probe ranks a progression/upgrades passage first, showing that a tighter passage is not automatically a sound match. [Open the passage comparison](../../experiments/2026/segmentation-models/outputs/profile-stability-v1/report/index.html#thinking-1366540-152493463).

The known Factorio/NPLH diagnostic has a fresh whole-review cosine of 0.4773 and a maximum cheap-section cosine of 0.5096. It remains explicitly displayed as a weak-looking pairing rather than being used to explain DSP.

These examples support keeping passage retrieval available alongside game profiles. They do not justify promoting thinking to all 600 reviews or selecting section pooling as a semantic winner. The next discussion can focus on whether the recovered inventory passage and context-preserving merges are worth the cost, and how to handle generic fragments and polarity-insensitive matches. The current prompts, samples and scoring constructions remain fixed for this comparison.

## Artifacts and replay

All new data stay below `06_review-segmentation/outputs/profile-stability-v1/`. The source dataset database is untouched. `analysis/embeddings.sqlite` records two separate template/model recipes, raw float32 vectors, rendered inputs, source ownership, exact offsets, query provenance and every review-level draw. `analysis/primary-cache.npz` stores scores and centroids for the 63 matched draw groups. `profiles.json` and `passages.json` contain all report values and source evidence. Per-input vectors and per-review generation traces remain resumable caches.

Use the existing environments; no package installation is needed. From `06_review-segmentation/`:

```sh
# A fresh directory; freezes source membership, prompts and draw paths.
.venv-llm/bin/python prepare_profile_experiment.py --output outputs/another-profile-run

# Commands for each mode are also recorded verbatim in the prepared plan.
.venv-llm/bin/python -u outputs/another-profile-run/frozen-inputs/run_profile_segments.py \
  --panel outputs/another-profile-run/all-cheap.json --output outputs/another-profile-run/cheap \
  --checkpoint-record outputs/another-profile-run/frozen-inputs/llm-checkpoint-qwen38-27b.json

# First whole/cheap embedding pass; run GPU jobs serially.
../02_embeddingdataset/.venv/bin/python -u embed_profile_bank.py --base outputs/another-profile-run

.venv-llm/bin/python -u outputs/another-profile-run/frozen-inputs/run_profile_segments.py \
  --panel outputs/another-profile-run/thinking-subset.json --output outputs/another-profile-run/thinking \
  --checkpoint-record outputs/another-profile-run/frozen-inputs/llm-checkpoint-qwen38-27b.json --thinking

# Reuse the exact existing vector caches; add only new thinking inputs.
../02_embeddingdataset/.venv/bin/python -u embed_profile_bank.py --base outputs/another-profile-run --include-thinking

../05_review-aggregation/.venv-analysis/bin/python analyze_profile_stability.py --base outputs/another-profile-run
../05_review-aggregation/.venv-analysis/bin/python retrieve_profile_passages.py --base outputs/another-profile-run
../05_review-aggregation/.venv-analysis/bin/python render_profile_report.py --base outputs/another-profile-run
../05_review-aggregation/.venv-analysis/bin/python verify_profile_experiment.py \
  --base outputs/another-profile-run \
  --node /Users/danielperry/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node \
  --embedding-python ../02_embeddingdataset/.venv/bin/python --llm-python .venv-llm/bin/python
```

Generation requires Metal access. CPU analysis can run while thinking inference runs; do not overlap the two model-loading GPU jobs. The embedding collector rejects any changed recipe, source membership or collector implementation between passes. The primary numeric cache fingerprints primary vectors and ownership, rather than the aggregate input file whose ordering expands when thinking vectors are added.

## Verification

All 87 tests pass (72 segmentation/sampling tests and 15 numerical/retrieval tests). The saved report audit replays all 63 matched centroid draws and 126 DSP/NPLH alignment comparisons, checks source weights and disjoint membership, replays all 662 segmentation outputs and native prompts, retokenizes all 2,476 embedding inputs, verifies checkpoint hashes, and round-trips vectors, recipes, offsets and draws through the local SQLite file. The largest replayed transport marginal error is below `1e-7`.

Offline viewer checks cover 72 ranking states, all 264 pair/construction states, 30 probe states, 36 thinking-passage states, and all 644 source displays. The scientific stability figure was inspected visually. UI checks use a mocked DOM; no browser visual QA is claimed. See [verification.json](../../experiments/2026/segmentation-models/outputs/profile-stability-v1/report/verification.json) for the complete audit record.
