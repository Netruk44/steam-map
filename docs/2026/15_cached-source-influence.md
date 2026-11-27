
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Cached source weighting and influence

Analysis date: October 26, 2026, America/New_York. Implements the first work package in [the post-experiment recommendation](14_after-input-and-page-experiments.md).

Open the [HTML report](../../experiments/2026/review-clustering/outputs/20261024T001105Z-16894afa/experiments/source-influence/index.html), [all-source CSV](../../experiments/2026/review-clustering/outputs/20261024T001105Z-16894afa/experiments/source-influence/review-influence.csv), or [full metrics](../../experiments/2026/review-clustering/outputs/20261024T001105Z-16894afa/experiments/source-influence/metrics.json).

**Finding:** unrestricted token weighting creates substantial single-source sensitivity in some games. A 256-token weight cap reduces that sensitivity, but remains a different representation from equal-review pooling. These results support explicit source accounting in the next segmentation experiment; they do not establish recommendation quality, justify deleting unusual text, or repair the semantic quality of individual embeddings.

## Fixed inputs and methods

The comparison uses the completed review-only individual extraction: **12 games, 3,383 frozen original reviews**, recipe `40bb9355ce83b714139b226dedef14f70f30517677275c9d8dcb1735134495b5`. Source texts and whole-review content-token counts come from its checksum-verified generation snapshot. Cached float32 chunks are verified against their manifest and frozen review membership. Each review's chunks are averaged in float64 and normalized before pooling; Satisfactory's two-chunk review therefore remains one source.

All three methods use these exact same review vectors:

| Method | Review weight |
| --- | --- |
| Equal review | `1` |
| Text tokens | `T_i` |
| Capped text tokens | `min(T_i, 256)` |

Each game is the normalized weighted sum. The cap is a declared sensitivity setting, not a tuned optimum. Whole-review token counts exclude the template heading and model framing. The tokenizer was not rerun. No pages are reweighted here: a scalar weight cannot recover separate source embeddings after joint encoding.

For each game and method, remove the most token-heavy source and recompute the game direction, holding all other vectors fixed. Ties use ascending review ID. Measure cosine and angular change, and compare the changed query against the same original candidate vectors for that method. Candidates are not simultaneously modified. Also compute leave-one-source-out direction changes for **every** original review, so the report can distinguish the most token-heavy source from the most directionally influential one. Undefined remaining directions have an explicit status rather than a fabricated score.

## Results

| Game / diagnostic | Equal review | Text tokens | Cap 256 |
| --- | ---: | ---: | ---: |
| Satisfactory: largest source weight | 1.00% | 40.44% | 4.56% |
| Satisfactory: effective weight count | 100.0 | 5.5 | 36.3 |
| Satisfactory: heaviest-source deletion angle | 0.447° | **24.138°** | 2.637° |
| Dungeon Brewmaster: heaviest-source deletion angle | 0.585° | **7.172°** | 1.707° |
| Loddlenaut: heaviest-source deletion angle | 0.458° | **4.724°** | 1.116° |
| GTA V Enhanced: heaviest-source deletion angle | 0.110° | 1.137° | 0.254° |
| Panel median heaviest-source deletion angle | 0.353° | 2.171° | 0.903° |

Effective weight count is `1 / sum(p_i²)` for normalized weights. It measures concentration only, not independent reviewers, statistical sample size, or exact influence on a normalized direction. The deletion angles measure actual direction changes for these cached vectors.

Satisfactory's Unicode-heavy review `153423546` is the clearest case. With token weighting, its top three panel neighbors are Stardew Valley, Factorio, and *So, uh... a spaceship crashed in my yard.* Removing just this source changes them to Factorio, Dyson Sphere Program, and Stardew Valley. Equal-review and capped-token pooling retain their respective top-three orderings after that removal. These are diagnostic rankings among only eleven candidates, not evidence that any ordering is more correct.

The concern is not limited to malformed or joke text. Dungeon Brewmaster's heaviest source is a long, structured review discussing graphics, gameplay and other experiences; Loddlenaut's is a detailed mixed assessment with several concrete criticisms. Capping text weight also reduces the contribution of potentially informative long reviews. It is a policy choice about source mass, not a content-quality filter.

Across the panel, median same-game cosine is **0.968571** for equal-review versus token weighting, **0.979449** for equal-review versus capped weighting, and **0.997256** for token versus capped weighting. The cap is close to token weighting in the median game while substantially limiting the exceptional Satisfactory source. Closeness to either baseline is not semantic accuracy.

The heaviest source is the largest deletion effect under token weighting in eleven games; GTA V Enhanced has a slightly more directionally influential source with fewer tokens. Under equal-review or capped weighting, the most influential source frequently differs. Weight share and directional influence should remain separate report fields.

## Implications

Keep equal-review pooling as the working source-balanced control. Carry capped weighting as an optional aggregation sensitivity control, without adopting it as a replacement or tuning more caps from these twelve games. Retain the existing page results as separately encoded representations.

For source-preserving segmentation, review-level mass accounting should be present from the beginning. Producing many segments from one review must not silently turn that review into many independent opinions. Neither equal-review mass nor a token cap removes repetition or writing style from the embedding itself. Boundary quality and semantic preservation still need inspection.

The user prefers discussing representative cases and broad patterns in chat, with suggestions for direction changes, rather than filling forms or judging every small rank change. Further evidence reports should support that workflow. The next segmentation direction is pretrained discourse/aspect models, described in [the feasibility note](16_pretrained-review-segmentation.md), rather than automatically adopting the earlier 128-token sentence-boundary proposal.

## Implementation and verification

`analyze_source_influence.py` exports a self-contained static HTML report, scientific figure, metrics and source evidence, all-source JSON/CSV, full/deletion game vectors with validity masks, copied cohort, and a complete/failed provenance manifest. Existing outputs cannot be overwritten. Manifests retain recipe, input/cache hashes, formulas, source and neighbor policies, software, and implementation/output hashes.

All **115 analysis tests passed** with warnings treated as errors, including six new tests covering explicit re-pooling parity, source caps and zero-token mass, degenerate deletion handling, fixed-candidate ranking/ties, cached round-trip/export integrity, preserved source files/database, and rejection of source drift. The test fixture opens its own tiny database to construct input caches; the actual analysis itself accesses only cached files. Independent checks verified all output/input/implementation hashes, agreement of the equal/token controls with the earlier page report, 36 explicit deletion re-poolings, source membership, local HTML/document links, and all 3,383 per-source records. The scientific figure was visually inspected; browser visual QA is not claimed. No new embeddings, segmentation inference, model downloads, dependency installation, database access or writes, review filtering, or production changes were performed for this weighting comparison.
