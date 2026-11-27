
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Full stored-review coverage: more stable profiles, no pooling winner

[Open the pilot-versus-full comparison](../../experiments/2026/bounded-map-comparison/outputs/bounded-map-all/report/comparison.html) or [the full-review interactive maps](../../experiments/2026/bounded-map-comparison/outputs/bounded-map-all/report/index.html). The comparison contains every game's old/new neighbors, bootstrap recurrence, and map retention; it requires no annotations.

The full run is complete: **20,500 reviews, 54,661 sections, and 63,264 distinct embedding inputs across the same 63 games**. It splits 10,323 reviews. All 3,137 pilot sources are an exact subset, with identical source records, section partitions, and byte-identical embedding vectors. The population records, embedding recipe, UMAP settings, and seeds also match. Population JSON files differ only because replay adds provenance metadata; the underlying source records match exactly.

“Full” means every eligible review in the frozen stored population, **not every review on Steam**. Available counts range from 39 to 671 per game; Stardew Valley and Satisfactory each have only 100. Every method includes the same review IDs, retaining duplicate-text source occurrences. Thinking remains disabled. Whole-review pooling and token-weighted sections within each review both give equal weight to reviews before normalizing the game mean.

## Coverage resolves much of the sampling uncertainty

The complete pilot and full-bank top-five sets overlap **81.3% for whole reviews and 81.0% for sections**: approximately one of five neighbors changes on average. The first neighbor changes for 20/63 and 21/63 games, respectively. These are effects of adding sources while preserving every previous vector, rather than effects of regenerating the pilot.

Twelve matched whole-review bootstrap draws within each bank show less sampling variation:

| Original-space top-five diagnostic | 50-review pilot | Full stored bank |
| --- | ---: | ---: |
| Whole-review between-draw replacement | 29.6% | 15.6% |
| Section-profile between-draw replacement | 31.9% | 15.3% |
| Whole bootstrap overlap with its bank reference | 78.2% | 88.3% |
| Sections bootstrap overlap with its bank reference | 75.9% | 88.1% |
| Whole/sections overlap on the complete bank | 82.5% | 85.1% |
| Paired representation replacement across draws | 21.9% | 17.3% |

Source variation previously exceeded the method effect. At full coverage, these descriptive replacement rates are closer, with the method effect slightly larger. This is not a significance test or evidence of greater relevance. Adjacent cyclic bootstrap contrasts are dependent, and each bank's bootstrap is conditional on its observed sources.

## Independent nested samples from the full bank

To check whether the pilot was unusual, the coverage comparison adds **100 independently seeded draws without replacement per game**, with nested budgets of 50, 100, and 200. Each budget takes a prefix of one shuffled source order per game/draw, capped at the available count. Both representations share each draw, and all sections remain attached to their source review. Every game profile, including every candidate neighbor, is resampled together.

| Up to reviews/game | Whole top-five overlap with full | Sections top-five overlap with full | Whole between-draw replacement | Sections between-draw replacement |
| --- | ---: | ---: | ---: | ---: |
| 50 | 81.3% | 81.1% | 25.3% | 25.2% |
| 100 | 89.7% | 89.2% | 13.8% | 14.0% |
| 200 | 94.7% | 93.9% | 7.4% | 8.3% |

The actual pilot's overlap is close to the repeated fifty-review average. One hundred to two hundred reviews recover substantially more of the stored-population ranking, with little difference between constructions. These results support increasing coverage, but do **not** establish that every available review is necessary. The capped budgets incorporate the complete bank for games with fewer sources, so the curve also reflects the cohort's unequal review counts. It should not be extrapolated to unlimited Steam populations.

Sample permutations are saved in `analysis/coverage-samples.npz`; the source order is pinned by the cohort. The JSON retains every draw's rankings, summary distributions, per-game results, source hashes, and implementation identity. Quantiles describe empirical variation, not confidence intervals. These without-replacement comparisons to a finite census answer a different question from the with-replacement bootstraps above.

## Representative original-space relationships

- **Counter-Strike: Source:** the same five Source shooters survive; Counter-Strike remains first, while Day of Defeat: Source and Team Fortress 2 exchange places. Every neighbor appears in all twelve full-bank bootstrap draws under both methods.
- **DSP:** the same five factory/logistics neighbors remain under both methods: Captain of Industry, FOUNDRY, Factorio, Plan B: Terraform, and shapez 2. Their order changes from the pilot, but all five appear in all twelve draws.
- **Factorio:** DSP enters the top five. Whole reviews retain Plan B: Terraform in fifth; sections retain shapez 2. The factory-game core is stable.
- **Loddlenaut:** No Place Like Home and My Time at Portia replace Stardew Valley and the spaceship adventure in the top five, alongside Fresh Start, Island Saver, and PowerWash Simulator. These are promising examples for discussion, rather than a universal improvement claim.
- **Stardew Valley:** Portia moves into second under both methods. Satisfactory remains third under both. Sections add Roots of Pacha in fourth, while whole reviews retain The Stanley Parable in fifth. Coverage improves some relationships without removing all questionable ones.
- **No Place Like Home:** Fresh Start, Portia, and Graveyard Keeper form a stable core. Sections also put Dungeon Brewmaster fourth in **all twelve draws**, and Techtonica fifth in 11/12. Whole reviews place Dungeon Brewmaster fifth in 7/12. This recurring cross-family relationship deserves content-level investigation; additional sources have not removed it. The reciprocal Dungeon Brewmaster section profile also contains Portia and NPLH.

These examples were inspected after the result; they are explanations of measured relationships, not a predeclared semantic benchmark. No claim is made yet about which passages cause the unexpected matches.

## Projection remains a separate limitation

Both geometries use the pilot's exact cosine-distance UMAP settings, without PCA, and seeds 0–4. The full bank plus three predeclared bootstrap panels yield forty fits. Independently fitted coordinate systems are not aligned or compared.

| Map diagnostic, five full-bank seeds | Pilot whole | Full whole | Pilot sections | Full sections |
| --- | ---: | ---: | ---: | ---: |
| Original top-five neighbors retained | 58.3% | 62.7% | 61.6% | 61.1% |
| Original top-ten neighbors retained | 64.1% | 64.6% | 63.7% | 64.7% |
| Between-seed map top-five overlap | 76.7% | 74.7% | 76.1% | 76.2% |

More stable original profiles do not make the two-dimensional display reliably preserve local neighborhoods. The pilot's small top-five retention advantage for sections reverses, while top-ten retention remains nearly identical. Neither result establishes semantic quality.

Local effects remain substantial: Satisfactory's original top-five retention improves from 4% to 36% for whole reviews and from 36% to 72% for sections. NPLH falls from 84% to 64% and from 64% to 48%. CSS and DSP retain 92–100% on the full maps. Broad factory, shooter, cleanup/farming, and comic-adventure groups recur in the scientific seed gallery, but individual neighbors still need the original-space panel.

## Cost and checks

The full generation reused the 3,137 pilot partitions and all 10,313 pilot vectors. Fresh additional segmentation model work took **3.67 hours**, close to the pilot's 3.61-hour supported-band estimate, and fresh embedding model work took **1.94 hours**. The estimate excluded four long reviews without pilot counterparts and did not promise wall time.

Actual elapsed generation was about **9 hours 58 minutes**, from October 29 at 6:07 p.m. to October 30 at 4:05 a.m. Eastern. Approximately 8 hours were segmentation wall time across the original controller and approved restart; embedding took 118 minutes. The original aggregate writer caused growing serialization overhead before the [incremental checkpoint fix](29_incremental-segmentation-checkpoints.md). Resumed segmentation took another 72.6 minutes. Timings include cache validation and orchestration; the frozen inference settings were preserved. This machine's 96 GB memory is shared by CPU and GPU.

Verification replays exact source membership, all thirteen full-bank original profiles, forty UMAP fits, map metrics/exports, native prompts, embedding token counts and model/vector hashes. The new coverage audit replays all 6,300 seeded permutations, independently recomputes nine sampled panels, and checks all saved ranking-overlap means. Offline controls exercise 2,520 states with mocked DOM/Plotly calls; this is separate from browser visual QA. The scientific seed gallery was visually inspected. The five numerical tests and synthetic projection/viewer integration test pass.

## Direction from here

Keep the full stored bank as the reference for this cohort. Whole-review pooling remains a useful simple game-profile baseline; these results provide no consistent reason to prefer section reconstruction for game ranking or maps. Sections remain useful for passage retrieval and for inspecting why a relationship appears.

The next informative work is to trace a few recurring relationships, especially NPLH/Dungeon Brewmaster and Stardew/Satisfactory, and compare them with coherent factory/shooter examples. Use source-balanced passage evidence and review contributions to distinguish shared gameplay content from generic sentiment, writing style, or other effects. The current results identify cases to investigate; they do not establish those causes. Further review generation or choosing one convenient map seed would not answer that question.

Reproduce the analysis using existing environments; these commands do not generate embeddings:

```sh
# From 12_plotly-map:
.venv-map/bin/python analyze_bounded_map.py --base outputs/bounded-map-all
.venv-map/bin/python compare_review_coverage.py \
  --base outputs/bounded-map-all --pilot outputs/bounded-map-v1
../05_review-aggregation/.venv-analysis/bin/python plot_bounded_gallery.py \
  --base outputs/bounded-map-all
.venv-map/bin/python render_bounded_map.py --base outputs/bounded-map-all
.venv-map/bin/python verify_bounded_map.py --base outputs/bounded-map-all \
  --node /Users/danielperry/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node \
  --llm-python ../06_review-segmentation/.venv-llm/bin/python \
  --embedding-python ../02_embeddingdataset/.venv/bin/python
```
