
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Bounded whole-review and section map comparison

The next experiment moves from twelve-game ranking checks to a broader neighborhood map in `12_plotly-map`. Thinking segmentation is set aside: the preceding eighteen-source comparison changed seven partitions at roughly 94 times the generation cost, without enough reliable benefit to justify scaling it.

This machine has 96 GB of unified memory shared by CPU and GPU. Both embedding models continue to run on Metal. UMAP and numerical calculations use their native CPU implementations; their placement is not a response to a separate GPU memory pool.

[Open the completed offline map comparison](../../experiments/2026/bounded-map-comparison/outputs/bounded-map-v1/report/index.html). All 63 games and 3,137 matched sources are complete, with forty projection fits and a saved verification audit.

## Frozen pilot

The pilot has **63 games and 3,137 matched review IDs**, sampled up to fifty per game with seed 45. Air Hockey has 48 eligible stored reviews and Startenders has 39; the remaining games contribute fifty each. No stored nonempty reviews in this cohort exceed the 8,192-token embedding context. Repeated text from distinct review IDs retains its frequency.

The source snapshot contains **20,500 eligible reviews** for the selected games. This is the available stored population, not a complete or uniform sample of all Steam reviews. The frozen population permits a later all-review run with the pilot as an exact subset, even if the database changes.

The twelve recent anchors are retained. Predeclared related candidates include:

- Source shooters around Counter-Strike: Source, including Counter-Strike, CS2, Team Fortress 2 and Day of Defeat: Source.
- Factory/logistics games around Factorio, Satisfactory and DSP, including shapez/shapez 2, Techtonica, FOUNDRY, Captain of Industry, Plan B: Terraform and Automation Empire.
- Farming/life games around Stardew Valley and No Place Like Home, including Sun Haven, Coral Island, Roots of Pacha, Graveyard Keeper, Portia and Sandrock.
- Cleanup/exploration games around NPLH and Loddlenaut, including PowerWash Simulator, Island Saver and Fresh Start.
- Open-world action around GTA V Enhanced, including its earlier version, Sleeping Dogs, Watch Dogs 2, Saints Row: The Third and Just Cause 3.
- VR jobs around Dungeon Brewmaster, with Bartender VR Simulator, Startenders, Job Simulator, Vacation Simulator and Cooking Simulator VR.
- Arcade/table sports around Shufflepuck Cantina Deluxe, with Air Hockey, Hypergalactic Psychic Table Tennis 3000 and Racket: Nx.
- Comic/adventure games around the spaceship and GlitchSPANKR anchors, including Four Last Things, The Procession to Calvary, There Is No Game, Dr. Langeskov, The Looker, Stanley Parable variants and Accounting+.

Contrasts include Cities: Skylines variants, Anno 1800/2205, XCOM 2, Assetto Corsa, Slay the Spire, Portal 2 and Beat Saber. These labels record why games were selected; they are not exhaustive relevance judgments. Cross-family neighbors can be valid.

## Controlled representations

Both constructions use the same review-only `Game Review` input heading, Qwen3-Embedding-4B revision, tokenizer and 8,192-token limit. No store description, title or community tags are embedded. Inputs are counted and rejected rather than truncated.

1. Normalize whole-review vectors, pool equally per review, normalize the game mean.
2. Token-weight sections within each review, normalize the reconstructed review, pool equally per review, normalize the game mean.

Segmentation uses the existing frozen non-thinking Qwen3.8-27B constrained ID protocol and one demonstration. Completed results can be reused only after matching source hashes, native prompts/token IDs, checkpoint and implementation. Embedding reuse requires exact rendered inputs and the same model/tokenizer/pooling recipe. Every source occurrence and its weight remain distinct even when identical inputs share a vector cache.

Original-space cosine rankings are computed before projection. Twelve predeclared matched whole-review bootstrap draws quantify sampling variation. All sections remain attached to their source review; duplicate draws multiply the entire bundle. Variation is conditional on this pilot bank. Paired representation changes are contrasted with changes between adjacent cyclic unsplit draws, which are dependent descriptive contrasts rather than independent statistical tests.

## Maps and neighborhood judgments

UMAP receives exact cosine distances without PCA. The two representations share settings: ten neighbors, minimum distance 0.01, spectral initialization, two dimensions and 500 epochs. Seeds 0–4 run independently for each representation. Three predeclared bootstrap source draws are also projected at every seed, yielding **forty maps**.

The UI places original-space neighbors before maps. It shows source-resampling neighbor frequencies, displayed Euclidean neighbors, original ranks of displayed neighbors, and map-neighbor recurrence across seeds. For each map it measures original top-5/top-10 neighbor preservation and trustworthiness. Both refer to that map's own representation and source draw. Neither is a relevance score.

Coordinates are not aligned or compared across representations. Shared seeds do not create comparable axes or distances when input geometries differ. Maps can be panned and zoomed independently; a selected game is highlighted in both by identity. Green outlines identify original-only neighbors, orange map-only neighbors, and blue shared neighbors. The goal is to discuss coherent local relationships, misplaced games, and relationships that survive different source draws and projection seeds.

See [UMAP's reproducibility explanation](https://umap-learn.readthedocs.io/en/latest/reproducibility.html) and [parameter definitions](https://umap-learn.readthedocs.io/en/latest/parameters.html). Settings and runtime versions are recorded rather than relying on fixed seeds alone.

## Artifacts, runtime and scaling

The new pipeline is isolated below `12_plotly-map/outputs/bounded-map-v1`. It leaves source database rows and existing full-map datasets unchanged. The standalone HTML bundles the same Plotly.js 3.3.0 used by the existing map; generated projection JSONs preserve its `{xs, ys, appids}` contract.

Original vectors/distances are saved in `analysis/original-space.npz`; neighbors and resampling results appear in `analysis/original-space.json`. All map coordinates, preservation metrics and seed comparisons are in `analysis/metrics.json`. Per-review partitions, prompts and token traces and per-input vectors remain resumable caches.

The timing report separates fresh generation from reused cached work, records source tokens and section counts, and estimates additional segmentation model time from fresh pilot means within fixed token bands. Stage wall times are also recorded; model-time estimates exclude checkpoint serialization, cache validation and other orchestration, whose costs need not scale linearly. The full stored population has about 6.53 times as many reviews as the pilot, but section counts and length distributions also affect embedding cost. Additional cache reuse can reduce the incremental work. These estimates are planning aids, not confidence intervals or promises of linear scaling.

A subsequent all-review experiment can preserve exact source membership:

```sh
# From 12_plotly-map, after the pilot has completed:
../06_review-segmentation/.venv-llm/bin/python prepare_bounded_map.py \
  --output outputs/bounded-map-all \
  --reviews-per-game 0 \
  --population-from outputs/bounded-map-v1/population.json \
  --reuse-from outputs/bounded-map-v1
.venv-map/bin/python -u run_bounded_map.py --base outputs/bounded-map-all
```

See [the map README](../../12_plotly-map/README.md) for environment setup, stage commands, monitoring and audits. Numerical/UI tests include an isolated synthetic projection fixture; synthetic data never enters the experiment. Final verification replays source membership, whole-review resampling, original-space profiles, UMAP coordinates, neighbor metrics, prompts, input token counts and model identities. Offline mocked Plotly checks are separate from browser visual QA.

## Pilot findings

**The broader cohort makes the original-space comparison more informative.** Both constructions recover strong Source-shooter, factory/logistics and comic-adventure neighborhoods. DSP's top five are the same games in both: FOUNDRY, Captain of Industry, Plan B: Terraform, shapez 2 and Factorio. Its first three candidates remain top-five neighbors in every bootstrap draw. CSS's first four are Counter-Strike, Team Fortress 2, Day of Defeat: Source and Half-Life 2: Deathmatch, also present in every draw.

Some unresolved cross-family relationships are already in original space. Stardew's first three neighbors are Sun Haven, Satisfactory and The Stanley Parable in both constructions. NPLH has a stable core of Fresh Start, Graveyard Keeper and Portia, while the remaining places change. These warrant content-level discussion; they cannot be blamed solely on UMAP.

**Source variation is larger than the average pooling effect in this pilot.** The complete selected-bank top-five sets overlap 82.5% between representations. Across matched bootstrap draws, switching representations replaces 21.9% of top-five neighbors on average. Changing the source draw replaces 29.6% for whole-review profiles and 31.9% for section profiles. Relative to the fixed selected-bank reference, bootstrap top-five overlap is 78.2% and 75.9%, respectively. These conditional bootstrap results support increasing review coverage before making a pooling selection; they do not prove that all stored reviews will produce semantically correct neighbors.

**Two-dimensional maps lose substantial local information.** Across the five full-selected-bank seeds:

| Neighborhood | Whole reviews retained | Sections retained |
| --- | ---: | ---: |
| Original top five | 58.3% | 61.6% |
| Original top ten | 64.1% | 63.7% |

The small section advantage at five neighbors does not persist at ten and does not establish semantic improvement. Between-seed top-five map-neighbor overlap is about 76.7% for whole reviews and 76.1% for sections. Thus apparent map neighbors can change even with fixed source vectors.

Local examples show why the original-space panel matters:

- **CSS:** whole-review maps retain 88% of original top-five neighbors across seeds; section maps retain all five in every seed.
- **DSP:** both constructions retain an average of 84% of original top-five neighbors.
- **Satisfactory:** whole-review maps retain an average of only 4%, including zero in four of five seeds. Section maps retain 36%, still low. Factorio is an original-space top-five neighbor in all whole-review bootstrap draws and 11/12 section draws. A visually isolated Satisfactory point therefore should not be treated as evidence that its embedding lacks factory-game relationships.
- **NPLH and Loddlenaut:** whole-review maps retain 84% of original top-five neighbors for each; section maps retain 64% and 68%. The global average hides these local reversals.

The five-seed gallery was inspected as a scientific figure. Broad groups recur while orientation, group arrangement and individual local neighbors vary. Interactive selection exposes the specific missed and introduced neighbors; no coordinate alignment or global-distance comparison is used.

## Measured cost and full-coverage planning

Segmentation took **52.0 minutes wall time**, including 37.7 minutes of fresh recorded model work for 2,938 sources. It reused 199 exact saved partitions. The result is 8,880 sections; 1,584 of the 3,137 reviews were split.

Embedding took **20.5 minutes wall time**, with 20.2 minutes of fresh recorded model work for 9,571 distinct inputs. Another 742 exact compatible vectors were reused. The final matched cache contains 10,313 distinct inputs. Original-space analysis and forty UMAP fits took about six seconds after environment setup and compilation had already been exercised by the runtime/integration tests. Verification and rendering are recorded separately in `pipeline.json`.

The frozen population has 20,500 eligible nonempty reviews: **17,363 more** than the pilot. Fixed source-length bands cover 17,359 of those additional reviews and project approximately **3.61 hours of segmentation model work** plus **1.90–1.93 hours of embedding model work**, depending on the input-reuse assumption. Four additional reviews exceed 2,048 content tokens and have no pilot timing counterparts; the report explicitly leaves their costs uncalibrated rather than extrapolating a nonexistent sample.

The approximately 5.5 hours is a model-time planning scenario for the supported bands, not a full wall-time promise. Segmentation already showed meaningful startup/validation/checkpoint overhead; full-bank checkpoint costs need not grow linearly. Additional cache hits can lower work. A full run is best budgeted as an overnight experiment after discussing the current cases, rather than started automatically from this pilot.

## Verification

All six new tests pass, including the isolated synthetic projection/viewer fixture. The real-data audit replays matched review sampling and all thirteen source-profile draws, checks exact original-space rankings, reruns all forty UMAP fits, recomputes neighbor preservation and trustworthiness, verifies the existing-map JSON exports, replays all 3,137 native prompts/output traces and exact source slices, retokenizes all embedding inputs, and checks checkpoint/vector hashes. The scientific gallery was visually inspected. The 2,520 interactive viewer states are exercised using mocked DOM/Plotly calls; this is not browser visual QA.

See [verification.json](../../experiments/2026/bounded-map-comparison/outputs/bounded-map-v1/report/verification.json), [timing-estimate.json](../../experiments/2026/bounded-map-comparison/outputs/bounded-map-v1/analysis/timing-estimate.json) and [the all-seed gallery](../../experiments/2026/bounded-map-comparison/outputs/bounded-map-v1/report/seed-gallery.png).
