
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Length-suppressed ordering before paging and mapping

This experiment follows [ordered paging](33_ordered-paging-findings.md) and [length correction](34_length-correction-findings.md). It applies the previously fitted corrections **only to the snippet vectors used for ordering**, embeds original page text in that order, and compares the resulting game profiles and maps with the preceding page experiment.

The source bank is the matched **50-review pilot: 63 games, 3,137 reviews, 8,880 snippets**. This preserves direct comparability with the existing PCA/shuffled page vectors. It does not replace the 20,500-review map v2 bank. There are no new source selections, text filters, segmentation runs, template changes or dataset database writes.

**The experiment is complete and verified.** [Open the map comparison](../../experiments/2026/bounded-map-comparison/outputs/suppressed-pages-v1/report/index.html) · [Inspect page contents](../../experiments/2026/bounded-map-comparison/outputs/suppressed-pages-v1/report/pages.html) · [Verification](../../experiments/2026/bounded-map-comparison/outputs/suppressed-pages-v1/report/verification.json).

Output: `12_plotly-map/outputs/suppressed-pages-v1`. Pipeline state and per-stage logs remain in the output root. The controller ran generation, analysis/maps and verification in sequence.

## Frozen arms

The three new page orders use:

1. Full removal of the within-game length-covariance direction.
2. Within-game length regression.
3. Four-bin LEACE.

All fits come unchanged from the previous full-bank correction experiment's `fits/sections.npz`. There is no fitting of new length corrections on this pilot. Each arm normalizes the corrected snippet vectors, fits the same centered full-SVD PCA1 separately within each game, uses the same canonical sign and source-ID tie policy, and packs in that order.

The correction bank's model recipe, snippet text and source metadata are checked against the unchanged pilot subset. The fitting/evaluation game split is retained: all 63-game maps are exploratory, while a separate original-space table restricts both queries and candidates to the correction experiment's 21 held-out evaluation games. Ordering PCA uses each game's unlabeled snippet vectors; that is distinct from the supervised length correction fit.

Previous PCA and shuffle 0/1/2 page profiles are reused exactly, not regenerated. Whole-review/section equal-review profiles and the matching unpaged token/review-input-mass controls remain available. Across the two pooling policies this gives **18 game-profile constructions**.

## Only the grouping changes

Every original snippet occurs exactly once per order, retaining its source offsets and review ID. The original text is concatenated with the previous separator. The same **512-source-token soft target**, common review heading, cached Qwen3-Embedding-4B model revision, execution policy and 8,192-token context are reused. Oversized snippets stay intact in their own pages. IDs never enter the model text and all rendered inputs are retokenized before generation.

Fresh page embeddings receive **no post-embedding length correction**. The new geometry therefore measures the consequences of different page membership/order and joint encoding, rather than combining ordering and another output transformation.

The primary aggregation weights page unit vectors by their source-token mass. Approximate review-mass page pooling remains a separately labeled sensitivity; scalar weights cannot undo mixed-source encoding. The actual source mass and every source character are checked against the previous page experiment.

## Preparation checks

| New ordering | Pages | Oversize singleton pages | Median absolute PCA-score/length correlation | Mean game page coherence in original snippet space |
| --- | ---: | ---: | ---: | ---: |
| Full length projection | 690 | 9 | 0.222 | 0.5828 |
| Length regression | 691 | 9 | 0.276 | 0.5812 |
| Four-bin LEACE | 688 | 9 | 0.259 | 0.5789 |
| Previous raw PCA | 686 | 9 | 0.555 | 0.5718 |

The ordering axis is less associated with length, while raw-space page coherence is slightly higher. This is promising as a grouping diagnostic, **not** evidence of improved retrieval or maps. Coherence is evaluated in the same original snippet geometry across orders; additional within-suppressed-geometry scores are recorded for old/new orders separately. In-sample geometry metrics are not semantic relevance labels.

The new arms have **2,046 distinct rendered inputs**, with **37 exact compatible cache hits** and **2,009 fresh inputs**. The template, tokenizer and complete provenance are frozen before the page encoder runs. Only exact input/recipe matches reuse a vector.

## Maps and comparisons

Original-space cosine neighbors come first, with top-five/top-ten overlap and same-game profile cosine relative to the preceding PCA and each shuffled packing. Greater agreement alone is not semantic quality; the purpose is to inspect changed relationships and page evidence.

All eighteen profiles receive the previous UMAP settings and **five seeds, 0–4**, yielding **90 maps**. UMAP consumes exact original cosine distances without PCA. The per-game PCA reduction is only the earlier ordering step, not a reduction of the game vectors supplied to UMAP.

The offline viewer selects a game and two profile constructions, showing original neighbors, displayed map neighbors, original ranks of displayed neighbors, neighbor recurrence across seeds, original-neighbor retention and trustworthiness. Separate maps have independent coordinate systems and view states. Shared seed numbers do not align their axes. Local neighbors and their preservation are the comparison target.

All map exports retain the existing `{xs, ys, appids}` format. Existing production map datasets and prior reports are preserved. No bootstrap of independent mixed pages is presented as source-review resampling: resampling entire source reviews would require rebuilding/re-encoding their pages.

## Reproduction and checks

Use the existing numerical and embedding environments; no new venvs or packages are required:

```sh
# From the repository root:
12_plotly-map/.venv-map/bin/python 07_review-paging/suppressed_pages.py
12_plotly-map/.venv-map/bin/python -u 07_review-paging/execute_suppressed_pages.py
```

Use `--output` on each command for a new experiment directory. Preparation protects an existing output. Execution resumes compatible vectors, then runs analysis/reporting and verification. The generation stages remain on MPS; CPU numerical analysis is native CPU work in the same unified-memory machine, not memory offload.

Eight tests cover the existing packer/pooling properties, fitted-correction reconstruction and temporary synthetic end-to-end profile/map/viewer fixtures. Synthetic vectors remain isolated from real output. Real-data verification replays all 189 new game/order combinations and their source characters, checks unchanged prior profiles and new vector/pooling identities, reruns all 90 UMAP fits, recomputes map metrics, verifies exports and input token counts, and exercises the offline controls with mocked Plotly/DOM calls. This is not browser visual QA.

## Completed fresh-vector results

The new orders produce profiles close to the original PCA-paged profiles, with meaningful but limited neighbor changes:

| Token-weighted page order | Top-five agreement with previous PCA pages | Mean same-game cosine with previous PCA pages |
| --- | ---: | ---: |
| Full length projection | 85.7% | 0.9900 |
| Length regression | 87.6% | 0.9910 |
| Four-bin LEACE | 87.9% | 0.9909 |

Agreement with the three shuffled packings ranges from **80.6% to 82.9%**. The earlier original-PCA versus shuffle agreement was 81.6% on average; the new method is not dramatically farther from those controls. These are geometric agreement metrics, not relevance judgments.

Five-seed map results show a small improvement in preservation and some improvement in seed recurrence:

| Token-weighted page order | Original top five retained | Original top ten retained | Between-seed top-five overlap |
| --- | ---: | ---: | ---: |
| Previous PCA pages | 66.4% | 67.0% | 75.5% |
| Full length projection order | 67.6% | 68.1% | 80.4% |
| Length regression order | 68.0% | 68.6% | 77.5% |
| Four-bin LEACE order | 67.6% | 68.0% | 77.5% |

Seed ranges overlap: previous PCA top-five retention is **64.8–67.3%**; projection **66.0–68.9%**; regression **65.7–69.5%**; LEACE **64.1–69.2%**. There are only five seeds. Preservation is assessed against each construction's own original neighbors, so a better score is not proof of better semantic neighbors. Roughly one-third of original top-five neighbors are still lost on the map.

Representative original-space observations:

- **Stardew:** the three new profiles remain farming/cleanup focused. Sandrock enters the top five in every new arm. Regression/projection put Roots of Pacha first; LEACE keeps Sun Haven first. These are plausible alternatives, not a measured relevance win.
- **Satisfactory:** all new arms retain five factory/logistics neighbors. LEACE restores Factorio to first; projection/regression keep shapez 2 first. The top-five set is the same as original PCA pages.
- **NPLH:** Fresh Start, Portia and Graveyard Keeper remain the core; Sandrock enters all three corrected orders' top five. Coral Island/Loddlenaut occupy the remaining place.
- **Dungeon Brewmaster:** NPLH re-enters its **original-space cosine** top five in every new arm, replacing Accounting+ from the old PCA pages. It is fourth under LEACE, fifth under regression/projection. All three shuffled controls also included NPLH fifth. This is a residual ranking question, not evidence that the displayed maps place the two games together; the distinction is quantified below. A single fifth-place cross-family candidate after four VR games is weaker evidence of a representation problem than the earlier summary implied.
- **DSP:** the new arms restore Factorio to the top five alongside FOUNDRY, Captain of Industry, Plan B and Automation Empire; the order varies.
- **Factorio:** regression loses Satisfactory from its top five, while projection and LEACE retain it. A correction should not be selected solely from average map retention.
- **GTA V Enhanced:** the previous core remains. Projection replaces Cities: Skylines II with Sleeping Dogs; CS2 remains a top-five neighbor in all arms.

Page inspection shows some clearer grouping. NPLH's first corrected-order pages combine vacuuming trash, farming and resource-loop descriptions; Dungeon Brewmaster's first pages group headset/platform compatibility. Stardew and Satisfactory still have pages of generic praise mixed with broader play-experience statements. A lower order/length correlation does not eliminate style or generic-content grouping.

**Conclusion:** suppression before ordering does what was intended at the grouping level and yields small map-preservation gains, but it does not establish a consistently better game representation. The interactive comparison and source pages are the next review surface. The experiment does not adopt any corrected order as the production default or trigger another full-bank generation run.

Generation took **599 seconds (10.0 minutes)**, analysis and 90 projections **8.4 seconds**, and verification **33.3 seconds**. Completion was October 30, 2026, at **3:58 p.m. Eastern**. The audit replayed all 189 new orders, verified exact old-profile reuse and new pooling/token counts, reran all 90 UMAP fits and metrics/exports, and exercised **11,664 mocked viewer states**. All eight tests passed. The [five-seed scientific gallery](../../experiments/2026/bounded-map-comparison/outputs/suppressed-pages-v1/report/seed-gallery.png) is a separate export; it is not a browser screenshot.

## Clarification: Dungeon Brewmaster / NPLH on the displayed maps

The user correctly observed that these games appear far apart across shuffle profiles and seeds. The table above the map ranks original 2,560-dimensional cosine similarities; the map ranks Euclidean distances after UMAP. Recomputing the pair's ranks from all saved coordinates confirms the observation:

| Profile | NPLH original-space rank for Dungeon Brewmaster | NPLH displayed-distance rank for Dungeon Brewmaster, seeds 0–4 |
| --- | ---: | --- |
| Shuffle 0 · token mean | 5 | 26, 18, 26, 26, 39 |
| Shuffle 1 · token mean | 5 | 26, 19, 26, 30, 39 |
| Shuffle 2 · token mean | 5 | 33, 27, 20, 17, 40 |

NPLH is never a displayed top-ten neighbor in these fifteen maps. In the reverse direction, Dungeon Brewmaster's original rank for NPLH is 8–11; its displayed rank is 30–60 across the fifteen maps. These are different local rankings even though cosine similarity and Euclidean distance within a map are individually symmetric.

The screenshot's Shuffle 0 table matches the saved data: Startenders 0.8968, Bartender VR Simulator 0.8658, Cooking Simulator VR 0.8278, Job Simulator 0.7946, NPLH 0.7730, followed by Accounting+ at 0.7671. Thus the stronger original-space core already consists of VR games; fifth place is a weaker cross-family tail, and the pair is not mutually top-five.

UMAP builds a locally scaled weighted neighborhood graph rather than preserving every pairwise cosine rank. Re-fitting the same graph for Shuffle 0 gives a Dungeon/NPLH edge weight of **0.232**, compared with **0.936** for Bartender VR Simulator and **1.0** for Startenders/Cooking Simulator VR/Accounting+. Accounting+'s strong reciprocal/local relationship makes its graph connection stronger despite being sixth in the direct cosine list. NPLH has graph weights of **1.0** to Fresh Start, Graveyard Keeper, Roots of Pacha and Coral Island. The corresponding Dungeon/NPLH weights for Shuffles 1/2 are **0.333/0.213**. This supports the coherent separate groups the user sees. The graph weights are local affinities, not calibrated semantic probabilities. See [the UMAP algorithm documentation](https://umap-learn.readthedocs.io/en/latest/how_umap_works.html).

The viewer's green outline means **original-space neighbor only**; it does not indicate closeness on the displayed map. Its fill colors come from the predeclared selection families, not an inferred class assignment. UMAP receives only numerical distances, so position near the VR or cleaning/farming group is a learned layout result rather than a consequence of those labels.

The interpretation is therefore narrower than the earlier wording: there is a residual cross-family cosine-ranking question, while the displayed maps consistently recover separate neighborhoods for this pair. It should not be described as a persistent map-placement failure. If retrieval uses the original cosine scores, the tail rank can still matter, but map quality and original-space ranking quality must be judged separately. No vectors, fits, coordinates or verified report files were changed for this clarification.
