
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Local objective comparison: implementation and bounded results

Investigation date: October 23, 2026. Implements the immediate experiment recommended in [04_local-clustering-path-forward.md](04_local-clustering-path-forward.md).

The spherical-k-means backend recovers more interpretable groups in several inspected examples, and some important groups survive review subsampling. Reliability is uneven across games and k. These results justify continued panel inspection, not a catalog rollout or renewed alpha tuning.

Open the [combined review panel](../../experiments/2026/review-clustering/outputs/20261024T001105Z-16894afa/experiments/local-objectives/review-panel/index.html). It opens on GTA V with spherical k-means; the objective selector switches to average linkage or Ward on the same frozen reviews. All proposals remain visible independently of mechanical retention rules. It includes source text, length/recommendation diagnostics, exact-duplicate display groups, assignment margins, per-cluster recovery and optional review-pair checks. No forms are required.

## Fixed scope

The [panel manifest](../../experiments/2026/review-clustering/cohorts/local-clustering-panel.json) was saved before alternative fits. Its 12 games contain 3,383 frozen reviews:

- The six previously inspected anchors: GTA V Enhanced, Counter-Strike: Source, Stardew Valley, Factorio, Satisfactory and Dyson Sphere Program.
- Three accepted average-linkage k=2 cases from the frozen main cohort, sampled across review-count bands: Shufflepuck Cantina Deluxe, Loddlenaut and No Place Like Home.
- Three rejected cases sampled the same way: Dungeon Brewmaster, So, uh... a spaceship crashed in my yard., and GlitchSPANKR.

Selection used the original average-linkage outcome and review-count bands, not alternative results. Semantic categories were not inferred from metadata or presumed representative. The panel is deliberately bounded, not a catalog benchmark.

## Implementation

- `cluster.py --backend` supports `average-linkage`, `spherical-kmeans`, and `ward`. New vector method names include the backend. The original full-cohort run remains unchanged.
- Spherical k-means uses exact float64 Gram updates, seeds 0–9, uniform distinct-review initialization, at most 200 iterations, and the highest objective among converged nonempty starts. Objective histories, iteration counts, seed choices, failure statuses and original-space verification are saved. Invalid starts are discarded without balancing or dropping reviews.
- Ward uses Euclidean distances on unit review vectors, not cosine distances passed as Euclidean input.
- Raw arithmetic means remain separate from normalized assignment directions. Both proposed and retained alpha=1 vectors reconstruct equal-review pooling within tolerance. The experiment uses `--proposal-only`: no tempered variants or game-neighbor quality comparison were generated.
- Proposed memberships, raw means, counts, dispersion, assignment margins and converged restart labels are cached. The linkage tree is optional.
- The evidence viewer reports per-cluster character-length quantiles and recommendation proportions from all available member metadata. It adds low-margin examples to central/random/farthest examples. Exact full-text duplicates are grouped for display with multiplicity and original IDs; their frequency is unchanged numerically.

The retention gates remain the earlier conservative minimum-review, minimum-size and silhouette rules. They are recorded mechanical gates, not validated semantic criteria. The proposal view exposes their rejected partitions.

## GTA V reproduces the probe

At k=4:

| Objective | Proposed sizes, descending | Mean cosine silhouette |
| --- | --- | ---: |
| Average linkage | 495 / 3 / 1 / 1 | 0.428 |
| Spherical k-means | 184 / 157 / 102 / 57 | 0.121 |
| Ward | 208 / 173 / 75 / 44 | 0.098 |

All ten original spherical starts converged. The selected seed is 5. Lower silhouette does not negate useful subjects, and healthier sizes do not establish them.

Central and seeded random examples support tentative descriptions of the spherical groups:

| Size | Tentative subject from inspected examples | Median characters | Recommended fraction |
| --- | --- | ---: | ---: |
| 57 | Account migration/access restrictions and support | 438 | 1.8% |
| 157 | Favorable upgrade/graphics experiences, with exceptions | 213 | 82.2% |
| 102 | Removed text chat and related upgrade complaints | 383 | 23.5% |
| 184 | Bugs, loading, crashes, platform/access and other technical complaints | 389.5 | 12.0% |

These are interpretations of limited evidence, not validated labels for every member. Random examples include mixed-aspect reviews and exceptions. The 57-review group has 56 unique full texts; duplicate migration complaints are visibly counted rather than shown as independent central evidence.

The brief migration complaint `189476036` and the longer complaint `189414007` are in the same spherical k=4 group, but different average-linkage groups. In the five 80% subsamples, both reviews appear together in four, and coassign in all four. This is a useful small check, not a semantic accuracy estimate. The provisional pair list also covers different negative complaints, praise versus criticism of upgrade quality, a verified exact duplicate, Factorio price complaints, and humorous Stardew complaints.

## Reliability checks

Each spherical proposal was first replayed from original frozen chunks to confirm its reference partition. Reliability was then measured on proposed memberships, without retention/fallback gates:

- All converged original starts, compared with the selected best-of-ten reference.
- Three independent best-of-ten refits.
- Five independent 80% review subsamples, each fitted with ten starts.
- Adjusted Rand index (ARI) on shared review IDs and independent best-Jaccard recovery for each reference cluster. Absent groups are flagged separately, not assigned a fabricated zero score.

Selected k=4 results:

| Game | Independent-refit median ARI | 80% subsample median ARI | Subsample minimum ARI |
| --- | ---: | ---: | ---: |
| GTA V Enhanced | 0.786 | 0.834 | 0.606 |
| Stardew Valley | 0.517 | 0.684 | 0.407 |
| Satisfactory | 0.627 | 0.482 | 0.313 |
| Shufflepuck Cantina Deluxe | 0.909 | 0.732 | 0.514 |

GTA's migration group recovers well: subsample best-match Jaccard minimum 0.911, median 0.957 across five samples. Its larger technical-complaint group is less consistent, with minimum Jaccard 0.618. Global agreement therefore should not be read as uniform group reliability.

Other cases remain problematic. Stardew's three-review group has a worst subsample Jaccard of 0.038; Satisfactory's singleton is absent once and, when present, usually merges into a larger group. Its median Jaccard among represented samples is about 0.021. The viewer retains these cases rather than presenting balanced counts as success.

Original individual starts can disagree substantially even when all converge: GTA k=4 has median ARI 0.452 across its ten starts. Best-objective selection improves optimization; it does not guarantee a semantically correct or globally optimal partition.

A spot check of random examples from additional games is also mixed. Shufflepuck has a recognizable VR-support-removal group with subsample Jaccard minimum 0.875 and median 1.0. Other groups separate long positive descriptions from shorter praise, or include mixed technical/content complaints. Loddlenaut and Dungeon Brewmaster still exhibit conspicuous length/style divisions. No automatic semantic pass/fail decision was assigned.

## Decision boundary

The requested backend, comparable artifacts, bounded panel, evidence diagnostics and initial reliability checks are implemented. The evidence is promising for selected recurring subjects, particularly GTA migration and text-chat complaints, while showing clear failure/instability cases elsewhere.

Keep the experiment at panel scale for the next review. Inspect random members, low-margin cases and the provisional pair checklist. Do not choose k by silhouette, objective value, balance, or a universal ARI cutoff. Do not resume frequency-tempering or game-neighbor evaluation until a subset of useful partitions and a defensible retention policy have been identified.

No new embedding model, metadata recipe, mean-centering transform, description blend, page-packing scheme or projection was introduced. Original embeddings, full-cohort partitions and earlier reports were preserved.

Subsequent decision, October 24: after inspecting this panel, the user approved trying mixture weighting. The [pilot weighting experiment and exported reports](06_spherical-mixture-weighting.md) record that next step. The decision boundary above describes the earlier panel stage; the weighting trial carries forward the mechanical gates without treating them as semantic validation.
