
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Local review clustering: findings and recommended next experiment

Investigation date: October 23, 2026. Follows [03_gta-v-embedding-geometry.md](03_gta-v-embedding-geometry.md) and reviews the implementation in [05_review-aggregation](../../experiments/2026/review-clustering/README.md). The earlier outline remains a historical plan.

**Recommendation:** retain the existing embeddings and experiment infrastructure, and make spherical k-means the next local clustering experiment. Compare it with the existing average-linkage proposals and a Ward control on a small set of games. Establish whether the resulting groups capture recurring review subjects before tuning frequency weights or comparing game neighbors again. The initial average-linkage result does not establish that the vectors lack usable review information.

I ran a bounded exploratory comparison on the same six games used in the geometry investigation. It gives a concrete reason to pursue this direction: spherical k-means recovers recognizable GTA V discussion groups from the existing vectors. Other games remain less convincing, so this is evidence for an experiment, not a recommendation to replace the production representation immediately.

**1. What the implementation and saved runs establish**

The frozen cohort contains 1,208 games and 176,219 reviews. Extraction, pooled controls, exact game-neighbor reports, proposed/retained cluster evidence, and geometry diagnostics are already implemented. The caches preserve review IDs and embedding hashes; alpha = 1 reconstructs the cached equal-review mean exactly in the saved run. The eight existing clustering tests also passed during this investigation. Those checks support the arithmetic and cache handling, not semantic quality.

This extraction has `include_descriptions: false`. Later description mixing will need a separately recorded description cache from the matching snapshot; it is not necessary for the next clustering experiment.

The local algorithm is cosine average-linkage agglomeration with cuts at 2, 4, and 8 clusters. Among the 1,058 games eligible for clustering:

| Requested clusters | Retained subdivisions | Proposals containing a singleton | Median largest-cluster share before fallback |
| --- | ---: | ---: | ---: |
| 2 | 138 | 774 | 99.0% |
| 4 | 1 | 1,041 | 96.3% |
| 8 | 0 | 1,058 | 91.0% |

The other 150 games use the sparse-review fallback. Every rejected eligible proposal was recorded with `small_cluster`; that check precedes the silhouette check, so it does not establish that all those proposals would pass the silhouette threshold. The fallback rejects the entire partition if any group has fewer than three members. Consequently, most saved mixture methods are identical to ordinary review averaging.

There are two separate issues: the proposed partitions mostly isolate outliers, and the retention policy then discards nearly all subdivisions. Lowering the size threshold would increase the number of retained partitions without addressing whether their groups are useful.

**2. Why average linkage and silhouette are misleading here**

For unit review vectors, average cosine distance between clusters A and B is exactly `1 - dot(raw_mean_A, raw_mean_B)`. The [SciPy definition of average linkage](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.linkage.html) averages all cross-cluster pair distances. On these inputs, a large, concentrated core merges while distant reviews or small groups survive until late in the hierarchy. Cutting near its root gives “most reviews versus a few unusual reviews,” rather than a useful inventory of discussion themes. This describes the observed behavior, not an assertion that average linkage always fails for text.

A sample-weighted mean silhouette can strongly favor that partition: the hundreds of core reviews can be much closer to each other than to a few distant reviews. GTA's 497/3 split scores 0.557; Factorio's 599/1 proposal scores 0.761. Neither number establishes topic coverage, useful minority opinions, or the right level of detail. Keep silhouette as a diagnostic, but do not choose an algorithm or k by maximizing it.

The geometry document appropriately distinguishes high cosine concentration from numerical collapse. Its six-game comparison also makes it difficult to blame GTA's particular split on unusually concentrated vectors. The length association is real in the inspected examples, but it does not identify a causal prefix effect or justify removing length-associated variation indiscriminately.

**3. What the bounded comparison found**

The probe used the cached normalized review vectors, float64 calculations, and no centering, PCA, UMAP, new embeddings, or size/silhouette gates. It compared saved average-linkage proposals with Ward and spherical k-means at k = 2, 4, and 8. Spherical k-means used ten uniform distinct-review initializations, seeds 0–9, a 200-iteration limit, and the highest converged spherical objective. All 180 starts converged without empty clusters. These are selected anchors, not a representative catalog benchmark.

The exact Gram-matrix implementation checks that the objective does not decrease and verifies the selected result against direct normalized-centroid assignments in the original vector space. Code and saved memberships/examples are available in the [exploratory probe](../../experiments/2026/review-clustering/outputs/20261024T001105Z-16894afa/clusters/local-mixtures/diagnostics/objective-probe-20261023/probe.py) and [results](../../experiments/2026/review-clustering/outputs/20261024T001105Z-16894afa/clusters/local-mixtures/diagnostics/objective-probe-20261023/results.json). Run the script from the repository root with `.venv-analysis`; it refuses to overwrite its results. This is an analysis artifact, not a production cluster backend.

For k = 4, sizes sorted from largest to smallest were:

| Game | Average linkage | Spherical k-means |
| --- | --- | --- |
| GTA V Enhanced | 495 / 3 / 1 / 1 | 184 / 157 / 102 / 57 |
| Counter-Strike: Source | 592 / 6 / 1 / 1 | 319 / 155 / 95 / 31 |
| Stardew Valley | 96 / 2 / 1 / 1 | 65 / 23 / 9 / 3 |
| Factorio | 597 / 1 / 1 / 1 | 322 / 163 / 88 / 27 |
| Satisfactory | 96 / 2 / 1 / 1 | 72 / 20 / 7 / 1 |
| Dyson Sphere Program | 590 / 1 / 1 / 1 | 354 / 96 / 92 / 51 |

Balanced sizes are not the success criterion. The more useful observation comes from the GTA text examples. The selected spherical run has a 57-review group with central examples about account migration, a 157-review group with favorable upgrade/graphics examples, a 102-review group with missing-text-chat examples, and a 184-review group with bugs and technical complaints. These are tentative interpretations of sampled evidence, not validated labels for every member. Boundary examples show that groups remain imperfect.

The three reviews from the original small group (`189354566`, `189414007`, `191228998`) now share the 57-review group with the short migration complaint `189476036`, which average linkage left in the 497-review core. This is a more specific indication of useful topic structure than merely obtaining more equal group sizes. The spherical k = 4 silhouette is only 0.121, lower than average linkage's 0.428 at the same k, despite its more useful central examples.

Other games show the limits. Factorio has recognizable price complaints and a recurring factory slogan, but also divides generic praise from longer descriptions. Stardew's 65-review group has median length 34 characters, while two longer positive groups have medians 331 and 340; its three-review negative group contains humorous complaints, so whole-review recommendation labels are not literal aspect sentiment. Satisfactory still has a singleton. A recurring meme may be a valid discussion pattern for this project's objective, but should not automatically be interpreted as a gameplay topic or substantive criticism.

Different spherical initializations also produce different partitions. Selecting the best objective is an optimization choice, not proof of semantic correctness or reliability. This probe did not measure resampling stability, annotate all cluster members, or test game-neighbor improvements.

Ward produced GTA groups of 208 / 173 / 75 / 44, providing another indication that the average-linkage hierarchy is not the only available partition. Retain it as a control rather than expanding immediately into a large algorithm search. Ward must use Euclidean distances on the unit vectors, equivalently `sqrt(2 * cosine_distance)`, not the existing cosine-distance array directly. [SciPy documents this Euclidean requirement.](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.linkage.html)

**4. The next implementation should change the objective, not the embeddings**

[Spherical k-means](https://www.cs.utexas.edu/~inderjit/public_papers/concept_mlj.pdf) assigns reviews to unit-normalized cluster directions and updates those directions from their member sums. Its objective is to maximize the sum of review-to-assigned-direction cosines. The paper establishes the algorithm for text vectors; it does not guarantee topics in these dense review embeddings. Ordinary [scikit-learn KMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html) uses a squared-Euclidean objective and is not made identical to spherical k-means merely by normalizing its inputs.

Keep two centroid concepts separate: normalized directions for spherical assignment, and raw arithmetic means for the existing game aggregation formula. Reusing the assignment directions in `mixture()` would silently change alpha = 1 and break the pooling control.

The smallest useful implementation work package is:

1. **Add an explicit clustering backend.** Extend `clustering.py` and `cluster.py` with `average-linkage`, `spherical-kmeans`, and optionally `ward`. Start the next inspection with k = 2 and 4; retain k = 1 as a valid outcome. Record seeds, initialization policy, restart objectives, convergence, iteration limits, and empty-cluster behavior. Never silently force equal-sized groups.
2. **Preserve comparable artifacts.** Continue saving proposed memberships before retention rules, exact review IDs, raw centroids, counts, dispersion, and alpha = 1 checks. Include the algorithm in method names: current `local_k4_a0p5` names would collide when loading two algorithms into one report. Treat the linkage tree as optional, since spherical k-means does not produce one. Keep the existing run unchanged.
3. **Extend the cluster evidence view.** Compare proposals on the same games before reviewing aggregated game vectors. Show central, random, and boundary examples, median/quantile review lengths, recommendation proportions, and assignment margins. Group exact duplicate examples for display and show their multiplicity; two duplicate central excerpts should not masquerade as independent evidence. Preserve their original frequency in the baseline calculations.
4. **Inspect a small, deliberately varied panel.** Use the six existing anchors plus several games from the frozen main group, including accepted and rejected average-linkage cases. Choose the extra games before inspecting alternative results. Include homogeneous praise, mixed recommendations, recurring technical complaints, and different review lengths. Do not require a useful multi-cluster partition for every game.
5. **Check semantic relationships and reliability.** Mark a small set of within-game review pairs or aspect tags, including the same complaint expressed briefly and at length, different complaints with the same recommendation label, praise and criticism about the same subject, duplicates, and jokes. Inspect random members, not only centroid-nearest examples. Compare repeat-seed and 80% subsample assignments on shared review IDs, using a label-invariant measure and per-cluster membership overlap. Global agreement can conceal an unstable small group, so inspect both. Separate “same subject” from “same opinion”; neither criterion alone covers the intended representation.
6. **Only then resume mixture weighting and game-neighbor evaluation.** Keep alpha = 1 as the control and begin with 0.75 for provisionally useful partitions. Include 0.5 as a sensitivity check, with the ordinary mean as the fallback when subdivision is unsupported. Compare both affected games and the whole cohort: widespread fallbacks otherwise make a method appear stable simply because it changed almost nothing. Add description mixing and projection evaluation after the review representation has earned further testing.

Use a modest semantic evidence panel rather than turning this into a large labeling project. Before expanding beyond it, require interpretable recurring content in random examples, useful short/long matches, and reasonable recovery of important groups under repeated fits. There is no justified universal silhouette or minimum-share cutoff from the current evidence.

**5. Keep frequency tempering behind the cluster-quality decision**

For the original 497/3 split, the smaller group's nominal share of the count-based coefficients changes from 0.6% at alpha = 1 to 2.1% at 0.75, 7.2% at 0.5, and 50% at 0. These are coefficient shares before vector summation; centroid norms and directions also affect the final normalized vector. An unstable tiny group can therefore acquire substantial influence.

Do not tune alpha to compensate for bad partitions. Likewise, do not loosen the minimum size until every game passes, or impose balanced clusters because their counts look healthier. During diagnosis, show all proposals; for aggregation, retain a conservative fallback until a retention policy has evidence behind it. If a later algorithm labels reviews as noise, preserve their contribution explicitly or document a changed weighting policy—silently dropping them would invalidate the all-review alpha = 1 control.

**6. Escalation path if the local experiment remains disappointing**

If groups primarily follow length/style or split the same subject across several groups, perform a small controlled input ablation with the same embedding model: current full-prefix recipe, minimal game context, and review text only. Re-embed all arms with the same model revision, tokenizer, chunking, and current review texts; comparing newly embedded review-only text directly with unverified historical embeddings would confound the experiment. Include the same short and long reviews, and inspect within-game semantic neighbors before clustering. This tests the prefix hypothesis without committing to a catalog re-embedding.

**Alternative input experiment: approximately fixed-size review pages.** If review length or the metadata-to-review-text ratio remains a plausible source of unwanted geometry, pack reviews from the same game into smaller pages targeting 256, 512, and 1,024 review-text tokens per embedding. This extends the earlier combined-review approach by testing explicit page sizes below the model's context limit. It controls the amount of text presented to the model and makes the prefix-to-body ratio more consistent within each game; it does not establish equal influence per review or eliminate every length-associated effect.

Use the same small frozen game/review panel and keep the model revision, tokenizer, prefix, and text preprocessing fixed. Regenerate individual-review controls with that same recipe rather than relying solely on historical embeddings. Compare:

| Variant | Purpose |
| --- | --- |
| Individual-review embeddings, equal-review pooling | Reference with equal weight per review |
| The same individual-review embeddings, weighted by review-text token count | Control for the greater influence of verbose reviews |
| Jointly embedded pages at each target size, pooled by review-text token count | Test joint context and page size under an explicit text-weighted aggregation policy |

The text-weighted individual baseline helps distinguish weighting effects from the effect of embedding reviews together. It is not algebraically equivalent to page embedding: the model combines text nonlinearly.

Pack complete reviews where practical, using clear separators and treating the token budget as a target rather than cutting blindly through sentences. Split oversized reviews at sentence boundaries, with a documented fallback for oversized sentences, and retain review IDs and source spans. Include every review exactly once per packing, without overlapping pages or repeating text to fill space. Keep the final short page and weight it by its actual review-text token count, excluding prefixes and separators. Record actual page lengths and review counts, since boundary preservation prevents perfectly uniform pages. For games with too little text to fill a page, retain the short input and report them separately.

Repeat each page size with three seeded review orders to measure sensitivity to page membership and order. Initially pack without inferred topic labels so this experiment does not depend on the clustering method being evaluated. Change the prefix in a separate ablation, rather than changing both prefix and page size without controls.

Evaluate two outcomes separately: whether page embeddings retain recognizable discussion themes, and whether their pooled game vectors yield useful, stable game neighbors. Several short comments may provide useful context together, but pages mixing unrelated praise and complaints may blur distinctions. Reduced within-game spread alone is not success; random pages can become similar simply because each approximates the game's overall opinion mixture. Inspect page contents and semantic neighbors before clustering pages, and check game-neighbor stability across packing seeds. A successful game-level aggregation need not be a successful representation for topic discovery. These page sizes and repeat counts are starting experimental settings, not established optimal values.

If individual reviews discuss several unrelated aspects, whole-review hard partitions may be the wrong unit. A subsequent small experiment can extract sentence/clause spans or evidence-backed aspect statements, retain their original review IDs and text offsets, and cluster those. Decide the counting rule explicitly: fractionally allocate each review's unit mass if retaining the current mixture interpretation, or count unique reviews mentioning each aspect and accept that aspect prevalences can sum above 100%. Raw sentence counts would give verbose reviews extra influence.

Keep centering/residual normalization as a labeled ablation, not a default repair. It changes the metric and may amplify weak directions. Merely subtracting a common mean does not change Euclidean pair distances; the renormalization is consequential. If transformed vectors are used for local assignments, compute aggregation centroids from the original vectors to preserve the shared game-comparison space. Do not pool per-game centered residuals as if they were interchangeable game embeddings.

Global topics, graph-community methods, summary centroids, and learned set aggregators remain possible later branches. None is the next prerequisite: changing algorithms cannot by itself recover missing aspect information, and a global vocabulary can still inherit metadata and length effects. First determine whether the existing vectors support reliable, interpretable local groups under the better-matched objective.

The immediate recommendation is therefore to implement and inspect a spherical-k-means backend using the existing evidence viewer, then decide whether it deserves frequency-tempered aggregation. The GTA probe justifies that next step; it does not yet justify a full-catalog rollout.

Scope of this review: inspected source and saved manifests/evidence, ran eight clustering tests, and created the isolated six-game probe. No embedding models were loaded, dependencies installed, production scripts changed, original partitions overwritten, or original outline updated. Review text was read from the historical database at probe time; its exact identity at embedding time remains unverified.
