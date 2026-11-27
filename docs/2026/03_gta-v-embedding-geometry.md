
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# GTA V review embedding geometry

Investigation date: October 23, 2026. This examines the frozen review cohort and local-cluster experiment, without generating new embeddings or changing the saved partitions.

**Finding:** GTA V Enhanced has a strong shared embedding direction, but its review vectors have substantial remaining variation. It is less concentrated than the five comparison games on the measures checked here. The evidence does not support blaming the 497/3 split on numerical collapse or an exceptionally tight GTA cloud alone. Length-associated geometry and the clustering objective need further investigation. Remaining variance does not by itself establish useful semantic topics or cleanly separated groups.

The [exported analysis](../../experiments/2026/review-clustering/outputs/20261024T001105Z-16894afa/clusters/local-mixtures/geometry/gta-v/index.html) includes figures, metrics, per-review measurements and a manifest. The reproducible command is documented in the experiment README.

## Inputs and scope

- All 500 frozen GTA V Enhanced reviews, app ID `3240220`, with 2,560-dimensional cached review vectors.
- Five familiar comparison games: Counter-Strike: Source, Stardew Valley, Factorio, Satisfactory and Dyson Sphere Program.
- Full-sample diagnostics plus a seeded sample of 100 reviews from each game for matched-size comparisons, seed 42.
- Review text and whole-review recommendation labels read from the historical embedded database. Text at embedding time and the exact embedding input recipe are unverified. The model identifier is user-declared `Qwen/Qwen3-Embedding-4B`.
- Calculations use float64 after unit-normalizing the saved float32 review vectors. Reported distances precede any map projection.

## The vectors are concentrated, but distinguishable

For GTA V:

| Diagnostic | Value |
| --- | ---: |
| Median within-game pairwise cosine | 0.852 |
| 5th–95th percentile pairwise cosine | 0.750–0.924 |
| Median nearest-review cosine | 0.939 |
| Median tenth-nearest-review cosine | 0.918 |
| Distinct cached vectors | 498 of 500 |
| Pairwise cosines above 0.999 | 2 of 124,750 |
| Squared norm of the mean unit review vector | 0.846 |
| Centered covariance participation ratio | 39.3 |
| Centered PCs explaining 50% / 90% of residual variance | 16 / 145 |

The mean direction accounts for about 84.6% of average squared vector magnitude; the remaining 15.4% still contains a broad variance spectrum. The participation ratio `(sum eigenvalues)^2 / sum(eigenvalues^2)` measures effective dimension, not the number of topics. With 500 samples the maximum centered rank is 499, regardless of the 2,560-dimensional embedding width.

The first two centered PCs explain only about 16.1% of residual variance. Their scatter plot can reveal length trends and outliers, but cannot validate or rule out semantic clusters.

GTA-to-other-game review pairs have median cosine 0.548 in a balanced reference set of 100 reviews per comparison game, versus 0.852 within GTA. This indicates a substantial same-game component in these examples. It does not identify whether that component originates from shared metadata, shared review subjects, or general properties of the embedding model.

## GTA is not the most concentrated example

| Game | Full sample | Full-sample median pairwise cosine | Centered effective dimension, matched n=100 | Length / centroid-distance Spearman rho |
| --- | ---: | ---: | ---: | ---: |
| GTA V Enhanced | 500 | 0.852 | 33.3 | 0.660 |
| Counter-Strike: Source | 600 | 0.930 | 18.2 | 0.677 |
| Stardew Valley | 100 | 0.969 | 18.8 | 0.654 |
| Factorio | 600 | 0.947 | 22.4 | 0.662 |
| Satisfactory | 100 | 0.956 | 21.1 | 0.677 |
| Dyson Sphere Program | 593 | 0.920 | 26.4 | 0.721 |

The matched-sample pairwise-cosine plot preserves this ordering: GTA has the lowest similarity and highest centered effective dimension among these six examples. These are selected anchors, not a random catalog sample. Their review length, sentiment and subject distributions are not controlled beyond matching sample counts.

## Length matters, but does not explain the three-review group by itself

For GTA, review length versus cosine distance from the game centroid has Spearman rho 0.660. The association remains within recommendation strata: 0.706 for the 176 recommended reviews and 0.620 for the 324 non-recommended reviews. This is an association, not proof of length causality.

The three-review group has mean within-group cosine 0.770 and mean cosine to the 497-review group of 0.654. Within the 497-review group the mean pairwise cosine is 0.848. The small group is therefore geometrically distinct in the original metric, though that alone does not make the overall partition useful.

Its three members also remain unusually far from the game center compared with ten similarly long, non-recommended reviews outside that group:

| Review ID | Characters | Cosine to game centroid | Median cosine of length-matched, non-recommended references |
| --- | ---: | ---: | ---: |
| 189354566 | 749 | 0.750 | 0.919 |
| 189414007 | 1,784 | 0.699 | 0.871 |
| 191228998 | 2,051 | 0.685 | 0.869 |

Matching uses the ten nearest log-character lengths with the same whole-review recommendation label. This small descriptive comparison does not isolate causal factors. The reviews share account enforcement, migration restrictions and support complaints; their separation cannot be attributed solely to being long or negative from these checks.

## Dependence on the common-direction geometry

As a diagnostic, subtracting the game's mean vector and then normalizing each residual changes the original 497/3 partition's silhouette from 0.557 to 0.014. Mean top-10 review-neighbor retention is about 60.1% after this transformation.

This transformation deliberately changes cosine geometry and can amplify weak residual directions. It is not an established improvement or a recommended production change. The result shows that the original split depends strongly on the uncentered geometry; it does not prove that centering discovers better topics or that the prefix is responsible.

For context, 100 random partitions with the same 497/3 sizes have median silhouette 0.014 and a 5th–95th percentile range of −0.163 to 0.202. This is a descriptive reference, not a significance test: the real partition was selected using the same distances being scored.

## Implications

1. There is no evidence of embedding collapse that would justify abandoning the stored vectors or re-embedding the catalog.
2. A strong game-level component and a broad length-associated gradient coexist with within-game variation. That variation may be continuous, semantic, stylistic or otherwise confounded; distinct topics are not established by the spectrum.
3. Compare a centroid-based cosine clustering objective with average linkage on these same frozen inputs before drawing conclusions from another game-neighbor comparison. Keep raw proposals visible.
4. A small same-model input ablation—full prefix, minimal context, review text only—is needed before attributing the common direction or length gradient specifically to repeated metadata. This analysis did not perform that ablation.

The analysis uses an isolated numerical-analysis venv. The source database, embeddings, cohort, clustering assignments and existing neighbor reports remain intact. Dependencies were installed only into that venv with user authorization.
