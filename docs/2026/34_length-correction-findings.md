
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Length correction: removable association, mixed semantic results

[Open the experiment report](../../experiments/2026/length-correction/outputs/length-v1/report/index.html) · [Implementation and reproduction](../../experiments/2026/length-correction/README.md) · [Results JSON](../../experiments/2026/length-correction/outputs/length-v1/analysis/results.json).

The user's proposed length-direction experiment is implemented on the existing **20,500 reviews / 54,661 snippets across 63 games**. No model inference, new embeddings, source filtering or database writes were required. Whole reviews and non-thinking snippets are evaluated separately. The original vectors remain intact.

**A small targeted correction substantially reduces held-out length predictability, but does not consistently fix the unwanted game relationships.** Normalization and probe strength matter enough that a simple “length removed” conclusion would be misleading.

## A shared correction, tested beyond its fitting data

The fixed split uses 21 games to fit corrections, another 21 to train length probes and 21 to evaluate them. The evaluation group includes all twelve anchors and related controls. No review or sibling snippet crosses game groups. Repeated identical text can occur across games, so a separately reported novel-text subset excludes any rendered input seen by either fitting stage.

Fits and scores balance games and source reviews; snippets divide their review's fitting mass by content-token fraction. Long reviews do not become many independent equal-weight observations. All 63-game game-profile comparisons preserve original source membership and equal-review pooling. Each representation uses a single shared transformation; independently centered per-game vectors are never pooled into a common map.

Methods are raw vectors, random rank-one/rank-three removal, half/full length-covariance projection, length regression, scalar-log-length LEACE and four-bin LEACE. Projection/regression estimate shared within-game trends. LEACE fits pooled weighted covariance. The latter difference is explicit; theoretical training guarantees do not extend automatically to new games or normalized outputs. The LEACE formulation follows the [paper](https://arxiv.org/abs/2306.03819) and [authors' implementation](https://github.com/EleutherAI/concept-erasure), with recorded numerical cutoffs, no shrinkage and no trace-constraining mixtures.

## Targeted removal works, but only partially on final vectors

The primary ridge probe is retrained on the separate probe games for every correction. Its fixed covariance penalty is 0.001. The target is `log(1 + content tokens)`.

| Method | Whole-review held-out R² | Snippet held-out R² |
| --- | ---: | ---: |
| Original normalized vectors | 0.867 | 0.764 |
| Random rank-one removal | 0.867 | 0.764 |
| Half length projection | 0.848 | 0.737 |
| Full length projection | 0.531 | 0.477 |
| Length regression | 0.476 | 0.413 |
| Scalar LEACE | 0.471 | 0.413 |
| Four-bin LEACE | 0.464 | 0.396 |

The random controls leave length predictability essentially unchanged, while the targeted transforms reduce it. Four-bin LEACE changes individual vectors only modestly: mean original/corrected cosine is **0.988 for whole reviews and 0.994 for snippets**. That shows a small geometric edit can meaningfully affect length prediction; it does not identify a pure causal length feature.

Results also generalize to previously unseen rendered inputs: primary four-bin LEACE R² is **0.437 for whole reviews and 0.364 for snippets**, versus raw **0.858 and 0.746**. There are 7,314 novel whole-review evaluation occurrences and 21,432 novel snippet occurrences.

These R² values describe how well a predictor estimates **log text length**. They are not percentages of embedding variation explained by length, or semantic-quality scores. Half suppression is invertible before normalization: its small primary-probe reduction should be read as geometric reweighting and regularization sensitivity, not irreversible information erasure.

## Normalization brings substantial signal back

| Method | Whole R² before → after normalization | Snippet R² before → after normalization |
| --- | ---: | ---: |
| Full projection | 0.196 → 0.531 | 0.159 → 0.477 |
| Length regression | 0.192 → 0.476 | 0.158 → 0.413 |
| Scalar LEACE | 0.192 → 0.471 | 0.161 → 0.413 |
| Four-bin LEACE | 0.212 → 0.464 | 0.158 → 0.396 |

The low pre-normalization scores are not zero because correction fit, probe training and evaluation use different games. Exact fitted-sample covariance closure is audited separately. After normalization the formerly fixed mean component and other coordinates can again reveal length-related structure. A numerical test demonstrates this on a simple unit-vector example with equal pre-normalization group means. Cosine comparison itself normalizes vectors; omitting an explicit normalization call would not avoid this issue for cosine retrieval.

Probe regularization is equally consequential. With the predeclared weaker penalty **0.00001**, final-vector R² is:

| Method | Whole reviews | Snippets |
| --- | ---: | ---: |
| Original | 0.928 | 0.878 |
| Full projection | 0.852 | 0.838 |
| Length regression | 0.573 | 0.625 |
| Scalar LEACE | 0.524 | 0.595 |
| Four-bin LEACE | 0.515 | 0.573 |

A full orthogonal projection therefore removes one identified direction but leaves a large amount of recoverable length information. Regression/LEACE do better under this stronger probe, while still leaving substantial signal. The report includes all three predeclared penalties without choosing a favorable evaluation setting.

The finite nonlinear RBF random-feature probe also falls: **0.753 → 0.306** for whole reviews and **0.637 → 0.247** for snippets under four-bin LEACE. This corroborates reduced predictability for that detector; it does not rule out other nonlinear recoveries. It is not a stronger universal detector than the full-dimensional linear probe.

## Semantic effects remain mixed

All pair examples have both games in the held-out evaluation group. These ranks use the original 63-game candidate set, which also contains calibration/probe games; the report separately gives neighborhoods restricted to the 21 evaluation games.

For corrected section profiles:

- **Dungeon Brewmaster remains fourth for NPLH**, under every full targeted method. Worse, **NPLH rises from fifth to second for Dungeon Brewmaster**. Length removal does not resolve this relationship.
- **Satisfactory moves from third to fourth/fifth for Stardew**, depending on method. Stardew moves from fifth to seventh for Satisfactory. This weakens one questionable relationship, but does not eliminate it.
- **NPLH moves from fourteenth to seventeenth for DSP** with full projection/scalar or binned LEACE; regression moves it to fifteenth.
- **CS2 remains third/fourth for GTA V Enhanced**. Shared online-play/cheating review content is still present.
- **Fresh Start remains first for NPLH**, and **Factorio remains first for Satisfactory**, under every targeted arm. Reciprocal Factorio/Satisfactory first places are preserved.
- **Sun Haven moves from first to second for Stardew**, so the correction is not an unambiguous improvement even among related-game controls.

Four-bin LEACE keeps roughly **86.3% of whole-review top-five neighbors and 87.9% of section-profile neighbors** from the raw bank. Bootstrap agreement remains near the original 88%, with no large stability gain. Source resampling holds fitted corrections fixed and therefore does not measure correction-fit uncertainty.

## Passage checks are informative but too small to choose a winner

Seven source pairs were fixed from the earlier investigation. Queries and all sibling snippets stay out of their own retrieval results; each hit is a distinct source review, and candidates come only from evaluation games. Pair cosines compare the same selected passages under every method.

- The **watering-plants** counterpart stays first globally under every method.
- The **motion-sickness** counterpart stays second globally and first within its target game.
- The **farming/adventuring** counterpart moves from sixth globally to fifth with regression/LEACE, remaining first within Sun Haven.
- The **factory/logistics** counterpart moves from tenth globally to third under binned LEACE, but twelfth under simple full projection; it remains first within Factorio. There is useful passage-level variation here, without a general quality result.
- The previously suspicious **Factorio addiction / NPLH motion-sickness** pair does not separate: its cosine rises from **0.5096 to 0.5363** with four-bin LEACE. It is already far down the expanded retrieval bank: raw source-review rank 6,692 globally and 276 within NPLH. It is not a dominant nearest passage in this larger experiment.
- Two literal **periods** remain identical vectors with cosine one under every correction, as they must under the same deterministic transform. Removing length cannot supply game-specific meaning to identical inputs.

The weak-pair source IDs were fixed throughout. An initial selector accidentally used topic names from the prior discussion as literal search strings. The final selector uses the actual frozen phrases “factory building crack” and “gave me motion sickness”; that repair did not change the fit or game results. Preliminary diagnostic outputs were retained separately.

## Consequence

The experiment validates the proposed mathematical mechanism: length-associated directions can be estimated and suppressed without another embedding run. It also limits the hypothesis: the unwanted geometry is not repaired by these length corrections alone. Length, generic language, specificity, formatting and review subject matter remain entangled; the result does not establish which is the primary cause.

**Keep the raw vectors as the baseline.** Regression and LEACE are useful diagnostic candidates, not adopted production replacements. Before pursuing more aggressive removal, distinguish the normalization/common-mean effect from length association and retain the same passage/game controls. A correction that lowers a length probe score while strengthening NPLH/Dungeon Brewmaster has not met the semantic objective.

## Numerical checks and artifacts

All six tests pass, including weighted source mass, LEACE mean preservation/covariance closure/idempotence, partial projection, final normalization leakage and probe generalization. The real-data audit checks source/model-input hashes and disjoint groups, all 208 representation/method/source-draw profile panels and rankings, original-baseline equality, the fitted erasure identities, selected held-out linear-probe grids before/after normalization and passage ranks/ownership. Nonlinear probes are not independently refitted by the audit; their weighted ridge equation residuals are checked during fitting.

The local Cholesky implementation rejected an independently verified positive-definite covariance, even after positive regularization. The final run uses an eigenbasis ridge solve and checks every normal-equation residual to relative tolerance `1e-7`. No dependencies were changed. This numerical repair is separate from the representation intervention.

The report requires no annotation forms and opens offline. `analysis/profiles.npz` stores every matched source-draw game profile; compact fitted factors are in `fits/`. Source vectors are never overwritten. See [the README](../../experiments/2026/length-correction/README.md) for reproduction commands and exact scope.
