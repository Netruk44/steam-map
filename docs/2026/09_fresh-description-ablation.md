
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Fresh with/without-description comparison

Analysis date: October 24, 2026. This is the matched comparison requested after the fresh with-description control completed. It supersedes the causal interpretation of the earlier [historical-versus-regenerated comparison](08_no-store-description-comparison.md); those earlier observations remain available as descriptive results.

Follow-up: the [completed review-only comparison](10_review-only-embedding-comparison.md) now adds the third template and a combined evidence viewer. The results below remain the matched description-only comparison.

Open the [main results](../../experiments/2026/review-clustering/outputs/20261024T001105Z-16894afa/experiments/description-ablation/results/index.html), [switchable cluster evidence with per-variant reliability](../../experiments/2026/review-clustering/outputs/20261024T001105Z-16894afa/experiments/description-ablation/cluster-review/index.html), [Satisfactory sensitivity check](../../experiments/2026/review-clustering/outputs/20261024T001105Z-16894afa/experiments/description-ablation/sensitivity/index.html), or [refit/resampling summary](../../experiments/2026/review-clustering/outputs/20261024T001105Z-16894afa/experiments/description-ablation/reliability/index.html). No forms are required. Keep PNG figures beside their corresponding summary HTML.

**Result:** removing the store description changes review neighborhoods and reduces the k=4 length association in many games, but does not consistently improve k=2 length dependence, fixed semantic pair relationships or partition reliability. The Satisfactory k=4 length result is sensitive to removing one review and refitting. The evidence does not establish that the store description is the main cause of length/style clustering, or that the no-description representation is uniformly better.

## Controlled inputs and scope

- Same 12 games, 3,383 review IDs, raw source texts and game metadata snapshots.
- Same recorded `Qwen/Qwen3-Embedding-4B` model revision, tokenizer rules, model-wrapper implementation, software versions, normalization and 4,096-token context.
- Individual-review mode, no paging or order variants. Each arm has 3,384 documents because one Satisfactory review spans two inputs.
- With-description recipe: `eb9ac568beebb3a0f7687c48e3719ccbe68f7d7ff0ade2c0a36127814e213138`.
- Without-description recipe: `6681f404ba0bdcd13740cb606f9d1b3925f476e02e0fef0b3df97b174ebfa17c`.
- The effective template difference is exactly the store-description section and its heading/separator. The title, platforms, genres, categories, publisher, developer and community tags remain in both arms.
- The experiment-runner fingerprint differs because the progress display was added between runs; the input-preparation and template-helper fingerprints are identical. The saved source/input verification found no other input differences apart from the expected long-review boundary shift.

The [verification record](../../experiments/2026/review-clustering/outputs/20261024T001105Z-16894afa/experiments/with-store-description/verification.json) and input/batch/vector checksums establish the matched inputs. Source snapshots, exact filled text and token counts were saved by the generator. Original embeddings and earlier analysis outputs remain unchanged.

Both arms use spherical k-means at k=2/k=4, seeds 0–9, best converged objective, maximum 200 iterations, and the same existing retention gates. Review chunks are averaged and normalized within each review before clustering, so the split review does not receive two votes. Proposals are measured independently of fallbacks; no tempered mixture variants or game-neighborhood ranking experiments were introduced.

## Length and review-neighborhood results

| Measure: median across matched games | With description | Without description | Games |
| --- | ---: | ---: | ---: |
| k=2 adjusted cluster/log-length association | 0.317 | 0.332 | 12 |
| k=4 adjusted cluster/log-length association | 0.447 | 0.383 | 12 |
| k=2 recommended-only association | 0.281 | 0.297 | 12 |
| k=4 recommended-only association | 0.427 | 0.350 | 12 |
| k=2 length-only balanced accuracy | 82.5% | 84.3% | 12 |
| k=4 length-only balanced accuracy | 54.8% | 53.1% | 10 |
| Absolute length–first-PC Spearman correlation | 0.651 | 0.694 | 12 |

Association measures the fraction of **log character-count variance** separated by cluster groups, adjusted for group/sample counts. It is not semantic accuracy or the fraction of embedding variance explained by length. The length-only predictor uses held-out reviews for fitting nearest cluster median length; balanced-accuracy chance is 50% at k=2 and 25% at k=4. The k=4 accuracy row uses the same ten measurable games in both variants; tiny groups are not given fabricated scores.

The no-description association is lower in 8/12 games at k=4, but only 5/12 at k=2. The fresh control therefore weakens the earlier apparent broad reduction seen against historical vectors: at k=2 there is no consistent benefit, and the leading-PC length correlation increases in the median game.

Mean within-game top-10 **review-neighbor** overlap is 61.1%, giving roughly four replacements per ten neighbors in the average game. This is not a game-recommendation metric. Substantial movement does not establish improved subjects or opinions.

| Selected k=4 cases | With-description length association | Without-description association |
| --- | ---: | ---: |
| Counter-Strike: Source | 0.372 | 0.162 |
| Satisfactory, all reviews | 0.431 | 0.141 |
| GlitchSPANKR | 0.477 | 0.288 |
| Loddlenaut | 0.556 | 0.418 |
| No Place Like Home | 0.470 | 0.491 |
| GTA V Enhanced | 0.063 | 0.187 |

Counter-Strike remains worth inspecting: the no-description sample has separate server/surf, general-approval and CS2-comparison evidence with overlapping median review lengths, plus a long general-description group. These are tentative interpretations of selected examples; the with-description control also separates some recognizable server discussion, and long-review style groups remain in both variants. No global semantic pass/fail label was assigned.

## Fixed semantic review pairs

The pre-existing six-pair checklist was reused, rather than selecting new successes after inspecting results. It is provisional and not an annotated accuracy benchmark. The summary includes both directional within-game review ranks and k=2/k=4 coassignment; these measure different properties.

- **GTA migration, short versus long:** both versions coassign the pair at k=2 and k=4. However, the long review is rank 497 of 499 from the short review in both representations. Same-cluster membership therefore conceals a weak nearest-neighbor subject match here. The short review is 67 characters and the longer review 1,784; their relationship remains provisional rather than a gold label.
- **Migration versus missing text chat:** the two complaints remain separated at k=4. At k=2 the description arm groups them together while the no-description arm separates them.
- **Factorio price complaints:** both versions coassign at k=2. At k=4 they coassign only with the description. Their directional neighbor ranks change from 5/77 to 6/53 without the description, so the coassignment change alone is not an unambiguous regression in embedding similarity.
- **GTA upgrade praise versus criticism:** both versions separate at k=4; only the no-description version coassigns at k=2. Whether shared subject or shared opinion should dominate remains an evaluation choice.
- **Verified exact duplicate:** mutual rank 1, cosine 1 and coassignment in both arms.
- **Stardew humorous romance complaints:** both versions coassign at both k values, and the reciprocal ranks remain near 1.

These checks provide no consistent semantic winner. The pair viewer retains full selection descriptions and excerpts so subject agreement and opinion agreement can be judged separately.

## Satisfactory exclusion sensitivity

Review `153423546` has a different context-driven split point under each template. Two checks remove it from both arms:

| Satisfactory length association | With description, k=2 | Without, k=2 | With, k=4 | Without, k=4 |
| --- | ---: | ---: | ---: | ---: |
| Original 100-review fits | 0.071 | 0.118 | 0.431 | 0.141 |
| Exclude it from statistics; keep original assignments | 0.080 | 0.136 | 0.500 | 0.159 |
| Remove it and refit both arms on 99 reviews | 0.142 | 0.172 | 0.164 | 0.342 |

The k=4 direction reverses after refitting. Simply excluding the review from the statistics does not erase the original length-association difference; the reversal accompanies a reorganization of the partitions. Refit-versus-restricted-original ARI is 0.524 with the description and 0.356 without it. Refitting changes optimization and sampled initialization review IDs as well as removing the review, so this is evidence of sensitivity, not proof that the chunk split itself caused the full-sample result.

Within-game neighbor overlap stays about 47% after exclusion, so representation changes extend beyond the split review. Replacing only Satisfactory's panel row with its 99-review refit leaves the overall k=4 median at 0.441 versus 0.383, with no-description association lower in 7/12 games. Thus the broad modest median reduction persists, while the strong individual Satisfactory improvement is not robust.

The subset tool copies only the requested cached review spans into a new extraction, records parent checksums and explicit exclusions, and subsets the generation source snapshots. No inputs were re-embedded and no original caches were edited.

## Optimization and resampling reliability

Because the exclusion result changed direction, both full 12-game representations were additionally checked using three independent best-of-ten refits and five independent 80% review subsamples, matching the earlier reliability protocol. Original proposals were replayed from the frozen chunks first. Statistics below are medians across games of each game's median ARI; they describe membership agreement, not semantic quality.

| Reliability summary | With description | Without description |
| --- | ---: | ---: |
| k=2 independent-refit median ARI | 0.938 | 0.938 |
| k=2 80% subsample median ARI | 0.845 | 0.894 |
| k=4 independent-refit median ARI | 0.752 | 0.561 |
| k=4 80% subsample median ARI | 0.666 | 0.547 |

Satisfactory's full-data k=4 refits have median ARI 0.766 with the description and 0.279 without; subsample medians are 0.356 and 0.535 respectively. The two perturbations need not favor the same arm. Counter-Strike is comparatively stable in both representations. Per-cluster recovery and absent groups remain available in the evidence viewer; global ARI alone can hide unstable small groups.

## Implication and verification

The store description contributes to the geometry, but this controlled pair does not support treating it as the sole explanation for length-driven clusters. Other metadata remains, length/style continues to predict memberships strongly, and whole-review hard clustering is itself sensitive in some games. The user's review-content-only experiment is the next relevant comparison; no results from that pending run are included here.

The tools now automatically distinguish matched recorded generation from unknown historical provenance, optionally require matching model/source/preparation settings, expose fixed semantic pair ranks, create explicit cache subsets, and attach separate reliability outputs to each embedding variant. All **90 analysis tests passed** with warnings treated as errors. Tests cover matching/source drift, source-span exclusions, native-cache compatibility, provenance, clustering/evidence exports and independent per-variant stability. The comparison figure was visually inspected; the browser was not used for visual QA. Existing artifacts and dataset embeddings were preserved.
