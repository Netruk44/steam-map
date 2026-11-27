
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Review-only embedding comparison

Analysis date: October 24, 2026. This adds the completed review-only arm to the [fresh description comparison](09_fresh-description-ablation.md).

Follow-up: the [completed 512-token page experiment](11_review-pages-512-comparison.md) now compares three seeded packings with the equal-review and token-weighted individual controls. The results below remain the individual-review template comparison.

Open the [three-way HTML overview](../../experiments/2026/review-clustering/outputs/20261024T001105Z-16894afa/experiments/review-only/index.html) or [switchable cluster evidence](../../experiments/2026/review-clustering/outputs/20261024T001105Z-16894afa/experiments/review-only/cluster-review/index.html). The viewer starts on **Review only**, includes all three templates, and shows independent reliability for each variant. No forms are required.

**Finding:** removing all game metadata changes review neighborhoods substantially, produces more balanced four-cluster proposals, and reduces length-only prediction in the median game. This is a partial improvement: length/style remains prominent, fixed semantic checks do not give a consistent winner, and four-cluster partitions remain unstable in some games. These analyses measure within-game reviews, not downstream game recommendation quality.

## Verified generation

The completed recipe is `40bb9355ce83b714139b226dedef14f70f30517677275c9d8dcb1735134495b5`. Its database-recorded template is exactly:

```text

Game Review:

{content}
```

It inserts no title, platforms, genres, categories, publisher, developer, community tags or store description. The constant review heading remains. No document instruction is applied by the model wrapper. A review can itself name its game; the experiment removes interpolated context, not words from the review.

The importer verified every saved input against its recorded template and raw source span, complete/nonoverlapping review coverage, recipe/batch/input identities, exact frozen membership, dimensions, finite vectors and embedding checksums. Current database evidence text matches the generation snapshots. The new analysis preserves the earlier caches and database embeddings; the database was opened read-only.

- Same **12 games and 3,383 review IDs** as both fresh controls.
- Same raw review texts, game-field snapshots and review ordering.
- Same `Qwen/Qwen3-Embedding-4B`, resolved revision `5cf2132abc99cad020ac570b19d031efec650f2b`, tokenizer, software versions, model wrapper, 2,560 dimensions, last-token pooling/L2 normalization and 4,096-token context.
- Same individual-review preparation, no paging and no order seed. The full-context/review-only runner fingerprints also match. The older no-description arm retains its documented progress-display fingerprint difference; input-preparation and template-helper fingerprints match across all three.
- All 12 batches are complete. There are **3,384 documents**, because Satisfactory review `153423546` is still split into two inputs. Its first source span ends at character 2,091 in review-only, versus 2,001 with full context and 2,024 with metadata without the description. Review-only input token counts are 4,096 and 665; its constant prefix is four tokens.

The [verification JSON](../../experiments/2026/review-clustering/outputs/20261024T001105Z-16894afa/experiments/review-only/verification.json) records the saved template/model, counts and split spans. The paired comparisons require matching recorded model, source snapshots and preparation settings; they do not infer the template from the current mutable template file.

All three arms use spherical k-means, k=2/k=4, seeds 0–9, best converged objective and maximum 200 iterations. Existing retention gates remain unchanged. Split chunks are averaged and normalized within each review before clustering, so the split review has one vote. Only alpha=1 controls are included; no mixture-weighting or catalog-wide ranking experiment was added.

## Length effects

Each row uses exactly the same games across all three arms. Values are medians across games, not pooled review-weighted estimates.

| Diagnostic | Full context | Metadata without description | Review only | Games |
| --- | ---: | ---: | ---: | ---: |
| k=2 adjusted cluster/log-length association | 0.317 | 0.332 | 0.295 | 12 |
| k=4 adjusted cluster/log-length association | 0.447 | 0.383 | 0.347 | 12 |
| k=2 recommended-only association | 0.281 | 0.297 | 0.288 | 12 |
| k=4 recommended-only association | 0.427 | 0.350 | 0.335 | 12 |
| k=2 length-only balanced accuracy | 82.5% | 84.3% | 77.9% | 12 |
| k=4 length-only balanced accuracy | 54.8% | 53.1% | 45.4% | 10 |
| Absolute length–first-PC correlation | 0.651 | 0.694 | 0.704 | 12 |

Association measures the fraction of log character-count variance separated by cluster groups, adjusted for sample/group counts. It does not measure embedding variance or semantic accuracy. As in the earlier audits, character counts exclude leading/trailing whitespace. Length-only prediction uses three held-out folds with nearest training-cluster median log length; balanced-accuracy chance is 50% at k=2 and 25% at k=4. The k=4 prediction row excludes Stardew Valley and Satisfactory because the no-description arm has groups smaller than three. Pairwise reports may show different medians when more games are jointly measurable; the overview consistently uses the three-way intersection.

At k=4, review-only association is lower in **9/12 games versus full context**, but only **6/12 versus metadata without description**. Its length-only predictor is lower in 10/12 games against full context and 8/10 measurable games against metadata. The high first-PC correlation and recommended-only association show that length-related structure persists after context removal.

Examples differ considerably:

| k=4 adjusted length association | Full context | Metadata without description | Review only |
| --- | ---: | ---: | ---: |
| Counter-Strike: Source | 0.372 | 0.162 | 0.262 |
| Factorio | 0.355 | 0.379 | 0.302 |
| Satisfactory | 0.431 | 0.141 | 0.261 |
| Loddlenaut | 0.556 | 0.418 | 0.343 |
| GlitchSPANKR | 0.477 | 0.288 | 0.515 |
| GTA V Enhanced | 0.063 | 0.187 | 0.237 |

The variants do not have a consistent ordering. GTA in particular is a counterexample to a universal reduction in length dependence.

## Neighborhoods, balance and evidence

Mean within-game top-10 **review-neighbor** overlap is **34.4%** against full context and **39.9%** against metadata without description. This indicates much larger movement than the description-only change. It is not a game-neighborhood comparison or evidence that replacements are better.

The median across games of each game's median pairwise review cosine drops from 0.934 with full context and 0.902 with metadata to 0.558 review-only. Removing shared context reduces common direction; the change in absolute cosine scale does not itself indicate semantic improvement.

The median largest proposed k=4 group occupies 52.0%, 44.8% and 36.1% of its game respectively. All 12 review-only k=4 proposals pass the unchanged gates, versus 12 full-context and 10 metadata proposals. No review-only proposal has a group below three members. Spherical k-means does not impose equal sizes; balanced counts and passing these heuristics are not semantic quality measures.

Selected central and random evidence gives useful topics to inspect:

- **Counter-Strike: Source:** server/bot complaints (99 reviews, median 150 characters), generic approval (193, median 92), CS2 comparisons (220, median 142), and longer broad descriptions (88, median 424). The first three groups overlap substantially in length; the fourth remains a recognizable style group.
- **Factorio:** addiction/time-loss jokes (223, median 116), “factory must grow” reviews (116, median 180), longer broad praise (126, median 543), and expansion/mod discussion (135, median 313). Topics and writing style still overlap.
- **GTA V Enhanced:** migration complaints and removed-text-chat/technical complaints are recognizable in the selected examples, alongside broad long reviews and shorter upgrade/bug reactions. Proposed counts are 81/124/131/164 and median lengths 662/157/375/410. This does not remove GTA's increased length association or unstable independent fits.

These are tentative descriptions of the selected evidence, not exhaustive or validated cluster labels. Boundary/low-margin examples and per-cluster recovery remain visible in the viewer. Repeated boilerplate or shared catchphrases can also produce apparently coherent groups.

## Fixed semantic checks

The same six-pair checklist was reused. It remains provisional; subject agreement and opinion agreement are different objectives.

- **Factorio short/long price complaints:** together at k=2/k=4 review-only. Their directional within-game ranks are 20/6, compared with 5/77 in full context and 6/53 with metadata. One direction improves and the other worsens; the metadata k=4 split is absent.
- **GTA short/long migration:** rank 473/265 of 499 review-only, versus 497/55 with full context and 497/78 with metadata. The pair remains together at k=4 but separates at k=2. Coassignment still conceals a poor nearest-neighbor match.
- **GTA migration versus missing chat:** k=4 separates the pair in all variants; review-only also separates at k=2. Directional ranks are 408/499 review-only.
- **GTA upgrade praise versus criticism:** review-only separates at both cuts. One rank improves to 82 while the reverse falls to 205, versus 94/33 in full context.
- **Exact duplicate:** cosine 1, mutual rank 1 and coassignment in every arm.
- **Stardew humorous romance complaints:** mutual rank 1 and coassignment at both cuts review-only, also near rank 1 in the controls.

The literal short-positive/negative-phrase audit has only two eligible cross-opinion pairs, both in No Place Like Home. All arms coassign them at k=2 and separate them at k=4. That narrow subset does not demonstrate an improvement in the original “bad game” versus “loved it” concern. A broader frozen set of subject/opinion examples is still needed.

## Reliability and split-review sensitivity

Original proposals were replayed before **three independent best-of-ten refits** and **five independent 80% review subsamples**, using the same protocol as the controls. Each entry below is the median across games of the within-game median ARI. Membership agreement is not semantic accuracy.

| Reliability | Full context | Metadata without description | Review only |
| --- | ---: | ---: | ---: |
| k=2 independent-refit ARI | 0.938 | 0.938 | 0.973 |
| k=2 subsample ARI | 0.845 | 0.894 | 0.947 |
| k=4 independent-refit ARI | 0.752 | 0.561 | 0.624 |
| k=4 subsample ARI | 0.666 | 0.547 | 0.590 |

Review-only k=2 is comparatively stable. Its k=4 median improves over metadata-only but remains below full context. GTA k=4 is a caution case: independent-refit median ARI is 0.443 and subsample median is 0.481. Factorio is comparatively stable (0.928 refit, 0.779 subsample). The viewer shows recovery separately for each embedding variant and cluster.

The same split Satisfactory review was excluded from each cached extraction; no other embeddings changed. On 99 reviews, review-only k=4 length association is **0.289 with original assignments** and **0.257 after refitting**, versus **0.261** on the original 100-review fit. Its refit-versus-restricted-original ARI is 0.440, so a similar scalar length statistic does not imply stable memberships. Full-context and metadata-only refitted associations are 0.164 and 0.342 respectively, retaining the previous ordering reversal. Refitting changes both the sample and initialization/optimization; it does not isolate the split boundary's causal effect.

Replacing Satisfactory's row with its 99-review refit leaves the panel k=4 median ordering at 0.441/0.383/0.347. Detailed [full-context sensitivity](../../experiments/2026/review-clustering/outputs/20261024T001105Z-16894afa/experiments/review-only/sensitivity/vs-full-context/index.html) and [metadata sensitivity](../../experiments/2026/review-clustering/outputs/20261024T001105Z-16894afa/experiments/review-only/sensitivity/vs-metadata/index.html) reports are available.

## Implication and verification

Shared metadata contributes strongly to embedding geometry and some length effects, but it is not a complete explanation for style-driven clustering. Review-only is a useful candidate for a paging experiment, rather than an established replacement based on semantic accuracy. A next controlled comparison could use a 512- or 1,024-token target with the same review-only template and frozen source reviews. Pages need page-aware weighting and evidence; they cannot be presented as independent original reviews. No new inference, paging generation or full-catalog processing was performed here.

The comparison viewer now verifies provenance for all variants in a three-way comparison, instead of showing the old historical-provenance warning merely because there are more than two inputs. A regression test covers the three-way case. All **91 analysis tests passed** with warnings treated as errors. The generated three-way viewer passed the DOM control harness; the overview figure was visually inspected. Local links and recorded checksums were checked. No browser visual QA is claimed.

The overview's `summarize_comparison.py` reproduces the summary, verification record and scientific figure from the saved artifacts. Its [manifest](../../experiments/2026/review-clustering/outputs/20261024T001105Z-16894afa/experiments/review-only/overview-manifest.json) records input/output hashes and the generator hash; original caches and prior reports remain available.
