
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# No-store-description experiment: verification and matched-panel comparison

Analysis date: October 24, 2026. Follows the [cluster-length audit](07_cluster-length-audit.md). The user completed a fresh embedding experiment without the store description and requested verification plus analysis-tool support.

Open the [comparison summary](../../experiments/2026/review-clustering/outputs/20261024T001105Z-16894afa/experiments/no-store-description/embedding-comparison/index.html) or the [switchable cluster evidence viewer](../../experiments/2026/review-clustering/outputs/20261024T001105Z-16894afa/experiments/no-store-description/cluster-comparison/index.html). Both use exactly the original 12-game panel and its 3,383 frozen review IDs. The viewer initially selects the new variant and exposes k=2/k=4 proposals, retained/fallback groups, central/random/boundary examples, length/recommendation diagnostics and the original provisional review-pair checks. No forms are required.

**Finding:** these embeddings are notably different from the historical vectors. Within-game nearest-review neighborhoods and cluster memberships change substantially. Length association generally weakens, but remains strong in several games, and increases in others. This does not establish improved semantic clustering or isolate the store description as the sole cause.

## What was actually generated

The database has one completed experiment recipe:

- Recipe ID: `6681f404ba0bdcd13740cb606f9d1b3925f476e02e0fef0b3df97b174ebfa17c`.
- Template ID: `235a7f9851dc4965a2f76bd005b9b3670df89f3cabc306d15a2efac7bb308496`.
- Model: `Qwen/Qwen3-Embedding-4B`, resolved revision `5cf2132abc99cad020ac570b19d031efec650f2b`.
- Context: 4,096 full-input tokens. Unit-normalized last-token pooling, no document instruction. Saved software metadata includes Transformers 4.57.6 and Torch 2.8.0.
- Mode: `individual_review_control`; target review-page tokens `null`; order seed `null`.
- Coverage: 12 complete batches; 3,383 reviews; 3,384 embedding documents, each 2,560-dimensional.

The template was verified from its **saved database record**, not inferred from the current file on disk. It retains title, platforms, genres, categories, publisher, developer and community tags. The short store description and its section heading are absent. These are still metadata-prefixed review embeddings, not review-text-only inputs.

There is no review grouping: every document contains exactly one source-review span. One Satisfactory review (`153423546`) was split into two documents because of the context limit:

| Source characters | Full-input tokens |
| --- | ---: |
| 0–2,024 | 4,095 |
| 2,024–2,429 | 922 |

Offsets are half-open Unicode character offsets. The spans cover the original review exactly once, without overlap or omitted characters. The adapter saves both chunks under the same review ID. Existing pooling then averages those chunk vectors and normalizes the review before clustering, so the review gets one vote rather than two.

## Verification and tooling

`import_experiment.py` exports completed individual-review batches into the existing extraction-cache format. It verifies template and recipe identities, batch/input hashes, vector-blob checksums, dimensions/finite values, exact frozen review membership, contiguous source coverage, rendered text against the saved template, and one source review per document. It rejects grouped-page recipes rather than pretending pages are independent reviews. Multiple completed source versions require explicit batch selection.

The exported snapshot preserves the original groups and review IDs, creates new embedding hashes, and retains full generation-source snapshots. Current analysis evidence text was verified against all saved generation review texts. The database is opened read-only; original embeddings and earlier outputs remain unchanged. Historical embedding-time text/model/prompt consistency remains unverified.

Native cache outputs work with the existing pooling, spherical clustering, length auditing, geometry and evidence tools. The cluster evidence combiner now has an explicit `--embedding-variants` mode: differing embedding hashes are permitted only with identical game/review membership, groups and clustering settings. The default objective-comparison mode still requires the original exact cohort, including embedding identity. Variant labels are separate from generated child-directory names.

`compare_embedding_variants.py` compares matched review vectors, exact within-game top-10 review neighborhoods, label-invariant partition agreement, length diagnostics and embedding-PC length correlation. It supports configurable display labels and produces a standalone HTML summary, scientific PNG, metrics JSON and a provenance manifest. Length-only predictor summaries use only games measurable in **both** variants.

## Matched-panel results

All clustering settings match: spherical k-means, k=2 and k=4, seeds 0–9, highest converged objective, 200-iteration limit, minimum 50 reviews, minimum three reviews per cluster and silhouette gate 0.05. Proposals are compared before fallback. Only alpha=1 controls were produced; no new frequency tempering or game-neighborhood evaluation was performed.

| Measure, median across matched games | Historical | No store description | Matched games |
| --- | ---: | ---: | ---: |
| k=2 adjusted cluster/log-length association | 0.373 | 0.332 | 12 |
| k=4 adjusted cluster/log-length association | 0.458 | 0.383 | 12 |
| k=2 recommended-only length association | 0.374 | 0.297 | 12 |
| k=4 recommended-only length association | 0.453 | 0.350 | 12 |
| k=2 length-only balanced accuracy | 85.1% | 84.3% | 12 |
| k=4 length-only balanced accuracy | 54.9% | 53.1% | 10 |
| Absolute length–first-PC Spearman correlation | 0.768 | 0.694 | 12 |

The adjusted length-association measure describes variance in log character count separated by the clusters, not embedding variance or semantic accuracy. Chance balanced accuracy is 50% at k=2 and 25% at k=4. Small groups can make the length-only cross-validation unavailable; those cases are not assigned fabricated scores. The k=4 accuracy comparison therefore uses ten matched games, not two differently filtered medians.

The k=4 length association is lower in **9/12 games**; at k=2 it is lower in 8/12. This supports a partial reduction in the length/style signal, not its elimination. The k=2 length-only predictor remains highly informative.

Within-game top-10 review-neighbor overlap averages **58.1% when games receive equal weight** (56.4% when reviews receive equal weight). Thus approximately four of ten nearest-review neighbors change in the average game. This is a comparison of review neighborhoods **inside each game**, not a game-recommendation metric. The median k=4 adjusted Rand agreement between historical and new proposals is 0.350, so the changes are not merely cluster-label permutations.

Median pairwise review cosine decreases in every panel game, consistent with a weaker common component. Reduced cosine concentration alone does not establish useful subject structure. Direct cosines between historical and new review vectors are descriptive because the historical model revision/input recipe is not verified.

## Selected cases

| Game | Historical k=4 length association | New k=4 length association | Mean top-10 review-neighbor overlap |
| --- | ---: | ---: | ---: |
| Counter-Strike: Source | 0.469 | 0.162 | 52.2% |
| Satisfactory | 0.448 | 0.141 | 46.2% |
| GlitchSPANKR | 0.552 | 0.288 | 49.3% |
| Stardew Valley | 0.572 | 0.441 | 57.6% |
| No Place Like Home | 0.527 | 0.491 | 60.0% |
| GTA V Enhanced | 0.061 | 0.187 | 68.5% |

Counter-Strike: Source is a promising inspection case. New sampled evidence separates discussion of servers/surf, general approval/nostalgia, and comparisons with CS2, while their cluster median lengths overlap at 134, 117 and 190 characters. A fourth group still contains long general descriptions, with median length 965 characters. These are tentative readings of selected central/random examples, not validated topic labels for every member.

No Place Like Home still has a conspicuously long-review group (median 1,797 characters) and a short-review group (134). GlitchSPANKR's length association weakens, but it still has a 16-review group with median length 1,071 characters alongside shorter groups. GTA V's length association increases; some broader complaint/upgrade groups reorganize even though several recognizable subjects persist.

The provisional pair checks are mixed. GTA's short/long migration complaints still coassign, and migration versus missing-chat complaints remain separated at k=4. Factorio's short/long price complaints, which coassigned at historical k=4, now split at k=4; at k=2 the direction reverses. These few non-gold checks are useful inspection aids, not accuracy estimates.

All 12 games retain k=2 subdivisions. At k=4, ten retain subdivisions; Stardew Valley and Satisfactory each have a two-review proposed group and fall back under the unchanged size gate. Alpha=1 reconstruction errors are zero. The evidence viewer preserves rejected proposals so fallback does not hide those groups.

## Limits and next decision

The experiment establishes that these regenerated inputs produce different representations on the same review IDs, with reduced length association in many cases. It does not establish that the new clusters are uniformly more meaningful. Remaining metadata and style/specificity differences can still organize the embeddings.

To attribute changes specifically to the store description, regenerate a with-description control using the same recorded model revision, tokenizer, context, preparation implementation, source texts and other metadata. Comparing only with unverified historical embeddings confounds those factors. No new model inference, paging experiment or catalog expansion was performed during this analysis.

Validation: all **88 analysis tests passed** with warnings treated as errors. New integration tests cover importing real generator-format records, multi-document review reconstruction, exact membership, read-only database behavior, no historical overwrite, checksum/evidence drift rejection, ambiguous source versions, rejection of grouped pages, explicit variant comparison, matched geometry export and deterministic neighbor tie breaking. The generated evidence viewer passed the Node interaction harness for variant switching, k, filters, evidence, sorting and search. The comparison figure was visually inspected; browser visual layout was not tested.

Follow-up: the fresh with-description control is complete. [The matched with/without comparison](09_fresh-description-ablation.md) now replaces the historical baseline for assessing the description's contribution. It shows a more mixed effect than this initial historical comparison.
