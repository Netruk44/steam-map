
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# After the input and page experiments: recommended next steps

Review date: October 25, 2026. This synthesizes the [matched description ablation](09_fresh-description-ablation.md), [review-only comparison](10_review-only-embedding-comparison.md), [512-token pages](11_review-pages-512-comparison.md), and [2,048-token comparison](13_review-pages-2048-comparison.md). It records proposed next steps, not an implemented or adopted replacement. Earlier outlines and experiment results remain historical records.

**Recommendation:** stop increasing page size as a remedy for topic clustering. Keep review-only individual embeddings as the working control, and 512-token pages as a separate candidate for game aggregation. The next representation experiment should use short passages from one source review at a time, with an explicit limit on each review's total contribution. Evaluate subject and opinion preservation before fitting another set of local clusters. A small semantic benchmark and a cached source-influence comparison should come first.

**October 26 follow-up:** the [cached weighting/source-influence comparison is complete](15_cached-source-influence.md). The user prefers discussing representative cases and direction changes in chat, rather than annotating every case or small rank change. The next boundary experiment will explore [pretrained SegBot, BERT/BART EDU segmentation, and a separate Span-ASTE extraction arm](16_pretrained-review-segmentation.md); the 128-token sentence-boundary policy below remains an earlier proposal, not an adopted next step.

**1. What the experiments now establish**

| Experiment | Useful evidence | Consequence for the next step |
| --- | --- | --- |
| Remove only the store description | Median k=4 adjusted length association falls from 0.447 to 0.383; k=2 changes from 0.317 to 0.332. Semantic pairs and reliability have no consistent winner. | The description contributes, but removing it is insufficient. |
| Remove all interpolated game context | Median k=4 association falls to 0.347; median pairwise cosine falls from 0.934 to 0.558. Some subjects become recognizable, while length/style persists. | Use this simpler recipe as an experimental control, not a proven production winner. |
| Pack into 512-token pages | Token-length association becomes much smaller; pooled game vectors have median cross-packing cosine around 0.999. Topic groups become less reproducible and mix subjects. | Keep the aggregation candidate; do not interpret input-length smoothing as recovered topics. |
| Pack into 2,048-token pages | Only five games have enough pages for k=4. On those same five games, median refit ARI is 0.148–0.288 across packings, versus 0.376–0.574 for 512 pages and 0.908 for individual reviews. | Larger pages have not earned another size sweep for topic discovery. |

The length-association statistics concern variance in scalar log length, not semantic accuracy or the fraction of embedding variance caused by length. The first two rows use twelve matched games; the last row deliberately uses the five games eligible in every variant. Fewer, more mixed observations confound any claim that large-page embeddings themselves are intrinsically worse.

The 2,048-token execution policy changed during the MPS memory repair. The saved audit finds almost identical vectors on 273 exact-input pages from 22 completed overlapping batches, and identical comparable partitions. That makes execution drift an unlikely explanation on the measured overlap, while retaining the documented provenance caveat.

The original goal is to represent what players discuss and think about games. A stable mean can serve that goal without useful local clusters; conversely, an interpretable cluster inventory does not automatically produce better game neighbors. These should have separate acceptance criteria.

**2. Paging exposes a source-influence problem as well as a length problem**

The page experiments deliberately weight text tokens. This changes whose contribution dominates. Satisfactory's Unicode-heavy review `153423546` supplies 4,751 of 11,747 whole-review tokens, or 40.4%. Its seed-0 text occupies ten exclusive 512-token pages and two exclusive 2,048-token pages. These are repeated observations from one source review, not ten or two independent opinions.

Recomputing concentration from the saved individual units in [the 512-token evidence JSON](../../experiments/2026/review-clustering/outputs/20261024T001105Z-16894afa/experiments/review-pages-512/evidence.json) gives:

| Game | Reviews | Largest review's token share | Five largest reviews' token share | Effective count of token weights |
| --- | ---: | ---: | ---: | ---: |
| Satisfactory | 100 | 40.4% | 62.4% | 5.5 |
| Dungeon Brewmaster | 92 | 16.9% | 41.4% | 19.0 |
| Loddlenaut | 105 | 12.9% | 35.1% | 25.2 |
| Counter-Strike: Source | 600 | 4.0% | 12.3% | 144.0 |

The effective count here is `(sum T_i)^2 / sum(T_i^2)` for saved whole-review token counts. It measures weight concentration only; it is not the number of independent reviewers, a statistical sample-size estimate, or exact influence on the normalized embedding. Source-review IDs do not establish distinct authors. Page span-token counts can differ slightly from whole-review counts at tokenization boundaries.

This explains why token-weighted individual pooling is an essential control. The 512-page means are much closer to it (median cosine about 0.985) than to equal-review pooling (about 0.929). Joint encoding still changes the result, but some of the apparent movement from equal-review pooling accompanies a different weighting policy.

A scalar page weight cannot recover independent source contributions after unrelated reviews have been jointly embedded. Dividing a mixed page's weight by its review count would not reconstruct equal-review embeddings. Keep any such approximation explicitly separate from an equal-review control.

**3. First work package: establish a semantic target and measure source influence**

The existing six provisional pairs are valuable examples but too narrow to select a representation. Expand them into a small, frozen evidence set before another fit: approximately 60–100 query/positive/distractor relationships spread across the existing panel, plus seeded random examples. Include short and long expressions of the same subject, different subjects with matching length and opinion, the same subject with opposing opinions, multi-aspect reviews, generic praise/criticism, jokes, and formatting/repetition cases. Separate development examples from held-out review IDs; reserve some games for a later generalization check. These counts are a proposed work budget, not a statistical guarantee.

Record subject agreement and opinion agreement separately. “Combat is excellent” and “combat is frustrating” share a subject but disagree; “awful game” contains a general opinion with little aspect detail. Preserve that distinction rather than requiring a single cosine or cluster label to answer both questions. Aspect extraction and aspect polarity are also distinct tasks in the [SemEval aspect-based sentiment framework](https://aclanthology.org/S14-2004/); its task design is relevant here, not evidence that its models will solve this dataset.

Evaluate within-game semantic retrieval before clustering. Show ranks and top neighbors for the annotated relationships, with separate short/long and opinion-conflict summaries. When using passages, exclude all passages from the query's source review and count distinct retrieved source reviews so a split document cannot occupy every hit. Audit exact duplicates separately. Keep random evidence to avoid judging only conspicuous known failures. The annotations need review; automatically generated labels are not independent ground truth.

In parallel, use cached individual embeddings to compare equal-review weighting, token weighting, and one declared capped-token sensitivity control such as `w_i = min(T_i, 256)`. Include a diagnostic that removes the most token-heavy source review and recomputes the game vector. Record direction change and source-weight concentration; twelve-game neighbor rankings remain descriptive. The cap is an experimental setting, not an established optimum, and deletion is an influence diagnostic, not a filtering recommendation. No model inference is needed for these comparisons.

Keep empty, repetitive, checklist, and Unicode-heavy text visible with explicit flags. Do not discard all short reviews, all jokes, all repeated comments, or all unusual Unicode. Repetition across independent source reviews may itself be a genuine recurring opinion; repeated tokens inside one review are a different phenomenon. Cleaning and deduplication need separate, reproducible comparisons.

**4. Next embedding experiment: passages kept within their source review**

Use the same twelve-game texts, recorded Qwen revision, review-only template, and audited execution policy. Start with one modest passage policy: paragraph/sentence boundaries with an approximately 128-token soft ceiling and a documented fallback for an oversized sentence. Preserve negation, contrast, and nearby context where a split would make the meaning unclear. Keep shorter reviews intact. Do not pad them, repeat their text, or join them to unrelated reviews. Store exact offsets and any context spans. The ceiling is a starting setting, not a claim that all aspects fit in 128 tokens.

This tests whether whole-review embeddings blend too many subjects. It does not equalize every input length, eliminate writing style, or guarantee that a sentence expresses only one aspect. Compare passage neighbors and semantic relationships against the individual-review control before clustering. If passages still retrieve by style rather than subject, another k-means run is unlikely to resolve that failure.

Preserve source accounting from the outset:

- For passage clustering, give each source review a total fitting mass of one, distributed across its passages, rather than allowing a long review to contribute dozens of independent observations. Report distinct supporting source reviews and dominant-source mass for each proposed group. Resample whole source reviews with all their passages together.
- For a game-vector control, first combine passages within each review and normalize that review representation, then pool reviews equally. Also retain the original whole-review equal mean; these two constructions are not algebraically identical.
- For an aspect inventory, count a source review at most once per aspect. A review may mention several aspects, so these prevalence percentages can sum above 100%. If a normalized mixture is required, use a separate policy that divides each review's unit mass among its distinct aspects. Do not silently substitute mention prevalence for the earlier disjoint-cluster counts.

There is no need to force every review into two or four coherent subjects. Retain generic opinion, off-topic/unclear material, and unsupported cases explicitly; allow no useful subdivision. These are evidence states to inspect, not automatic deletion rules. Keep the k=2/k=4 fits as diagnostic controls if helpful, while treating multi-aspect assignment as a possible endpoint.

**5. If raw passages still fail: extract evidence-backed aspect statements**

The next escalation would be a bounded structured extraction trial. For each review, record a short subject/claim, its stance (including mixed or unclear), and an exact supporting quote with source offsets. For example, a migration complaint could produce “account migration is blocked” with a negative stance and its quoted evidence. Do not invent a gameplay aspect for generic praise or expand a joke into a factual complaint.

Compare raw passages with these statements on the same held-out relationships. Audit omitted aspects, unsupported claims, lost negation, and irony before embedding or grouping the statements. Keep frequency from the original source-review memberships, not from how many statements the extractor generated. Do not impose a fixed statement count or fixed output length that encourages invented content.

A task-specific embedding instruction is another bounded control, rather than a reason to switch models immediately. [Qwen documents instruction-aware embeddings](https://huggingface.co/Qwen/Qwen3-Embedding-4B), but the completed document runs use no instruction, and the current ordinary document path does not apply `embedding_instruction`. An instruction experiment must explicitly render and record the actual input, re-embed the relevant controls, and be evaluated independently. Merely changing that option would not establish an intervention.

If evidence-backed statements work, group their subjects across games using shared representations while retaining stance and original quotations. This offers a path toward “games discussed similarly” without assuming that independently discovered local labels are comparable. A shared vocabulary still needs open/unknown categories and evaluation on held-out games.

**6. Evaluate game aggregation separately, before returning to maps**

Retain 512-token pages as a candidate alongside equal-review individual pooling and token-weighted individual pooling. Carry the capped-token control forward only if the source-influence inspection warrants it. The 2,048-token result can remain a reference; it need not be the next default or trigger another larger-page run.

For this branch, freeze a broader candidate pool, initially roughly 150–300 games including close alternatives, cross-genre games with similar review subjects, and sparse-review games. Use identical source membership and fresh matched representations across methods. Historical full-context vectors can be a separately labeled reference, not interchangeable candidates mixed into the new review-only index. Predeclare query games and split tuning/evaluation cases. This expansion requires new generation and is proposed work, not part of this review.

Compare exact original-space game neighbors with method names hidden during evidence assessment. Judge similarity of recurring player experiences and opinions separately from genre similarity. Include both changed and unchanged results, independent source-review subsamples, and removal of the most influential source as a sensitivity check. Existing packing-seed agreement measures reproducibility only; eleven possible neighbors per game cannot establish useful catalog retrieval. Preserve an explicit fallback for sparse games rather than fabricating local topics.

Only after that comparison should description blending, frequency tempering, or UMAP become selection tools. Return to alpha tuning only when the units being reweighted represent useful, adequately supported content.

**7. Recommended implementation sequence**

1. Extend the evidence checklist and add cached source-influence/weighting comparisons. This gives a decision criterion and a low-cost diagnosis using existing vectors.
2. Add one source-preserving passage recipe, review-level mass accounting, and semantic-neighbor evaluation on the current panel. Inspect held-out subject/opinion relationships before fitting clusters.
3. If passages improve those relationships, test source-weighted grouping and source-review resampling. If they do not, try evidence-backed aspect extraction on the same bounded panel rather than another page-size or k sweep.
4. Evaluate the simple aggregation candidates on a broader frozen game pool. This can proceed independently of topic discovery when map quality is the immediate priority.
5. Choose aggregation and any topic weighting from semantic/game-level evidence; then revisit description mixing and visualization.

Scope: reviewed the saved experiment write-ups, metrics, source/page evidence, semantic checklist, and relevant implementation; recomputed source token concentration from the exported individual units. No new embeddings, clustering runs, filtering, database writes, or production changes were performed. Existing reported test results belong to their experiment runs; no new runtime tests were required for this recommendation document.
