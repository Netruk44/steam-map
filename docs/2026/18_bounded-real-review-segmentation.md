
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Thirty real reviews: learned boundaries and aspect extraction

Experiment date: October 26, 2026, America/New_York. Follows [the runtime smoke experiment](17_segmentation-runtime-smoke.md).

Open [the full comparison](../../experiments/2026/segmentation-models/outputs/real-reviews-30/report/index.html), [all model/window results](../../experiments/2026/segmentation-models/outputs/real-reviews-30/report/metrics.json), or [the frozen sources](../../experiments/2026/segmentation-models/cohorts/real-reviews-30.json). The viewer provides discussion links and every original review; it has no judgment forms.

**Finding:** BERT/BART often produce useful clause-boundary proposals on ordinary prose, but many resulting EDUs are too dependent on neighbors to serve as independent embedding documents. Span-ASTE finds recognizable aspect/opinion evidence, alongside missed aspects, incorrect attachments and polarity errors. Both kinds of output are useful candidates for further inspection; none is yet a reliable automatic replacement representation. SegBot was left out of this larger run after the user's initial inspection; its earlier outputs remain available.

## Frozen scope

The panel contains **30 complete original reviews from all 12 existing games**, drawn before new inference:

- Twelve seeded uniform draws, one per game.
- Twelve seeded draws from reviews with at least 300 saved Qwen review-content tokens, one per game.
- Six declared targets: the Satisfactory combining-mark review, a long Loddlenaut assessment, Factorio's praise/price complaint, a longer GTA migration complaint, and short No Place Like Home criticism/approval.

Seed 42 is derived separately for each game/selection role. Sources already selected are excluded from subsequent draws. Frozen IDs, entire texts, source hashes, selection reasons and literal text-feature flags are saved. The selected reviews contain **14,916 saved Qwen content tokens**. This is an intentionally mixed inspection set, not a population sample or a labeled semantic benchmark. The seeded long draw also selected Stardew pixel art and game-review checklists; these remain in the experiment.

No store metadata is added. All models use the same raw reviews and existing audited checkpoints in their separate native CPU environments, with PyTorch 2.8.0. Span-ASTE retains the documented AllenNLP dependency overrides.

## Long-input handling

BERT uses 256-token technical windows with 64-token overlap; BART retains its published 128-position input and uses 32-token overlap. These are each model's tokenizer tokens, not Qwen tokens or proposed embedding-page targets. Adjacent overlap midpoints assign each token one prediction owner. Only owned model predictions become candidate source boundaries. BART's clipped pointer termination at a window end is excluded; window edges do not automatically become discourse breaks. The original review end is retained as source coverage, separately from learned boundaries.

Span-ASTE uses its sentence-level task preparation. Sentences above the limit use overlapping windows of at most 96 whole words, with 24-word overlap where the wordpiece budget permits, and at most 510 BERT pieces plus special tokens. The aspect-span midpoint chooses an owner; associated opinion evidence remains in the same inference window. Exact original offsets, proposed/retained triplets, technical windows and uncovered text remain inspectable. No across-review packing, source weighting or new embedding generation occurs.

The combining-mark review exposed a tokenizer-normalization case: one original word produces zero uncased BERT pieces. The author AllenNLP tokenizer already represents such words with no piece span. The bounded adapter now accounts for zero-piece words without rewriting or deleting them and records their source offsets. A single-word “boring” review is unsupported by the author Span-ASTE input contract; it is retained explicitly with no fabricated extraction. The first Span-ASTE attempt stopped on the zero-piece condition; its failed artifact and exact implementation snapshot are preserved. The completed run is `span-aste-v2`.

All model inference has a 1,000-window run budget, enforced before calls. Exact source snapshots of the implementation accompany each run. BERT/BART finished before the zero-piece Span-ASTE handling change; their recorded implementation copies preserve that distinction. The change concerns Span-ASTE normalization handling and source snapshots, not their model computation.

## Measurements

| Model | Inference windows | Output | Recorded case time |
| --- | ---: | ---: | ---: |
| BERT EDU | 69 | 1,024 segments | 3.07 s |
| BART EDU | 179 | 2,808 segments | 107.57 s |
| Span-ASTE | 370 | 447 triplets in 27/30 reviews | 5.57 s |

Times include tokenization and adapter work but exclude model loading. Runs overlapped on CPU; they are observations from this inspection, not a throughput benchmark. Segment/triplet counts are not independent opinions, supporting-source counts, semantic recall, or accuracy.

BERT's pooled median segment length is 34 characters; BART's is 3. Those pooled figures are dominated by different numbers of units from particular sources. Giving each review equal weight before summarizing its median gives **33 characters for BERT and 29 for BART**. Both commonly produce small clauses or formatting fragments. Before any future game pooling, total contribution must remain associated with the original source review.

The two non-prose stress cases illustrate opposing failures:

| Input | BERT | BART | Span-ASTE |
| --- | --- | --- | --- |
| Satisfactory combining-mark source `153423546` | Ten tokens, all `[UNK]`; one retained segment | 4,803 tokens; **1,364 fragments**, 1,342 cuts meeting the literal inside-word-looking flag | Four largely unusable decorated-span triplets, including a zero-piece-word involvement |
| Stardew pixel art `151079559` | Sixteen tokens, all `[UNK]`; one retained segment | 831 tokens; 213 segments | No triplets |

Thus BERT's low fragmentation on these sources does not establish meaningful semantic preservation. It has lost lexical detail into unknown tokens. BART preserves byte-level input but turns decorative text into many boundaries. Neither outcome justifies silently cleaning these reviews or treating their units as independent opinions.

All 30 sources remain in the main measurements. For descriptive context only, excluding those two named stress cases leaves **1,022 BERT segments versus 1,231 BART segments** on the other 28 reviews. This is not a new filtered method or an accuracy comparison. BART has seven other inside-word-looking cuts and BERT has one. The flag means a cut between adjacent alphanumeric characters or immediately before a combining character; it is a literal inspection aid, not a language-independent word-boundary gold label.

## Representative evidence for discussion

**Loddlenaut, long mixed assessment (`150560089`).** Both EDU models expose useful material about inventory, travel, loddles and presentation, but split much of it into context-dependent fragments. BERT separates “but one”, “that becomes a bit of a chore”, and “to play after a while due to some frustrating design choices:”. BBCode also becomes separate units. Span-ASTE produces useful candidates such as `gameplay / relaxing / POS`, `inventory management / issues / NEG`, and `travel speed / slow / NEG`; later outputs also include questionable associations. It is an evidence inventory, not an automatically trustworthy summary.

**Loddlenaut, shorter criticism (`150471579`).** Span-ASTE correctly finds `features / tedious / NEG`, but also labels `inventory / full / POS` where the review complains that full inventory forces repeated trips to base. It labels fast travel positive in a passage describing restrictions. This shows that an aspect/opinion pair can be recognizable while its contextual stance is wrong.

**Dyson Sphere Program (`172016042`).** The source says “Don't let Early Access scare you.” Span-ASTE emits `Access / Early / NEG`, failing to preserve the reassuring negation/subject relationship. It extracts several legitimate positive subjects, but misses the explicit “Flight controls are frustrating” complaint. More extracted tuples would not necessarily repair those omissions. The original text makes these failures visible without assigning a numerical semantic score.

**GTA migration complaint (`189414007`).** Both boundary models separate many recognizable clauses, but also produce pronoun-dependent fragments and isolated markup/punctuation. Span-ASTE finds migration, transparency and enforcement evidence, but assigns neutral polarity to some disappointment statements and creates overlapping aspect candidates. Claims about the publisher and legal obligations are review evidence, not verified facts endorsed by the report.

**Short generic opinion.** “boring” remains intact in both EDU arms and explicitly unsupported for Span-ASTE. “cozy love it” also remains available but produces no triplets. Generic opinion needs a retained source-level representation; an absent aspect extraction does not imply irrelevant or empty evidence.

These examples were chosen after inspection to discuss recurring behavior. Every targeted, random and long source is available in the viewer. No independent semantic labels or per-case user judgments were generated.

## Implication

Keep BERT as the practical first boundary-proposal candidate and BART as a comparison on prose. Both need a policy for retaining neighboring context or joining dependent EDUs before embeddings; a raw learned boundary should not automatically create a document. Unknown-token and non-prose cases need visible fallback decisions, not a silent claim that whole-source output is successful segmentation.

Keep Span-ASTE as a candidate aspect/evidence aid. Its negation, subject attachment, generic-opinion coverage and stance need attention before using it to determine topic prevalence or game representations. Missing/unsupported content should retain the original review fallback. No model is promoted to a production default from this panel.

The next conversation can focus on these broad choices—context-preserving units versus raw EDUs, and how much reliance to place on extracted aspect/stance—rather than reviewing hundreds of individual fragments or minor rank differences. No further embedding run, mixture weighting, cleaning, database change or larger corpus processing was performed.

## Verification

All **18 segmentation/source-mapping/report tests passed** with warnings treated as errors. Tests cover token/word window coverage, exact prediction ownership, token and wordpiece budgets, exclusion of clipped BART terminals, pre-inference budget rejection, source-offset/coverage preservation and rejection of incomplete or misleading reports. The [saved audit](../../experiments/2026/segmentation-models/outputs/real-reviews-30/verification.json) replayed the deterministic selection, checked complete source membership/text, extraction complements, input/result/implementation identities, declared inference totals, and local links. A DOM harness verified fragment navigation for all 30 cases. Static HTML/content checks do not claim browser visual QA. The first failed Span-ASTE attempt remains distinguishable from the completed run and is excluded from the report inputs.
