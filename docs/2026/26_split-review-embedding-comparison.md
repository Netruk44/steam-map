
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Embedding split reviews and comparing aggregation methods

Date: 2026-10-29. This follows the [fresh-panel ID segmentation experiment](25_fresh-review-id-validation.md) using its frozen outputs. The work now compares representations and game similarities directly, with thinking as the local segmentation candidate and no-thinking as the cheap comparison. No new segmentation inference was needed.

[Open the interactive embedding comparison](../../experiments/2026/segmentation-models/outputs/id-validation-v1/embedding-comparison/report/index.html). It includes review-to-unsplit and thinking-to-no-thinking cosines, section evidence, nearest other reviews, game neighbors under 16 methods, source weights, removal sensitivity, and matched-section evidence for game pairs. There are no annotation forms.

The main result is that **splitting and aggregation change the representations much more than the typical thinking/no-thinking difference**. Some cases differ materially, especially the Satisfactory narrative. Pooling also raises similarities broadly, so larger cosines alone are not evidence of better game similarity.

## Matched inputs and fresh embeddings

The experiment uses exactly the same 30 reviews from 12 games in the fresh panel. It embeds:

| Condition | Logical documents |
| --- | ---: |
| Original unsplit reviews | 30 |
| Thinking sections | 191 |
| No-thinking sections | 161 |
| Total source occurrences | 382 |

There are **260 distinct rendered inputs**. Identical inputs share one newly generated vector, while every occurrence retains its source-review membership and weighting. This includes reviews that stayed whole and sections shared between the two partitions. All 260 embeddings were generated successfully, with 38.6 seconds of recorded document-encoding time, excluding loading/checkpoint verification.

All three conditions use the existing **Qwen/Qwen3-Embedding-4B**, revision `5cf2132abc99cad020ac570b19d031efec650f2b`, producing 2,560-dimensional normalized vectors. The original review-only recipe's effective template is retained exactly:

```text
"\nGame Review:\n\n{content}"
```

No game metadata, provenance IDs, section markers or new instructions are added. The body is the exact original whole review or exact source slice. All inputs fit the unchanged 4,096-token context; truncation is refused. Text-token weights exclude the heading, model special tokens and masked padding.

The cached model and installed environment were reused offline. The current memory-safe wrapper uses no KV cache, masked right padding in 128-token MPS buckets and per-forward cleanup. The run completed under its 32 GiB driver cap. All unsplit controls are freshly generated under this same execution policy, rather than substituting historical vectors.

## Review reconstruction

Every section vector is normalized by the encoder. Two reconstruction methods combine vectors within a review, then normalize the result:

- **Equal sections:** each section contributes equally.
- **Token-weighted sections:** weights are separately measured source-text token counts.

| Reconstructed review | Median cosine to its unsplit control | Minimum cosine |
| --- | ---: | ---: |
| Thinking, equal sections | 0.8595 | 0.7440 |
| Thinking, token-weighted | 0.8933 | 0.7442 |
| No-thinking, equal sections | 0.8837 | 0.7371 |
| No-thinking, token-weighted | 0.9103 | 0.7396 |

Token weighting stays closer to the unsplit representation here. Closeness to an unsplit embedding measures fidelity to that control, not semantic accuracy: an unsplit vector may already blend unrelated subjects.

The reconstructed thinking and no-thinking vectors are much closer to **each other**:

| Same reconstruction policy in both conditions | Median cosine, all 30 reviews | Median among the 20 changed partitions | Minimum |
| --- | ---: | ---: | ---: |
| Equal sections | 0.9937 | 0.9871 | 0.7937 |
| Token-weighted sections | 0.9962 | 0.9890 | 0.8436 |

The ten identical partitions contribute exact-input reuse, so the changed-only comparison matters. Even on those twenty, the median difference is modest relative to split-versus-unsplit reconstruction. The largest thinking/no-thinking disagreement under both policies is [Satisfactory's connected personal narrative](../../experiments/2026/segmentation-models/outputs/id-validation-v1/embedding-comparison/report/index.html#case-526870-151689289), which thinking splits into nine parts and the cheap arm keeps whole.

Encoding a whole text is not algebraically equivalent to averaging separately encoded sections. This experiment measures that difference while holding model, framing, source text and execution policy fixed. It does not establish that every direction change reflects improved aspect representation.

## Game representations and comparisons

The same sources participate in every method. There are **only two or three sampled reviews per game**, and eleven possible neighboring games. These are controlled internal comparisons rather than reliable catalog profiles or retrieval-quality estimates.

Ten methods produce ordinary game vectors:

1. Two unsplit controls: normalized mean of whole-review vectors, weighted either equally per review or by whole-review text tokens.
2. For each segmentation condition, normalize an equal-section or token-weighted review mean, then pool reviews equally and normalize again.
3. For each condition, two flat sensitivity controls: pool every section equally, or by section text tokens, without first giving every source review a normalized unit contribution.

Six additional methods retain multi-vector distributions. Each has an unsplit control and thinking/no-thinking variants:

- **Symmetric best-section matching (MaxSim):** average each unit's best cross-game match in both directions. Each review has total mass `1/N`, distributed by its section text tokens. More target sections can still increase the opportunity for a strong match, so source weighting does not eliminate target-count bias.
- **Balanced optimal alignment:** maximize weighted cosine while enforcing both source-balanced marginal distributions. Unlike unconstrained best matches, many query sections cannot all claim unlimited mass from the same target section. This is a linear-program comparison, not a single game vector. An optimal alignment can be nonunique; the report displays one solution's high-mass evidence.

Every method is compared with its own unsplit weighting/scoring control. Centroid cosine, MaxSim and aligned cosine are different score functions; raw values across these families are not interchangeable.

## What changes between games

For the main equal-review game policies:

| Section reconstruction | Segmentation | Mean top-5 overlap with unsplit centroid control | Games whose nearest neighbor changes |
| --- | --- | ---: | ---: |
| Equal sections | Thinking | 0.633 | 7/12 |
| Equal sections | No-thinking | 0.650 | 8/12 |
| Token-weighted sections | Thinking | 0.683 | 9/12 |
| Token-weighted sections | No-thinking | 0.767 | 8/12 |

These changes are larger than the earlier minor neighborhood shuffles, but do not automatically represent improvements. Mean off-diagonal centroid cosine increases from **0.6234** with unsplit/equal-review pooling to **0.8385** with equal-section thinking reconstruction, **0.7899** with token-weighted thinking reconstruction, and **0.7665** with token-weighted no-thinking reconstruction. Broad similarity inflation needs to be distinguished from useful discrimination. The experiment measures the effect but does not isolate its cause.

Between thinking and no-thinking themselves, token-weighted/equal-review game vectors have median cosine **0.9953**; their 66 pair scores have Spearman correlation **0.9127**, and three games change their nearest neighbor. The equivalent balanced-alignment pair scores have correlation **0.9821**, also with three changed nearest neighbors. The typical reasoning premium therefore does not produce a large direction change under these constructions, while individual sources can still matter.

For a concrete example, select [Factorio](../../experiments/2026/segmentation-models/outputs/id-validation-v1/embedding-comparison/report/index.html#game-427520):

- Unsplit/equal-review centroid pooling ranks **Dyson Sphere Program** first (0.753).
- Token-weighted section reconstruction followed by equal-review pooling ranks **No Place Like Home** first in both split conditions (0.830 thinking; 0.825 no-thinking).
- Balanced multi-vector alignment retains **Dyson Sphere Program** first in both conditions (0.530 and 0.539). The next thinking alignment neighbor is close at 0.525.

Preserving that pair is an example to inspect, not proof of an optimal method. Shared player experiences can cross genre boundaries, and the sampled game profiles are sparse. The viewer exposes the contributing review/section pairs so these changes can be assessed from text rather than rank counts alone.

Balanced alignment preserves more of its own unsplit control's top-five neighborhoods: mean overlap is **0.867** for both segmentation conditions, versus 0.767/0.800 for best-section matching. Staying close to a baseline is a stability property, not a semantic quality score.

## Source weighting matters

Flat pooling can change who contributes to a game, independently of how good the boundaries are. In Dungeon Brewmaster's two-review sample, flat equal-section pooling assigns the longer source **91.7%** of nominal mass with thinking and **93.3%** without, compared with 50% in an equal-review construction. Token-weighted game pooling assigns Satisfactory's long narrative **98.5%**, since the other sampled review is extremely short; this occurs in the token-weighted unsplit control too.

The report therefore distinguishes source-balanced candidates from flat sensitivity controls. It shows nominal mass and the actual cosine drift from removing each source and recomputing the game vector. Nominal coefficients are not identical to influence after normalization. No sources are discarded by these diagnostics.

## Artifacts, provenance and replay

The experiment is under `06_review-segmentation/outputs/id-validation-v1/embedding-comparison/`:

- `plan.json`: exact common recipe, template, documents, source mappings and pinned segmentation inputs.
- `runtime.json`: actual model/device/dtype and cached checkpoint asset hashes.
- `vectors/` and `embeddings.npz`: finite normalized float32 document vectors with checksums; loading requires no pickle.
- [Pooled vectors](../../experiments/2026/segmentation-models/outputs/id-validation-v1/embedding-comparison/report/pooled-vectors.npz): five review-vector and ten game-vector constructions. The six mixture methods instead retain similarity matrices and matched-source evidence in the metrics.
- [Local provenance database](../../experiments/2026/segmentation-models/outputs/id-validation-v1/embedding-comparison/report/embeddings.sqlite): templates, recipes, exact input documents, raw little-endian float32 vectors, source reviews and all 382 source occurrences. Every vector is linked through its recipe to the actual template. This is a separate experimental SQLite file; dataset databases and legacy embeddings are unchanged.
- [Exportable heatmaps](../../experiments/2026/segmentation-models/outputs/id-validation-v1/embedding-comparison/report/game-cosines.png), numerical evidence, and [verification results](../../experiments/2026/segmentation-models/outputs/id-validation-v1/embedding-comparison/report/verification.json).

From `06_review-segmentation`, choose a new output directory to reproduce using the same completed segmentation outputs and installed environments:

```sh
../02_embeddingdataset/.venv/bin/python embed_split_reviews.py prepare --output outputs/my-split-embeddings
../02_embeddingdataset/.venv/bin/python -u embed_split_reviews.py run --output outputs/my-split-embeddings
../05_review-aggregation/.venv-analysis/bin/python analyze_split_embeddings.py \
  --base outputs/my-split-embeddings --output outputs/my-split-embeddings/report
../05_review-aggregation/.venv-analysis/bin/python verify_split_embeddings.py \
  --report outputs/my-split-embeddings/report \
  --node /Users/danielperry/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node

.venv-bert-edu/bin/python -W error -m unittest discover -s tests
../05_review-aggregation/.venv-analysis/bin/python -W error -m unittest discover -s tests_numerical
```

Preparation loads only cached configuration/tokenizer assets. Generation requires MPS and resumes verified per-document caches. All model loads force offline operation. Existing embedding and numerical environments are separate because one supplies Torch and the other SciPy; no packages were installed.

Verification passed for all 260 embedding/input checksums, checkpoint assets, independently retokenized inputs, source coverage, database template/recipe/vector round-trips, numerical/HTML replay and pooled vector arrays. The **68 existing tests plus nine numerical tests** pass in their appropriate runtimes. The offline viewer test exercises 30 review sources, 192 game/method states and 2,112 game-pair choices. The standalone scientific heatmap was visually inspected; no browser visual QA or independent recomputation of neural embeddings is claimed.
