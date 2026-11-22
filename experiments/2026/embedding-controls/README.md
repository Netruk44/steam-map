
> [!IMPORTANT]
> This README was written entirely by AI. It has not been human-edited for readability.

# Embedding generation and review-page experiments

`run.py` is the single embedding runner. The outdated `run_threaded.py` was removed: its input omitted community tags and differed from the sequential recipe. Description, individual-review and legacy combined-review inputs now use files in [templates/](templates). Their existing game fields, community tags, short store description, headings and separators are preserved.

No existing database was migrated or re-embedded during implementation. The commands below use an existing environment containing the ML dependencies in `requirements.txt`; no new environment or packages are needed for the code changes. Model/config/tokenizer files are loaded when you run the commands. `--local-files-only` prevents fetching uncached assets.

## Templates and provenance

The default documents are:

| File | Content after the game metadata |
| --- | --- |
| `templates/description.txt` | Detailed store description |
| `templates/review.txt` | Short store description, then one review |
| `templates/reviews.txt` | Short store description, then review-document content |

Fields use plain `{name}` substitution, with `{content}` exactly once at the end. Format expressions and unknown fields are rejected. A final file newline after `{content}` is ignored so the historical prefix does not acquire an extra newline; the exact effective template is what is saved and hashed. Field values are substituted as data, including literal braces in review/game text.

For new successful writes, additive tables record:

| Table | Record |
| --- | --- |
| `embedding_templates` | Immutable effective template text and its SHA-256 ID |
| `embedding_recipes` | Template ID; model/config/tokenizer identity; context, software and preparation settings |
| `embedding_inputs` | Exact rendered inputs, token counts, source spans, and result/checksum metadata |
| `embedding_legacy_links` | Association of a **newly inserted** legacy embedding row with its recorded input |
| `embedding_batches` | One game/recipe/source snapshot, with `prepared` or `complete` status |

The original embedding table schemas and existing blobs are unchanged. **Historical rows receive no template link.** Missing provenance remains unknown, even when a new template resembles an old prompt. New legacy embeddings and their provenance links commit together; a failed provenance write rolls back the embedding insert.

The exact input records retain the filled game fields and review/description content. For experiments they also retain the source review texts, original review-text token counts and NULL-text flags. Model identity includes the resolved Hugging Face revision, model-config hash, tokenizer-rules hash, context, pooling, library versions and model-wrapper implementation hash. Config, tokenizer and weights use the same resolved revision. Local models without a resolved repository revision retain that unknown value rather than claiming a verified revision.

Qwen's document path continues to apply **no embedding instruction**. The existing `--embed-description` and `--embed-review` flags are retained for compatibility and documented as inactive for Qwen documents. They are not silently added to the text. Document encoding checks the fully rendered token count, including special tokens, and refuses truncation. Chunking now preserves original source characters using sentence-first boundaries and a character-boundary fallback, with the actual chunks recorded; it does not claim historical chunk-by-chunk parity.

Normal missing-embedding generation remains:

```sh
python 02_embeddingdataset/run.py \
  --db datasets/qwen3-4b/embedded.db \
  --model-name Qwen/Qwen3-Embedding-4B
```

This still generates only missing descriptions/reviews in the legacy tables. `--single-review-doc` retains the old combined-document mode, including its existing review-ID framing and blank-review omission. New paging is a separate experiment with a lossless membership policy.

## Inspect a page plan without embedding weights

The recommended first scope is the existing 12-game panel's **frozen review IDs**:

```sh
python 02_embeddingdataset/run.py \
  --db datasets/qwen3-4b/embedded.db \
  --model-name Qwen/Qwen3-Embedding-4B \
  --max-length 16384 \
  --cohort 05_review-aggregation/outputs/20261024T001105Z-16894afa/experiments/local-objectives/spherical-kmeans/cohort.json \
  --review-page-tokens 1024 \
  --prepare-only
```

Preparation loads only model configuration and tokenizer assets, not embedding weights. It saves templates, recipes, exact inputs and source composition with batch status `prepared`. Adding `--local-files-only` requires those lightweight assets already be cached. Remove `--prepare-only` to generate vectors for the same plans; completed matching batches are reused. Use the same explicit `--model-revision` commit for all comparison arms; a changed revision or tokenizer creates a distinct recipe.

Experiments require exactly one explicit scope:

- Repeat `--appid 3240220 --appid 413150` for specific games.
- Use `--cohort <file>` for frozen `games`/`review_ids`, a panel with an `appids` list, or a JSON app-ID list. A frozen cohort selects exactly its saved review IDs; missing IDs fail instead of shrinking the set. An app-ID-only panel selects all current reviews for those games.
- Use `--limit 5` for the first five eligible games.

The existing game/type/content-descriptor and optional `--require-tags` eligibility rules still apply. Requested ineligible or missing games fail explicitly. Experiments do not default to processing the catalog, and they do not generate or replace legacy description/review embeddings.

## Compare fresh individual reviews and pages

Generate the **fresh individual-review control** with the same model, revision, context, source cohort and template:

```sh
python 02_embeddingdataset/run.py \
  --db datasets/qwen3-4b/embedded.db \
  --model-name Qwen/Qwen3-Embedding-4B \
  --max-length 16384 \
  --cohort 05_review-aggregation/outputs/20261024T001105Z-16894afa/experiments/local-objectives/spherical-kmeans/cohort.json \
  --review-experiment
```

For paged variants, replace `--review-experiment` with one of:

```text
--review-page-tokens 512
--review-page-tokens 1024
--review-page-tokens 2048
--review-page-tokens 4096
--review-page-tokens 8192
```

The experiment control and pages both default to `templates/reviews.txt`, including the current store description and community tags. Each control input contains one review (or one fragment of an oversized review). Pages combine source spans with the existing blank-line/dash separator. **Numeric review IDs remain in provenance, not in the model input.** This avoids adding ID-heavy content to short reviews. The experiment control intentionally uses the same plural-review heading/framing as pages; it is a newly generated control, not a claim that historical individual embeddings used this recipe.

`--review-template <file>` can select another template for future controlled tests; use the same file in every arm of the paging comparison. The supplied templates retain the store description. No description-free ablation is included in this change.

The target is the sum of **review-text-only token counts**, excluding game metadata, separators, special tokens and provenance IDs. It is an upper budget and approximate packing target, not a padding requirement. Every fully rendered input is independently checked against `--max-length`, including all framing and model special tokens. The default model context remains 4,096; targets 4,096 and 8,192 need a larger context. Keep the context fixed across the compared arms; 16,384 in these examples accommodates all five targets within the model's supported context. A metadata-heavy page can fill the hard context before reaching its review-text target; recorded actual counts expose that underfill.

Packing behavior:

- Pack within each game, preserving whole reviews when they fit. Never mix games, pad with repeated text, overlap windows, drop a final short page, or split by inferred topic labels.
- Split oversized reviews at fitting sentence/paragraph boundaries first. A too-long sentence is split at verified fitting Unicode character boundaries. This avoids lossy token decoding; every resulting input is retokenized and checked.
- Retain each source character exactly once, including leading/trailing whitespace. Distinct reviews with duplicate text remain distinct. Empty/NULL reviews retain explicit membership; NULL is rendered as empty text and recorded as NULL in the source snapshot.
- Record ordered review IDs, original source-text hashes, character offsets, per-span text-token counts, review counts, page-body counts, prefix counts and full-input counts. Source coverage is validated before saving.
- Default to **three seeded orders: 0, 1 and 2**. Override with one or more `--page-seed` arguments. Orders derive independently from seed and app ID, so adding/reordering other games does not change a game's packing. Seeds affect review order, not model sampling. The individual control has no order variants.

Tokenization can change at a span boundary. Page weights are therefore explicitly defined as the sum of separately tokenized source-span counts, not an attempt to subtract prefix counts from the combined sequence. Both original full-review counts and actual span counts are saved. Zero-review-text-token pages have weight zero; downstream aggregation must not interpret a prefix-only embedding as substantive review evidence or normalize an all-zero weighted sum.

## Resume and compare outputs

Different templates, models/revisions, contexts, targets, seeds or preparation implementations get different recipe IDs. Each batch ID also covers its exact source snapshot and ordered page inputs. Source text/metadata changes create a new batch, preserving the prior result. Historical embeddings are never used as substitutes for the fresh individual control.

Preparation and inference commit per game/recipe. A model failure leaves a resumable `prepared` plan, not a partially completed embedding batch. A completed batch is reused only after verifying its source, input records and embedding checksums. Pages live in `embedding_inputs.embedding` as the existing trusted-local pickle format, with **one vector inside a two-dimensional list** per page. Legacy provenance records refer to the existing blob through `embedding_legacy_links` and do not duplicate that embedding blob.

Interactive experiment runs show nested `tqdm` progress bars: overall games and actual embedding documents for the current game/order, including counts, elapsed time, rate and ETA. The game bar identifies the app, seed and preparation/embedding/saving stage. Cached batches are labeled and advance game progress without running inference; preparation-only mode shows game progress without an inference bar. Progress/status messages go to stderr, leaving stdout for the final JSON summary. Bars automatically disable when stderr is not a terminal; per-batch status lines remain available in redirected logs. Runner source fingerprints are part of recipe identity, so code updates (including this display change) produce new recipe IDs while preserving existing results.

## MPS memory growth and diagnostics

The 2,048-token run exposed retained MPS driver/framework allocations with varying attention shapes on the installed PyTorch 2.8.0. A capped standalone reproduction grew to about 4 GiB after 35 calls despite releasing all live tensors, synchronizing and emptying the allocator every call. Restricting the same inputs to 128-token shape buckets plateaued around 411 MiB through 60 calls. See [the diagnosis and validation](../../../docs/2026/12_mps-embedding-memory.md).

The Qwen wrapper now:

- Disables the autoregressive key/value cache for embedding forwards (`use_cache=False`).
- On MPS, pads tensor lengths to a 128-token bucket, capped at the configured context. These are masked **right** padding tokens, with the last real token explicitly pooled. An MPS smoke test found NaNs with masked left padding in this installed backend; right padding avoids fully masked leading rows.
- Releases input/output tensor references and synchronizes/empties the MPS allocator after each forward, instead of waiting only for a game/seed batch to end. The compact embedding returned to callers is on CPU.
- Records the inference policy in model provenance. It keeps the model precision, source documents, tokenizer vocabulary, page packing and stored text-token counts unchanged. Device padding is not counted as source text or page pooling weight.

Rerun the existing command with `--memory-log-every 10` to report actual/padded input lengths and live-tensor/driver memory bytes after the first input and every ten inputs. Logs go to stderr. `--mps-pad-multiple` defaults to 128; `0` disables bucketing for diagnostics. The padding policy is recorded in recipe identity; the log interval is not. CPU/CUDA inputs retain their existing padding behavior, with embedding KV caching disabled.

**The implementation update creates new recipe IDs.** Existing completed and prepared batches are preserved and are not relabeled or overwritten. The first run after this update regenerates the selected inputs under the new recipe instead of silently reusing vectors with an older implementation fingerprint. Subsequent restarts reuse completed batches from the new recipe normally. Comparisons against earlier runs must acknowledge the changed execution policy; a small parity check is not a claim of globally bitwise-identical generation.

The real cached 4B model was checked on eight saved pages from the prior 2,048-token run, repeated three times with read-only database access and a 32 GiB GPU cap. Driver memory plateaued around 20 GiB, varying by 8 MiB after warm-up. All 24 outputs were finite; the largest component difference from the original saved embeddings was 3.7×10⁻⁷ and cosines were effectively 1. No inference results were saved by that diagnostic. The full 12-game run was not resumed automatically.

Optional offline GPU checks, using the existing ML environment and no downloads:

```sh
02_embeddingdataset/.venv/bin/python 02_embeddingdataset/diagnose_mps_memory.py \
  --case cleanup --iterations 60 --heads 4 --limit-gib 4
02_embeddingdataset/.venv/bin/python 02_embeddingdataset/diagnose_mps_memory.py \
  --case bucketed --iterations 60 --heads 4 --limit-gib 4
02_embeddingdataset/.venv/bin/python 02_embeddingdataset/tests/check_qwen_mps_memory.py
```

The first varying-shape diagnostic is expected to stop at its memory bound on an affected backend. These caps are diagnostic process limits, not changes to the normal embedding runner's memory allowance. No high-watermark limits are disabled. `tests/check_qwen_cached_mps.py` additionally checks explicitly selected saved documents against cached full-model weights; it requires `--db` and `--recipe-id` and never writes vectors.

Inspect saved inputs:

```sql
SELECT b.appid, b.batch_id, b.status, r.configuration_json,
       i.logical_id,
       json_extract(i.input_json, '$.review_text_token_count') AS page_weight,
       json_extract(i.input_json, '$.input_token_count') AS full_input_tokens,
       json_extract(i.input_json, '$.text') AS rendered_input
FROM embedding_batches AS b
JOIN embedding_recipes AS r USING (recipe_id)
JOIN embedding_inputs AS i USING (batch_id)
ORDER BY b.appid, b.batch_id, i.logical_id;
```

Retrieve a recorded template with `embedding_inputs.recipe_id → embedding_recipes.template_id → embedding_templates.template_id`. Original source text and game-field snapshots live in `embedding_batches.source_json`; page spans live in `embedding_inputs.input_json`.

The stored data supports the three comparisons in section 6 of the path-forward analysis:

1. Fresh individual-review embeddings, pooled equally per review.
2. The same fresh individual-review embeddings, pooled by original review-text token count.
3. Page embeddings, pooled by saved page review-text token count.

For a control review split across multiple inputs, first combine its chunk vectors into that review's representation; do not give it extra votes merely because it has multiple chunks. Then apply the equal-review or text-token-weighted policy. Jointly embedded pages are not algebraically equivalent to weighted individual embeddings.

This implementation prepares and generates these inputs/vectors. It does not replace the historical map or establish that paging improves semantic quality. The analysis pipeline now has an explicit [individual-experiment importer and matched embedding comparison](../review-clustering/README.md#import-and-compare-newly-generated-review-embeddings). It reconstructs per-review chunk grouping and preserves frozen membership; grouped-page recipes still require their own page-level analysis rather than pretending pages are independent reviews. Semantic evaluations need completed real-model batches and inspection of the resulting content and neighbors.

## Verification

Tests use temporary databases and a deterministic fake embedding model, without downloading models or touching dataset databases:

```sh
python -W error -m unittest discover -s 02_embeddingdataset/tests -v
```

They check original prefix text/tags, template validation, all five targets, exact source coverage, blank and duplicate reviews, oversized Unicode/sentence handling, real full-input budgets, seeded order, fixed control framing, additive schema, no historical backfill, atomic legacy links, fresh target/seed variants, preparation/resume, source changes, frozen selection, corruption rejection, model failure, CLI validation and Qwen revision/token/truncation guards. A separate local byte-level BPE smoke check exercised all five targets with special tokens; no Qwen weights were loaded. The existing review-aggregation test suite also passes.
