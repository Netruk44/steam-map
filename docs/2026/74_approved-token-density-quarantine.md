
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Approved token-density quarantine

Current workflow update: [document 75](75_preflight-input-preparation.md) consolidates classification in preflight/`review_inputs.py`. Packing and embedding consume recorded decisions without running classifiers or requiring completed check records. Thresholds, existing quarantines and the initial application results below are unchanged.

2026-11-12. The user approved excluding the complete reviews from the [token-density candidate report](../../experiments/2026/input-quality/outputs/token-density-catalogue-v1/index.html), including useful tables or prose mixed with technical dumps or large pictures. Their purpose here is to describe games for similarity embeddings; retaining these mixtures can instead make formatting, encoded data or engine diagnostics dominate. No span extraction is introduced.

## Rule

For each exact raw review version, measure the effective whole-review text **after existing approved sanitization**:

1. If the effective text is shorter than **1,024 UTF-8 bytes**, retain it without tokenization for this rule.
2. Otherwise count content tokens with the frozen embedding tokenizer, with **no heading, special tokens, padding or truncation**.
3. Quarantine the whole raw review version when **tokens / effective UTF-8 bytes > 0.5**. Exactly 0.5 is retained.

The byte denominator avoids the observed character-count penalty on Chinese. This does not claim that every high-density review is incomprehensible. Numerical tables, technical dumps and prose mixed with art are intentionally accepted exclusions under this approved policy. Short inputs remain exempt; existing Unicode and lower-compressibility policies still apply independently.

The rule is implemented in [token_density_rule.py](../../03_review-inputs/lib/token_density_rule.py). Its versioned record includes the threshold, byte minimum, counting contract, frozen tokenizer model/revision/hash, active sanitizer identity and rule implementation hash. A tokenizer/sanitizer/rule mismatch requires an explicit policy migration. The existing sanitizer and lower-compression policy records remain unchanged.

## Catalogue application

Applied to `datasets/2026-mid-refresh/outputs/catalogue-v1`:

| Result | Count |
|---|---:|
| Raw-long review versions checked | **852,019** |
| Newly quarantined exact versions | **1,018** |
| Affected games/apps | **942** |
| Stale source versions encountered | **0** |
| Raw review rows retained | **7,618,141** |
| All quarantined versions including previous policies | **31,141** |
| Remaining primary reviews | **7,587,000** |

The new exclusions are approximately **0.0134% of stored reviews** (0.1195% of the audit's 851,918 eligible effective long inputs). They include the DDLC PNG-like source, Bloons serialized source, Pixel Composer encoded source, SnowRunner tire table and Dust to the End Unity dump. The five inspected bilingual controls remain eligible. This is not a claim that every excluded source lacks useful prose; whole mixed reviews were explicitly approved for exclusion.

Policy SHA: `b6e67f97a1dc9b944428b0fcf9867e3b489fe7408e95bc827d04bec42c9034d2`.

The production checker independently retokenized the current inputs rather than blindly applying historical candidate IDs. It took **470.4 seconds**, including the catalogue-wide segmentation-count refresh performed after the bounded writes. The token/check pass itself took approximately **400.3 seconds**. No embedding weights were loaded. Policy evidence is saved under `token-density-policy/<policy-sha>/policy.json` in the run directory, and source decision evidence is in the existing `quarantine/<batch>/` ledger directories.

## Incremental processing

[token_density_inputs.py](../../03_review-inputs/lib/token_density_inputs.py) uses schema **7**, adding `review_token_density_checks`. Each check binds review ID, exact raw hash, effective-input hash and token-density policy SHA, and records effective bytes/content tokens. A raw-long source whose sanitized text drops below the minimum receives an explicit retained check without tokenization.

The normal entry point remains:

```sh
02_embeddingdataset/.venv/bin/python -u 13_review-pipeline/review_inputs.py \
  --run datasets/2026-mid-refresh/outputs/catalogue-v1
```

Normal `preflight.py`, `pack.py` and `embed.py` call the same standing policies. The order is lower-compressibility checks, Unicode/sanitization checks, then token-density checks. Preflight still reports context/quality candidates afterward; unconfigured datasets remain report-only. None of these normal commands automatically enables a policy that has not been explicitly activated.

One-time activation for an approved dataset uses:

```sh
02_embeddingdataset/.venv/bin/python -u 13_review-pipeline/token_density_inputs.py \
  --run datasets/2026-mid-refresh/outputs/catalogue-v1 --activate
```

Reruns check additions/edits and reuse unchanged checks. Packing omits unchecked long versions until their exact effective input is checked. Sources are hash-validated before tokenization and revalidated, along with active policy identities, inside the write transaction. Concurrently edited versions are deferred to the next invocation. Tokenization takes place outside the writer lock; checks/quarantines commit in batches of **at most 100 reviews**. Interruption preserves completed batches. Progress uses `tqdm(smoothing=0)` and shared throttled JSON reporting with forced terminal writes.

Initial activation invalidates only games with excluded reviews. Later checks also invalidate a game if packing under this policy could previously have omitted the unchecked source. Raw review text, segmentation attempts/history, sanitizer transforms and cached vectors remain retained. Quarantine evidence stores raw and effective text, hashes, measurements and reason. Existing exported maps are not rewritten. Normal packing rebuilds affected games and its existing cleanup may then remove obsolete cached vectors.

`quarantine.py restore` records an explicit allow override for the exact raw hash and every active policy, including token density. The next normal check does not immediately re-quarantine that restored version; edited text is a new source version and gets checked again. Forks copy the policy, checks and overrides. `status.py` reports the active token-density policy and latest counters.

## Validation

All **10 focused tests** pass in the embedding environment. They cover the strict cutoff and UTF-8 minimum; sanitized and subminimum effective input; preservation of raw text/vectors and unaffected pages; cached reruns; new/edited sources and packing guards; normal packing/embedding/preflight entry points; interruption/rollback/resume with terminal progress; restore/fork behavior; policy mismatch rejection; source changes during tokenization; and coexistence of all three active policies in the normal checking order. They use isolated synthetic catalogues and injected token counts, without model weights. The broader map-environment regression run passed **172 tests, with 37 expected skips**, before the final Unicode-coexistence test was added. All nine existing lower-compression integration tests also pass in the embedding environment.

The [production verification](../../experiments/2026/input-quality/outputs/approved-token-density-v1/validation.json) confirms:

- Exactly the independently audited **1,018** source versions were quarantined, including all target/table/dump examples; all selected raw hashes and evidence files match.
- All **851,918** effective long-input byte/token measurements exactly match the independent audit. The other **101** raw-long sources sanitized below the minimum were retained without tokenization for this rule.
- All **942** affected apps have no stale current pages, packed-game markers, profiles or profile-input records.
- All **136,818 unaffected pooled profile vectors** checked against the baseline are unchanged, and all **1,329,961 cached page vectors** remain present.
- Raw review count, prior policies and encoder/page recipe metadata are preserved. The five bilingual controls remain primary. Source revision stays **3**; quarantine revision is **888**, reflecting bounded committed exclusion batches.

An [unchanged production rerun](../../experiments/2026/input-quality/outputs/approved-token-density-v1/unchanged-rerun.json), with tokenization calls set to raise if attempted, completed with **zero checks, tokenizations, quarantines or invalidations** and an unchanged quarantine revision. This validates reuse through the actual normal checker. The initial application counters are preserved under `token-density-policy/<policy-sha>/activation.json`; normal progress/status report the latest invocation.

Packing, embedding, pooling and map export remain under the user's control. No replacement model generation process is started by applying this policy.
