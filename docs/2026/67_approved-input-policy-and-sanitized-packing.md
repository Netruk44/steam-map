
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Approved input policy and sanitized packing

Current workflow update: [document 75](75_preflight-input-preparation.md) consolidates classification in preflight/`review_inputs.py`. Packing and embedding now consume recorded decisions without running classifiers or requiring completed check records. The application evidence below is historical.

Date: 2026-11-11

The reviewed Unicode policy is now applied to `datasets/2026-mid-refresh/outputs/catalogue-v1`. Normal packing and embedding reconcile incoming review versions automatically. This implements the explicit approval to quarantine above-threshold drawing/non-word candidates and use sanitized text for embedding inputs.

## Applied decision

The [v2 audit](66_unicode-threshold-and-sanitization-drafts.md) identified 25,831 candidate reviews. We quarantined the 25,622 matching `drawing_dominated_review` or `nonword_dominated_review`. The generic ratio is strictly **greater than 75%**, with the existing minimum-size and grapheme rules. The separate drawing rule remains as reviewed. The 209 mark-only candidates were retained for sanitization rather than discarded.

The database retains all **7,618,141 raw review rows**. Including the earlier 72 exclusions, there are now **25,694 quarantined versions** and **7,592,447 primary reviews**. The new quarantine affected 14,767 games. Source revision remains 3.

The approved sanitizer registered **314 retained derived review versions**; one becomes empty and is omitted from packing. Initial activation reused 7,592,112 exact audit-negative checks and processed 335 other source versions. Sanitization/check activation invalidated another 301 games (which can overlap quarantine-affected games). It did not generate embeddings or rewrite existing map exports.

Activation evidence is retained at:

- Policy SHA: `d3fb615fd995898403d20a49af8fe15acb924b639329a32e281bda63f6bbc7a0`.
- `datasets/2026-mid-refresh/outputs/catalogue-v1/input-policy/<policy-sha>/activation.json`.
- Quarantine batch `774bbbd292dcb02c98a3a1f172233f628795667460463b6e74a58d7bb08e9e0f` under the same run's `quarantine/` directory, with the approved panel, raw evidence, manifest and application result.

## Normal operation

Run the same packing and embedding commands used previously:

```sh
DATASET_DIR=datasets/2026-mid-refresh/outputs/catalogue-v1

02_embeddingdataset/.venv/bin/python -u 13_review-pipeline/pack.py \
  --run "$DATASET_DIR" --workers 8 --token-batch-size 128

02_embeddingdataset/.venv/bin/python -u 13_review-pipeline/embed.py \
  --run "$DATASET_DIR" --batch-size 2 --max-batch-tokens 4096 --lookahead 128 \
  --inference-process isolated --worker-recycle-gib 24
```

Each entry point reconciles new/edited source versions against the persisted approved policy before its own stage. It does not require the preceding stage to be complete. `embed.py` consumes currently packed pages; it does not run packing itself. Repeat normal pooling and export afterward to refresh the map from available embedded pages.

After importing sources through the existing source-sync command, an optional model-free step can apply the same policy before segmentation, avoiding generation for newly quarantined reviews:

```sh
02_embeddingdataset/.venv/bin/python -u 13_review-pipeline/review_inputs.py --run "$DATASET_DIR"
```

Use the embedding environment: the approved detector/sanitizer implementation and Unicode/runtime identity are verified. No new packages or environment were installed for this change. The standalone checker is optional; packing and embedding call it automatically. Input checking uses `tqdm(smoothing=0)` and the shared throttled progress reporter, including final error/interruption writes.

The policy was activated once using `activate_inputs.py --run ... --report .../input-quality-audit-v2`. Ordinary reruns do not require activation or another full audit. Preflight reports alone still do not enable an unapproved production policy on other datasets.

## Versioning, provenance and cache reuse

Schema 5 adds approved policies, exact checked review versions, derived text and explicit restoration overrides. Raw reviews and segmentation offsets are unchanged. Each derived record binds its source ID/hash, sanitized text/hash, removed spans and retained source-to-derived mapping to the approved policy. Historical transformations remain evidence when a source changes.

Packing projects existing source cuts into derived text. Empty derived sections are omitted; an empty review contributes no input. Page membership retains original source spans plus derived coordinates, hashes and policy identity. Token budgets and pooling weights count the actual sanitized snippet text. The encoder consumes the resulting page body and does not sanitize it a second time.

The fixed shuffle/512-token packing recipe and frozen encoder model/template/config remain unchanged. Input-policy provenance is recorded separately. Only affected games lose current pages/profiles; their prior vectors remain in the content-addressed cache during repacking. A new rendered page requires embedding; an identical page can reuse its existing vector. Quarantine itself does not erase raw sources, attempts or historical cached embeddings. The subsequent [automatic vector cleanup](68_unused-vector-cleanup.md) removes vectors still unreferenced after successful packing, unless explicitly retained. Existing exported maps remain on disk until the normal export is rerun.

Checking and packing revalidate exact source hashes and policy identity before committing. A source edited during a check is deferred; unchecked current versions are omitted until checked, without blocking other sources. New valid checks invalidate affected games so later normal packing incorporates them. Complete flags never suppress new work. Forks inherit the policy/check/transformation/allow records.

An explicit `quarantine.py restore` records an allow override for that exact source hash and active policy. The next check still sanitizes it when necessary but does not immediately re-quarantine it. A changed source body is checked anew. This keeps approved automatic quarantine reversible.

## Validation

The existing regression suite passed **105 tests** in the map environment. The embedding environment passed **20 Unicode audit tests**, **8 sanitizer tests**, and **8 new approved-input integration tests**. The latter cover normal pack/embed entry points, clean bodies/weights, raw/derived provenance, selective invalidation, exact cache reuse, new/edited sources, concurrent edits, empty results, activation idempotency, restores and forks. These use injected embeddings rather than GPU inference.

A tokenizer-only production check prepared pages for Satisfactory, Mortal Kombat 11, Factorio and Dyson Sphere Program without loading model weights or writing production pages. It verified rendered hashes, member weights and current policy state. Satisfactory review `526870-153423546` contributes **10 clean content tokens**, compared with **4,751 raw tokens** in the earlier audit. All prepared Factorio and Dyson Sphere Program pages matched existing cached inputs. Evidence: [validation.json](../../experiments/2026/input-quality/outputs/production-input-policy-v1/validation.json).

A subsequent unchanged production check completed with zero new checks, sanitizations, quarantines or invalidations. Full repacking and new embedding generation remain the user's next normal pipeline invocations; this validation makes no GPU throughput or post-change map-quality claim.
