
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Consolidate input screening in preflight

2026-11-12. The user requested that compressibility, Unicode/sanitization and token-density classification belong to the preflight/input-preparation and quarantine step. Packing and embedding should consume available recorded decisions without initiating classification or requiring completed check records.

## Normal workflow

After importing newly fetched reviews into the existing catalogue, apply standing approved policies with:

```sh
DATASET_DIR=datasets/2026-mid-refresh/outputs/catalogue-v1
02_embeddingdataset/.venv/bin/python -u 13_review-pipeline/review_inputs.py --run "$DATASET_DIR"
```

This performs the incremental lower-compression, Unicode/sanitization and token-density checks, in that order, and applies approved quarantines. It reuses unchanged source-version decisions. For the quality/context reports as well, use the existing `preflight.py --run "$DATASET_DIR"` command instead; it runs the same preparation before reporting. Explicit `quarantine.py apply/restore` continues to manage reviewed source exclusions and restoration overrides. Policy activation remains a separate one-time action for an explicitly approved dataset.

Then use the usual segmentation/resolution, packing, embedding, pooling and map-export commands. Preparation can run before segmentation to avoid generating sections for newly excluded reviews; it can also run after segmentation and invalidate the affected packed inputs. No upstream stage needs to be 100% complete to run another stage.

## Changes

- Removed automatic `review_inputs.reconcile()` calls from `pack.py` and `embed.py`.
- Removed compression/token-density check prerequisites and the `review_input_checks` inner join from packing source selection. Available accepted/unresolved segmentations are included unless the exact source version is quarantined. A pending quality check does not itself exclude a review.
- Packing still uses an existing sanitizer transform only when raw source hash and active sanitizer policy match. Otherwise it uses the current raw source. Historical transforms cannot attach to edited reviews. Existing quarantines, empty sanitized-input handling, page budgets and source-signature checks remain effective.
- Embedding consumes existing packed pages and maintains its usual model/runtime, vector-validation, cache-reuse and batching behavior. It does not scan raw reviews for input quality or create quarantine/sanitization decisions.
- Completing a retained check with unchanged effective text does not invalidate pages/profiles. New quarantines and applicable sanitization changes still invalidate affected games, so the next normal packing pass incorporates those decisions. Removed activation-time invalidation based solely on missing check records.

If preparation is skipped or incomplete, packing uses currently available decisions and may include unscreened raw text. No preview mode, completion gate or new command flag is introduced. Run preparation again after subsequent imports/edits to update decisions; later packing and embedding reruns reuse unchanged work normally.

The frozen embedding recipe, existing policy records/hashes, thresholds and quarantined source versions are unchanged. No production database preparation, packing, model inference or embedding is launched by this code update.

## Verification

Regression tests exercise pending long reviews under active compression/token-density policies, pending Unicode review edits with historical sanitizer records, raw-source inclusion in packed membership, no classifier calls from packing/embedding, and explicit preparation afterward invalidating excluded/sanitized inputs. Additional cases verify that retained checks preserve packed pages/profiles. Existing tests cover sanitized provenance, normal preflight application, policy coexistence, restores, interruption/resume and source edits during classification.

All **30 focused policy integration tests passed** in the existing embedding environment: ten compression, eleven token-density and nine Unicode-input tests. The full map-environment suite discovered **176 tests: 137 passed and 39 regex-dependent tests were skipped**. `git diff --check` passed. Validation used isolated synthetic databases and injected inference/tokenizer outputs; no production processing was run.
