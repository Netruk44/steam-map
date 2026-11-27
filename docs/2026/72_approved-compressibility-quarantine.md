
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Approved highly-compressible-review quarantine

Current workflow update: [document 75](75_preflight-input-preparation.md) consolidates classification in preflight/`review_inputs.py`. Packing and embedding consume recorded decisions without invoking these checks or gating inputs on check completion. The original application evidence below is retained.

2026-11-12. Implements the user's approval to exclude whole reviews containing extreme repetition or redundant whitespace, even where meaningful prose is also present. The user explicitly declined an incompressibility/upper-ratio exclusion. Alternatives for binary-looking/technical inputs remain separate future work.

## Approved rule and application

For each exact **raw review version**:

1. Encode the original text as UTF-8, without normalization or prior sanitization.
2. If it is shorter than **1,024 bytes**, retain it without a compression check.
3. Otherwise compress with **zlib level 1**, including the normal zlib wrapper.
4. Quarantine if compressed bytes / original bytes is **strictly below 0.10**. Exactly 10% is retained.

There is **no upper-ratio quarantine**. New compression reports also disable upper flags by default; explicit `--high` remains available for report-only historical exploration. Raising an upper cutoff can never enable an upper-ratio production exclusion.

Applied to `datasets/2026-mid-refresh/outputs/catalogue-v1` using its completed whole-catalogue audit:

| Result | Count |
|---|---:|
| Newly quarantined exact review versions | **4,429** |
| Affected games/apps | **4,035** |
| All quarantine entries including previous decisions | **30,123** |
| Raw review rows retained | **7,618,141** |
| Current primary reviews | **7,588,018** |
| Previously inspected upper-ratio reviews still eligible | **277 / 277** |
| Exact reviewed compression checks reused | **856,448** |

The mixed Fargone, Narita Boy and Project Highrise examples were excluded, consistent with the approval. The DDLC PNG-like review `698780-152733180`, Bloons `979060-204895435` and Pixel Composer `2299510-167504404` remain primary. The existing Unicode/sanitizer policy is unchanged, as are the frozen packing/encoder configuration and embedding runtime. Quarantine removed no raw reviews, historical attempts, transformations or cached vectors. Affected current pages and pooled profiles were invalidated and will rebuild through normal processing.

Policy SHA: `e972d7c1283d2ff0ff69dedeff3cc3fe2b31c65020cee59eace6de884da0595d`.

Initial decision batch: `334b34c81d84d705cfad1321d6e544493a73848c372febb7d0d9d60a876b49a3`.

The initial activation record is under `compression-policy/<policy-sha>/activation.json` in the run directory; raw source evidence, the selected low-only panel, decision manifest and result are under `quarantine/<batch>/`. Source revision stayed 3; quarantine revision became 4.

## Normal commands and incoming data

The one-time approval has already been performed:

```sh
02_embeddingdataset/.venv/bin/python -u 13_review-pipeline/approve_compression.py \
  --run datasets/2026-mid-refresh/outputs/catalogue-v1 \
  --report datasets/2026-mid-refresh/outputs/catalogue-v1/compression-audit-v1
```

Do not repeat approval for normal refreshes. Normal `pack.py` and `embed.py` call the approved compression checker before the existing Unicode checker. New/edited long reviews are checked by source ID/hash and policy identity; unchanged measurements are reused. No upstream-completion flag prevents processing available data. An arriving long source is omitted from packing until checked, then its game's old packed membership is invalidated so a rerun incorporates it. Short sources require no stored compression decision. A rerun of the production checks after activation found **zero** new compression checks/quarantines/invalidations and **zero** new Unicode/sanitization work.

To check imported reviews before segmentation and avoid generating partitions for excluded inputs, use the existing model-free entry point:

```sh
02_embeddingdataset/.venv/bin/python -u 13_review-pipeline/review_inputs.py \
  --run datasets/2026-mid-refresh/outputs/catalogue-v1
```

Use the documented embedding environment so the approved compressor/Unicode/runtime identities match. Each checker uses `tqdm(smoothing=0)` and throttled JSON progress with terminal writes. Compression approvals and checks hold their own stage lock. Exact-body check results bind the approved rule, not the earlier exploratory report's upper threshold.

Schema **6** adds `review_compression_checks` for eligible long source versions. `compression_policy` is a separate versioned record alongside the original `input_policy`, avoiding changes to existing sanitized-text provenance. The current policy records implementation and zlib runtime identity. Forks copy the policy/check registry and generic explicit-allow overrides. `status.py` reports `compression_inputs`, its latest counters and the active compression policy.

An explicit `quarantine.py restore` records an allow override for the exact source hash and each active policy, and clears its checks for re-evaluation. Later normal checks do not immediately re-quarantine that restored version. Edited content is a new version and is checked afresh. Historical quarantine evidence remains retained.

Next processing is the normal sequence: **packing → embedding → pooling → map export**. Packing reconstructs affected games and then runs its normal unused-vector cleanup. Unchanged current inputs remain reusable; new page bodies need new vectors. Existing exported maps remain unchanged until the normal export is rerun.

## Lock incident and correction

The initial application used the existing quarantine helper, whose catalogue-wide segmentation-outcome recount occurred inside its write transaction. This held SQLite's writer lock long enough for the concurrently running embedding process to hit `OperationalError: database is locked`. Its previously committed vectors were preserved; the initial uncommitted embedding batch can be regenerated on resume. The vector cache had **1,329,961** rows afterward, compared with **1,329,909** immediately before application; quarantine did not delete vectors.

The helper now validates the panel before any changes, then applies exclusions/restorations and associated game invalidation in **at most 100-review transactions**, rechecking source hashes under the writer lock. Completed batches remain durable on interruption, and reruns finish the remaining entries idempotently. A catalogue-wide recount runs **after commit**, outside the writer lock, followed by a short metadata write. Automatic compression checking also uses bounded 100-review transactions. Quarantine progress includes forced terminal error/interruption writes.

The user elected to handle resuming embedding. **Embedding was left stopped; no replacement process or model load was started.**

## Validation

[Production verification](../../experiments/2026/input-quality/outputs/approved-compression-v1/validation.json) checks all 4,429 selected low-ratio sources against the exact current quarantine ledger/raw hashes; all 277 upper sources remain primary. It verifies the three deferred binary/technical examples, the mixed-content examples, source population, preserved Unicode policy/model recipe/runtime, retained vectors and absence of stale current pages for affected games.

The map environment passed **163 discovered tests: 126 passed and 37 regex-dependent cases skipped**. The embedding environment passed all **nine** approved-compression tests, including Unicode coexistence, and the existing eight approved-Unicode tests. The lower-tail suite covers the UTF-8 minimum and strict threshold, whole-review exclusion of mixed prose, upper-source retention, normal pack/embed entry points, additions/edits, stale concurrent source changes, interrupted transactions, restoration/reapproval and forks. Two added quarantine tests prove another connection can write before the expensive count refresh and prove interruption preserves completed bounded batches. Existing quarantine tests continue to validate rejection of an invalid panel before any exclusions are committed.

The final verification loaded no model weights and generated no production pages, embeddings or projections. It does not predict map placement after the remaining embeddings and repacking complete.
