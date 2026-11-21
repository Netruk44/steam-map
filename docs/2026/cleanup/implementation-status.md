# Cleanup implementation results

Implemented locally on November 14, 2026, following the user's authorization.
The active processing database is **`datasets/2026-mid-refresh/source.db`**.
The disposable earlier contents were replaced only after full catalogue parity.
`datasets/__source/source.db`, its directory/sidecars and the live fetcher's entire
`01_gamedataset` runtime were neither opened for cleanup nor changed/moved.

## Data and source refreshing

The authoritative catalogue was copied from a consistent standalone recovery
snapshot into a fresh resumable candidate. Every migrated record was compared,
including all vector/profile payload checksums and all recipe/policy/evidence data.
The [full validation](catalogue-validation.json) covers:

| Preserved state | Rows |
| --- | ---: |
| Games | 287,881 |
| Reviews | 7,721,896 |
| Segmentation attempts | 8,729,964 |
| Selected segments | 7,721,350 |
| Pages | 1,791,951 |
| Cached vectors | 1,570,142 |
| Game profiles | 148,266 |
| Exact-version quarantines | 31,633 |
| Sanitizer transforms | 321 |
| Active policies | 3 |

All other tables also passed exact parity; no policy activation was replayed, no
vector pruning or compaction was run on the main dataset, and no production model
work was regenerated. The current pending page-input count is 219,201, as before
cutover. Catalogue-derived raw records explicitly record that original full Steam
response payloads were unavailable. A later deliberate source refresh can fill them.

The current corpus contains 1,869 recommendation IDs shared across two apps.
Composite working raw keys preserve both existing app/review cases. The archive
and writable 2025 fixture retain their original raw key schemas.

The [cutover record](cutover.json) records the UUID, active filename and upstream.
Before replacement, the selected files had no open handles; the candidate was
checkpointed and closed as a standalone file. The original catalogue at
`datasets/2026-mid-refresh/outputs/catalogue-v1/pipeline.sqlite3` and recovery
snapshot at `datasets/2026-mid-refresh/cleanup-recovery/catalogue.sqlite3` remain
available. Retain both during the initial use of the migrated dataset; removal
is a later explicit retention decision.

`tools/refresh_source.py --db DEST [--source-db UPSTREAM]` imports supported raw
appdata/reviews with read-only/query-only upstream access and bounded destination
commits. Omitting `--source-db` uses the destination's remembered upstream, currently
`datasets/__source/source.db`. The writable destination always remains explicit.
Ordinary processing never follows that pointer. Missing IDs are retained;
blank edits deactivate inputs; recorded population limits are respected.
Interrupted imports preserve lineage and do not adopt a new default prematurely.
No actual import from the live archive was run during cleanup.

The [storage contract](storage-contract.md) documents canonical raw tables,
namespaced state, transactional dirty-key/version checks, history and resources.
Full status output before/after the view optimization is identical. Measured
elapsed status time fell from 256.260 to 15.357 seconds on sequential local runs;
this is an operator-query observation, not a controlled cold-cache model benchmark.

## Commands and layout

Stages 02–08 now have independent root commands, READMEs, setup scripts, pinned
requirements and freshly created final-path environments. The root
[workflow instructions](../../../readme.md) use explicit `--db` commands.
Private implementations/resources moved to their stages or shared contracts;
production commands have no import fallback into experiments or legacy products.
The exact sampler, vendor modules, tokenizer/input rules and approved policy
fingerprints were retained. All three policies match the final tokenizer runtime.

The [layout report](layout-validation.json) records 418,583 moved files including
ignored study outputs/caches, and 462 tracked files verified byte-for-byte during
relocation. The [move manifest](move-manifest.json) and [relocation index](relocation.md)
locate research by year/subject and retired search products under `legacy/search`.
Thirty-eight moved report-output symlinks resolve. Historical frozen artifacts
and command blocks were preserved; Markdown links were retargeted separately.
An explicit historical compatibility-workspace tool is available.

Map export now supplies `coming_soon` metadata and compressed hashed lazy filter
indexes from the same eligible exported snapshot. Static builders live in stage
08. The maintained viewer/pin storage and historical map datasets remain in
`12_plotly-map`; no deployment was performed.

## Verification

- **186 existing pipeline tests:** passed across the final map and tokenizer
  environments. The map run's 39 regex-related skips are covered by the separate
  30 input-policy and 28 quality/sanitizer tests, all passing.
- **25 new direct-storage/workflow/raw-tool tests:** pass across both environments;
  each environment's one dependency-specific skip is covered by the other.
  These include source edits/rollback/REPLACE, stale results, shared occurrences,
  read-only remembered refresh, blank/backfilled/scoped inputs, concurrent source
  snapshots, interrupted refresh/migration, protected aliases, report destinations,
  namespace/idempotency, restored policies, no-op work and export ownership.
- **19 preserved Plotly Python tests:** 17 archived bounded-map tests and two active
  filter-index builder tests pass. Both viewer JavaScript suites pass.
- **Legacy migration:** full before/after hashing of all legacy embedding payloads,
  schema/count parity and repeated additive initialization passed on the authorized
  writable `qwen3-4b` fixture. Its old vectors remain separate and are not represented
  as completed current pipeline work. See [legacy validation](legacy-validation.json).
- **Real MPS embeddings:** two migrated cached pages reproduce their 2,560-dimensional
  vectors exactly, with cosine 1 and maximum absolute error 0. This check made no
  processing-data writes. See [real-model check](real-embedding-validation.json).
- **Real MLX/local DB-only round trip:** two bounded review cases match reference
  segmentation offsets. Final stage CLIs pack, embed and pool them; only the DB
  crosses two clean-location handoffs. Completed records survive no-op local resume,
  and repeated export reuses coordinate bytes. See [portable workflow](portable-workflow-validation.json).
- **Browser/static host:** actual Plotly rendering, search/app identity, persistent
  pins after clear/reload, lazy year/platform/tag categories, filter/reset behavior
  and 1280×720 / 390×844 layouts passed on the bounded export. An old development
  origin had stale cached modules; a fresh origin loaded the current files. Both
  temporary loopback servers were stopped. See [browser validation](browser-validation.json).
- All 22 final root Python entrypoint help commands succeed. Environment inventories,
  setup paths, production Python syntax and Git whitespace checks were verified.

## Collector cleanup after the refresh

On November 21, 2026, after the user confirmed the refresh had finished, package I
moved the collector implementation to `01_gamedataset/lib/`, archived the notebook,
and added the standard `setup.sh` and dependency lock. The existing `.venv` stayed
in place. A fresh environment built offline from verified local wheels and passed
the 16 collector tests. A mocked fetch and refresh on temporary databases also
verified new and edited reviews, metadata and sentiment, and an unchanged raw
source during import. No live fetch or archive import ran as part of this work.

## Explicit remaining boundaries

A remote host was not supplied: the serial round trip was local Apple Silicon.
CUDA segmentation is unsupported, and switching a device-pinned embedding recipe
to CUDA requires a separate compatibility decision. No remote/backend or full-corpus
throughput acceptance is claimed. Normal main-dataset processing and a future live
archive import remain deliberate user operations, ready through the new commands.
