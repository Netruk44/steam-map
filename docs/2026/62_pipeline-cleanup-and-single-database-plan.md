
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Pipeline cleanup and single-database migration plan

Planning date: **2026-11-09**. Current-state review: **2026-11-14**, against repository commit `4eeb7c4` and the user's operational update. Status: **implementation authorized and executed; see [results](cleanup/implementation-status.md)**.

Refresh-contract follow-up: inspected catalogue metadata read-only after the user clarified that `__source` is the raw Steam archive. The live source DB was not opened. The catalogue's completed import **4** and `latest_source_path` both identify `datasets/__source/source.db`; its original import used the mid-refresh source. The user subsequently confirmed that the old mid-refresh `source.db` contents, including embeddings, need not be preserved: **the current catalogue is the migration authority**.

This document was initially a review-only proposal. The user subsequently authorized implementation. The migration, cutover, directory moves and local acceptance checks are recorded in [implementation results](cleanup/implementation-status.md). The original working tree was clean. Historical reports describe jobs that were running when written; they are not current process-status evidence.

### Operational boundary for this cleanup

- **Inactive migration input:** `datasets/2026-mid-refresh/outputs/catalogue-v1/`, including its processing DB, frozen assets, policies, evidence and exports. The user confirms no work is currently running on this dataset. Recheck for writers when implementation starts; there is no known mid-refresh job to stop now. The old `datasets/2026-mid-refresh/source.db` is disposable and may be replaced by the validated catalogue-derived dataset; its rows and old embeddings have no migration-parity requirement.
- **Writable legacy validation dataset:** `datasets/qwen3-4b/embedded.db` is a fully processed legacy dataset from 2025, per the user, who has other copies/backups and explicitly permits modifying this local copy during cleanup implementation. Use it for real legacy-schema/embedding compatibility checks without another permission step or a mandatory full preservation copy. This planning review does not modify it. This permission does not extend to `__source` or to mixing legacy vectors into the current catalogue's representation.
- **Protected live ingestion:** `datasets/__source/source.db` is receiving a live review refresh. Leave the DB, WAL/SHM companions, directory and live job untouched. Do not migrate, rename, replace, checkpoint, vacuum, back up, add tables/triggers to, or merge from/into it as part of cleanup. This review does not open that DB. Exclude `datasets/__source/` from bulk moves, inventories that open DBs, backup/cleanup scripts and default discovery.
- **Keep the live fetcher's dependencies stable:** retain `01_gamedataset/` code, helper paths, environment, credentials and launch paths while this refresh is running. Any fetcher refactor that could affect it is a separate deferred work package. Do not restart or redirect the job to make cleanup possible.
- **Recommended destination:** build and validate a fresh candidate such as `datasets/2026-mid-refresh/dataset.db` from the current catalogue's committed corpus, app metadata and processing state. Do not copy/merge the old mid-refresh raw DB or preserve its old embedding tables. Inventory source fields the catalogue never retained rather than inventing complete Steam payloads; retain exact known raw text and recorded metadata, with explicit completeness/provenance. Keep the catalogue and its backup as recovery inputs. The validated candidate may replace the inactive mid-refresh `source.db` at cutover, or remain at the candidate path; the chosen filename is not a recipe identity. There is one active processing DB and a separate supported read-only upstream archive.

The live refresh may continue throughout the mid-refresh migration and most repository cleanup. Implement and test the supported read-only refresh operation during cleanup, using fixtures; invoking it on the live archive is a separate ingestion operation. Never replace the migrated DB wholesale with a raw fetch DB and thereby lose its derived state. Remembering `__source` as an upstream location is allowed; inferring it as a writable target is forbidden.

## 1. Intended outcome

Restore the original repository contract: **the same processing database file moves through independently runnable, incremental processing stages**. A command should accept `--db /path/to/whatever.db` and operate on that file directly. Renaming a processing DB must not require a new dataset, a special import, or recomputing compatible results. The raw `__source` archive has a separate role: it stores fetched Steam records and fetch bookkeeping, and receives no derived processing tables, sanitization, quarantine, vectors or processing migrations. Only deliberate Steam-ingestion commands update its raw records as Steam adds/changes data.

The desired main path is:

```text
Steam fetching → __source raw archive (Steam-ingestion writes only)
                         │
                         │ explicit refresh; upstream opened read-only
                         ↓
                 chosen processing .db (all processing writes here)
                         ↕
              tags / approved input preparation
                         ↓
segmentation → snippet paging → page embedding → game pooling → Plotly export/viewer
```

Raw Steam records, processing state, source versions, recipe/configuration identities, segmentation evidence, page membership, embeddings and pooled profiles belong in that database. Downloadable models, tokenizers, code, assets and environments can remain external. Small dataset-specific configuration such as the exact chosen template text can be recorded in the DB without requiring every asset's bytes to be embedded there.

The portability test is **copy DB to a remote GPU host → prepare that step's environment/download its recorded dependencies → process pending work → copy DB back → resume locally**. This must not require a second processing database or an unrecorded adjacent catalogue directory.

Keep the numbered-directory distinction: **01–09 are processing steps; 10 and above are user-facing products**. A processing root should contain its README, supported entry points, per-step `requirements.txt`/locks and optional environment/model setup scripts. Step-specific `.venv/`, implementation, resources and tests can live inside that step. Experiments must not be intermingled with the normal commands.

The static Plotly map is the maintained user-facing output. Mark the Flask API, React search interface and old search/index CLI code as **legacy**, with no obligation to keep an embedding-model server running. Any future local/browser semantic search is a separate optional investigation.

This is a storage and organization change. It does **not** select a new representation or change segmentation, sampling, weighting or map settings.

## 2. What exists today

### Two databases and a required refresh hop

The original fetched copy lives in `datasets/2026-mid-refresh/source.db`. Current processing instead opens `datasets/2026-mid-refresh/outputs/catalogue-v1/pipeline.sqlite3` and loads required frozen assets from that catalogue's `assets/` directory. The **separate** live Steam-refresh target is `datasets/__source/source.db`; this cleanup does not open it as a migration input or write target.

Read-only catalogue inspection confirmed `latest_source_path` and `snapshot.source_path` point directly to `datasets/__source/source.db`; completed source import **4** used it. Imports 1–3 used the mid-refresh raw copy, and `original_snapshot.source_path` still records that origin. Therefore current `sync.py --run CATALOGUE` without `--db` reads `__source`, not the older raw copy. It opens that source with SQLite `mode=ro` and `query_only=ON`, and writes imported state to the catalogue. `segment.py --run` alone does not import; its explicit legacy `--db ... --run ...` combination does.

[`source_sync.py`](../../tools/legacy_catalogue/source_sync.py) copies source rows into separate `games` and `reviews` tables. It detects new/edited text, archives prior selections, and invalidates affected pages/profiles. [`common.connect()`](../../shared/pipeline/common.py) takes a catalogue directory and appends `pipeline.sqlite3`; it does not accept the original fetched DB as the processing database. This is why a source merge was invisible to `segment.py --run ...` until a separate refresh occurred.

Useful properties of this arrangement are source isolation, resumability, historical evidence, and frozen recipe assets. Those properties do not require a permanently separate database. Namespaced tables, versioned inputs, short transactions and configuration/asset identity records can provide them inside the dataset DB. Normal WAL read/write overlap supports this design; serialized writes are an operational consideration, not a reason to retain the extra catalogue by default.

### Repository inventory

A filesystem-only inventory on November 14 found **14 numbered directories, 324 files immediately inside them, and 223 top-level Python files**. `13_review-pipeline` now has **68 root Python files**, rather than 53. These are local inventory counts, including ignored/generated files where present, not deletion targets. No database scan or model run was needed.

### Changes since the original proposal

| Current addition/change | Consequence for cleanup |
| --- | --- |
| Approved Unicode quarantine and sanitizer v2 ([67](67_approved-input-policy-and-sanitized-packing.md)) | Preserve raw segmentation offsets, derived text/hash, removed spans, coordinate mappings, active policy and exact-version restore overrides. Budget and pool by effective snippet tokens. |
| Approved lower-compressibility and token-density quarantine ([72](72_approved-compressibility-quarantine.md), [74](74_approved-token-density-quarantine.md)) | Current code defines schema version **7**. Migrate all three active policies/check registries; do not reactivate policies or rescan millions of unchanged reviews to compensate for incomplete migration. |
| Input preparation moved out of packing/embedding ([75](75_preflight-input-preparation.md)) | `review_inputs.py`/preflight applies standing policies in compression → Unicode/sanitization → token-density order. Packing/embedding consume available decisions and never require completed checks. This supersedes the historical automatic-classification descriptions in 67/72/74. |
| Automatic unused-vector pruning ([68](68_unused-vector-cleanup.md)) | Successful packing, even a no-work run, deletes currently unreferenced vectors unless `--keep-unused-vectors` is selected. Separate migration preservation from subsequent normal cache maintenance. |
| Parallel UMAP exporter ([77](77_parallel-umap-export.md)) | Preserve UMAP 0.6.0 parallel Adam, repulsion 4, invocation-local neighbor sharing, worker/thread controls, durable per-perspective resume, metadata-file reuse and legacy-export archival. Scheduling is execution metadata. |
| Static viewer pins and lazy filters (`fd8f3a1`, `4eeb7c4`) | Keep pin persistence and marker identity, filter modules, index generation/compression and JS/Python tests. Export must supply indexes, not merely copy the new UI. |
| Later diagnostic studies ([63](63_satisfactory-unicode-page-diagnosis.md), [69](69_suspicious-map-cluster-repetition-diagnosis.md), [73](73_token-density-and-chinese-tokenizer-diagnosis.md), [76](76_satisfactory-partial-profile-and-recipe.md)) | Preserve evidence and reproduction scripts. Partial coverage and readable off-topic reviews remain diagnostic cases; cleanup does not add relevance filtering or a completion gate. |

| Current directory | Main role today | Proposed disposition |
| --- | --- | --- |
| `01_gamedataset` | Fetch Steam apps, details and reviews; live refresh dependency | Keep as the first stage, including its requirements/setup/venv. Defer internal moves/refactors while the refresh uses it; archive its notebook and reorganize helpers only after that boundary. |
| `01a_gametags` | Fetch community tags | Keep as a distinct stage, recommended as `02_gametags`. Move the response example out of its root and add a README. |
| `02_embeddingdataset` | Original embedding runner, template/provenance support, whole-review/page experiments; current embedding environment | Promote the required Qwen implementation and provenance concepts into the current embedding stage. Preserve the original runner and historical comparison work under experiments unless explicitly retained as a supported alternative. |
| `03_hnsw-index` | Original search-index builder | Archive under `legacy/search/`; no current processing-stage number. Move the notebook separately to `experiments/2025/notebooks/`. |
| `04_querydataset` | Original text/similar-game query CLI | Archive under `legacy/search/`; it currently defaults to Instructor and is not a verified consumer of current page profiles. Move its notebook to the 2025 experiment archive. |
| `05_review-aggregation` | Cohort, clustering, pooling and mixture experiments | Move to `experiments/2026/review-clustering/`; production pooling already has a separate implementation to promote. |
| `06_review-segmentation` | Many model/prompt/segmentation experiments, checkpoints and environments | Promote the selected production implementation/resources first, then move the experiment tree. It is not safe to move this whole tree while its environment/checkpoint paths are in use. |
| `07_review-paging` | PCA/suppressed ordering and paging comparisons | Promote the tested shuffle packer, then archive the experiment tree. Production paging remains a real stage even though most of this directory is experimental. |
| `08_length-correction` | Length-vector regression/projection/LEACE experiments | Move to `experiments/2026/length-correction/`. Length correction is not part of the current production recipe. |
| `09_throughput-benchmark` | Portable Mac/CUDA benchmark package and results | Retain under `experiments/2026/throughput-benchmark/`. Useful benchmark tooling, not a mandatory processing stage. |
| `10_flask-embedding-api` | Original search API, currently configured for Instructor | Mark legacy and preserve under `legacy/search/flask-api/`; no active server-maintenance commitment or automatic deployment. |
| `11_react-interface` | Search UI consuming the API | Mark legacy and preserve under `legacy/search/react-interface/`, with its original JS project/deployment files. |
| `12_plotly-map` | Static viewer with pins/filters, data builders, bounded comparison tools and numerical environment | Keep the viewer and its JS tests at `12_plotly-map`. Promote supported data/filter/archive builders and export generation into `08_map-export`; archive bounded experiments and historical data-building alternatives with their provenance. |
| `13_review-pipeline` | Current production implementation mixed with benchmark/trace/analysis tools | Distribute entry points and private implementation across the appropriate steps; put cross-step code in `shared/`. Move research tooling to `experiments/2026/`; retire the separate numbered umbrella directory after migration. |

Legacy search should have a relocation index and a clear README stating its historical model/schema assumptions. Preserve it for reference without advertising it as part of the supported processing workflow. Porting or redeploying it is outside this cleanup's scope. Use `legacy/` for retired product implementations and year-grouped `experiments/` for research; these have different meanings.

### Dependencies that make blind moves unsafe

- Production loads seven frozen modules originating in experiments: `llm_constraints.py`, `llm_demonstrations.py`, `llm_segment_reviews.py`, `moe_target_math.py`, `moe_temperature_math.py`, `paging_math.py`, and `qwen3_model.py`. They are already copied into `13_review-pipeline/vendor/` and catalogue assets. Promote the actual production versions; do not substitute newer similarly named experiment files.
- [`export_map.py`](../../08_map-export/lib/export_map.py) copies `index.html`, `index.js`, `index.css`, `modules/` and `icons/` from `12_plotly-map`. That dependency must move with the production viewer.
- Active Python environments are inside `06_review-segmentation`, `02_embeddingdataset` and `12_plotly-map`. Checkpoint records also contain machine-specific paths. Environment relocation cannot be treated as an ordinary file move.
- Input policies also fingerprint `input_quality.py`, `text_sanitization.py`, `compression_rule.py` and `token_density_rule.py`, plus regex/Unicode/zlib and tokenizer identities. These are production dependencies even though the original seven-module vendor list omits them. `preflight.py` and token-density preparation currently borrow tokenizer/counting helpers from packing; extract the shared contract before splitting stages.
- Frozen manifests, implementation hashes, test fixtures, historical report links, generated viewers and copied benchmark packages contain paths. Some hashes participate in recipe compatibility checks. A path-only cleanup must not accidentally invalidate millions of completed results.
- Quarantine evidence and policy activation records also live in catalogue directories; quality/compression audits use additional SQLite caches. Inventory these explicitly rather than treating every file outside `pipeline.sqlite3` as disposable. See section 4.3.

### Confirmed integration gaps to close

[`export_map.app_detail()`](../../08_map-export/lib/export_map.py) does not currently export `coming_soon`, and `export_map.py` does not invoke [`make_filter_indexes.py`](../../08_map-export/lib/make_filter_indexes.py). The latter is called separately for the main viewer data. Merely copying the current viewer into a pipeline export leaves its lazy filter requests without generated indexes. Add this bounded integration to the map-export work package: derive indexes from the same eligible exported metadata snapshot, preserve explicit upcoming/unknown status, publish hashed category files before the manifest, and cover cold/missing/retry paths. Metadata-only changes refresh shards/indexes without fitting new coordinates.

The repository README still primarily advertises the old search API/UI and its numbered workflow. Rewrite it around the final supported commands during cutover/relocation, retaining historical instructions through archive links. Do not advertise proposed `--db` commands before they exist.

## 3. Behavior that must survive unchanged

1. **Incremental normal commands.** Every stage processes currently available committed inputs and resumes on rerun. No mandatory all-upstream-complete gate, separate preview path, automatic downstream launch, or all-reviews-embedded requirement for placing a game.
2. **Existing semantic recipe and approved inputs.** Keep the current non-thinking MoE segmentation, target-rate retry rules and optional 27B follow-up. Keep raw-source offsets, sanitizer-to-source mappings, deterministic shuffle seed 0, the soft 512-token page target, current review-only embedding template, float32 Qwen3-Embedding-4B contract and effective-token-weighted page pooling. Preserve current UMAP 0.6 parallel Adam, repulsion 4, min-dist 0.01, 500 epochs and explicitly requested neighbors/perspectives; do not substitute an old experiment's settings or assume every export uses the CLI's default 10 neighbors.
3. **Execution improvements.** Preserve the supported shared-weight worker/batch path, prefix/retry caching, tokenizer batching and parallel page preparation, bounded embedding batches, isolated inference-worker recycling and bounded OOM recovery. Do not replace them with slower experimental predecessors while reorganizing files.
4. **Progress and durability.** Keep `tqdm(smoothing=0)`, durable per-attempt/per-batch commits, throttled routine JSON updates and immediate final/error/interruption updates. JSON is an observability export, not the authoritative completion record.
5. **Version safety.** A result belongs to the exact review text, selected partition, recipe and model that produced it. Edits must not attach old offsets or embeddings to new text. Concurrent stale work must be rejected at commit.
6. **Eligibility policy.** Maps and original-space neighbor queries include confirmed Steam type `game` and exclude content descriptor IDs 3 or 4, including mixed lists. Do not infer eligibility from names, ban all mature descriptors, or restore excluded DLC/soundtracks. Keep raw records and caches; do not turn output filtering into destructive source deletion.
7. **Approved, reversible quarantine.** Retain review-ID-plus-text-hash exclusions, raw text, reasons, evidence and per-policy allow overrides. Preserve existing standing policies: drawing/non-word exclusions and sanitizer v2; raw UTF-8 inputs of at least 1,024 bytes with zlib-level-1 ratio strictly below 0.10; and effective sanitized inputs of at least 1,024 UTF-8 bytes with content-token/byte ratio strictly above 0.5. Keep exact thresholds/runtime identities and short-input exemptions. No upper-compression-ratio exclusion. New text versions are evaluated independently by preparation; unconfigured datasets stay unconfigured. Cleanup introduces no new policy.
8. **No unproven semantic fixes.** The approved whole-review compressibility quarantine above is current behavior. Additional repetition removal, relevance filtering, length correction, PCA ordering, clustering and weighting changes remain separate research questions. Preserve the [Stanley Parable case](61_stanley-parable-map-diagnosis.md) and [Satisfactory partial-profile case](76_satisfactory-partial-profile-and-recipe.md), without adopting diagnostic ablations.
9. **Static product.** Viewing, filtering and navigating the published map must not require Flask, Python, a database connection or a running embedding model. Keep saved pins keyed by app ID, browser-storage version, four-trace click identity, lazy year/platform/tag filters, search-within-filters and pin visibility/reset behavior. Static hosting still needs the current CDN/image network dependencies; this is not an offline-bundling project.
10. **Preparation is independent.** Only explicit input preparation/preflight runs classifiers, without model weights (token-density/context checks need the tokenizer). Packing uses a matching recorded sanitizer transform or current raw text, excludes quarantined/empty effective inputs, and does not gate on check completion. Embedding reads current pages. Later preparation invalidates only effective input changes; unchanged retained checks do not invalidate pages/profiles.
11. **Normal vector maintenance.** Preserve post-success, reference-safe batched vector cleanup, its separate lock/counters/progress, interruption behavior and `--keep-unused-vectors`. Cleanup neither deletes source evidence nor runs `VACUUM`. Migration itself retains every extant vector before normal maintenance is deliberately resumed.

## 4. Single-database design

### 4.1 One explicit file path

Use `--db FILE` consistently across fetching, segmentation, paging, embedding, pooling, status and export. The filename is not part of recipe or dataset identity. Do not require a file to be named `source.db`, append `pipeline.sqlite3`, or guess a DB when multiple files exist in a directory.

Store a stable dataset identity and schema version inside the database. Runtime caches, advisory locks and export ownership records should use that identity plus the actual selected file. A later filename change must retain cached work and recognize existing exports; never rename an open production DB and its WAL as a shortcut.

The normal workflow should become conceptually:

```text
prepare-inputs --db FILE          # standing approved policies; preflight adds reports
segment --db FILE
resolve --db FILE                 # optional
pack --db FILE
embed --db FILE
pool --db FILE
export-map --db FILE --output DIRECTORY
```

These are proposed interfaces, not commands available today. There is no required catalogue `snapshot` or `sync` hop after raw rows have been refreshed into the processing DB. Cross-dataset refresh remains an explicit supported operation (section 4.7); ordinary processing discovers changes already committed inside its selected DB and does not silently fetch from remembered upstream paths. Preparation is recommended before segmentation, but is independent and is not a downstream completion gate. No ordinary command activates a new policy.

Make `--db` the sole authoritative input locator. Reports/progress can use an optional `--work-dir`; export uses `--output`. Neither directory supplies required dataset state, policy decisions or unrecorded resources. Status/inspection should work with read-only DB access and no model imports. Keep legacy `--run` commands usable against the old catalogue through migration validation, then document their retirement rather than silently changing their meaning.

Current `segment.py --db ... --run ...` means source import plus catalogue processing. Do not silently reinterpret that combination as direct-DB processing. Introduce an explicit direct-file entry point/mode, reject ambiguous combinations, and test both legacy and new invocations during transition. Retire the legacy import CLI only after the new stage commands and migration have passed acceptance.

### 4.2 Compatible raw tables; namespaced processing tables

Use compatible `gamelist`, `appdetails`, `appreviews`, review-summary and tag tables in the processing destination so supported refresh/fetch tools can address it. Populate them from the authoritative catalogue for migration, without copying the disposable older raw DB. Keep exact imported source characters, IDs and available metadata; record absent full Steam payloads as unavailable/partial rather than presenting reconstructed fields as a complete original response. Future read-only source refresh fills those gaps. Add a separately versioned `rp_` namespace for derived state; finalize exact DDL before implementation. The protected archive's own raw tables and bookkeeping remain untouched.

| Current catalogue state | Proposed same-DB home / treatment |
| --- | --- |
| `games`, active `reviews` source clone | Read the canonical source tables through shared adapters/views. Do not maintain a second independently refreshed active corpus. Preserve source fingerprints and necessary historical evidence separately. |
| `meta`, stage status, recipe pins, execution history | Namespaced dataset/stage/configuration tables. Separate semantic recipe identity from execution settings and local paths. |
| `latest_source_path`, snapshot origin and refresh import lineage | Destination-owned read-only upstream configuration plus preserved historical lineage. Never resolve the processing write target from these values. |
| `attempts`, `segments`, `resolved` | Versioned segmentation records linked to stable app/review identity and exact text hash. Retain original IDs and evidence. |
| `review_history`, `source_imports` | Historical source versions and migration/import records; preserve evidence even after the normal source-copy/import hop is removed. |
| `quarantine_batches`, `review_quarantine` | Namespaced immutable decisions keyed to ID and exact text version. |
| `input_policies`, `review_input_checks`, `review_input_transforms`, `review_input_allow`, `review_compression_checks`, `review_token_density_checks`; active policy metadata | Namespaced policy/check/transform/override records. Preserve policy IDs/SHAs, runtime identities, effective-input hashes, byte/token measurements, mappings and historical transformations. Do not manufacture checks for previously unchecked inputs. |
| `packed_games`, `pages` | Page sets keyed to app, current source/partition signature and packing recipe; retain ordered source-span membership and token counts. |
| `vectors` | Exact vector blobs/checksums plus input-document and embedding-recipe identity. Reuse only an exact compatible rendered input. |
| `profiles`, `profile_inputs` | Profile blobs, recipe, contributing current-page signature, token mass and partial-coverage counters. |
| Required `assets/` contents | Record configuration, origin/version/hash manifests and any unique dataset-specific configuration. Downloadable payloads can live in external caches or versioned repository resources. |
| Processing progress JSON / map files | Optional/rebuildable exports, not required to resume the database. |
| Quality/compression measurement caches, audit scan membership and external decision evidence | Separate reconstructible measurements from irreplaceable reviewed/activation evidence; preserve the latter in DB records or immutable retrievable records with exact content. Optional measurement caches can be imported into namespaced cache tables or retained as documented disposable accelerators. No sidecar DB may be required for normal resume or activation of an already-approved policy. |

The old mid-refresh source's `description_embeddings`, `review_embeddings`, `review_singledocument_embeddings` and `embedding_*` provenance/experiment tables need not be preserved or migrated. Populate the fresh destination from the current catalogue instead of merging competing old embedding namespaces. This permission does not discard catalogue vectors, profiles or historical evidence, nor authorize changes to other datasets. Any separately retained historical embeddings with unknown provenance must remain unknown and outside the current vector space.

Source history may legitimately retain prior raw text, and page inputs necessarily contain source excerpts. The target is to eliminate the separate live source clone and its refresh requirement, not to discard historical evidence or prohibit all repeated text storage.

Finalize keys and indexes before implementing the adapter. The current source has recommendation-ID primary keys, while catalogue case IDs are `appid-recommendationid`; preserve both and report conflicting identities rather than silently remapping evidence. Token-density scanning currently uses `reviews.rowid`; an adapter view does not automatically preserve that cursor contract. Use an explicit stable processing key or tested keyset pagination, independent of raw-table `REPLACE` rowids. Inventory actual copied schemas before final DDL; code-defined schema 7 is not an assertion that every historical DB is already upgraded.

### 4.3 Portable data, external reproducible dependencies

Store **processing data and configuration identities** in the DB. Do not require all assets, code or model weights to be DB blobs.

| Belongs in the transferable DB | Can remain outside the DB |
| --- | --- |
| Source records/history, review versions, pending/completed work, attempts, partitions, page text/spans, vectors, profiles and quarantine decisions | Python code, environments and installed packages |
| Model repository and immutable revision, checkpoint/quantization identity, tokenizer revision/hashes, embedding dimension and normalization/pooling contract | Downloaded checkpoints, tokenizers and conversion artifacts identified by those records |
| Recipe settings, exact selected small custom template/configuration text or an immutable retrievable reference, content hashes and execution provenance | Versioned repository resources such as templates/examples/calibration when their recorded version is readily retrievable |
| Integrity checksums and migration/source lineage | Download caches, unpacked assets, generated static exports, optional diagnostic logs |

Small bespoke assets may still be stored directly for convenience. An uncommitted custom prompt or local-only calibration is not retrievable merely because its hash is known: preserve its exact content in the DB or publish it as a versioned resource before retiring its old location. Do not bulk-import model weights, tokenizer files and all frozen Python sources into SQLite simply to claim self-containment.

Each step's optional setup script can download the recorded dependencies to the host cache. Verify versions/hashes before processing; a missing cache can be downloaded again without transferring it with the DB. Local checkpoint/cache paths are configurable locations, not semantic identities. Offline operation remains possible after the required downloads are prepared, but offline reconstruction from the DB alone is not a requirement.

Preserve the old catalogue manifests as evidence and record how each old asset is now resolved. This replaces the unrecorded required catalogue-side directory, not provenance checking.

For schema-7 input preparation, that inventory includes `input-policy/`, `compression-policy/`, `token-density-policy/`, `quarantine/`, quality-cache DBs and compression-report `measurements.sqlite3`. The active policy/check tables are authoritative for ordinary reruns; old activation commands also depend on completed report/cache paths. Port already-activated policies directly, with their reviewed manifests and raw/effective decision evidence, instead of replaying activation from machine-specific paths. Retain report HTML and full exploratory caches in the historical archive; moving the processing DB alone must preserve approved decisions, transforms, overrides and their evidence. Import reusable measurements only when exact policy/runtime/source keys match.

Do not put UMAP neighbor arrays into the portable DB: their lifetime is one export invocation. Exported profile banks, coordinate JSON, hashed filter indexes and report HTML remain external static/rebuildable artifacts, with recorded ownership and checksums. Browser pins remain browser state; cleanup must not change their storage key or claim to migrate them through SQLite.

### 4.4 Discover new and changed data without a manual import

- New source review IDs become pending segmentation on the next normal run. An unchanged text hash and compatible recipe reuse existing work.
- An edited body creates a new source version; prior evidence remains recorded, while the new version needs segmentation. Changes invalidate the affected page/profile inputs, not every game's work.
- Metadata changes update labels/type/content eligibility without forcing review inference when the review-only input is unchanged.
- Source deletion and blanking remain explicit, documented cases. A merge that omits IDs is not a deletion request. Do not add cascading source/legacy-embedding deletion as an accidental consequence of new foreign keys.
- A source can change while a model call or packing task is executing. Verify the live review/version or game input signature within the commit transaction before accepting the result.

Correctness comes before avoiding scans. A first implementation can reconcile source fingerprints at stage start, without copying all source text into a new active-review table. Do not use only filename, modification time, row count, maximum ID or an old `complete` flag: those miss edits and some backfilled IDs.

For efficiency, evaluate lightweight source-change queues maintained by supported fetch/merge writers or SQLite triggers. Queues can identify affected reviews/apps; Python can compute exact hashes. Test every actual write pattern, including `INSERT OR IGNORE`, `INSERT OR REPLACE`, updates, deletes and rollback. In particular, do not assume `REPLACE` behaves like `UPDATE` or that delete-trigger behavior is identical across connection settings. Trigger bookkeeping must stay small and must not load models or repack a game inside a fetch transaction.

Retain a reconciliation path for older/uninstrumented imports and schema changes. Old selected text versions must be preserved before they can be lost, including replacements by an external writer; specify the history/trigger/version-snapshot mechanism before cutover. Merely detecting a changed hash after old text has disappeared is not enough for historical source evidence.

**Recommended first design:** namespaced source-version evidence for every input handed to processing, plus a full content reconciliation baseline at normal stage entry and exact raw-source revalidation at commit. A selected result must join its current raw version; stale pages/profiles must be withheld or invalidated before pool/export even if segmentation has not run since an edit. Specify transactional capture for supported source writers and test trigger behavior for external `REPLACE`/delete before enabling concurrent ingestion on a unified DB. Detecting changes later alone cannot promise to retain every intermediate, never-processed version. Queue optimization follows correctness and is not a prerequisite for copied-fixture development. No triggers or writer instrumentation are installed on the protected live ingestion DB.

### 4.5 Concurrency and partial data

WAL normally permits readers and a writer to proceed concurrently; a reader sees a committed snapshot. The user's read/write expectation is correct. Separate processing storage is not needed merely to let a map reader coexist with embedding writes. [SQLite isolation documentation](https://sqlite.org/isolation.html).

There is still only **one writer at a time**. Long-lived readers can delay checkpoint progress, and occasional busy conditions still need handling. Keep short commits, bounded busy timeouts/retries and end the map's source read transaction before UMAP. WAL coordinates processes on one host, not a DB opened concurrently across remote hosts through a network filesystem. [SQLite WAL documentation](https://sqlite.org/wal.html).

These are distinct from application-level job coordination: preventing two segmenters from selecting/committing conflicting work is not a reader/writer lock. Keep per-stage duplicate-writer protection or equivalent transactional job claims; do not restore a dataset-wide application lock that blocks independent readers/stages.

Keep model inference, tokenization and UMAP outside DB write transactions. Embedding children return vectors; the coordinator remains the writer. Measure fetch/merge commit latency alongside processing throughput on a copied fixture.

Use input/version signatures to mark stale page sets and profiles. New data must not make the whole dataset unusable until all processing completes. A game with any eligible current embedded page can be pooled and exported, just as today. No new preview mode or full-game completion gate.

Map/neighbor eligibility should share one implementation with the source adapter. Current game/type and descriptor exclusions must be checked before projection and candidate ranking, not just hidden in the browser.

Retain the bounded-write fix from the compression rollout: quarantine application uses at most 100-review transactions, tokenization/classification occurs outside writer locks, and catalogue-wide recounts occur after commit. That rollout actually caused a `database is locked` failure before the fix; concurrency validation must exercise this path, not just synthetic independent readers.

Unused-vector pruning keeps its separate stage lock and rechecks references under each short write transaction. Migration validation must not invoke normal packing without `--keep-unused-vectors`, because even a no-work pack now mutates cache contents. Retention during migration does not disable pruning permanently.

### 4.6 Local → remote GPU host → local

The default is a **serial handoff of one authoritative dataset**, not automatic multi-host synchronization:

1. Finish the current batch, stop relevant writers cleanly and produce a consistent transferable DB snapshot. SQLite's backup API can produce a separate snapshot file from a live DB; copying just the main file while writes remain in its WAL is not the handoff procedure. [SQLite backup documentation](https://sqlite.org/backup.html).
2. Copy that DB to the remote host. Check out the recorded code/resources and construct only the processing step's environment from its own requirements/setup files. Download its recorded models/tokenizers rather than shipping a model cache or a venv.
3. Process some pending work with `--db FILE`, retaining committed progress on interruption. Record host/backend/software/execution provenance in the same DB.
4. Stop the remote process cleanly and return a consistent updated DB. Replace the local working DB only when the local authoritative copy has not independently advanced, then resume normal commands.

Do not imply that replacing a locally changed DB with a remote copy merges them. If local fetching/merging is to continue during a remote job, leave incoming data in a separate staging DB and merge it after the processed DB returns, or design a separate validated results-import tool. The existing protected live refresh is already separate; this cleanup does not alter or merge it. Divergent-copy reconciliation is additional scope, not an invisible feature of file copying or WAL.

Preserve semantic recipe identity across locations. Hostname, absolute paths and accelerator name are execution metadata. Model weights, quantization/precision, tokenizer, prompts, rendered input and pooling define compatibility; changing them cannot be hidden by moving hosts. Cross-backend numerical/segmentation parity must be measured before permitting mixed backend results in one recipe. A new GPU family should not force reprocessing completed work solely because its device string differs.

Data portability does not itself provide every inference backend. The present production segmenter is MLX on Apple Silicon; generic CUDA execution for that selected MoE model needs its own adapter and bounded verification. The embedding step already has device choices, but its recipe checks also need auditing for portable execution. Keep CUDA/Metal requirements and compatibility notes with each step.

### 4.7 Explicit refresh from a read-only upstream archive

Keep these roles separate in APIs, metadata, documentation and path validation:

| Role | Example | Access and ownership |
| --- | --- | --- |
| Raw Steam archive / upstream | `datasets/__source/source.db` | Only deliberate Steam-ingestion commands add/update fetched records and fetch bookkeeping. Processing, refresh importers, map builders and migration tools never write to it or install processing state. |
| Processing destination | `datasets/2026-mid-refresh/dataset.db` (or the replaced mid-refresh `source.db`) | Explicitly selected writable dataset containing imported raw records and `rp_` state. All processing and refresh changes occur here. |
| Remembered upstream locator | Destination metadata, migrated from `latest_source_path` | A read-only input hint for the explicit refresh command. It is never a default for `--db`, output, schema initialization or a writable connection. |

Provide a supported command with unambiguous roles, conceptually:

```text
refresh-source --db PROCESSING_FILE --source-db UPSTREAM_FILE
refresh-source --db PROCESSING_FILE   # use this destination's remembered upstream
```

These are proposed interfaces, not available commands. `--db` is required and always means the destination. Omitting `--source-db` may reuse the destination's configured upstream (including `__source`); no configured source means a clear error. No automatic DB discovery or source-as-destination fallback. Ordinary segment/pack/embed/pool/export commands do not invoke refresh or follow upstream locators. The processing DB must resume independently when the upstream is unavailable.

Persist the default upstream locator separately from successful refresh lineage and original import provenance. An explicit source override takes precedence; adopt it as the remembered default only after successful validated refresh. Preserve interrupted-refresh records for resume without silently switching the configured default on failure. Migration translates the catalogue's confirmed `latest_source_path` into a **read-only upstream** field and preserves `original_snapshot`, current snapshot and import history as evidence. Historical origin paths are lineage, not current upstream/write-target configuration; the old mid-refresh origin does not prevent its explicitly authorized replacement. Do not require the upstream to exist or open it while migrating these records. A remote/copied destination may override the locator locally; an old absolute upstream path must never redirect processing writes.

The refresh importer must:

- Open upstream connections explicitly with SQLite `mode=ro` and query-only access. Do not call writable `common.connect()`, run migrations/DDL, change journal settings or checkpoint the upstream. Read a consistent committed snapshot; concurrent/uncommitted Steam fetch work is not imported. A live WAL reader may participate in normal SQLite locking/SHM coordination; read-only import promises no SQL/data/schema writes or manual sidecar manipulation, not an absence of all filesystem-level reader coordination.
- Copy/update the supported raw app list/details, review summaries, tags and review records **in the destination**. New/changed reviews update the exact-version/history/invalidation mechanism; unchanged bodies retain results. New raw metadata fields can fill gaps left by the legacy catalogue without triggering review inference. Missing incoming IDs are retained; explicit blank edits deactivate destination processing inputs. No default deletion/corpus replacement and no implicit copy of upstream processing tables or fetch scheduling state into processing configuration.
- Preserve destination policy decisions, restores, attempts, compatible pages/vectors/profiles and export identity. Apply reviewed input preparation separately after refresh. Emit added/edited/blanked/unchanged/metadata counters and destination-owned lineage/progress, with bounded durable writes and interruption/resume.
- Keep existing raw merge helpers explicit. `merge_db.py` currently attaches its source by filename without enforcing `mode=ro`, despite its CLI help describing that input as read-only; fix this in the supported helper or route through the importer. Its default `IGNORE` also does not propagate edits, so it cannot substitute for an edit-aware refresh. Keep generic opt-in `REPLACE` behavior separate and test its history/invalidation contract on fixtures.

Enforce write-target validation **before opening any writable connection or creating directories/locks**. Reject processing/refresh/migration/maintenance destinations inside the protected `datasets/__source/` root, any registered raw-only archive, and the configured upstream file. Compare resolved paths and existing file identity to catch symlink/hard-link aliases and identical source/destination inputs. Processing initialization requires an explicit destination and must reject protected raw files before creating `rp_` metadata. Inspection/builders that only need data use read-only connections. These guards also cover shell wrappers, examples and default output/work directories. Only the dedicated Steam-ingestion path may write raw archive records; no processing `--force` bypass is introduced.

Acceptance requires fixtures for remembered and explicit sources, missing/unavailable sources, changed/unchanged/blank/backfilled reviews, metadata-only changes, partial incoming copies, concurrent source edits and interrupted refreshes. Verify source logical contents/schema remain unchanged, compatible destination work survives, and all alias/protected-target mistakes fail before writes. An unchanged refresh followed by ordinary processing is a no-op for model work. Actual refresh from the live archive is not run during cleanup validation.

## 5. Repository organization

### Proposed final layout

Keep processing steps in **01–09** and active user-facing products at **10 or higher**. Recommend the following numbering, adding a dedicated input-preparation stage because it now owns an independent production operation and tokenizer/Unicode environment. These are proposed destination names, not directories to create during review. Retaining `12_plotly-map` avoids needless consumer-path changes; there is no need to fill the vacated legacy product numbers 10 and 11.

```text
01_gamedataset/              README.md, run.py, requirements.txt, [setup.sh], .venv/
02_gametags/                 README.md, run.py, requirements.txt, [setup.sh], .venv/
03_review-inputs/            README.md, run.py, preflight.py, quarantine.py,
                             activate_inputs.py, approve_compression.py, activate_density.py,
                             requirements.txt, [setup.sh], .venv/, lib/, resources/, tests/
04_review-segmentation/      README.md, run.py, resolve.py, apply_overrides.py,
                             requirements.txt, [setup.sh], .venv/, lib/, resources/, tests/
05_review-paging/            README.md, run.py, prune_vectors.py,
                             requirements.txt, .venv/, lib/, tests/
06_embeddingdataset/         README.md, run.py, requirements.txt, [setup.sh], .venv/,
                             lib/, resources/, tests/
07_review-aggregation/       README.md, run.py, neighbors.py, requirements.txt,
                             .venv/, lib/, tests/
08_map-export/               README.md, run.py, requirements.txt, .venv/, lib/, tests/

12_plotly-map/               static HTML/CSS/JS viewer, modules/, icons/, JS tests, README

shared/                     code genuinely reused across processing steps
  storage/                  source adapters, schema, versioning, locks, progress
  provenance/               recipes, hashes, dependency and runtime identity
  eligibility.py            shared game/content policy
  embedding_contract/       shared tokenizer/model input contract where needed
  input_contract/           exact-version policy/transform lookup and span projection

tests/                      cross-step integration/regression tests
tools/                      status, refresh-source, one-time migration and backup/merge utilities
experiments/
  2025/notebooks/            pre-existing notebooks, grouped by original component
  2026/                     this year's studies, grouped by related subject
legacy/search/              retired index/query CLI, Flask API and React search UI
docs/                       plans, findings and historical narrative
datasets/                   chosen DBs and regenerable exports
```

Brackets mark optional files, not literal filenames. Each processing step owns its environment definition and private `.venv/`; do not run production by borrowing a venv inside an archived experiment. Requirements/locks may have platform-specific variants in the same stage, e.g. macOS/MLX and Linux/CUDA. A setup script may create the venv and download pinned assets. No new root `envs/` directory or environments inside the DB are proposed.

Use `shared/` only for actual cross-step dependencies. Segmentation workers, page preparation, isolated embedding workers and map-export internals should live under the relevant step's `lib/` unless another stage genuinely needs them. Avoid moving every implementation module into a misleading global shared package. Numbered directories remain independently runnable; importing storage/status must not import Torch or MLX.

`03_review-inputs` owns classification, approval/activation and human-readable quality/compression/context reports. Keep these supported operator tools with their implementation and templates, rather than archiving them as research because they generate HTML. Its environment needs the pinned tokenizer and regex/Unicode/zlib contracts, without inference weights. `04_review-segmentation` owns generation/resolution and manual partition overrides. Share only the transform/tokenizer/boundary contracts actually needed by preparation and packing; remove preparation's import of the packing CLI.

`08_map-export` generates the map dataset, metadata shards and filter indexes and bundles the viewer from `12_plotly-map`; the latter is the user-consumable static product. Keep spawn-safe `map_projection.py` with the exporter, and split the current numerical lock from historical bounded-experiment requirements without upgrading packages. Publishing needs static files and appropriate cache/compression headers, not the builder's venv or source DB. Keep the existing browser storage key; serving a copied export on a different origin does not transfer local-storage pins automatically.

Root-level `extract_table.py`, `merge_db.py` and `merge_db_tables.sh` belong in `tools/` after their callers are updated. Preserve `IGNORE` versus opt-in `REPLACE` semantics and explicit table selection; future source merges must not bulk-copy derived `rp_` tables. Test the helpers on synthetic unified DBs. Environment installation scripts, requirements and locks stay with the step they configure. The existing fetcher's private `.env` and current runtime paths stay in place while its live job runs; defer that stage's internal cleanup.

### Root-file rules

| Item | Destination / rule |
| --- | --- |
| README and supported stage Python commands | Keep at processing-stage root. Prefer a consistent `run.py`; additional named commands only when they implement a real operation for that stage. |
| Python helpers and duplicated SQLite/model modules | Step-specific `lib/` or genuinely cross-step `shared/`. Avoid a new copy of `common.py` in every stage. |
| Regression tests and synthetic fixtures | The step's `tests/`, with cross-step tests at repository `tests/`. Keep useful coverage. |
| Benchmarks, experiment runners, comparative analysis, report builders, trace tooling | `experiments/<year>/<study>/`, with their own README and reproduction commands. |
| Active prompts/defaults/calibration/tokenizer manifests | Versioned step resources or downloadable pinned assets. DB records the chosen configuration/identity; unique small custom text can be stored there. Historical variants remain with their experiments. |
| Plotly HTML/CSS/JS/modules/icons and UI tests | Keep the maintained static product in user-facing `12_plotly-map`, separate from processing builders and experimental report viewers. Preserve current Plotly 4.2.0 CDN pin; historical reports keep their own pinned bundles. |
| Production preflight/quality/compression report builders and templates | `03_review-inputs` private implementation/resources. Archive exploratory threshold studies, not the maintained report commands. |
| Notebook playgrounds | `experiments/2025/notebooks/<original-component>/` for the existing notebooks, per their actual project year. Preserve relative data references through a relocation map. |
| Example responses and obsolete one-off scripts | Related year/study archive; delete only after checking for unique evidence. |
| Generated reports, maps, logs, traces, benchmark bundles | Dataset exports or experiment outputs. No generated HTML/log/archive at numbered-stage root. |
| `requirements*`, dependency locks, optional environment/model setup scripts | Keep with each processing step, including at its root when useful for fresh-host setup. These are intentional exceptions to the earlier Python-only-root draft. |
| Venvs and downloaded checkpoint caches | Each processing step has its own `.venv/`; model caches remain external/downloadable. Recreate environments at their final paths after jobs finish rather than treating a venv as a portable directory. |
| `.DS_Store`, bytecode and redundant caches | Disposable after jobs finish; keep ignore rules at an appropriate parent. |

These cleanup rules apply to numbered processing steps below 10. User-facing directories at 10+ can contain the HTML/JS or other project files their product needs, while keeping experiment/report generation separate. The legacy API/React archive retains its original project/deployment files but is no longer an actively maintained product.

### Experiment structure and preservation

Group studies by **year of the work**, then related subject, using descriptive stable names rather than pipeline numbers. A study should contain a README, runnable code, fixtures/resources and outputs in clearly named subdirectories. Existing notebooks belong in 2025; the studies introduced in this experimentation branch belong in 2026. For example:

```text
experiments/
  2025/
    notebooks/
      gamedataset/playground.ipynb
      hnsw-index/playground.ipynb
      querydataset/playground.ipynb
  2026/
    review-clustering/
    segmentation-models/
    ordered-review-paging/
    length-correction/
    throughput-benchmark/
    pipeline-performance/
      segmentation-cache/
      batching-and-workers/
      metal-traces/
      embedding-memory/
      packing-throughput/
    bounded-map-comparison/
    input-quality/           Unicode, compression and token-density studies/evidence
    map-diagnostics/         Stanley Parable, Satisfactory, suspicious clusters
    map-performance/         frozen banks, UMAP timing/quality comparisons
```

Preserve finished studies that explain production choices, failed approaches, raw measurements and diagnostic cases. Do not delete the length-correction study merely because it was not adopted. Historical outputs, frozen code, licenses and model-origin records remain evidence.

Future annual experiments get a new year directory. Keep related runs within a study together; record continuation links when a later year's work builds on it. Do not infer the experiment year solely from a filesystem timestamp changed by a copy or move.

Record an old-path → new-path move manifest before reorganizing. Update active READMEs, local report links, resource locators, environment references, workspace configuration and package builders. Historical command examples can remain verbatim where editing would misrepresent a recorded run; add a clear relocation index. Historical fingerprinted artifacts should not be rewritten simply to make their internal paths prettier.

If an old report needs an old layout, reproduce it in an explicit experiment compatibility workspace or adapt its loader using a path map. Do not leave a hidden production dependency on archived experiment paths. Static import analysis is only a starting point: `sys.path` changes, subprocess commands, template loads and frozen modules also need checking.

### Optional future browser/local text search

Keep this optional and deferred. A future study can investigate local inference with the current model or a separate compact search index using a compatible query/document encoder. Matching vector dimensions alone does not establish compatible semantics. Any such study needs its own current dependency research, measurements of download/memory/latency/browser coverage and retrieval checks. It may highlight matching app IDs without changing map coordinates. The ordinary static map, name search, pins and filters must work without loading an embedding model. No browser-search prototype, new server or production-vector change is a cleanup dependency.

## 6. Concrete split of `13_review-pipeline`

There are now **68 Python files** at this directory's root. The old 14-entry-point dependency walk predates production input screening, pruning and parallel map projection and must not drive moves. Build a fresh import/resource/subprocess manifest, including CLI and spawned-worker entry points. The following classification is the starting point, not a deletion list.

| Current files | Proposed home |
| --- | --- |
| `review_inputs.py`, `preflight.py`, `quarantine.py`, `activate_inputs.py`, `approve_compression.py`, token-density activation | `03_review-inputs` supported entry points. Split token-density activation from its current checker module through a thin CLI; ordinary runs retain already-approved policies. |
| `input_quality.py`, `text_sanitization.py`, `compression_inputs.py`, `compression_rule.py`, `token_density_inputs.py`, `token_density_rule.py`, `quality_audit.py`, `quality_report.py`, `compression_audit.py`, `compression_report.py` | Production input-preparation implementation/report resources. Only reused transform lookup/projection and tokenizer/counting contracts belong in shared modules; do not archive these production helpers. Preserve fingerprinted implementations until compatibility is demonstrated. |
| `segment.py`, `resolve.py`, `apply_overrides.py` | `04_review-segmentation` entry points with private implementation in `lib/`. |
| `pack.py`, `embed.py`, `pool.py`, `neighbors.py`, `export_map.py` | Paging, embedding, pooling/neighbors and map stages respectively. |
| `prune_vectors.py` | Paging-owned normal maintenance and explicit model-free command; preserve successful-pack hook, opt-out and tests. |
| `map_projection.py` | Map-export private implementation; preserve spawn safety, transient neighbor sharing and failure cleanup. |
| `status.py` | Lightweight cross-stage operator tool accepting the same DB file. |
| `snapshot.py`, `sync.py` | Retain legacy catalogue replay/migration interfaces during transition. Replace their required catalogue-copy hop with a supported explicit `refresh-source` operation that updates raw rows in the selected processing DB from a read-only upstream. |
| `fork_dataset.py` | Optional dataset-copy/experiment utility in `tools/` or experiments, adapted to a self-contained DB. A fork must not be required for ordinary source growth. |
| `common.py` | Split storage, provenance, invalidation, eligibility, locking and progress concerns into shared production modules. Preserve behavior before further simplification. |
| `inference.py`, `fast_inference.py`, `batch_inference.py`, `worker_segmentation.py` | Segmentation step's `lib/`. |
| `packing_workers.py` | Paging step's `lib/`. |
| `page_embedding.py`, `embedding_process.py` | Embedding step's `lib/`; only any truly reused model/input contract belongs in `shared/`. |
| `source_sync.py` | Reuse version/history/invalidation semantics in the maintained read-only-upstream → processing-raw-table importer. Remove the extra raw → derived catalogue copy, not the ability to refresh from another dataset. Keep one-time migration separate. |
| `audit_context_risks.py` | Useful operator inspection, not merely a benchmark. Retain under `tools/` or a segmentation inspection command with supporting code in the package. |
| `continuous_inference.py` | Retain with batching experiments; continuous refill was investigated but is not the current production decoder path. |
| `benchmark_segmentation.py`, `benchmark_batches.py`, `benchmark_continuous.py`, `benchmark_workers.py`, `benchmark_worker_grid.py`, `benchmark_decode_ablation.py`, `benchmark_packing.py` | Related studies under `experiments/2026/pipeline-performance/`. |
| `check_segmentation_cache.py`, `check_worker_cache.py`, `check_worker_grid_cache.py`, `probe_batch_numerics.py`, `prepare_catalogue_worker_panel.py` | Experiment validation/fixture tools alongside the relevant studies. |
| `profile_segmentation.py`, `profile_workers.py`, `analyze_metal_trace.py`, `analyze_counter_capture.py`, `compare_worker_traces.py`, `render_worker_traces.py` | Metal profiling study. |
| `audit_batch_slots.py`, `audit_worker_grid.py`, `summarize_batches.py`, `summarize_workers.py`, `render_worker_grid.py`, `analyze_decode_ablation.py` | Experiment analysis/reporting beside their measurement runners. |
| `diagnose_page_memory.py`, `verify_embedding_batches.py`, `verify_embedding_process.py`, `verify_worker_runner.py` | Keep bounded real-model verification harnesses as explicitly invoked experiment/integration tools. Preserve their useful CPU regression cases in `tests/`. |
| `config/`, `vendor/` | Promote authoritative versions into step resources/implementation or `shared/` where reused. Preserve origins/hashes in DB configuration; publish retrievable resources and retain exact unique configuration. Do not require all payload bytes in the DB. |
| `tests/`, `outputs/` | Tests move to component regression suites; completed experimental outputs move with their studies. Dataset-owned outputs remain with the dataset. |

Likewise, extract the production Plotly viewer before relocating `12_plotly-map`'s bounded preparation, comparison, relationship-evidence, resampling, report, gallery and verification tools. Preserve `05_review-aggregation` and `06_review-segmentation` studies together with their fixtures and reports; do not decide file roles solely from names such as `run.py`, `pool.py` or `verify.py`.

Classify `make_data_dir.py`, `make_shared_json.py`, `make_filter_indexes.py` and `compress_data_dir.sh` as current static-data tooling. Consolidate their supported paths into map export without silently discarding the existing main viewer datasets or requiring that their membership equal the segmented-review export. Review `make_data_json.py` separately for historical embedding assumptions. Keep `filters.test.mjs` and `map-markers.test.mjs` with the viewer; builder tests move with the exporter. Preserve hashed filter publication ordering and old category files referenced by cached manifests. A static-product move is not authorization to republish a site.

## 7. Migration of already completed work

### Timing and recovery

The mid-refresh dataset is currently inactive, so implementation can develop the adapter and migration without waiting for the unrelated live fetch to finish. Before making baseline snapshots or switching authoritative processing, verify that mid-refresh has no writers or submitting inference children. If a writer has appeared, establish a maintenance boundary for that dataset only. The protected `datasets/__source/` refresh continues untouched.

Take a consistent SQLite backup of **the inactive catalogue**, never of the protected live DB as part of cleanup. Preserve its required assets/evidence alongside that recovery baseline. The disposable older mid-refresh `source.db` needs no preservation backup or legacy-embedding parity. Keep recovery inputs outside proposed move/delete targets and record hashes/schema versions, manifests and available disk space. The November 14 catalogue file size was approximately **57.0 GiB**, excluding sidecars/assets/exports. Budget for that original, its backup, the fresh unified candidate, indexes/WAL and validation artifacts; do not budget only for vector payload. Record actual sizes when implementation starts. A plain file copy of an open WAL database is not the backup procedure.

Use a copied dataset to develop and verify the migration first. Do not begin with a destructive live move or delete the old catalogue as soon as rows appear in the destination. A resumable, idempotent migration and its validation manifest must exist before production cutover.

### Validation datasets and order

1. **Small synthetic fixtures:** exercise failure injection, rollback, interruption/restart, exact-version refresh races, namespace collisions and protected-source write guards. Use these for repeated development and controlled edits.
2. **Writable 2025 legacy dataset:** use `datasets/qwen3-4b/embedded.db` for realistic raw-schema compatibility, additive `rp_` initialization/migration, legacy embedding/provenance handling and unchanged reruns. Capture its actual schema, row counts, vector dimensions/blob checksums and known/unknown provenance before mutation, then verify preservation of compatible legacy records and idempotency. The existing local copy may be changed in place; the user's external backups remove a mandatory extra full-copy requirement. Its November 14 main-file size was approximately **133.3 GiB**, so account for WAL/index/test growth even when no full copy is made. Reset/recovery can use the user's available backups if needed; do not assume their locations or restore them automatically.
3. **Current catalogue migration rehearsal:** retain the backed-up authoritative mid-refresh catalogue and build the fresh candidate described below. This verifies the current segmentation/attempt history, sanitized page membership, three active policies, restores, page vectors, profiles and export ownership. Legacy checks do not replace these checks.

“Fully processed” describes the legacy dataset's own 2025 workflow, not completion of today's segmentation/paging stages. Do not mark those stages complete, silently rerun models, assign missing template provenance or reinterpret legacy vectors as current Qwen page/profile vectors. Keep historical embedding namespaces/identities separate from newly initialized processing state. This writable legacy fixture is distinct from the disposable old mid-refresh raw DB: preserving legacy records is the test objective here. If the legacy dataset is selected as an upstream in a refresh test, the importer still opens it read-only and writes only to a separate explicit destination.

### Migration sequence

1. Inventory the **catalogue** schema, corpus, metadata and provenance read-only without calling `common.connect()` in writable mode (it can auto-upgrade schema). Record exact table/row/vector counts, active policies/checks/transforms/overrides, raw/effective evidence, required asset hashes, recipe identifiers, exclusions and known source-field completeness. Preserve import 4 and its remembered read-only `__source` locator. Earlier investigation counts are not a migration baseline. Record every sidecar/report-cache disposition separately; no scan of the live upstream is required.
2. Create a fresh candidate `dataset.db` with compatible raw tables, `rp_` state and a resumable migration ledger. Populate current raw review text/membership and app metadata from the catalogue, not the disposable old mid-refresh source. Record immutable catalogue-backup identity and per-table/chunk progress/checksums. Re-running an interrupted migration must neither duplicate evidence nor reapply policy activation.
3. Map catalogue app IDs, recommendation IDs and exact text hashes into destination source identities, preserving original case IDs and current/historical/quarantined distinctions. The current catalogue defines the current destination corpus. A mismatch between a copied current review and its catalogue hash is a migration failure to investigate, not a reason to demote completed work to history.
4. Transfer attempts, selected partitions, second-pass decisions, source histories, quarantines, all three active policy records/check registries, sanitizer transforms/mappings, exact-version allow overrides, activation/evidence manifests, recipe/asset records, cached vectors and dependency metadata. Copy vector bytes and checksums exactly; do not decode/re-encode them through a different numeric dtype or serialization format. Preserve legitimate pending/unchecked states.
5. Preserve catalogue historical source versions and their evidence as history; do not reactivate superseded or blanked versions. There is no obligation to retain reviews or embeddings present only in the disposable old mid-refresh `source.db`. After migration, a genuine later refresh edit archives the previous version and invalidates dependent current work through the normal version contract.
6. Reuse page sets and profiles only when their complete recorded raw/effective-input, partition, policy, packing and embedding signatures still match. Preserve **all extant vectors**, including unreferenced cache entries, for migration parity. Do not run pruning as part of migration; use `--keep-unused-vectors` for pack validation. Previously pruned vectors cannot be recovered from this catalogue and need not be regenerated to prove migration. After acceptance, normal successful packing may prune unreferenced vectors again under the existing policy.
7. Transfer recipe/asset identity manifests and unique small configuration. Ensure external resources are retrievable at recorded immutable versions, then test fresh-host download/verification on the copy. Do not migrate model caches or venvs into the DB.
8. Replace absolute catalogue-path identity in locks/export/report ownership with the stored dataset identity and explicit file selection. Adopt existing export markers only through a verified old-catalogue → dataset mapping; retain original markers/manifests in history. A dataset copy for the same serial handoff retains identity; an independent experiment fork gets a new identity with parent lineage. Lock the selected local file consistently across aliases, not just a freely chosen work directory. Preserve existing map exports and provenance. A path-only migration must not require a new UMAP fit when profiles and projection recipe are unchanged; a genuine old-layout → UMAP 0.6 upgrade retains its existing explicit archival/regeneration behavior.
9. Run the validation matrix below and produce a parity report before switching commands. Select the candidate explicitly as authoritative. It may remain at `dataset.db`, or replace the old mid-refresh `source.db` after closing/checking all handles and safely handling any old sidecars; never replace/rename an open WAL DB as a shortcut. This overwrite permission applies only to the old mid-refresh DB, not `__source`. Observe a bounded resume before launching a large pass. Keep the original catalogue, assets/evidence and backup until accepted. Newly fetched live data is not merged during this cutover.

Avoid silently weakening fingerprint checks. Sampler/packing/embedding code, input-quality/sanitizer/compression/token-density implementations and runtime versions participate in current identities. First preserve exact implementation bytes where possible; change import wrappers separately. Where import refactoring changes hashed bytes, require a documented old → new compatibility record and regression evidence before allowing unchanged decisions/results to be reused. Preserve original identities as historical facts and record the new implementation/execution identity explicitly; never rewrite old provenance, bypass a mismatch, or reactivate all policies merely to clear it.

Ordinary filename changes and output-directory choices must not create new semantic recipe identities. Actual model/template/tokenization/packing changes still need a new compatible namespace or explicit new recipe; they must not overwrite old cached vectors.

### Rollback

Before accepting new processing results in the unified DB, rollback selects the retained original catalogue and old commands; the candidate can remain for diagnosis. Reverting does not require the disposable old mid-refresh `source.db`: the catalogue resumes existing work independently, and its remembered `__source` locator remains read-only for an explicit refresh. Keep the consistent catalogue backup for recovery independently.

After new results exist in the unified DB, switching back to the old catalogue would strand that work. Prefer retaining the unified DB and reverting to a known compatible direct-DB code revision; record that revision before layout changes. A reverse-results migration would need separate implementation/validation. State this rollback boundary in the cutover runbook; do not promise lossless rollback by deleting new tables or copying an older DB over the candidate.

## 8. Implementation phases and acceptance criteria

Use separate reviewable changes for the following work packages. Each package supplies its own validation evidence; code moves and semantic/dependency changes do not share a patch merely for convenience.

| Package / dependency | Concrete work and deliverable | Acceptance gate |
| --- | --- | --- |
| A. Baseline and design / first | Confirm inactive mid-refresh state; read-only catalogue schema/provenance inventory, production dependency graph, sidecar/evidence inventory, old → new path manifest and storage estimate. Write exact raw/`rp_` DDL/key/index/view mapping, source-history/write protocol, refresh-role/write-guard design and CLI transition contract. Record copied-fixture baselines and environment inventories. | Catalogue is authoritative; the old raw DB/embeddings are disposable. Protected live paths are excluded explicitly. Every catalogue table/meta record and required asset/evidence source has a disposition. Resolve history/`REPLACE`, source-field completeness, keyset scanning and identity/locking design before code depends on it. |
| B. Storage foundation / A | Add direct-file storage/source adapters, namespaced migrations, identity/config resolution and shared pre-write target guards, keeping implementation in current locations initially. Separate remembered upstream from writable dataset identity. Preserve old catalogue access for comparison. Do not broadly refactor `common.py` yet. | Synthetic legacy/direct-file paths work; arbitrary DB filename, unchanged reruns, source edit/blank/backfill/rollback, stale commits, missing sidecars and lightweight read-only inspection pass. Protected/aliased/upstream destinations fail before writes; no processing target is inferred from source metadata. |
| C. Current production stages and refresh / B | Implement explicit read-only-upstream refresh with remembered/overridden source, edit-aware destination updates and lineage. Adapt preparation/policies, segmentation/resolve/overrides, packing/pruning, embedding, pooling/neighbors and export. Close filter-index/`coming_soon` export gap; retain parallel UMAP and ownership/adoption rules. | Full synthetic pipeline on one DB; source-refresh isolation/resume/parity tests pass. Ordinary stages never follow upstream locators. Existing policies/overrides/derived spans retained; no classifier/check gates in pack/embed; pruning opt-out works; metadata-only updates refresh filters without projection. No model/dependency/threshold changes. |
| D. Resumable migration and rehearsal / C | Back up inactive catalogue; populate a fresh catalogue-derived candidate with chunk ledger, evidence records, compatibility mappings and bytewise checks. Supply machine-readable parity/completeness reports plus rollback runbook. Exercise interruption/restart and a second idempotent migration run. | Current catalogue corpus and all extant vectors/evidence accounted for; compatible work byte-identical; historical versions retained; no reactivation/full rerun. Remembered `__source` is migrated without opening it. Candidate works with old catalogue/assets/upstream unavailable. Bounded real-model checks reuse completed work and process only planned pending inputs. |
| E. Mid-refresh cutover / D | Recheck no mid-refresh writers; select validated candidate as authoritative, optionally replacing the disposable mid-refresh `source.db` safely. Update commands and verified export ownership. Run bounded resume, unchanged rerun, partial pool/export and source-growth checks on controlled inputs/copies. | Record active processing path; retain original catalogue/backup and evidence; verify expected invalidation/cache reuse and unchanged-map reuse. No import from or operation on live `datasets/__source/`. |
| F. Processing layout and environments / E | Promote input preparation and other stages into the eight-stage layout; extract only shared contracts, then recreate per-step environments at final paths with existing pinned versions. Move tests/resources and update spawned-worker/import/resource paths. | Each stage runs independently with its own documented environment. Fingerprint compatibility passes again after relocation. Import/resource/subprocess tests work with experiment/legacy paths unavailable. No implicit MLX/Torch import for status/storage. |
| G. Research, legacy and documentation / F | Move classified studies/outputs to year/subject directories; retire old search products; promote static builders; update repository/stage READMEs, tools, workspace settings and relocation index. Preserve old viewer datasets, reports and frozen artifacts. | No hidden production dependency on archive paths; historical report/symlink links resolve through documented relocation. Viewer pin/filter/search tests and static-host checks pass. No site publishing or dataset-output deletion. |
| H. Portability and operational acceptance / F–G | Exercise DB-only relocation/rename and serial host round trip on a copy, required-resource retrieval, supported platform environments, writer contention and representative throughput. Record final baseline comparison and retention decision. | No lost compatible work or required unrecorded sidecars; existing map coordinates reusable; current filtering/partial coverage and bounded-write behavior preserved. Unsupported CUDA segmentation is reported as a separate backend task. |
| I. Fetcher-internal cleanup / only after live refresh ends | If still needed, reorganize `01_gamedataset` helpers/notebook and validate fetch/merge compatibility on synthetic DBs using final paths. Keep credentials private. | User's live refresh is no longer using the affected paths. `datasets/__source/source.db` remains unchanged/unmoved by cleanup even then; later ingestion is separate. This deferred package does not block mid-refresh cutover. |

Do not combine semantic tuning, dependency upgrades, environment relocation and storage migration into one unreviewable change. Directory-only changes should be separate from the validated DB cutover where practical. If a production resource must be extracted first to enable the adapter, keep that extraction narrow and behavior preserving.

Package C should itself land in stage-sized changes: read-only source refresh, preparation/policy state, segmentation/resolution, packing/pruning, embedding, pooling/neighbors, then export/filter integration. Keep the legacy path and synthetic parity checks usable throughout. Package F likewise moves one stage at a time, updating imports/resources/tests before retiring its old location. Do not turn the table into a requirement for one large patch per row.

Include the writable `qwen3-4b` baseline in package A, exercise it after synthetic adapter checks in B/C, and complete its legacy-parity/idempotency report before the full catalogue migration in D. Existing backup availability permits direct local fixture mutation; it does not weaken the current-catalogue rehearsal/backup gates or the upstream read-only contract.

**Original execution order:** package A, followed by B on synthetic/copied fixtures. Do not begin with renumbering, migrating the live fetch DB, compacting either catalogue, or regenerating production embeddings. Baseline and design are complete only when the DDL/history protocol and artifact dispositions are reviewable, not when the filesystem counts have been refreshed.

### Required verification

- **Byte/evidence parity:** compatible attempts, offsets, selected outcomes, history, quarantine decisions, page members, vector blobs, profile blobs and configuration/provenance survive migration. Required external resources resolve to verified bytes. Check all migrated vector checksums; use bounded real inference separately for execution parity.
- **2025 legacy compatibility:** use the authorized writable `qwen3-4b` fixture to verify namespaced schema additions do not clobber existing raw/embedding records, compatible vector bytes survive and reruns are idempotent. Unknown provenance stays unknown; legacy workflow completion is not translated into modern stage completion or current-vector compatibility. Report this separately from catalogue-specific parity.
- **Existing test coverage:** preserve the expanded suite rather than the old 105-test baseline. Static inspection currently finds **186 declared test methods in 28 pipeline test files**, plus **19 in five Plotly Python test files** and the two viewer JS suites; this review did not execute them. Run relevant suites in their required environments during implementation, recording skips. The map environment alone previously skipped regex-dependent cases; run policy/Unicode cases in a compatible tokenizer/regex environment instead of treating those skips as validation. Retain source-edit races, stale packing rejection, no-op reruns, partial profiles, duplicate-writer prevention, failed/retried batches, memory recycling, and empty/small map cases.
- **Source growth and refresh:** use the explicit refresh operation to pull inserted/edited/blank/backfilled reviews and changed app metadata from read-only source fixtures, including a remembered upstream. Source contents/schema remain unchanged; raw destination changes become visible to normal processing without an extra catalogue sync. Unchanged reviews retain work, missing incoming IDs remain retained, and interrupted work resumes. Missing upstream does not prevent processing already imported data.
- **History:** edits and `REPLACE` preserve prior source evidence and never reuse offsets against changed text. Test source changes during segmentation/embedding/packing and during a rolled-back source transaction.
- **Approved policies and derived inputs:** all three active policies, strict boundary/short-input behavior, exact-version restores, effective text/hash/token counts and raw-to-derived spans survive. Test policy coexistence/order, edits during classification and empty sanitized inputs. Unchecked raw inputs remain packable; later unchanged retained checks do not invalidate work. No activation is replayed, and no new policy is enabled on an unconfigured DB.
- **Vector maintenance:** migration parity precedes any pruning. Verify default successful/no-work pack cleanup, explicit retention, no cleanup after failure/interruption, reference races and restartable short delete batches. Do not add automatic compaction or delete raw/evidence records.
- **Portable data:** copy the unified DB alone to a clean host/location, check out code/resources, build the step's own venv and download its recorded dependencies. Inspect/resume/export without the old catalogue, borrowed experiment environments or unrecorded asset sidecars. Downloading known resources is expected, not a portability failure.
- **Round trip:** process pending records remotely, return a consistent DB, and resume locally with all completed work retained. Test the default serial handoff; do not claim divergent local/remote updates have been merged. Verify backend compatibility before accepting remote inference under an existing recipe.
- **Per-step setup:** each processing directory has a usable `requirements.txt`/locks and documented venv construction, plus optional model setup. Exercise supported macOS and Linux configurations separately; do not invent CUDA segmentation support by documenting it.
- **Rename:** process an arbitrarily named DB, close it safely, rename it, and resume with the new path without losing recipe/cache/export identity.
- **Eligibility:** only confirmed games enter map/neighbor populations; descriptors 3/4 remain banned; other mature descriptors do not acquire a blanket ban. Metadata changes are picked up without unnecessary model inference.
- **Concurrency:** source writes, inference result commits and partial pool/export coexist with bounded lock waits. Export releases its DB snapshot before projection, and two workers cannot commit contradictory versions of one selection.
- **Layout:** production import/resource/subprocess checks succeed without `experiments/` and `legacy/`. README commands work from the documented location. Processing roots contain no benchmark/report/notebook/generated artifacts; per-step environment/setup files are allowed. Existing notebooks appear under `experiments/2025/`; this year's studies appear under `experiments/2026/`.
- **Static product:** serve the generated `12_plotly-map` output from a generic static host. Check all four traces, click identity after filtering, persistent/remapped/unavailable pins, year/upcoming/unknown metadata, platform/tag any/all/exclusions, search/reset interactions, lazy category fetch and failed-load retry. Verify shard/index population matches the eligible exported snapshot and hashed-file/manifest/compression behavior. Use current JS tests plus browser checks at narrow/wide viewports. No Flask, DB or embedding service is required to view it; retain current CDN/image dependencies.
- **Projection:** unchanged export/ownership migration reuses map checksums and builds no neighbor graph. Changed scheduling does not change recipe pins; interruption keeps completed perspectives; spawn-worker failures clean temporary arrays. Preserve the existing explicit legacy-layout archive/upgrade behavior. Compare profile bytes/membership and coordinate reuse for unchanged maps; new stochastic fits use neighborhood/landmark checks, not an invented exact-coordinate requirement.
- **Live-refresh isolation:** audit commands and changed paths against the explicit allowlist of mid-refresh/candidate/fixture paths. Resolve symlinks and existing file identity before any write. No script defaults its writable DB/output/work directory to `datasets/__source/`, a remembered upstream, or an alias of one; no automatic writable DB discovery. Test processing/init/refresh/migration/maintenance guards before schema/lock/output creation. An upstream default is allowed only as a read-only refresh input. The live job/environment remains untouched, and package I stays deferred while those paths are in use.
- **Performance:** compare representative pending-review and packing/embedding work with the existing runner, measuring DB lock time as well as throughput. Do not use an active competing GPU job as the final benchmark. Retain small-memory smoke settings until standalone measurement is possible.

## 9. Recommended decisions and remaining design work

The agreed direction is **one portable processing DB, independent stage commands with per-step environments, static map as the maintained product, legacy server search, shared cross-step code, and year-grouped experiments**. Downloadable assets/models stay outside the DB, identified by recorded configuration. Processing numbers are below 10; user-facing products are 10+.

This revision recommends:

1. Use the **eight processing stages in section 5**, including dedicated `03_review-inputs`, while keeping `12_plotly-map` as the static product. Archive server search and research separately; defer fetcher-internal moves until the live refresh ends.
2. Build **a fresh candidate from the current catalogue**, preserving catalogue corpus/metadata/results/history and extant policy/evidence/cache state before resuming normal pruning. The old mid-refresh raw DB and embeddings need not survive; a validated candidate may replace that DB. Leave `datasets/__source/` and its live writer/dependencies untouched throughout.
3. Keep **explicit read-only upstream refresh** as a supported operation, with remembered source location and required explicit processing destination. Guard all processing writes against protected/aliased/upstream paths. Preserving the catalogue's current `__source` locator does not grant it writable-target status.
4. Follow **storage/guards → stage and refresh adaptation → migration rehearsal → cutover → layout/archive → portability acceptance**. Treat the missing filter-index export integration as a bounded production gap to close with export adaptation. Keep dependency upgrades, policy tuning, semantic research, site publication and actually importing the live refresh outside this work.

Package A must still produce the exact DDL/indexes, source-history/`REPLACE` protocol, provenance compatibility mapping, source-identity conflict policy, backup locations/retention and command transition details. These are implementation design gates, not reasons to wait for the unrelated live refresh or redo completed model work. Recreate stage environments only at final paths with recorded compatible versions, and distinguish verified embedding platforms from the separate unsupported CUDA segmentation backend.

Implementation was subsequently authorized by the user. Packages A–H were executed locally, and package I was completed after the user confirmed the live refresh had finished on November 21, 2026. See the [implementation results](cleanup/implementation-status.md) for validation and limits. A remote-host/CUDA acceptance run remains unverified because no remote host/backend was supplied.
