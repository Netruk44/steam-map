# Pipeline cleanup and single-database migration plan

Planning date: **2026-11-09**, revised after discussion of portability, static hosting and directory conventions. Status: **proposal only**.

This document is the only new deliverable for this planning task. The processing pipeline is running. Do not move files, edit runtime code or frozen assets, modify databases, rebuild environments, or interrupt processing as part of preparing this plan. Existing uncommitted changes to the pipeline README, segmentation message and incremental test are unrelated prior work and must remain intact.

## 1. Intended outcome

Restore the original repository contract: **the same database file moves through independently runnable, incremental processing stages**. A command should accept `--db /path/to/whatever.db` and operate on that file directly. Renaming `source.db` must not require a new dataset, a special import, or recomputing compatible results.

The desired main path is:

```text
Steam fetching / source merge
           ↓
the chosen dataset .db
           ↕
tags → review segmentation → snippet paging → page embedding → game pooling
           ↓
Plotly export / viewer
```

Raw Steam records, processing state, source versions, recipe/configuration identities, segmentation evidence, page membership, embeddings and pooled profiles belong in that database. Downloadable models, tokenizers, code, assets and environments can remain external. Small dataset-specific configuration such as the exact chosen template text can be recorded in the DB without requiring every asset's bytes to be embedded there.

The portability test is **copy DB to a remote GPU host → prepare that step's environment/download its recorded dependencies → process pending work → copy DB back → resume locally**. This must not require a second processing database or an unrecorded adjacent catalogue directory.

Keep the numbered-directory distinction: **01–09 are processing steps; 10 and above are user-facing products**. A processing root should contain its README, supported entry points, per-step `requirements.txt`/locks and optional environment/model setup scripts. Step-specific `.venv/`, implementation, resources and tests can live inside that step. Experiments must not be intermingled with the normal commands.

The static Plotly map is the maintained user-facing output. Mark the Flask API, React search interface and old search/index CLI code as **legacy**, with no obligation to keep an embedding-model server running. Any future local/browser semantic search is a separate optional investigation.

This is a storage and organization change. It does **not** select a new representation or change segmentation, sampling, weighting or map settings.

## 2. What exists today

### Two databases and a required refresh hop

The fetched data lives in `datasets/2026-mid-refresh/source.db`. Current processing instead opens `datasets/2026-mid-refresh/outputs/catalogue-v1/pipeline.sqlite3` and loads required frozen assets from that catalogue's `assets/` directory.

[`source_sync.py`](../../13_review-pipeline/source_sync.py) copies source rows into separate `games` and `reviews` tables. It detects new/edited text, archives prior selections, and invalidates affected pages/profiles. [`common.connect()`](../../13_review-pipeline/common.py) takes a catalogue directory and appends `pipeline.sqlite3`; it does not accept the original fetched DB as the processing database. This is why a source merge was invisible to `segment.py --run ...` until a separate refresh occurred.

Useful properties of this arrangement are source isolation, resumability, historical evidence, and frozen recipe assets. Those properties do not require a permanently separate database. Namespaced tables, versioned inputs, short transactions and configuration/asset identity records can provide them inside the dataset DB. Normal WAL read/write overlap supports this design; serialized writes are an operational consideration, not a reason to retain the extra catalogue by default.

### Repository inventory

A filesystem-only inventory found **14 numbered directories, 308 files immediately inside them, and 207 top-level Python files**. These counts include operational code and configuration as well as experiments; they are not a deletion count. No database scan or model run was needed for this inventory.

| Current directory | Main role today | Proposed disposition |
| --- | --- | --- |
| `01_gamedataset` | Fetch Steam apps, details and reviews | Keep as the first stage, including its own requirements/setup/venv. Move its old notebook to `experiments/2025/notebooks/` and helpers into a subdirectory. |
| `01a_gametags` | Fetch community tags | Keep as a distinct stage, provisionally numbered `02`. Move the response example out of its root and add a README. |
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
| `12_plotly-map` | Actual Plotly viewer/export utilities plus bounded comparison tooling and numerical environment | Keep the static viewer as user-facing directory `12_plotly-map`. Promote export generation into processing step `07_map-export`; move bounded comparison tooling to the 2026 experiments. |
| `13_review-pipeline` | Current production implementation mixed with benchmark/trace/analysis tools | Distribute entry points and private implementation across the appropriate steps; put cross-step code in `shared/`. Move research tooling to `experiments/2026/`; retire the separate numbered umbrella directory after migration. |

Legacy search should have a relocation index and a clear README stating its historical model/schema assumptions. Preserve it for reference without advertising it as part of the supported processing workflow. Porting or redeploying it is outside this cleanup's scope. Use `legacy/` for retired product implementations and year-grouped `experiments/` for research; these have different meanings.

### Dependencies that make blind moves unsafe

- Production loads seven frozen modules originating in experiments: `llm_constraints.py`, `llm_demonstrations.py`, `llm_segment_reviews.py`, `moe_target_math.py`, `moe_temperature_math.py`, `paging_math.py`, and `qwen3_model.py`. They are already copied into `13_review-pipeline/vendor/` and catalogue assets. Promote the actual production versions; do not substitute newer similarly named experiment files.
- [`export_map.py`](../../13_review-pipeline/export_map.py) copies `index.html`, `index.js`, `index.css`, `modules/` and `icons/` from `12_plotly-map`. That dependency must move with the production viewer.
- Active Python environments are inside `06_review-segmentation`, `02_embeddingdataset` and `12_plotly-map`. Checkpoint records also contain machine-specific paths. Environment relocation cannot be treated as an ordinary file move.
- Frozen manifests, implementation hashes, test fixtures, historical report links, generated viewers and copied benchmark packages contain paths. Some hashes participate in recipe compatibility checks. A path-only cleanup must not accidentally invalidate millions of completed results.

## 3. Behavior that must survive unchanged

1. **Incremental normal commands.** Every stage processes currently available committed inputs and resumes on rerun. No mandatory all-upstream-complete gate, separate preview path, automatic downstream launch, or all-reviews-embedded requirement for placing a game.
2. **Existing semantic recipe.** Keep the current non-thinking MoE segmentation, target-rate retry rules and optional 27B follow-up. Keep source-preserving offsets, deterministic shuffle seed 0, the soft 512-token page target, current review-only embedding template, float32 Qwen3-Embedding-4B contract, token-weighted page pooling and current map defaults.
3. **Execution improvements.** Preserve the supported shared-weight worker/batch path, prefix/retry caching, tokenizer batching and parallel page preparation, bounded embedding batches, isolated inference-worker recycling and bounded OOM recovery. Do not replace them with slower experimental predecessors while reorganizing files.
4. **Progress and durability.** Keep `tqdm(smoothing=0)`, durable per-attempt/per-batch commits, throttled routine JSON updates and immediate final/error/interruption updates. JSON is an observability export, not the authoritative completion record.
5. **Version safety.** A result belongs to the exact review text, selected partition, recipe and model that produced it. Edits must not attach old offsets or embeddings to new text. Concurrent stale work must be rejected at commit.
6. **Eligibility policy.** Maps and original-space neighbor queries include confirmed Steam type `game` and exclude content descriptor IDs 3 or 4, including mixed lists. Do not infer eligibility from names, ban all mature descriptors, or restore excluded DLC/soundtracks. Keep raw records and caches; do not turn output filtering into destructive source deletion.
7. **Explicit quarantine.** Retain review-ID-plus-text-hash exclusions, raw text, reasons, evidence and reversible decisions. New text versions are evaluated independently. Do not introduce automatic quarantine rules as part of cleanup.
8. **No unproven semantic fixes.** Repetition suppression, length correction, PCA ordering, clustering and the Stanley Parable weighting/map observations remain separate research questions. The current request is not authorization to adopt them. See [the recorded Stanley Parable case](61_stanley-parable-map-diagnosis.md).
9. **Static product.** Viewing, filtering and navigating the published map must not require Flask, Python, a database connection or a running embedding model. Assets and exported datasets can be served by ordinary static hosting. Optional future text embedding must not become a requirement for loading the map.

## 4. Single-database design

### 4.1 One explicit file path

Use `--db FILE` consistently across fetching, segmentation, paging, embedding, pooling, status and export. The filename is not part of recipe or dataset identity. Do not require a file to be named `source.db`, append `pipeline.sqlite3`, or guess a DB when multiple files exist in a directory.

Store a stable dataset identity and schema version inside the database. Runtime caches, advisory locks and export ownership records should use that identity plus the actual selected file. A later filename change must retain cached work and recognize existing exports; never rename an open production DB and its WAL as a shortcut.

The normal workflow should become conceptually:

```text
segment --db FILE
resolve --db FILE                 # optional
pack --db FILE
embed --db FILE
pool --db FILE
export-map --db FILE --output DIRECTORY
```

These are proposed interfaces, not commands available today. There is no required `snapshot` or `sync` command between a merge and ordinary processing. Source-change discovery becomes internal processing behavior against the same file.

### 4.2 Preserve source tables; namespace processing tables

Leave `gamelist`, `appdetails`, `appreviews`, review-summary, tag and fetch bookkeeping tables readable by the existing source tools. Add a separately versioned namespace for derived state. Use a prefix such as `rp_` to avoid collisions with legacy embedding tables; finalize exact DDL before implementation.

| Current catalogue state | Proposed same-DB home / treatment |
| --- | --- |
| `games`, active `reviews` source clone | Read the canonical source tables through shared adapters/views. Do not maintain a second independently refreshed active corpus. Preserve source fingerprints and necessary historical evidence separately. |
| `meta`, stage status, recipe pins, execution history | Namespaced dataset/stage/configuration tables. Separate semantic recipe identity from execution settings and local paths. |
| `attempts`, `segments`, `resolved` | Versioned segmentation records linked to stable app/review identity and exact text hash. Retain original IDs and evidence. |
| `review_history`, `source_imports` | Historical source versions and migration/import records; preserve evidence even after the normal source-copy/import hop is removed. |
| `quarantine_batches`, `review_quarantine` | Namespaced immutable decisions keyed to ID and exact text version. |
| `packed_games`, `pages` | Page sets keyed to app, current source/partition signature and packing recipe; retain ordered source-span membership and token counts. |
| `vectors` | Exact vector blobs/checksums plus input-document and embedding-recipe identity. Reuse only an exact compatible rendered input. |
| `profiles`, `profile_inputs` | Profile blobs, recipe, contributing current-page signature, token mass and partial-coverage counters. |
| Required `assets/` contents | Record configuration, origin/version/hash manifests and any unique dataset-specific configuration. Downloadable payloads can live in external caches or versioned repository resources. |
| Processing progress JSON / map files | Optional/rebuildable exports, not required to resume the database. |

Existing `description_embeddings`, `review_embeddings`, `review_singledocument_embeddings` and `embedding_*` provenance/experiment tables, if present, remain intact. Audit them before final DDL. Historical embeddings with unknown template provenance must remain unknown; do not retroactively link them to the current template or mix vector spaces.

Source history may legitimately retain prior raw text, and page inputs necessarily contain source excerpts. The target is to eliminate the separate live source clone and its refresh requirement, not to discard historical evidence or prohibit all repeated text storage.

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

### 4.4 Discover new and changed data without a manual import

- New source review IDs become pending segmentation on the next normal run. An unchanged text hash and compatible recipe reuse existing work.
- An edited body creates a new source version; prior evidence remains recorded, while the new version needs segmentation. Changes invalidate the affected page/profile inputs, not every game's work.
- Metadata changes update labels/type/content eligibility without forcing review inference when the review-only input is unchanged.
- Source deletion and blanking remain explicit, documented cases. A merge that omits IDs is not a deletion request. Do not add cascading source/legacy-embedding deletion as an accidental consequence of new foreign keys.
- A source can change while a model call or packing task is executing. Verify the live review/version or game input signature within the commit transaction before accepting the result.

Correctness comes before avoiding scans. A first implementation can reconcile source fingerprints at stage start, without copying all source text into a new active-review table. Do not use only filename, modification time, row count, maximum ID or an old `complete` flag: those miss edits and some backfilled IDs.

For efficiency, evaluate lightweight source-change queues maintained by supported fetch/merge writers or SQLite triggers. Queues can identify affected reviews/apps; Python can compute exact hashes. Test every actual write pattern, including `INSERT OR IGNORE`, `INSERT OR REPLACE`, updates, deletes and rollback. In particular, do not assume `REPLACE` behaves like `UPDATE` or that delete-trigger behavior is identical across connection settings. Trigger bookkeeping must stay small and must not load models or repack a game inside a fetch transaction.

Retain a reconciliation path for older/uninstrumented imports and schema changes. Old selected text versions must be preserved before they can be lost, including replacements by an external writer; specify the history/trigger/version-snapshot mechanism before cutover. Merely detecting a changed hash after old text has disappeared is not enough for historical source evidence.

### 4.5 Concurrency and partial data

WAL normally permits readers and a writer to proceed concurrently; a reader sees a committed snapshot. The user's read/write expectation is correct. Separate processing storage is not needed merely to let a map reader coexist with embedding writes. [SQLite isolation documentation](https://sqlite.org/isolation.html).

There is still only **one writer at a time**. Long-lived readers can delay checkpoint progress, and occasional busy conditions still need handling. Keep short commits, bounded busy timeouts/retries and end the map's source read transaction before UMAP. WAL coordinates processes on one host, not a DB opened concurrently across remote hosts through a network filesystem. [SQLite WAL documentation](https://sqlite.org/wal.html).

These are distinct from application-level job coordination: preventing two segmenters from selecting/committing conflicting work is not a reader/writer lock. Keep per-stage duplicate-writer protection or equivalent transactional job claims; do not restore a dataset-wide application lock that blocks independent readers/stages.

Keep model inference, tokenization and UMAP outside DB write transactions. Embedding children return vectors; the coordinator remains the writer. Measure fetch/merge commit latency alongside processing throughput on a copied fixture.

Use input/version signatures to mark stale page sets and profiles. New data must not make the whole dataset unusable until all processing completes. A game with any eligible current embedded page can be pooled and exported, just as today. No new preview mode or full-game completion gate.

Map/neighbor eligibility should share one implementation with the source adapter. Current game/type and descriptor exclusions must be checked before projection and candidate ranking, not just hidden in the browser.

### 4.6 Local → remote GPU host → local

The default is a **serial handoff of one authoritative dataset**, not automatic multi-host synchronization:

1. Finish the current batch, stop relevant writers cleanly and produce a consistent transferable DB snapshot. SQLite's backup API can produce a separate snapshot file from a live DB; copying just the main file while writes remain in its WAL is not the handoff procedure. [SQLite backup documentation](https://sqlite.org/backup.html).
2. Copy that DB to the remote host. Check out the recorded code/resources and construct only the processing step's environment from its own requirements/setup files. Download its recorded models/tokenizers rather than shipping a model cache or a venv.
3. Process some pending work with `--db FILE`, retaining committed progress on interruption. Record host/backend/software/execution provenance in the same DB.
4. Stop the remote process cleanly and return a consistent updated DB. Replace the local working DB only when the local authoritative copy has not independently advanced, then resume normal commands.

Do not imply that replacing a locally changed DB with a remote copy merges them. If local fetching/merging is to continue during a remote job, leave incoming data in a separate staging DB and merge it after the processed DB returns, or design a separate validated results-import tool. Divergent-copy reconciliation is additional scope, not an invisible feature of file copying or WAL.

Preserve semantic recipe identity across locations. Hostname, absolute paths and accelerator name are execution metadata. Model weights, quantization/precision, tokenizer, prompts, rendered input and pooling define compatibility; changing them cannot be hidden by moving hosts. Cross-backend numerical/segmentation parity must be measured before permitting mixed backend results in one recipe. A new GPU family should not force reprocessing completed work solely because its device string differs.

Data portability does not itself provide every inference backend. The present production segmenter is MLX on Apple Silicon; generic CUDA execution for that selected MoE model needs its own adapter and bounded verification. The embedding step already has device choices, but its recipe checks also need auditing for portable execution. Keep CUDA/Metal requirements and compatibility notes with each step.

## 5. Repository organization

### Proposed final layout

Keep processing steps in **01–09** and active user-facing products at **10 or higher**. Exact names/numbers remain provisional, but this distinction is intentional. Retaining `12_plotly-map` avoids needless consumer-path changes; there is no need to fill the vacated legacy product numbers 10 and 11.

```text
01_gamedataset/              README.md, run.py, requirements.txt, [setup.sh], .venv/
02_gametags/                 README.md, run.py, requirements.txt, [setup.sh], .venv/
03_review-segmentation/      README.md, run.py, resolve.py,
                             preflight.py, quarantine.py, apply_overrides.py,
                             requirements.txt, [setup.sh], .venv/, lib/, resources/, tests/
04_review-paging/            README.md, run.py, requirements.txt, .venv/, lib/, tests/
05_embeddingdataset/         README.md, run.py, requirements.txt, [setup.sh], .venv/,
                             lib/, resources/, tests/
06_review-aggregation/       README.md, run.py, neighbors.py, requirements.txt,
                             .venv/, lib/, tests/
07_map-export/               README.md, run.py, requirements.txt, .venv/, lib/, tests/

12_plotly-map/               maintained static HTML/CSS/JS viewer, modules/, icons/, README

shared/                     code genuinely reused across processing steps
  storage/                  source adapters, schema, versioning, locks, progress
  provenance/               recipes, hashes, dependency and runtime identity
  eligibility.py            shared game/content policy
  embedding_contract/       shared tokenizer/model input contract where needed

tests/                      cross-step integration/regression tests
tools/                      status, one-time migration and backup/merge utilities
experiments/
  2025/notebooks/            pre-existing notebooks, grouped by original component
  2026/                     this year's studies, grouped by related subject
legacy/search/              retired index/query CLI, Flask API and React search UI
docs/                       plans, findings and historical narrative
datasets/                   chosen DBs and regenerable exports
```

Brackets mark optional files, not literal filenames. Each processing step owns its environment definition and private `.venv/`; do not run production by borrowing a venv inside an archived experiment. Requirements/locks may have platform-specific variants in the same stage, e.g. macOS/MLX and Linux/CUDA. A setup script may create the venv and download pinned assets. No new root `envs/` directory or environments inside the DB are proposed.

Use `shared/` only for actual cross-step dependencies. Segmentation workers, page preparation, isolated embedding workers and map-export internals should live under the relevant step's `lib/` unless another stage genuinely needs them. Avoid moving every implementation module into a misleading global shared package. Numbered directories remain independently runnable; importing storage/status must not import Torch or MLX.

`07_map-export` generates the map dataset and bundles the viewer from `12_plotly-map`; the latter is the user-consumable static product. Publishing must require only static files, not the builder's venv or the source DB. Its maintained UI assets can follow normal web project conventions.

Root-level `extract_table.py`, `merge_db.py` and `merge_db_tables.sh` belong in `tools/` after their callers are updated. Environment installation scripts, requirements and locks stay with the step they configure. Do not move secrets into documentation or version control; the existing fetcher's `.env` must remain private and have an explicit runtime location.

### Root-file rules

| Item | Destination / rule |
| --- | --- |
| README and supported stage Python commands | Keep at processing-stage root. Prefer a consistent `run.py`; additional named commands only when they implement a real operation for that stage. |
| Python helpers and duplicated SQLite/model modules | Step-specific `lib/` or genuinely cross-step `shared/`. Avoid a new copy of `common.py` in every stage. |
| Regression tests and synthetic fixtures | The step's `tests/`, with cross-step tests at repository `tests/`. Keep useful coverage. |
| Benchmarks, experiment runners, comparative analysis, report builders, trace tooling | `experiments/<year>/<study>/`, with their own README and reproduction commands. |
| Active prompts/defaults/calibration/tokenizer manifests | Versioned step resources or downloadable pinned assets. DB records the chosen configuration/identity; unique small custom text can be stored there. Historical variants remain with their experiments. |
| Plotly HTML/CSS/JS/modules/icons | Keep the maintained static product in user-facing `12_plotly-map`, separate from the processing export step and experimental report viewers. |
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
```

Preserve finished studies that explain production choices, failed approaches, raw measurements and diagnostic cases. Do not delete the length-correction study merely because it was not adopted. Historical outputs, frozen code, licenses and model-origin records remain evidence.

Future annual experiments get a new year directory. Keep related runs within a study together; record continuation links when a later year's work builds on it. Do not infer the experiment year solely from a filesystem timestamp changed by a copy or move.

Record an old-path → new-path move manifest before reorganizing. Update active READMEs, local report links, resource locators, environment references, workspace configuration and package builders. Historical command examples can remain verbatim where editing would misrepresent a recorded run; add a clear relocation index. Historical fingerprinted artifacts should not be rewritten simply to make their internal paths prettier.

If an old report needs an old layout, reproduce it in an explicit experiment compatibility workspace or adapt its loader using a path map. Do not leave a hidden production dependency on archived experiment paths. Static import analysis is only a starting point: `sys.path` changes, subprocess commands, template loads and frozen modules also need checking.

### Optional future browser/local text search

Browser-side embedding is feasible in principle: Transformers.js documents text feature extraction using WebGPU through ONNX Runtime Web. That makes a static page with optional local inference a plausible experiment, rather than requiring a maintained Flask service. It is not evidence that the current 4B checkpoint already runs acceptably in all browsers. [Transformers.js WebGPU guide](https://huggingface.co/docs/transformers.js/v3.8.1/en/guides/webgpu).

The current representation uses Qwen3-Embedding-4B, with up to 2,560 dimensions. Its four billion parameters imply roughly 2 GB of raw 4-bit weights or 8 GB at 16-bit, before runtime overhead; these are size arithmetic, not browser download or memory measurements. [Qwen model card](https://huggingface.co/Qwen/Qwen3-Embedding-4B).

An arbitrary smaller encoder does not produce queries compatible with the existing game vectors just because dimensions match. Two sensible research options are testing a supported export of the same model, or building a **separate compact search index** with a browser-friendly model for both game documents and queries. The latter can highlight matching app IDs on the existing map without changing its coordinates.

Keep this optional and deferred. A bounded experiment should measure first download/cache size, cold/warm query latency, browser/GPU coverage, numerical/retrieval quality, game-index bandwidth and local processing of user text. The ordinary static map and game-name filtering must work without loading any embedding model. If investigated, place the study under its actual year's experiment directory; do not introduce a new active server or change production vectors during this cleanup.

## 6. Concrete split of `13_review-pipeline`

There are **53 Python files** at this directory's root. A static walk from its 14 operational CLI entry points reaches nine local helper modules. The remaining 30 files are mostly research/diagnostic tooling; this is a classification aid, not proof they are all disposable.

| Current files | Proposed home |
| --- | --- |
| `segment.py`, `resolve.py`, `preflight.py`, `quarantine.py`, `apply_overrides.py` | Segmentation-stage entry points with private implementation in that step's `lib/`. |
| `pack.py`, `embed.py`, `pool.py`, `neighbors.py`, `export_map.py` | Paging, embedding, pooling/neighbors and map stages respectively. |
| `status.py` | Lightweight cross-stage operator tool accepting the same DB file. |
| `snapshot.py`, `sync.py` | Retain for legacy replay/migration if needed; remove from the required normal workflow after direct-DB cutover. |
| `fork_dataset.py` | Optional dataset-copy/experiment utility in `tools/` or experiments, adapted to a self-contained DB. A fork must not be required for ordinary source growth. |
| `common.py` | Split storage, provenance, invalidation, eligibility, locking and progress concerns into shared production modules. Preserve behavior before further simplification. |
| `inference.py`, `fast_inference.py`, `batch_inference.py`, `worker_segmentation.py` | Segmentation step's `lib/`. |
| `packing_workers.py` | Paging step's `lib/`. |
| `page_embedding.py`, `embedding_process.py` | Embedding step's `lib/`; only any truly reused model/input contract belongs in `shared/`. |
| `source_sync.py` | One-time legacy migration/reconciliation logic where needed; remove the permanent cross-DB source-copy architecture. |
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

## 7. Migration of already completed work

### Timing and recovery

Implementation must wait for an agreed maintenance boundary. The currently running command stays untouched. At cutover, stop relevant writers cleanly, ensure no inference child is still submitting, and take consistent SQLite backups of **both** the fetched DB and catalogue. A plain file copy of an open WAL database is not the backup procedure.

Use a copied dataset to develop and verify the migration first. Do not begin with a destructive live move or delete the old catalogue as soon as rows appear in the destination. A resumable, idempotent migration and its validation manifest must exist before production cutover.

### Migration sequence

1. Inventory the schemas and provenance in both DBs, their source identities and any legacy embeddings. Record exact table/row/vector counts, required asset hashes, recipe identifiers and current exclusions. Counts change as processing proceeds; earlier investigation counts are not a migration baseline.
2. Create additive namespaced destination tables and a migration ledger. Avoid existing table names. Do not modify the canonical fetched review text to match the old catalogue.
3. Reconcile source identities by app ID, recommendation ID and exact text hash, preserving original case IDs. Classify exact matches, new destination reviews, edited destination reviews, missing source rows and quarantined versions separately.
4. Transfer attempts, selected partitions, second-pass decisions, source histories, quarantines, recipe/asset records, cached vectors and dependency metadata. Copy vector bytes and checksums exactly; do not decode/re-encode them through a different numeric dtype or serialization format.
5. A catalogue result whose text no longer matches the destination remains historical evidence, not a current selection. An old-only raw review must remain recoverable as history; do not silently add it back to the live fetched table or silently discard it.
6. Reuse page sets and profiles only when their complete recorded input signatures still match. Preserve other content-addressed vectors as cache entries, even when their old page membership is no longer current. Unreferenced cache entries are not corruption and are not automatically deleted.
7. Transfer recipe/asset identity manifests and unique small configuration. Ensure external resources are retrievable at recorded immutable versions, then test fresh-host download/verification on the copy. Do not migrate model caches or venvs into the DB.
8. Replace absolute catalogue-path identity in locks/export ownership with the stored dataset identity. Preserve existing map exports and provenance. A path-only migration should not require a new UMAP fit when the eligible input profiles and projection recipe are unchanged.
9. Run the validation matrix below, then switch the documented commands to `--db FILE`. Observe a bounded resume before launching the next large pass. Keep the original catalogue and backups until the migration has been accepted.

Avoid silently weakening fingerprint checks. For example, the current sampler hashes its implementation file and recipes include software versions. Package moves/refactoring may alter those hashes. Preserve the old identities as historical facts and record the new implementation/execution identity explicitly. Define and test the compatibility mapping; never rewrite old provenance to claim that old results were generated by the relocated code.

Ordinary filename changes and output-directory choices must not create new semantic recipe identities. Actual model/template/tokenization/packing changes still need a new compatible namespace or explicit new recipe; they must not overwrite old cached vectors.

### Rollback

Before new results are written, rollback can restore the consistent pre-cutover backups and old commands. After new results exist in the unified DB, switching back to the old catalogue would strand that work. Either migrate those new records back with validation or retain the unified DB while reverting code against a compatible schema. Document the selected rollback boundary; do not promise a lossless rollback by simply deleting new tables.

## 8. Implementation phases and acceptance criteria

| Phase | Work | Exit condition |
| --- | --- | --- |
| A. Planning and inventory | This document; read-only dependency inventory and proposed moves | No runtime/data changes; stage/experiment boundary and target storage contract are reviewable. |
| B. Same-file storage adapter | Add namespaced schema, raw-table adapters, versioned work discovery and portable dependency/configuration records on copied fixtures | A complete synthetic pipeline runs against one arbitrarily named DB with no required catalogue directory or manual sync. |
| C. Legacy migration | Build resumable migration and provenance/bytewise verification using a dataset copy | Existing compatible work survives; edited/new inputs alone become pending; rollback is documented. |
| D. Production cutover | At a maintenance boundary, back up and migrate; run bounded real-model resume checks | Normal direct-DB commands work, prior caches are reused, source fetching/merging remains compatible. |
| E. Directory and environment cleanup | Promote step/private/shared modules; move year-grouped experiments and legacy search; retain per-step requirements/setup/venvs; finalize numbering and docs | Production runs without `experiments/` or `legacy/`; processing and user-facing directories respect the numeric boundary and each step can prepare its own environment. |
| F. Operational verification | Resume normal work, test partial pool/export and source growth, measure writer contention and throughput | No unintended full reruns, completion gates, filtering regressions or material execution regressions. |

Do not combine semantic tuning, dependency upgrades, environment relocation and storage migration into one unreviewable change. Directory-only changes should be separate from the validated DB cutover where practical. If a production resource must be extracted first to enable the adapter, keep that extraction narrow and behavior preserving.

### Required verification

- **Byte/evidence parity:** compatible attempts, offsets, selected outcomes, history, quarantine decisions, page members, vector blobs, profile blobs and configuration/provenance survive migration. Required external resources resolve to verified bytes. Check all migrated vector checksums; use bounded real inference separately for execution parity.
- **Existing test coverage:** adapt the current 105-test pipeline suite rather than replacing it with a smaller smoke test. Retain source-edit races, stale packing rejection, no-op reruns, partial profiles, duplicate-writer prevention, failed/retried batches, memory recycling, and empty/small map cases.
- **Source growth:** insert, edit, blank and backfill reviews through actual fetch/merge paths; rerun normal commands without `sync.py`. Unchanged reviews retain work, missing incoming IDs remain retained, and failed/unfinished work resumes.
- **History:** edits and `REPLACE` preserve prior source evidence and never reuse offsets against changed text. Test source changes during segmentation/embedding/packing and during a rolled-back source transaction.
- **Portable data:** copy the unified DB alone to a clean host/location, check out code/resources, build the step's own venv and download its recorded dependencies. Inspect/resume/export without the old catalogue, borrowed experiment environments or unrecorded asset sidecars. Downloading known resources is expected, not a portability failure.
- **Round trip:** process pending records remotely, return a consistent DB, and resume locally with all completed work retained. Test the default serial handoff; do not claim divergent local/remote updates have been merged. Verify backend compatibility before accepting remote inference under an existing recipe.
- **Per-step setup:** each processing directory has a usable `requirements.txt`/locks and documented venv construction, plus optional model setup. Exercise supported macOS and Linux configurations separately; do not invent CUDA segmentation support by documenting it.
- **Rename:** process an arbitrarily named DB, close it safely, rename it, and resume with the new path without losing recipe/cache/export identity.
- **Eligibility:** only confirmed games enter map/neighbor populations; descriptors 3/4 remain banned; other mature descriptors do not acquire a blanket ban. Metadata changes are picked up without unnecessary model inference.
- **Concurrency:** source writes, inference result commits and partial pool/export coexist with bounded lock waits. Export releases its DB snapshot before projection, and two workers cannot commit contradictory versions of one selection.
- **Layout:** production import/resource/subprocess checks succeed without `experiments/` and `legacy/`. README commands work from the documented location. Processing roots contain no benchmark/report/notebook/generated artifacts; per-step environment/setup files are allowed. Existing notebooks appear under `experiments/2025/`; this year's studies appear under `experiments/2026/`.
- **Static product:** serve the generated `12_plotly-map` output from a generic static host. Map navigation/name filtering works without Flask, Python, a source DB or an embedding-model service. Any optional future browser embedding is not downloaded merely to open the map.
- **Performance:** compare representative pending-review and packing/embedding work with the existing runner, measuring DB lock time as well as throughput. Do not use an active competing GPU job as the final benchmark. Retain small-memory smoke settings until standalone measurement is possible.

## 9. Decisions to settle before implementation

The agreed direction is **one portable processing DB, independent stage commands with per-step environments, static map as the maintained product, legacy server search, shared cross-step code, and year-grouped experiments**. Downloadable assets/models stay outside the DB, identified by recorded configuration. Processing numbers are below 10; user-facing products are 10+.

The following details need explicit resolution during design review, without blocking this planning document:

1. Finalize the processing-stage names/numbers while retaining the processing/product distinction. Search/index/API/UI retirement is the default; a local/browser embedding prototype is an optional later experiment, not a cleanup dependency.
2. Finalize namespaced DDL and the source-change/history mechanism, including external `REPLACE` writes. Choose a simple correct reconciliation baseline before optimizing it.
3. Choose the maintenance boundary, backup location and cutover/rollback procedure after the current processing job is safe to stop. Recreate each step's venv at its final path, with platform-specific model/setup support verified separately. Do not move a live environment or ship venvs/model weights with the DB.

Do not perform the proposed moves or database migration merely because this document exists. It records a concrete plan for a later implementation task.
