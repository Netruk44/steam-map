
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Incremental processing of currently available data

Date: 2026-11-05

The normal pipeline commands now process currently committed data without requiring any previous stage to be 100% complete. They can be rerun unchanged as fetching, segmentation and embedding produce more data. Pooling and export run alongside the live embedding process, and games can appear on the map with only some of their reviews/pages embedded.

The first production validation created **56,119 app profiles**, followed by exports for **seeds 0, 1 and 2**, while embedding continued. Of those app profiles, 50,148 had partial current-page coverage and 5,971 had all current pages embedded. That first export exposed a missing legacy app-type filter: its counts included non-game apps. [Document 59](59_game-only-map-eligibility.md) records the subsequent game-only correction; normal export and neighbor queries now require stored Steam type `game`, independently of embedding completeness.

The map lives in the ordinary dataset output, `datasets/2026-mid-refresh/outputs/catalogue-v1/plotly`. Repeat the same commands to refresh it:

```sh
REPO_DIR=/Users/danielperry/Developer/repos/steam-natural-search
DATASET_DIR="$REPO_DIR/datasets/2026-mid-refresh/outputs/catalogue-v1"
"$REPO_DIR/12_plotly-map/.venv-map/bin/python" -u \
  "$REPO_DIR/13_review-pipeline/pool.py" --run "$DATASET_DIR"
"$REPO_DIR/12_plotly-map/.venv-map/bin/python" -u \
  "$REPO_DIR/13_review-pipeline/export_map.py" \
  --run "$DATASET_DIR" --output "$DATASET_DIR/plotly" --seeds 0 1 2
```

There is no extra mode, coverage threshold, alternate dataset or separate publishing workflow for partial data. The original complete-data calculations remain the same once all of their inputs have arrived.

## Stage behavior

| Command | Inputs consumed and rerun behavior |
|---|---|
| `snapshot.py` / `sync.py` | Import currently fetched source rows. Already committed working rows are usable during or after an interrupted import. Another refresh finds new/edited reviews and metadata. |
| `segment.py` | Process reviews without a valid completed result, using saved attempts where applicable. A concurrently edited source version is deferred rather than receiving results generated for its old text. |
| `resolve.py` | Process currently available unresolved/failed selections without waiting for the first pass to finish. Previously resolved selections remain tracked. |
| `pack.py` | Pack accepted/unresolved partitions currently available for a game. Other reviews can still be missing segmentation or have failed. Later valid selections invalidate that game's pages/profile for the next packing pass. |
| `embed.py` | Embed currently packed unique inputs and reuse content-addressed cached vectors. Packing need not be complete. With no pages, finish successfully without loading weights or prematurely pinning an absent packing recipe. |
| `pool.py` | Pool all embedded current pages available for each game. Missing vectors do not block the game. Reruns recompute changed profiles and preserve unchanged ones. |
| `export_map.py` | Project all currently pooled profiles into the same normal output. Changed geometry/membership refits requested seeds; unchanged geometry reuses coordinates and refreshes metadata. |
| `neighbors.py` / `status.py` | Inspect currently committed profiles/counts without requiring complete upstream status. |

With no available input, processing commands can complete an empty invocation and be rerun later. An initially empty map export returns successfully without pinning settings. If an existing map loses all eligible games, it is refreshed to an empty map, and the same output can refill on a subsequent invocation. One/two-game maps use simple fixed coordinates; larger populations use the existing UMAP configuration. Actual invalid source offsets, corrupt vectors and hard context violations are still errors; completeness requirements were removed, while data/model integrity checks remain.

A stage's `complete` status now describes a completed invocation. It does not assert that the fetch is finished or that no later input can arrive. Work arriving behind a running stage's cursor is picked up by the next invocation. The normal commands do not automatically launch one another or become permanent polling services.

## Incremental pooling

Previously, `pool.py` skipped every game already present in `profiles`. That would leave partial profiles permanently stale after more embeddings arrived.

Schema version **4** adds `profile_inputs`, keyed by app ID. Each row records a signature of the current available page IDs, document hashes, page token weights, vector dimensions/checksums, and the current page count. It also records embedded-page count, total current-page count, and available source-token mass.

On a rerun, an unchanged signature reuses the existing profile bytes. A changed signature recomputes the source-token-weighted normalized mean from available vectors and replaces that game's profile and input record atomically. A shared cached vector contributes separately to every page occurrence and game that uses it. Profiles with no remaining embedded current pages are removed. Source/selection invalidations also remove their input-tracking records.

The migration is additive and automatic. Existing pages, vector caches, model/recipe pins and profiles are retained; the next pooling pass establishes signatures for legacy profiles. Coverage is included in the normal export's `data/shared.json`, and `status.py` reports coverage recorded at the last pooling pass. The current page count covers currently packed reviews; it is not a claim that the Steam fetch or segmentation has finished.

## Concurrent stages

Normal processing commands use per-stage invocation locks instead of a dataset-wide pipeline lock. Two invocations of the same stage are rejected, while different stages can work concurrently. SQLite WAL and short write transactions arbitrate updates. Map export locks its own output directory, not the source dataset.

The embedding process that was already running when this change was made still holds the legacy dataset lock. Pooling/export work alongside it without restarting it. A new embedding invocation checks that legacy lock as well as its stage lock, preventing a second model-bearing run from being launched over the old one.

Concurrency is guarded at the affected data boundaries:

- Serial and batched segmentation commit attempts/selections only if the source text hash is still current. A newer selection is not overwritten by an in-flight older first-pass result. Resolution also checks that its prior selection has not changed.
- Packing prepares outside the write transaction, then verifies the game's current review/text-hash/offset signature in the commit transaction. A changed input set is left pending for the next run instead of committing stale pages.
- Pooling rereads each changed game's available inputs after obtaining its short write transaction, so an import/repack cannot resurrect a profile derived from removed pages.
- Export copies profiles, source metadata and coverage from one SQLite read snapshot. It ends that source transaction **before UMAP**, allowing embedding/import commits and WAL checkpointing during projection. The exported profile bank, metadata and coordinates retain matching membership even if new profiles arrive meanwhile.
- Source/segmentation forks copy their source tables and metadata from one attached-database read snapshot without taking the source's dataset-wide lock.

Frozen asset checksums, tokenizer/model/runtime identity, selected page-packing configuration, vector checksums and projection-setting pins remain enforced. Routine progress JSON remains throttled to 60 seconds with unconditional terminal status writes.

## Verification

**101 tests pass.** Added coverage exercises the ordinary command entry points with incomplete/running upstream statuses, partial game profiles, unchanged-byte reuse, refresh after a new page vector, and repacking after another review receives a segmentation. Tests also cover concurrent legacy embedding locks, duplicate-stage rejection, serial/batched stale-source rejection, resolution during an unfinished first pass, stale prepared-game rejection, source-snapshot release before projection, normal map refitting/reuse, and zero/one/two-game handling. Existing durability, provenance, quarantine and memory-worker tests continue to pass. Python 3.9 compilation passed for all changed runtime modules.

The initial all-app production validation had a **56,119 × 2,560** profile bank; the corrected game-only export is documented in [document 59](59_game-only-map-eligibility.md). Verification checked finite normalized vectors, exact agreement between profile/map/shared-metadata membership, finite coordinates for all three seeds, and profile/projection file checksums. Embedding was `running` both at export snapshot time and after export, when its progress had reached **171,313 inputs**. The ordinary Plotly viewer was opened successfully over localhost and rendered that initial map; the game-only correction regenerates the same normal output.

Artifacts: [production validation](../../experiments/2026/pipeline-incremental/outputs/available-data-v1/validation.json), [normal map export](../../datasets/2026-mid-refresh/outputs/catalogue-v1/plotly/export.json). The output contains currently processed data; later normal pooling/export invocations update it as the source bank grows.
