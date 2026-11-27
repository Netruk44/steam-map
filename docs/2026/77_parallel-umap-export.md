
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Parallel UMAP export on the M5 Ultra

2026-11-14. Implements the user's requested UMAP update, invocation-local neighbor reuse and simultaneous map generation. Exact seeded reproducibility is secondary to producing three useful perspectives and checking local neighborhoods/landmark relationships. Live page embedding remained running throughout the experiment; no review processing or inference configuration was changed.

## Environment and fixed inputs

- Existing map environment updated from **umap-learn 0.5.9.post2 to 0.6.0**. No other installed package changed; `requirements-bounded-map.lock` now pins 0.6.0. The earlier package inventory and lock are retained in the experiment output.
- Machine reports **30 logical CPU cores**. No CPU inference fallback or GPU model run was introduced.
- Completed production export copied into a separate frozen benchmark bank: **106,453 games × 2,560 float32 dimensions**, about 1.09 GB of vector data. The copied bank and archived legacy coordinates are independent of subsequent pooling/embedding progress.
- Cosine metric on the original profiles, no PCA, min-dist 0.01, **500 epochs**, seeds/perspectives 0, 1 and 2. The legacy map exports supply the comparison layouts; the user's approximately five minutes per old seed is a reported baseline, not an instrumented legacy rerun in this experiment.

The implementation uses UMAP 0.6's **parallel Adam optimizer and recursive initialization**, with `compatibility_layout=False`. Upgrading the package without selecting this path would keep legacy compatibility behavior. The new layout intentionally changes coordinates. See the [official large-dataset documentation](https://umap-learn.readthedocs.io/en/latest/large_datasets.html).

## Layout concurrency measurements

Each row generates all three full-size maps. One shared neighbor search precedes the layouts; its time is included separately, not multiplied by the number of perspectives. Processes receive bounded Numba thread counts and one BLAS thread, avoiding nested numerical thread pools. These are single traversal measurements on a machine with live embedding, not confidence intervals or a universal optimum.

### 100 neighbors, repulsion 1

| Simultaneous maps × threads/map | Three layouts, wall seconds | Neighbor search + layouts, seconds |
|---|---:|---:|
| 1 × 12 | 48.3 | 67.0 |
| 1 × 24 | 32.1 | 50.9 |
| 1 × 30 | 29.6 | 48.3 |
| 2 × 12 | 35.0 | 53.9 |
| 3 × 4 | 40.8 | 59.6 |
| 3 × 6 | 32.0 | 50.7 |
| 3 × 8 | 32.7 | 51.6 |
| **3 × 10** | **24.5** | **43.2** |

Shared neighbor search used 24 threads and took about **18.7–18.8 seconds**. The 3 × 10 layout trial accumulated about **18 average CPU-core equivalents** across its processes, versus about 13.7 for sequential 1 × 30. It was approximately 17% faster in layout wall time than 1 × 30. Each 100-neighbor map process peaked around 4.2 GB RSS; summed RSS double-counts shared mapped pages and is not a measurement of total physical memory.

### 500 neighbors, repulsion 1

| Simultaneous maps × threads/map | Three layouts, wall seconds | Neighbor search + layouts, seconds |
|---|---:|---:|
| **3 × 10** | **46.2** | **106.1** |
| 1 × 30 | 63.5 | 123.5 |
| 2 × 15 | 58.8 | 118.7 |

The shared neighbor search took **60.0 seconds** and accumulated about 18.8 CPU-core equivalents. Larger neighbor counts still cost more, but the three layouts do not repeat the expensive search. This supports a provisional default of three simultaneous perspectives, with logical CPU cores divided between them, rather than serializing every map or assuming that every extra worker improves throughput.

## Local neighborhood and landmark checks

The initial UMAP 0.6 default (repulsion 1) was fast but retained fewer local neighbors on this bank. A bounded comparison of repulsion 2 and 4 used the same shared graph, seeds and full profile bank:

| Layout | Mean sampled original-neighbor retention at 10 |
|---|---:|
| Legacy exported maps, three seeds | **7.21%** |
| UMAP 0.6 Adam, repulsion 1 | 5.49% |
| UMAP 0.6 Adam, repulsion 2 | 6.38% |
| UMAP 0.6 Adam, repulsion 4 | **7.26%** |

The reference is the shared **approximate** cosine neighbor graph for 513 fixed query games, not exact all-pairs ground truth. Ties/near-identical generic game profiles also affect this measure. These results support comparable sampled local retention; they do not establish better semantics or every pair's correctness. Thread-allocation trials with the same graph/seed produced matching displayed-neighbor measurements, while different seeds supplied different perspectives.

Repulsion **4** is therefore the new explicit exporter default, configurable with `--repulsion`. Its three layouts took **31.9 seconds**, with **18.8 seconds** of shared neighbor work, about **50.7 seconds** combined. The earlier 43.2-second concurrency result used repulsion 1 and should not be presented as the tuned default's measured time.

For repulsion 4, Satisfactory's displayed-distance ranks to Factorio were 34, 15 and 1, and to Dyson Sphere Program 23, 76 and 19 across the three perspectives. TCG Card Shop Simulator was thousands of points away by rank. Other named landmark neighborhoods are saved in `quality.json`. These checks compare neighborhoods and distance ranks, not matching coordinate axes or requiring identical positions.

## Production implementation

`map_projection.py` supplies spawn-safe numerical workers. `export_map.py` remains the normal entry point and keeps the existing Plotly data contract and type/content eligibility filters.

- **Per-invocation graph only:** build neighbors once, write temporary memory-mapped arrays, share them across pending maps, then delete them on completion/interruption/error. Workers use copy-on-write mappings because UMAP may modify supplied arrays. No neighbor graph is retained or reused across invocations.
- **CPU settings:** default up to three map workers; threads/map default to logical cores divided by active workers. On this machine that is 3 × 10 for three maps. Shared neighbor search defaults to 24 threads. `--map-workers`, `--threads-per-map` and `--neighbor-threads` are execution settings, so they can change on resume without changing map recipe pins.
- **Durable results:** the coordinator alone publishes map JSON/checksums and updates the manifest. Each completed perspective survives interruption. Resume verifies completed maps and regenerates only missing ones; an unchanged completed export performs no neighbor search. Failed/interrupted workers terminate siblings before transient arrays are removed.
- **Normal upgrade:** a legacy export with otherwise matching requested parameters archives its old perspectives/metadata and regenerates in place once, even if profiles have not changed. Other geometry-setting changes still use a different output directory. Existing export history and cached-map validation remain intact.
- **Progress/timing:** `tqdm(smoothing=0)`, throttled `export-progress.json` with forced terminal writes, and `export-timings.json` with phase wall time and per-process CPU/RSS. Seeds label stochastic perspectives; byte-for-byte reproducibility is not a user requirement.
- **Metadata output:** create each prefix directory once per export and preserve identical per-game JSON files instead of rewriting all 106,453. Changed metadata is still refreshed atomically. This reduces a fixed export cost that becomes more visible once numerical projection is faster.

The first end-to-end run exposed an overly strict neighbor validation guard: cosine distances for identical/nearly identical vectors can be slightly negative from floating-point rounding. The guard now clamps values in `[-1e-5,0)` to zero and rejects larger negatives/NaNs or invalid indices. Missing-neighbor indices retain infinite distance. A dedicated regression covers this distinction. Failed test invocations published no completed maps and were safely resumed.

No database snapshot is held during neighbor construction/layouts. Export only reads the production database; pooled vectors, embeddings, quarantines and model recipes are unchanged. The supplied source bank is memory-mapped rather than copied wholesale for every worker. The normal embedding process remains independent.

## Reproduction

```sh
DATASET_DIR=datasets/2026-mid-refresh/outputs/catalogue-v1
12_plotly-map/.venv-map/bin/python -u 13_review-pipeline/export_map.py \
  --run "$DATASET_DIR" --output "$DATASET_DIR/plotly-neighbor500" \
  --neighbors 500 --seeds 0 1 2 --map-workers 3
```

To run two complete exports simultaneously without assigning the whole CPU budget to each, the end-to-end test uses `--map-workers 3 --threads-per-map 5 --neighbor-threads 15` for each invocation. This partitions the 30-core machine into two 15-thread jobs. Independent output directories have separate locks; each invocation still has its own transient neighbor bank.

## Completed simultaneous exports

Both normal exporters ran together against the same frozen 106,453-profile bank, at repulsion 4 and 500 epochs, while the existing embedding process continued:

| Neighbors | Profile/metadata preparation | Shared neighbors | Neighbors + three layouts/output | Whole export |
|---|---:|---:|---:|---:|
| 100 | 24.1 s | 27.1 s | 72.3 s | **96.8 s** |
| 500 | 24.1 s | 89.2 s | 151.4 s | **175.9 s** |

All **six maps completed within 175.9 seconds combined wall time**. These complete-export measurements differ from the isolated numerical grid: each concurrent export was assigned half the machine's thread budget, used tuned repulsion 4, and includes data preparation and publishing. Metadata files had already been created during the initial validation-guard failure; all 106,453 unchanged files per output were reused in the successful invocation. The reported whole-export times therefore represent normal metadata refresh/reuse, not first creation of a completely empty directory. A comparison with two fully timed sequential production exports was not run; the numerical grid separately establishes the benefit of simultaneous layouts.

The new outputs are:

- `datasets/2026-mid-refresh/outputs/catalogue-v1/plotly-neighbor100-umap06`
- `datasets/2026-mid-refresh/outputs/catalogue-v1/plotly-neighbor500-umap06`

Each has the normal viewer and seeds 0/1/2. Existing `plotly-neighbor100-refresh1` maps were preserved for comparison. The 500-neighbor worker processes peaked around **9.6 GB RSS** each; RSS includes shared mapped data, so summing it is not a physical-memory measurement.

Using the same fixed query panel, the actual production outputs retained **7.80%** of sampled top-10 original-space neighbors at 100 neighbors and **6.37%** at 500, versus **7.21%** for the legacy 100-neighbor maps. These differ slightly from the numerical prototype due to the final guarded distance handling/neighbor construction. Higher neighbor count is a locality/global-structure choice, not automatically better local retention. Landmark neighborhoods, pair-distance ranks and individual-seed scores are in `quality.json`.

## Final verification

[Validation evidence](../../experiments/2026/map-performance/outputs/map-performance-v1/validation.json) confirms all six map checksums, finite coordinates, exact membership/order and bitwise-identical input profile banks. Legacy input profiles remain unchanged. Both temporary neighbor directories were removed. A normal cached-only rerun with changed scheduling settings reused all three map checksums, built no neighbors, generated no layouts and took **31.3 seconds**, dominated by current profile/metadata inspection. All 106,453 metadata files were reused without rewriting.

The complete map-environment test suite discovered **186 tests: 147 passed and 39 environment-dependent cases skipped**. Ten focused projection tests cover invocation-local reuse and cleanup, no cross-run graph cache, copy-on-write isolation across seeds and spawned workers, failure termination, small/empty banks, thread validation, malformed distances and roundoff, legacy migration, metadata reuse, interruption checkpoints/resume and scheduling changes without geometry invalidation. `git diff --check` passed. Only the UMAP package version changed; no production database writes or embedding configuration changes were made, and the live embedding progress still reported `running` after the tests.

Frozen inputs, complete per-worker timing/CPU measurements, quality/landmark JSON, old package inventory, scripts and failure diagnostics are under `13_review-pipeline/outputs/map-performance-v1/`. The historical reference profile bank and map checksums are retained there. No data-dependent speed ratio against a newly timed legacy run is claimed.
