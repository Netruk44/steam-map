# Cleanup relocation index

The implementation moved 462 tracked files and preserved ignored study outputs,
model caches and historical environments. Every moved tracked file was hashed
before and after the move. Active adapters/tests/docs were then updated separately.
The machine-readable [move manifest](move-manifest.json) records old/new paths.
The complete local ignored-file manifest is `.private/cleanup-file-moves.json`.

The current stage paths are `05_paging`, `06_embedding`, and `07_aggregation`.
The tracked move manifest points to those paths for historical replay. Earlier
validation reports retain the names in use when they were recorded.

| Former path | Current home |
| --- | --- |
| `01_gamedataset` | `run.py` remains the entry point, helpers are in `lib/`, and `setup.sh` replaces `init.sh`. The notebook is under `experiments/2025/notebooks/01_gamedataset`. |
| `01a_gametags` | `02_gametags`; old environment under `experiments/2026/metadata-fetching` |
| `02_embeddingdataset` | `experiments/2026/embedding-controls` |
| `03_hnsw-index`, `04_querydataset` | `legacy/search/hnsw-index`, `legacy/search/querydataset`; notebooks under `experiments/2025/notebooks` |
| `05_review-aggregation` | `experiments/2026/review-clustering` |
| `06_review-segmentation` | `experiments/2026/segmentation-models`; selected checkpoint caches under new stage 04 |
| `07_review-paging` | `experiments/2026/ordered-review-paging` |
| `08_length-correction` | `experiments/2026/length-correction` |
| `09_throughput-benchmark` | `experiments/2026/throughput-benchmark` |
| `10_flask-embedding-api`, `11_react-interface` | `legacy/search/flask-api`, `legacy/search/react-interface` |
| `12_plotly-map` builders | `08_map-export/lib`, with supported wrappers at stage root |
| `12_plotly-map` bounded scripts/outputs | `experiments/2026/bounded-map-comparison` |
| `13_review-pipeline` production commands | Stage 03–08 `lib/`, explicit-DB wrappers at each root |
| `13_review-pipeline/common.py`, sanitizer | `shared/pipeline` |
| `13_review-pipeline/config`, `vendor` | `shared/resources/pipeline-v1` |
| `13_review-pipeline` research tools/outputs | `experiments/2026` by subject |
| `13_review-pipeline/tests` | `tests/pipeline` |
| `snapshot.py`, `sync.py`, `source_sync.py`, `fork_dataset.py` | `tools/legacy_catalogue`; old catalogue replay only |
| Root merge/extract helpers | `tools` |

Frozen Python/resources, report HTML/JSON and measurement payloads were not rewritten
just to change embedded paths. Moved symlinks were retargeted to the mapped destination.
Markdown links now follow the new files; historical shell command blocks retain their
recorded commands. The old catalogue README is preserved as
[legacy catalogue commands](legacy-catalogue-commands.md).

For tools that assume the original numbered layout, create an explicit workspace:

```sh
python3 tools/experiment_workspace.py --output /existing/parent/replay-workspace
```

It reconstructs tracked source/resource paths by copying code and linking immutable
assets, includes shared production contracts, and links available archived output
folders. It does not link `datasets`, credentials, `.venv` or model caches. Install
the study's recorded environment and provide explicit disposable data/model paths.
This workspace is optional historical support, never part of production imports.
