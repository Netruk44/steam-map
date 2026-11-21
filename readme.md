# Steam natural search

This project turns Steam reviews into segmented snippets, shuffled pages, Qwen3
embeddings and game profiles, then exports an interactive static Plotly map.
The map supports name search, persistent pins and lazy year/platform/tag filters.

## Run the processing stages

Run commands from the repository root. Every processing command requires the
chosen database file explicitly. The same file holds raw records, versioned
processing evidence, approved input decisions, pages, vectors and profiles.
Stages run independently and resume available work; each uses its own environment.

```sh
DB=datasets/2026-mid-refresh/source.db
03_review-inputs/.venv/bin/python 03_review-inputs/run.py --db "$DB"
04_review-segmentation/.venv/bin/python 04_review-segmentation/run.py --db "$DB" --workers 2 --batch-size 2
04_review-segmentation/.venv/bin/python 04_review-segmentation/resolve.py --db "$DB"
05_review-paging/.venv/bin/python 05_review-paging/run.py --db "$DB" --workers 2
06_embeddingdataset/.venv/bin/python 06_embeddingdataset/embed_reviews.py --db "$DB" --batch-size 2 --max-batch-tokens 8192 --memory-gib 64 --worker-recycle-gib 32
06_embeddingdataset/.venv/bin/python 06_embeddingdataset/embed_store.py --db "$DB" --batch-size 2 --max-batch-tokens 8192 --memory-gib 64 --worker-recycle-gib 32
07_review-aggregation/.venv/bin/python 07_review-aggregation/run.py --db "$DB"
08_map-export/.venv/bin/python 08_map-export/run.py --db "$DB" --output datasets/2026-mid-refresh/map-settings --seeds 0 1 2 --neighbors 500 --repulsion 8 --deployment-bundle deploy.tar.gz --settings 08_map-export/settings.json --datasets reviews combined
python3 tools/status.py --db "$DB"
```

Input preparation applies only policies already activated for that dataset. It
loads the tokenizer when needed, without inference weights. Packing and embedding
consume available approved inputs; they do not run classifiers. Successful packing
normally prunes unreferenced cached vectors; use `--keep-unused-vectors` to retain them.
Optional resolution, manual overrides, reports, policy activation and maintenance
commands are documented in the stage READMEs.

The current mid-refresh `source.db` was rebuilt from the authoritative catalogue.
Its original raw response payloads were not retained by that catalogue; exact known
review text/IDs and metadata are preserved, with this completeness limitation
recorded in the database. The original catalogue and its recovery snapshot remain
available. [Implementation results](docs/2026/cleanup/implementation-status.md) and
[relocation index](docs/2026/cleanup/relocation.md) describe the cutover.

## Refresh from the Steam archive

`datasets/__source/source.db` stores fetched Steam records. It currently has a live
review refresh running. Cleanup leaves that database, its sidecars and
`01_gamedataset` runtime untouched. Only deliberate Steam ingestion writes to it.

Refreshing a working dataset is a separate explicit operation:

```sh
python3 tools/refresh_source.py --db "$DB" --source-db datasets/__source/source.db
# Later, use the upstream remembered by that destination:
python3 tools/refresh_source.py --db "$DB"
```

Refresh reports metadata, tag memberships, reviews scanned, and review
reconciliation on stderr. The final JSON summary stays on stdout. For a tqdm
bar with an ETA during the review scan, set up the optional tools environment
and use its interpreter:

```sh
uv venv --python python3 tools/.venv
uv pip sync --python tools/.venv/bin/python tools/requirements.txt
tools/.venv/bin/python tools/refresh_source.py --db "$DB"
```

Without tqdm or when stderr is redirected to a log, refresh prints periodic
counts and rates. The review total comes from the upstream snapshot and includes
unchanged and out-of-scope reviews because the importer still scans them.

These examples describe a later ingestion operation; cleanup did not import the
live refresh. Upstream connections use SQLite read-only/query-only access.
New/changed raw records are written into the explicitly selected destination;
missing incoming IDs are retained. Existing results survive when their inputs
remain compatible. Ordinary processing uses only its selected database and does
not follow the remembered upstream. Processing, initialization, migration, merge
and output destinations reject the protected archive and file aliases of it.

`01_gamedataset/run.py` remains the original explicit ingestion interface while
its live job uses its code/environment. [Tag fetching](02_gametags/README.md) writes
to an explicit working dataset and cannot target the protected archive.

## Environments, models and database handoff

Each processing stage owns `requirements.txt`, `setup.sh` and `.venv/`. The locks
retain the tested package versions. See each stage README before recreating its
environment; preparation policies also pin Python Unicode/zlib identities.

```sh
./06_embeddingdataset/setup.sh --python /path/to/compatible/python --online
06_embeddingdataset/.venv/bin/python tools/prepare_model.py --db "$DB" --model embedding
# Preparation/paging need only the embedding tokenizer/config:
03_review-inputs/.venv/bin/python tools/prepare_model.py --db "$DB" --model embedding --tokenizer-only
```

Processing itself is offline and checks recorded model/tokenizer/resource hashes.
Required small custom configuration and evidence live in the DB. External resources
resolve from verified repository bytes or recorded Git objects; retain Git history.
The local segmentation backend is MLX on Apple Silicon. CUDA segmentation and a
remote-host round trip have not been validated. The embedding device remains part
of the existing recipe pin; changing it needs a separate compatibility decision.

For a **serial** handoff, finish processing on one copy before using another.
Create a consistent standalone copy rather than copying or renaming an open WAL
main file:

```sh
python3 tools/copy_dataset.py --db "$DB" --output /existing/directory/renamed.db
```

Transfer that DB plus a checkout of the code/history, prepare the chosen stage's
own environment and recorded downloadable models, then use `--db` at its new path.
No catalogue/work cache is required. `--work-dir` optionally selects regenerable
reports/resources and is bound to the dataset UUID; it never locates the DB.
Independent divergent copies are not automatically merged.

For a new writable legacy/raw dataset, explicitly initialize the additive processing
namespace first: `python3 tools/process_dataset.py init --db /path/to/chosen.db`.
Legacy embedding tables retain their bytes and provenance; they are not silently
translated into current page vectors or marked as modern completed work.

## Static map

Serve a generated export using any static HTTP host:

```sh
python3 -m http.server 8000 --directory datasets/2026-mid-refresh/map
```

The [maintained viewer](12_plotly-map/README.md) needs no Python/API/model service
at viewing time. It retains the Plotly CDN and Steam-image dependencies. Export
bundles eligible game metadata, hashed filter indexes, profiles and coordinates;
unchanged reruns reuse coordinates. Browser pins belong to the serving origin.
No deployment is part of cleanup.

For review-only, store-only and weighted combined maps in one viewer, see the
[reusable export settings](08_map-export/README.md#reusable-embedding-settings).
After generating store embeddings, export the presets with:

```sh
08_map-export/.venv/bin/python 08_map-export/run.py --db "$DB" \
  --settings 08_map-export/settings.json \
  --output datasets/2026-mid-refresh/map-variants --seeds 0 1 2 --neighbors 100
python3 -m http.server 8000 --directory datasets/2026-mid-refresh/map-variants
```

The settings file defines review-only, store-only and 50/50 combined embeddings;
edit its weights or add `--datasets store combined` to select particular presets.
Combined maps use whichever requested components are available for each game.
Use a new output directory once for a settings collection, then reuse it on later
incremental exports. The exporter consumes available vectors without loading
inference models.

## Research and historical search

[Experiments](experiments/README.md) preserve the 2025 notebooks and 2026 studies,
including unsuccessful approaches and generated evidence. [Legacy search](legacy/search/README.md)
preserves the old index/query CLI, Flask API and React UI with their historical
model/schema assumptions. Those products are retired; the supported output is the
static map. Historical commands can be replayed in an explicit compatibility
workspace rather than adding archive paths to production imports.
