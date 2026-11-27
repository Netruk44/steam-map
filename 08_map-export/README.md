
> [!IMPORTANT]
> This README was written entirely by AI. It has not been human-edited for readability.

# Export the static Plotly map

### Project coordinates and assemble the viewer separately

```sh
08_map-export/.venv/bin/python 08_map-export/project.py --db "$DB" \
  --output datasets/map-bundles/2026 --settings 08_map-export/settings.json \
  --datasets reviews combined --seeds 0 1 2 --neighbors 500 --repulsion 8
python3 08_map-export/assemble.py --config 08_map-export/historical-map.example.json \
  --output datasets/2026-mid-refresh/map-history
```

`project.py` writes `coordinate-bundle.json`, coordinates, and the metadata and
filter snapshot for each representation. It uses the same resumable projection
settings as `run.py` and does not generate HTML. The assembler needs only Python's
standard library; it does not read the processing DB or import UMAP. It accepts
completed exports from the older `run.py` as well.

Bundle paths in the assembly config are relative to the config file. The example
uses the saved 2026 `map-settings` export. Change that path to
`../datasets/map-bundles/2026` to use the new projection output above instead.
Under each bundle, `maps` selects map IDs and their display labels; omit it to
include every map. The site's `default` is the bundle ID plus the map ID, joined
by a hyphen. Each year has its own metadata and filters; switching snapshots
resets filters while keeping pins keyed by AppID. The assembler also accepts
`--index-html FILE` and `--deployment-bundle FILE.tar.gz`.

To import the saved legacy coordinates once:

```sh
python3 08_map-export/import_legacy.py --data 12_plotly-map/data \
  --db datasets/qwen3-4b/embedded.db --output datasets/map-bundles/2025
```

The importer preserves the coordinate files and uses the legacy database only
to verify eligibility and fill missing metadata. It does not regenerate UMAP.

### Combined export command

```sh
08_map-export/.venv/bin/python 08_map-export/run.py --db FILE --output DIRECTORY --seeds 0 --neighbors 10
python3 -m http.server 8000 --directory DIRECTORY
```

Export uses eligible currently available profiles, snapshots metadata, then releases
its database read transaction before projection. The current UMAP 0.6.0 parallel
Adam recipe retains repulsion 4, min-dist 0.01 and 500 epochs. Worker/thread settings
are execution controls; neighbor arrays are shared only within one invocation.
Completed perspectives and metadata files are reusable. Export ownership follows
the dataset UUID, including after a DB rename or adoption of its original catalogue.

The export bundles `12_plotly-map` plus game shards/shared metadata and hashed,
compressed filter indexes from the same eligible snapshot. Explicit upcoming/unknown
release status is preserved. The existing viewer datasets are not overwritten.
No model weights are required. The local environment uses Python 3.12.15.

## Reusable embedding settings

[settings.json](settings.json) defines review-only, store-description-only and
50/50 combined representations. Export all three, with three perspectives each:

```sh
DB=datasets/2026-mid-refresh/source.db
# Prepare, embed, and pool missing/changed store descriptions:
05_paging/.venv/bin/python 05_paging/run.py --db "$DB" --source store
06_embedding/.venv/bin/python 06_embedding/embed_store.py --db "$DB" --batch-size 2 --memory-gib 24
07_aggregation/.venv/bin/python 07_aggregation/run.py --db "$DB" --source store
08_map-export/.venv/bin/python 08_map-export/run.py --db "$DB" \
  --settings 08_map-export/settings.json \
  --output datasets/2026-mid-refresh/map-variants --seeds 0 1 2 --neighbors 100
```

The generated viewer's dataset selector lists every selected representation and
seed. To export a subset, add `--datasets reviews combined` (IDs from the JSON).
Copy the settings file to define your own reusable selection. Each definition has
exactly these fields:

```json
{
  "version": 1,
  "datasets": [
    {
      "id": "combined",
      "label": "Store + reviews (25/75)",
      "review_weight": 0.75,
      "store_weight": 0.25
    }
  ]
}
```

For games with both components, the exporter computes
`normalize(review_weight * normalize(review) + store_weight * normalize(store))`.
Weights are relative: 3 and 1 are equivalent to 0.75 and 0.25. They must be finite,
nonnegative, and at least one must be positive. The review component is the
existing pooled game profile, independent of how many pages it currently includes.

**Missing inputs remain incremental.** If only one requested component is available,
the combined representation uses it. A zero-weight component is never used as a
fallback. Store-only therefore includes games without review embeddings, while
review-only requires an available pooled profile. All representations preserve the
game-only and sexually explicit content exclusions. Changed descriptions invalidate
their old store profiles at read time; rerun store paging, embedding, and pooling
to regenerate them. During migration, compatible current whole-description vectors
can still serve as fallbacks until the paged store profiles are available.
Store and review model recipes/dimensions must be compatible before mixing.
Until store vectors exist, combined maps will effectively use the review inputs.

Each representation has its own `representations/ID/profiles.npy` and `export.json`
checkpoint, recording weights, source recipes, coverage, source revision and input
bank hash. These are **derived export banks**; pooled review profiles in the DB are
unchanged. Representation snapshots are taken independently as processing progresses;
their recorded inputs can therefore differ if the DB changes during a long export.
Metadata/filter membership in the bundled viewer is the union of exported games.
No model inference happens in stage 08.

Rerun the same command as more data arrives. Unchanged banks reuse their completed
maps. Changed banks archive old coordinates and refit only affected representations;
changing a label alone does not trigger a projection. UMAP geometry settings remain
pinned per output. Changing those settings requires a new output directory.

Without `--settings`, the existing review-only command and single-bank output layout
continue to work. Use a **new output directory once** for a settings collection;
an existing single-bank export is preserved. Thereafter reuse that collection output
on ordinary incremental reruns. The usual `--deployment-bundle` option works for
collections too and contains all selected maps, without the build-time banks.

## Viewer HTML

The exporter copies `12_plotly-map/index.html` **byte-for-byte**. It does not replace
paragraphs, counts, dates or descriptions in HTML. For different text, create a
separate complete HTML file with the viewer's required DOM and pass
`--index-html /path/to/alternative.html`; that file is copied verbatim as `index.html`.
The JS dataset manifest is generated from the selected representations and seeds.

Add `--deployment-bundle FILE.tar.gz` to also create a compressed deployment
archive after the export completes:

```sh
08_map-export/.venv/bin/python 08_map-export/run.py --db FILE --output DIRECTORY --seeds 0 --neighbors 10 --deployment-bundle steam-map.tar.gz
```

The archive contains `index.html`, `index.js`, `index.css`, `modules/`, `icons/`
and `data/`, with no enclosing directory. It excludes the build-time
`profiles.npy`, history, logs and export bookkeeping. The bundle must be outside
the export directory, and its parent directory must already exist. An existing
bundle is replaced atomically only after compression succeeds. Re-running an
export with this option reuses completed projections and creates a fresh bundle.

Copy the archive to the server, then extract it into your web root:

```sh
mkdir -p /path/to/web-root
tar -xzf steam-map.tar.gz -C /path/to/web-root
```

`build_details.py --db FILE --out-dir DIRECTORY`, `build_shared.py --db FILE
--output FILE`, and `build_filters.py --data-dir DIRECTORY` expose the separate
static builders. Their database inputs are read-only. `archive_data.py --data-dir
DIRECTORY --output FILE` publishes a compressed data archive. Export itself already
builds the required metadata and filters.

## Setup and storage

Run from the repository root with this stage's own `.venv/bin/python`.
Run `./08_map-export/setup.sh --online` to set up this stage.
For a new `.venv`, `uv` selects CPython 3.12.15 and downloads it if needed.
An existing `.venv` is reused. Omit `--online` for offline setup;
`--cache-dir` and `--wheel-dir` can point to prepared package caches.

`--db FILE` is required. `--work-dir DIRECTORY` is optional, regenerable and bound
to the dataset UUID. It never supplies an implicit processing destination.
The protected `datasets/__source` archive is a read-only upstream for the separate
`tools/refresh_source.py` command. Normal stages do not import it automatically.
Use `python3 tools/status.py --db FILE` to inspect committed progress.
