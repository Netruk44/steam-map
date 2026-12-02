
# Plotly Map Export

This stage consumes the aggregates produced by step 07 and the static HTML
resources contained in step 12, then produces the final deployable HTML bundle
which can be deployed on any static web host.

Expect this stage to take **less than an hour**.
- Total run time depends on CPU cores/strength, dataset size, and total number
  of sets of coordinates produced.

> [!IMPORTANT]
> This stage cannot be run as-is on your computer, as the configuration json
> files reference datasets created on my own local computer. You will need to
> update `path` values in this json file for your own machine:
>   - [assemble.json](./assemble.json)
>
> See [Map Assembly JSON Configuration](#map-assembly-json-configuration) for
> more details.


## Setup

Follow the default setup guidance: run the provided setup shell script.

```sh
08_map-export/setup.sh --online
```

## Creating the Map

The map creation process is broken down into two steps: Vector Projection and
Map Assembly.

### Vector Projection

This step converts the vectors produced by step 07 into a set of 2-dimensional
points which can be plotted onto a graph. This step uses
[UMAP](https://umap-learn.readthedocs.io/en/latest/) to do the projection.

You can run this step multiple times with different settings each time in order
to produce different sets of embeddings, then join them together into a single
final product in the next step.

This is an example of a single run you might perform:

```sh
08_map-export/.venv/bin/python 08_map-export/project.py --db "$DB" \
  --output datasets/map-bundles/2026/mixed_30_70 --id mixed_30_70 \
  --label "30% store / 70% reviews" --store-weight 0.3 --review-weight 0.7 \
  --neighbors 500 --repulsion 8
```

This will produce a single set of 2D coordinates in the specified `--output`
directory.

#### Reusable Configurations

The file `settings.json` contains reusable definitions that can be used to
(re-)make a specific set of coordinates using the same arguments.

Outputs assembled using a json input are more efficient to host, because the 
backing json data containing metadata, filters, store info, and so on is shared
across all outputs. It's recommended to use json configuration for a deployment
of many (3+) map bundles.

`defaults` defines the settings which apply to all runs, and each individual
run defines the settings which apply to it. For a complete example of which
settings are supported, see [settings.zoo.json](./settings.zoo.json) for a
contrived example which details all supported options and how they can be used.

To create a set of output directories from a JSON file, use this command:

```sh
08_map-export/.venv/bin/python 08_map-export/project.py --db "$DB" \ 
  --output datasets/map-bundles/2026 --settings 08_map-export/settings.json
```

Each `id` in the json file will result in one set of usable 2D coordinates in
the output directory under `data/maps/<id>/map-seed-<seed>.json`. Export
metadata is stored under `work/<id>/`.

Each run of the `project.py` script using `--settings` will share a `data`
directory across all configured runs, including filter data, game details, and
associated metadata.

If you only want to create a subset of the defined runs, you can use the
`--datasets` argument. Keep in mind that once you create an output directory
with a certain subset of datasets, the selected subset cannot be changed.
Modifications to the `--datasets` argument won't be used.

```sh
08_map-export/.venv/bin/python 08_map-export/project.py --db "$DB" \
  --output datasets/map-bundles/2026 --settings 08_map-export/settings.json \
  --datasets review store
```

#### Useful Arguments for Projection Step

|Argument | Purpose |
|---------|---------|
| `--neighbors <NUM>` | (Default: `10`) UMAP parameter for `n_neighbors`. See [UMAP Documentation (n_neighbors)](https://umap-learn.readthedocs.io/en/latest/parameters.html#n-neighbors) for more details. |
| `--min-dist <NUM>` | (Default: `0.01`) UMAP parameter for `min_dist`. See [UMAP Documentation (min_dist)](https://umap-learn.readthedocs.io/en/latest/parameters.html#min-dist) for more details. |
| `--repulsion <NUM>` | (Default: `4`) UMAP parameter for `repulsion_strength`. See [UMAP Documentation (Turning up the repulsion)](https://umap-learn.readthedocs.io/en/latest/large_datasets.html#turning-up-the-repulsion) for more details. |
| `--epochs <NUM>` | (Default: `500`) UMAP parameter for `n_epochs`. Controls the number of steps used when processing the point positions. |
| `--seeds <NUM/[NUMS]>` | (Default: `[0]`) The seed(s) to use when creating the 2D points for a run. UMAP is not a very stable algorithm, each seed can produce a drastically different output. Multiple seeds allow you to see which points stay clustered while using the same settings. |
| `--map-workers <NUM>` | (Default: `3`) The number of simultaneous UMAP projections run, used when multiple seeds have are being built for a single run. |
| `--review-weight <NUM>` | (Default: `0.5`) How strongly to weight the combined review embedding when combining with the store embedding. |
| `--store-weight <NUM>` | (Default: `0.5`) How strongly to weight the store embedding when combining with the review embedding. |
| `--require-both/--no-require-both` | (Default: `--no-require-both`) For mixed weights, whether to require a game to have to have both store and review vectors in order to be included. |
| `--title/--label <TEXT>` | The name this run's output should have in the map settings screen. |
| `--description <TEXT>` | The description this run's output should have in the map settings screen. |

### Map Assembly

This step takes multiple 2D coordinate outputs and combines them along with the
stage 12 map content into a single compressed artifact which can be deployed to
a static file host.

```sh
08_map-export/.venv/bin/python 08_map-export/assemble.py \
  --config 08_map-export/assemble.json \
  --output datasets/map-output/2026 \
  --deployment-bundle deployment.tar.gz
```

This command results in `deployment.tar.gz` being output to the directory where
the command was run. This file can be copied and extracted to a static file
host and served as-is.

You can also omit `--deployment-bundle` and serve the `--output` directory
itself with the command:

```sh
python3 -m http.server 8000 --directory datasets/map-output/2026
```

You can then open your browser to [http://localhost:8000](http://localhost:8000)
to browse the map.

> [!NOTE]
> Loading the `index.html` file directly with your browser will probably not
> work as expected. Fetching relative resources (such as the json scripts
> required to initialize the map) is not allowed from a local `file://` resource
> in most browsers.

This step requires using json configuration to define a reusable set of outputs.
See [assemble.zoo.json](./assemble.zoo.json) for a contrived example file which
exhibits the supported options, or
[the Map Assembly JSON Configuration section](#map-assembly-json-configuration).

#### Useful Arguments for Map Assembly

|Argument | Purpose |
|---------|---------|
| `--full` | Rebuild the output directory from scratch. Normally, backing files are reused if their inputs haven't changed. |
| `--check` | Check the output directory for issues without copying data. |

#### Map Assembly JSON Configuration

The configuration is made up of an array of `sections` and one `default`. The
value for `default` should be in the format of: 
`<section:id>-<bundle:id>-<map:key>`.

Sections are used inside the HTML map's settings popup to split the list of
maps the user can choose from. Treat a section like a category of map, maps in
each section will be put together (in the order they're listed in the json).

Here's the simplest example of an `assemble.json` file:

```json
{
  "version": 1,
  "default": "example-section-example-bundle-example-map-0",
  "sections": [
    {
      "id": "example-section",
      "label": "Visible Section Title in HTML Settings",
      "bundles": [
        {
          "id": "example-bundle",
          "path": "../datasets/example/bundle"
        }
      ]
    }
  ]
}
```

The map output will include all `runs` defined by the output bundle
automatically.

You can also customize which maps are included in the output:

```json
{
  "version": 1,
  "default": "example-section-example-bundle-example-map-0",
  "sections": [
    {
      "id": "example-section",
      "label": "Visible Section Title in HTML Settings",
      "bundles": [
        {
          "id": "example-bundle",
          "path": "../datasets/example/bundle",
          "maps": {
            "example-map-0": "Visible map name in HTML Settings",
            "example-map-1": "Another example map"
          }
        }
      ]
    }
  ]
}
```

Keys used in the `maps` dictionary are required to be in the format of:
`<run_id>-<map_seed>`, as defined in the `settings.json` file which generated
the output.

Titles will automatically have the map's game count (`[1,234 Games]`) appended
to them.

<!-- README review
- The single-run example must use --id mixed-30-70. Projection IDs reject
  underscores. The subset example must use --datasets reviews store, and
  its preceding command has a space after a shell continuation backslash.
- Version 2 --datasets changes which runs are listed in the rewritten
  coordinate-bundle manifest on a rerun. Existing coordinate/work files can
  remain, while the new manifest lists the current selection. Geometry is
  still pinned per run's output. Run-specific settings override JSON
  defaults, which in turn override the CLI fallbacks.
- Current settings.json is version 2 and works with project.py followed by
  assemble.py. The appendix uses it with run.py, which rejects version 2,
  and describes the legacy version 1 datasets schema. With the current
  preset, the combined map is 20% store / 80% reviews and requires both.
  The no-settings CLI defaults to a 50/50 mixed map, rather than review-only.
  If retaining a version 1 example, use legacy-settings.json with explicit
  --review-weight 1 and --store-weight 0 to pass the legacy settings guard.
- Make the projection and assembly examples agree on the bundle path.
  The checked-in assemble.json expects datasets/map-bundles/2026/output
  and an imported 2025 bundle. A minimal fresh build can use a custom
  config for the new bundle alone. Paths resolve relative to the config.
  The historical assembly example also selects seeds 0, 1 and 2, while
  the current settings.json supplies seed 42 even if --seeds is passed.
- --check validates config and source bundles and lists map IDs rather than
  verifying the built output. Sections and default are optional. A nested
  bundle uses section-id + bundle-id + map-id, while a top-level bundle
  uses bundle-id + map-id. Map IDs come from the bundle manifest. Current
  projections use run-id + seed, while imported maps can have other keys.
  Custom titles and label overrides are preserved without a game-count suffix.
-->

<!-- TODO: Remove everything after this point -->
--------------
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
