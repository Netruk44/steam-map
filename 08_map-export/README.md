# Export the static Plotly map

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

`build_details.py --db FILE --out-dir DIRECTORY`, `build_shared.py --db FILE
--output FILE`, and `build_filters.py --data-dir DIRECTORY` expose the separate
static builders. Their database inputs are read-only. `archive_data.py --data-dir
DIRECTORY --output FILE` publishes a compressed data archive. Export itself already
builds the required metadata and filters.

## Setup and storage

Run from the repository root with this stage's own `.venv/bin/python`.
`setup.sh --python /path/to/compatible/python --online` recreates the pinned
package environment. Omit `--online` for cached-only installation; optional
`--cache-dir`/`--wheel-dir` select a prepared cache. Existing environments were
recreated at these final paths and their inventories were verified.

`--db FILE` is required. `--work-dir DIRECTORY` is optional, regenerable and bound
to the dataset UUID. It never supplies an implicit processing destination.
The protected `datasets/__source` archive is a read-only upstream for the separate
`tools/refresh_source.py` command. Normal stages do not import it automatically.
Use `python3 tools/status.py --db FILE` to inspect committed progress.
