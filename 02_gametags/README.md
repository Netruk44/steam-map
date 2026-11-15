# Fetch community tags

```sh
02_gametags/.venv/bin/python 02_gametags/run.py --db datasets/2026-mid-refresh/source.db
```

This preserves the existing Steam-client tag fetching implementation. `--update-all`
refreshes existing memberships; `--limit` bounds the app population. Credentials
and live app/review ingestion remain in `01_gamedataset`, which was not moved.
Tag fetching requires network access. It cannot write to the protected archive.
The local environment uses Python 3.9.6. The response example lives in `resources/`.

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
