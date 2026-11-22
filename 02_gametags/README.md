> [!IMPORTANT]
> This README was written entirely by AI. It has not been human-edited for readability.
# Fetch community tags

```sh
02_gametags/.venv/bin/python 02_gametags/run.py --db datasets/__source/source.db
```

This preserves the existing Steam-client tag fetching implementation. `--update-all`
refreshes existing memberships; `--limit` bounds the app population. App and review
ingestion use the separate [Steam collector](../01_gamedataset/README.md).
Tag fetching requires network access. The command writes Steam tag names, app
memberships, and fetch timestamps to the selected database. You can also point
it directly at a working dataset.
The local environment uses Python 3.9.6. The response example lives in `resources/`.

## Setup and storage

Run from the repository root with this stage's own `.venv/bin/python`.
`setup.sh --python /path/to/compatible/python --online` recreates the pinned
package environment. Omit `--online` for cached-only installation; optional
`--cache-dir`/`--wheel-dir` select a prepared cache. Existing environments were
recreated at these final paths and their inventories were verified.

`--db FILE` is required and must point to an existing Steam dataset. After fetching
to the archive, import the tags into a working dataset with the usual refresh:

```sh
python3 tools/refresh_source.py --db "$DB" --source-db datasets/__source/source.db
```

Refresh preserves working tags for apps that have no tags or successful tag fetch
record in the archive. Processing and maintenance commands still cannot use the
archive as a write target.
