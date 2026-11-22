
> [!IMPORTANT]
> This README was written entirely by AI. It has not been human-edited for readability.

# Pack deterministic snippet pages

```sh
05_review-paging/.venv/bin/python 05_review-paging/run.py --db FILE --workers 2
05_review-paging/.venv/bin/python 05_review-paging/prune_vectors.py --db FILE
```

Packing retains the existing shuffle seed 0, soft 512-token target, source membership
and effective sanitized-token accounting. It consumes available approved decisions;
it does not classify unchecked reviews or wait for all segmentation to finish.
Parallel preparation uses independent read-only connections and rejects stale commits.
Successful/no-work packing prunes unreferenced vectors in bounded batches. Use
`--keep-unused-vectors` to retain those caches. Migration preserved every vector
before any normal maintenance resumed.

The local environment is Python 3.9.6 with the pinned embedding tokenizer packages.
Only tokenizer/config downloads are required; use `tools/prepare_model.py --db FILE
--model embedding --tokenizer-only` in this environment when needed.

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
