
> [!IMPORTANT]
> This README was written entirely by AI. It has not been human-edited for readability.

# Pool available game profiles

```sh
07_review-aggregation/.venv/bin/python 07_review-aggregation/run.py --db FILE
07_review-aggregation/.venv/bin/python 07_review-aggregation/neighbors.py --db FILE --help
```

Pooling retains source-token weighting and normalization. It produces profiles from
currently embedded pages and records partial coverage; it does not require full
corpus completion. Compatible profiles survive reruns. Neighbor queries use the
original vector space and the same confirmed-game/content eligibility policy.
No model weights are required. The local environment uses Python 3.12.15 / NumPy 2.2.6.

## Setup and storage

Run from the repository root with this stage's own `.venv/bin/python`.
Run `./07_review-aggregation/setup.sh --online` to set up this stage.
For a new `.venv`, `uv` selects CPython 3.12.15 and downloads it if needed.
An existing `.venv` is reused. Omit `--online` for offline setup;
`--cache-dir` and `--wheel-dir` can point to prepared package caches.

`--db FILE` is required. `--work-dir DIRECTORY` is optional, regenerable and bound
to the dataset UUID. It never supplies an implicit processing destination.
The protected `datasets/__source` archive is a read-only upstream for the separate
`tools/refresh_source.py` command. Normal stages do not import it automatically.
Use `python3 tools/status.py --db FILE` to inspect committed progress.
