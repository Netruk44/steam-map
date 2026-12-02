
# Pooling

This stage combines all of the separate pages of reviews and store descriptions
into a single vector representation (for each, one for reviews and one for
store descriptions).

Expect this stage to take **a few minutes**.

## Setup

Follow the default setup guidance: run the provided setup shell script.

```sh
07_aggregation/setup.sh --online
```

## Running the Pooling

```sh
07_aggregation/.venv/bin/python 07_aggregation/run.py --db "$DB"
```

## Useful Arguments

By default, this stage performs all its work automatically. No additional
arguments are necessary.

### Miscellaneous Arguments

|Argument | Purpose |
|---------|---------|
| `--source <both,reviews,store>` | (Default: `both`) Choose what to embed |
| `--work-dir <DIR>` | The working directory for processing. (Default: Next to the database in a hidden `.work` directory.) |

<!-- README review
- --source selects which page vectors to pool. This stage performs no
  embedding. The overview should say that each game can get a separate
  profile per source from the pages already embedded, even when some current
  pages still lack vectors. Keep the appendix's token-weighting and partial
  coverage explanation.
-->

<!-- TODO: Remove everything after this point -->
<!--
---------------
> [!IMPORTANT]
> This README was written entirely by AI. It has not been human-edited for readability.

# Pool available game profiles

```sh
07_aggregation/.venv/bin/python 07_aggregation/run.py --db FILE
07_aggregation/.venv/bin/python 07_aggregation/neighbors.py --db FILE --help
```

Pooling creates separate review and store-description profiles from currently
embedded pages. Use `--source reviews` or `--source store` to pool only one;
the default is both. Multipage profiles weight each page by its content token
count and record partial coverage. Compatible profiles survive reruns. Neighbor queries use the
original vector space and the same confirmed-game/content eligibility policy.
No model weights are required. The local environment uses Python 3.12.15 / NumPy 2.2.6.

## Setup and storage

Run from the repository root with this stage's own `.venv/bin/python`.
Run `./07_aggregation/setup.sh --online` to set up this stage.
For a new `.venv`, `uv` selects CPython 3.12.15 and downloads it if needed.
An existing `.venv` is reused. Omit `--online` for offline setup;
`--cache-dir` and `--wheel-dir` can point to prepared package caches.

`--db FILE` is required. `--work-dir DIRECTORY` is optional, regenerable and bound
to the dataset UUID. It never supplies an implicit processing destination.
The protected `datasets/__source` archive is a read-only upstream for the separate
`tools/refresh_source.py` command. Normal stages do not import it automatically.
Use `python3 tools/status.py --db FILE` to inspect committed progress.
-->