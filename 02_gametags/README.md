# Steam Game Community Tag Collector

This stage queries Steam for the user-assigned tags associated with each game
in the store.

Expect this stage to take about **1 week** to complete.

## Setup

Follow the default setup guidance: run the provided setup shell script.

```sh
02_gametags/setup.sh --online
```

## Running the collector

```sh
02_gametags/.venv/bin/python 02_gametags/run.py --db "$DB"
```

### Useful Arguments
|Argument | Purpose |
|---------|---------|
|`--limit <number>` | (Default: 5000) Update this number of games before exiting. |
|`--update-all` | Ignore limit and update all available games. |

## Implementation Details

### Collection Method

This collection script uses the
[open-source python-based steam client](https://github.com/valvepython/steam)
to fetch the live tags associated with each game.

This client uses the same APIs and interface that the Steam desktop client
uses. This is currently the only known way to fetch user-assigned tags for
games.

### Collection Limit

By default, tags for 5,000 games will be fetched and then the script will exit.
The database keeps track of the last time tags for a game have been 
successfully fetched, and selects the games which have been least recently
updated.

This limit can be bypassed with `--update-all`.

### Errors

Occasionally fetching tags will fail for a variety of reasons. Failures get
retried a few times with an increasing delay when they are encountered.

> [!CAUTION]
> The client created by this script occasionally enters a state where all
> requests to Steam will fail. After 5 consecutive game fetch failures, the
> script will automatically stop and exit. 
> 
> You will need to manually restart collection when this happens.

<!-- README review
- --update-all expands selection to apps with stored tags and still honors
  --limit. Default runs select apps without stored tag memberships, including
  apps whose last successful fetch returned an empty set, and order them by
  oldest fetch timestamp. Pass the existing source database to --db, then
  use refresh_source.py to transfer tag names and memberships to the
  working database. The tag collector rejects working databases.
- App memberships come from the Steam client API, and names come from
  IStoreService/GetTagList. The claim that this is the only way to fetch
  memberships needs a source.
- Timeouts trigger reconnection and up to three attempts per app. Other app
  fetch errors skip that app. The five-app stop applies to consecutive apps
  that exhaust connection attempts, with five- and thirty-minute pauses
  after the third and fourth such apps.
-->

<!-- TODO: Remove everything after this point -->
<!--
---------------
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
Run `./02_gametags/setup.sh --online` to set up this stage.
For a new `.venv`, `uv` selects CPython 3.9.6 and downloads it if needed.
An existing `.venv` is reused. Omit `--online` for offline setup;
`--cache-dir` and `--wheel-dir` can point to prepared package caches.

`--db FILE` is required and must point to an existing Steam dataset. After fetching
to the archive, import the tags into a working dataset with the usual refresh:

```sh
python3 tools/refresh_source.py --db "$DB" --source-db datasets/__source/source.db
```

Refresh preserves working tags for apps that have no tags or successful tag fetch
record in the archive. Processing and maintenance commands still cannot use the
archive as a write target.
-->