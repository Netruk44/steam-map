
# Steam Dataset Collector

This stage queries the Steam Store APIs for information about the current list
of games for sale, and their store metadata (containing information such as:
price, description, supported platforms, store screenshot URLs).

Expect this stage to take approximately **1 month** to complete. (Yes, really.)

## Setup

Follow the default setup guidance: run the provided setup shell script.

```sh
01_gamedataset/setup.sh --online
```

## Running the Collector

The collector requires you to have a Steam API key set as `STEAM_API_KEY` in
your environment, or provided as an argument with `--api-key`.

```sh
export STEAM_API_KEY=ABC123
# or `source 01_gamedataset/.env` if you've created one

01_gamedataset/.venv/bin/python 01_gamedataset/run.py --db "$DB"
```

### Useful Arguments

|Argument | Purpose |
|---------|---------|
|`--new`  | Creates a new database instead of updating an existing one. |
|`--api-key`  | Specify the Steam API key via argument instead of environment. |
|`--review-count` | (Default: 500) Sets the number of reviews to fetch for each app in the store. |
|`--update-type <all/reviews/details>` | (Default: all) Specify what to update. |
|`--fast-skip` | Skip retries when fetching details or reviews for an app fails. |
|`--limit <number>` | (Default: 5000) Update this number of games before exiting. |
|`--update-all` | Ignore limit and update all available games. |
|`--update-all-start-at <number>` | Resume updating all from a specific app id. |

#### Miscellaneous Arguments

|Argument | Purpose |
|---------|---------|
|`--update-type <app_list>`  | Updates only the app list, then exits. Normally, the app list gets updated by any other invocation. |
|`--update-type <review_summaries>` | Updates review summaries for apps missing them, without fetching reviews. Summaries normally get updated as part of a `review` update. |
|`--audit-app-list` | Compare Steam's live app list with the one stored in the database, and print a JSON dump about missing games. |

## Implementation Details

### Rate Limiting

Steam enforces a rate limit for API calls to the store of about 200 requests /
5 minutes. That's about 40 requests/minute sustained, or one request every 1.5
seconds. This rate limit is respected by this tool, and so to fully fetch all
the games in the store along with user reviews it will take you a considerable
amount of time.

|Refresh Subject|Estimated Time|
|----|----|
|Game details|~1 week |
|User reviews|~2 weeks (for 500 review count)|

> [!IMPORTANT]
> You browsing the Steam Store page in your browser **does** consume API calls
> which are shared with the collection script. You may encounter rate limiting
> errors if you (or someone else) is actively browsing the Steam Store on
> another computer while this script is running.

### Incremental Refresh

By default, 5,000 apps are refreshed with a single call to `run.py`. The script
keeps track of the last time an app was successfully refreshed, and chooses the
ones which have been least recently updated.

Using `--update-all` will always update all app ids regardless of the last time
they were updated.

### Refresh details

#### App Details Refresh

App details fetches the current app list from Steam, followed by fetching store
metadata for each game in the known app id list.

#### User Reviews Refresh

The User reviews collection pass collects up to the configured amount of
reviews from Steam. This pass also updates an app's review summary from Steam.

User reviews are first filtered for 'helpful' marked reviews within the past
year. If a game doesn't have enough of these to reach the configured review
count, the collector adds the most recent reviews until the configured count is
reached.

User reviews are deduplicated based on their recommendation ID across passes.
If a user edits their review, it will be refreshed in the database on the next
collection pass (if it still meets the requirements.)

Old reviews are currently never deleted from the database.

### Errors, Timeouts and Retries

It's very common for app details and reviews to fail to be fetched during the
collection process. Many games which are assigned an app id do not have public
store details or user reviews. Fetching details or reviews for these games will
always fail, and so it can be useful to use `--fast-skip` to avoid waiting for
these games which will never succeed.

Review fetching has a 30-second timeout. Transient network failures and HTTP
400-500 error codes get retried automatically unless `--fast-skip` is used.

### Tests

From the repository root, run the focused tests without contacting Steam:

```sh
01_gamedataset/.venv/bin/python -m unittest discover -s 01_gamedataset/tests -v
```

<!-- README review
- Define DB in the example. For a fresh archive, create its parent directory
  first and use --new with datasets/__source/source.db, the path protected from
  downstream writes. The API key is used for the app list.
- --limit applies separately to details, reviews, and summary selection.
  Details are ordered by last attempt, including failures. Ordinary review
  runs select apps below --review-count, ordered by last update. An edited
  review can be refreshed only if its app is selected and the review is fetched
  again. --update-all-start-at applies to details with --update-all.
  --update-all --update-type review_summaries revisits summaries for all known
  AppIDs, while the limited summary pass selects missing summaries.
- Describe the local request behavior as 1.5 seconds of pacing per call.
  A universal 200-per-five-minute Steam quota and the browser-sharing claim
  need evidence. Treat collection durations as estimates tied to the app count,
  review target, and responses. Reviews retry transient network/JSON errors,
  HTTP 429 and 5xx, rather than the full 400–500 range stated above. Helpful
  requests use Steam's quality ranking with a 365-day window Steam can widen.
  See https://partner.steamgames.com/doc/webapi/IUserReviewsService#GetAppReviews.
  Carry the current collection and retry details forward from the appendix.
-->

<!-- TODO: Remove everything after this point -->
---------------
> [!IMPORTANT]
> This README was written entirely by AI. It has not been human-edited for readability.

# Steam game dataset collector

Run from the repository root. The collector always takes an explicit database
path. To update the raw Steam archive, set `STEAM_API_KEY` in your shell and run:

```sh
01_gamedataset/.venv/bin/python 01_gamedataset/run.py --db datasets/__source/source.db
```

Pass `--new` to create a database at a new path, or `--update-type reviews` to
refresh reviews and their summaries without fetching app details. The collector
writes raw Steam records and fetch bookkeeping. To bring these changes into a
working dataset, use the separate [refresh command](../readme.md#refresh-from-the-steam-archive).

To set up the stage on a fresh checkout, use the matching dependency lock:

```sh
./01_gamedataset/setup.sh --online
```

For a new `.venv`, `uv` selects CPython 3.9.6 and downloads it if needed.
An existing `.venv` is reused. Omit `--online` for offline setup.

The collector uses Steam's public
[GetAppReviews API](https://partner.steamgames.com/doc/webapi/IUserReviewsService).
Review requests use `input_json`, numeric filter enums, and English reviews from
all purchase types. Off-topic activity remains filtered out.

`--review-count` (default 500) is the target per app. The collector first requests
Helpful reviews with `day_range=365` and Steam's review quality ranking enabled.
Steam may widen that time window when it finds no reviews. If Helpful returns
fewer than the target, the collector starts a separate Recent traversal and adds
unseen reviews until it reaches the target or exhausts the results. Reviews are
deduplicated by recommendation ID across both passes. Recent has no date window
or minimum helpful-vote requirement. Existing stored reviews are not deleted.

The summary from the first page is retained. Summary-only updates request one
Recent review to retrieve the summary without traversing the review collection.
The existing SQLite schema supports the new raw review JSON, including numeric
`weighted_vote_score` and `refunded`; `author.num_games_owned` is no longer returned.

Review calls have a 30-second timeout. Transient network/JSON failures, HTTP 429,
and HTTP 5xx responses get up to three attempts with exponential backoff.
`--fast-skip` disables retries but still allows the Recent fallback. The current
1.5-second request spacing is retained; anonymous review requests share Steam's
lower rate limit. The key (from `STEAM_API_KEY` or `--api-key`) is used for the game list; reviews are
fetched anonymously. A normal user API key does not grant publisher rate limits.

Failed review or summary fetches are logged and skipped without marking the app
updated. Partial fetches are not saved as successful collections. App selection
uses the configured review target, so apps with 100 reviews can still be selected
when the target is 500.

From the repository root, run the focused tests without contacting Steam:

```sh
01_gamedataset/.venv/bin/python -m unittest discover -s 01_gamedataset/tests -v
```
