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
./01_gamedataset/setup.sh --python /path/to/compatible/python --online
```

Omit `--online` for a cached-only install. The lock records the dependencies
from the existing Python 3.9 collector environment. The setup script uses
`01_gamedataset/.venv`.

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
