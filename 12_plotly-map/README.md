
# Map Viewer Assets

This directory contains the static HTML, JavaScript and CSS which gets bundled
with map coordinates generated in stage 08.

This stage has no setup step, and does not involve any script execution.

If you want to export a usable map, then use the scripts in stage 08 to create
a deployment bundle (which includes map coordinates).

Otherwise, you can use this to browse the map without generating/loading data:

```sh
python3 -m http.server 8000 --directory 12_plotly-map
```

> [!NOTE]
> Loading the `index.html` file directly with your browser will probably not
> work as expected. Fetching relative resources (such as the json scripts
> required to initialize the map) is not allowed from a local `file://` resource
> in most browsers.

## Implementation Details

Since there's not much to do here, here's a brief overview of some
implementation details describing how the map works.

### Dependencies

The final map requires Plotly.js to display the points. This dependency is
currently fetched via its CDN, not vendored.

### Display Layers

The map is broken down into a few different z-layers to keep the map readable
while displaying hundreds of thousands of points:
- Active Selection (Yellow Circle Outline)
- Search Matches (Red Circle)
- Saved Pins (Custom Icons/Colors)
- Background Games (Colored based on reviews)

### Pins

Pinned games are stored in the browser's local storage, keyed by origin. Pins
are based off Steam AppID so that they remain visible when changing between
different datasets.

### Filters

To help keep bandwidth down, filter indexes are loaded on-demand once the user
expands a given category. The index which backs a filter is generated as part
of stage 08's map assembly step.

### Tests

Tests can be run with node:

```sh
node 12_plotly-map/tests/map-markers.test.mjs
node 12_plotly-map/tests/filters.test.mjs
node 12_plotly-map/tests/review-filters.test.mjs
```


<!-- README review
- Serving this directory loads the historical datasets under data/ when
  those files are present. They are ignored by Git and absent from a fresh
  checkout. For a working viewer, serve a stage 08 export or supply the
  historical assets referenced by the local manifest.
- Pins persist by AppID and origin. A pin appears on the plot only when the
  active dataset contains that AppID and the filter settings allow it.
  Rating and review-count filters persist between maps sharing a data root,
  and reset with the other filters when the data root changes.
- Describe review counts as stored Steam summary totals. The current
  collector stores query_summary from a request with language and off-topic
  filters. The claim that the counts cover all Steam reviews is broader
  than the API's documented query totals.
  See https://partner.steamgames.com/doc/webapi/IUserReviewsService#GetAppReviews.
- Stage 08 projection/export generates filter indexes. Assembly copies the
  indexes for each selected snapshot. Add dataset-snapshots.test.mjs to the
  documented test commands and update or drop the missing relocation link
  below.
-->

<!-- TODO: Remove everything after this point -->
<!--
---------------
> [!IMPORTANT]
> This README was written entirely by AI. It has not been human-edited for readability.

# Static Steam map viewer

Serve this directory or a generated export over HTTP. The viewer uses Plotly.js
4.2.0 from its existing CDN and Steam images. It needs no database/API/model service.
The original dataset manifest/data stay here; production exports bundle a configured
copy using [stage 08](../08_map-export/README.md).

Four scattergl traces draw background games, saved pins, search matches and active
selection. Clicks resolve app IDs through the active dataset. Pins persist in
versioned browser local storage, survive search/reset/dataset changes and retain
unavailable games. Their symbols/colors can be edited in the Pins panel. Browser
storage is per origin; changing hosts does not transfer saved pins.

Filters lazily load hashed year/status, platform and tag indexes. They support
upcoming/unknown release status, platform/tag any/all/exclusions and searching
within the filtered population. A failed category load can be retried. The exporter
builds these files from the same eligible metadata snapshot as its map.

Review rating has Include/Exclude buttons for each Steam summary category. Included
ratings combine with OR; an excluded rating always fails. Selecting Include clears
Exclude for that rating and vice versa. Number of reviews accepts an inclusive
minimum and/or maximum (zero is valid), with an option to include unknown counts.
Negative, absent, or invalid counts remain unknown rather than becoming zero.
These two groups combine with every other active filter using AND and survive
dataset switches. They use `review_score` and `total_reviews` already in
`data/shared.json`, so opening them fetches no extra indexes. Counts represent
all Steam reviews in that stored snapshot, not processed review/page coverage.
The existing stage-08 exporter and legacy shared-data builder already export both
fields; no database change, index rebuild, or new processing run is needed.

```sh
python3 -m http.server 8000 --directory 12_plotly-map
node 12_plotly-map/tests/map-markers.test.mjs
node 12_plotly-map/tests/filters.test.mjs
node 12_plotly-map/tests/review-filters.test.mjs
08_map-export/.venv/bin/python 08_map-export/build_filters.py --data-dir 12_plotly-map/data
```

For production generation, use `08_map-export/run.py --db FILE --output DIRECTORY`.
The supported separate metadata/archive builders and numerical environment also
live in stage 08. Viewing requires only the resulting static files.
Add `--deployment-bundle FILE.tar.gz` to produce an archive you can extract
directly into a server's web root; build-time files such as `profiles.npy` are
excluded.

Historical bounded maps, report builders and comparison locks now live under
[bounded-map-comparison](../experiments/2026/bounded-map-comparison/README-historical.md).
Their reports and frozen relative symlinks were preserved; historical coordinates
were not regenerated. See the [relocation index](../docs/2026/cleanup/relocation.md).
-->