# Static Steam map viewer

Serve this directory or a generated export over HTTP. The viewer uses Plotly.js
4.2.0 from its existing CDN and Steam images. It needs no database/API/model service.
The original dataset manifest/data stay here; production exports bundle a configured
copy using [stage 08](../08_map-export/README.md).

Four scattergl traces draw background games, search matches, saved pins and active
selection. Clicks resolve app IDs through the active dataset. Pins persist in
versioned browser local storage, survive search/reset/dataset changes and retain
unavailable games. Their symbols/colors can be edited in the Pins panel. Browser
storage is per origin; changing hosts does not transfer saved pins.

Filters lazily load hashed year/status, platform and tag indexes. They support
upcoming/unknown release status, platform/tag any/all/exclusions and searching
within the filtered population. A failed category load can be retried. The exporter
builds these files from the same eligible metadata snapshot as its map.

```sh
python3 -m http.server 8000 --directory 12_plotly-map
node 12_plotly-map/tests/map-markers.test.mjs
node 12_plotly-map/tests/filters.test.mjs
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
