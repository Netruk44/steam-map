
> [!IMPORTANT]
> This README was written entirely by AI. It has not been human-edited for readability.

## Main Steam map viewer

Serve this folder over HTTP and open `index.html`. The main viewer pins Plotly.js
4.2.0 from the Plotly CDN. It uses four `scattergl` traces in drawing order:
background games, search matches, saved pins, and the active selection outline.
Search matches are redrawn in the foreground rather than recolored in place.
All trace clicks resolve Steam app IDs through the active dataset lookup.

Select a game and click **Pin game**. The **Pins** toolbar button opens the saved
list, where each game can be centered, given a built-in symbol and custom color,
or removed. Pins use versioned browser local storage and survive clearing search,
reloading, and changing datasets. Games absent from a dataset stay in the list
with an unavailable message. Storage failures leave pins usable for the visit.

Marker regression checks (Node 22+):

```sh
node --experimental-default-type=module 12_plotly-map/tests/map-markers.test.mjs
```

These cover search clearing, trace-local click identity, stale selection requests,
pin remapping across datasets, and malformed or unavailable browser storage.
Browser checks should additionally exercise dense overlap, pan/zoom, saved pin
appearance, and narrow viewports with the real Plotly bundle.

# Plotly game maps

The [review pipeline](../../../docs/2026/cleanup/legacy-catalogue-commands.md) exports full processed datasets in this application's `{xs,ys,appids}` format, with shared metadata, game shards and a configured copy of this viewer. Its exports do not replace the existing dataset manifest. Use `export_map.py` after pooling, then serve the generated directory over HTTP.

`index.html` remains the existing large-dataset map. Bounded v1/v2 reports live under `outputs/`, without replacing the existing map datasets or changing the source database.

The latest [suppressed-order paging map comparison](outputs/suppressed-pages-v1/report/index.html) is complete: 63 games and the matched 3,137-review pilot, comparing newly encoded pages ordered by length-suppressed snippets with the prior PCA/shuffle pages. Eighteen profile constructions have five seeds each. [Read the findings](../../../docs/2026/35_length-suppressed-paging-and-maps.md) or [inspect page contents](outputs/suppressed-pages-v1/report/pages.html). This pilot-sized comparison is separate from the full-review v2 map below.

## Lazy filters

The main viewer supports inclusive release-year ranges, Windows/macOS/Linux
(any/all), and included community tags (any/all) plus excluded tags. Categories
combine with AND. Missing years can be included explicitly; missing platform or
required-tag metadata does not match. Upcoming releases are excluded from active
year ranges unless enabled. Existing exports without `coming_soon` retain an
unknown release status rather than guessing from a date string.

The Filters button downloads no index data. Expanding a category fetches a tiny
manifest and only that category's JSON. Concurrent requests are shared, successful
loads are cached in memory, and failed loads offer Retry without changing the
current filters. Filter settings persist across dataset changes within the visit.
Reset filters leaves search and saved pins intact. Search operates within filters
and reports hidden title matches. Pins outside filters remain visible by default,
are labelled in the Pins list, and can be hidden with the panel's checkbox.

Generate indexes after exporting game details:

```sh
cd 12_plotly-map
python3 make_filter_indexes.py --data-dir data
# Prefer the source DB when available, to preserve explicit release status:
python3 make_filter_indexes.py --db ../steam_qwen3.db --data-dir data
```

Outputs live in the ignored `data/filters/` directory: a version-1 manifest,
content-hashed category JSON files, and gzip companions. Install the optional
Python `brotli` package to also generate `.br` files and report Brotli sizes.
Upload the new category files before their manifest; retain old hashes while
cached manifests may reference them. Configure the host to revalidate
`manifest.json` and cache hashed files long-term. Enable HTTP compression (or
serve the companions with the correct `Content-Encoding` and `Vary:
Accept-Encoding` headers); simply uploading `.gz`/`.br` files does not enable
compression. The data archive script now includes `data/filters`.

Measured on the current export (231,339 games):

| Category | Raw bytes | Gzip bytes | Brotli bytes (quality 9) |
| --- | ---: | ---: | ---: |
| Years | 6,218,661 | 650,696 | 654,187 |
| Platforms | 2,715,990 | 607,900 | 509,382 |
| Tags | 20,022,915 | 6,712,136 | 5,498,428 |

These sizes support keeping tags separate. Brotli was measured with Node's
built-in compressor; raw JSON parsing in that local runtime took about 5–20 ms
per category, excluding fetch, decompression, and membership-set construction.
Actual browser performance depends on the device.

Validation:

```sh
python3 -m unittest discover -s 12_plotly-map/tests -p 'test_filter_indexes.py' -v
node --experimental-default-type=module 12_plotly-map/tests/filters.test.mjs
node --experimental-default-type=module 12_plotly-map/tests/map-markers.test.mjs
```

## Bounded whole-review / section comparison

**[Bounded map v2](outputs/bounded-map-v2/report/index.html)** uses all 20,500 eligible stored reviews for the same 63 games. It adds [review-level evidence](outputs/bounded-map-v2/report/evidence.html) for the recurring unusual relationships and related-game controls, with links from the selected game to its cases. [Read the evidence findings](../../../docs/2026/31_review-relationship-evidence.md). V2 reuses the completed full-bank vectors and forty maps; it does not regenerate embeddings or alter their geometry. Large frozen generation artifacts use relative symlinks to `outputs/bounded-map-all`, so keep that sibling directory.

V2 is a report publication. Treat its shared generation artifacts as read-only; use the original generation directory for any future generation work.

The **full stored-review comparison is complete**: [compare v2 with the pilot](outputs/bounded-map-v2/report/comparison.html) or [read the coverage findings](../../../docs/2026/30_full-review-map-comparison.md). Original-space source variation drops substantially, while whole-review and section profiles still give similar neighborhoods and neither consistently improves map retention. Nested matched samples of up to 50/100/200 reviews recover approximately 81%/89–90%/94–95% of full-bank top-five neighbors. “Full” refers to the frozen stored population, not all Steam reviews.

The [50-review pilot report](outputs/bounded-map-v1/report/index.html) and [its findings and scaling estimate](../../../docs/2026/28_bounded-map-comparison.md) remain available. In that pilot source variation exceeded the average pooling effect, and maps retained about 58–62% of original top-five neighbors. Segmentation took 52 minutes and embedding 20.5 minutes. Both reports keep original rankings beside the projection.

The first run freezes **63 games and 3,137 review IDs**, up to fifty per game. Air Hockey has 48 and Startenders 39 eligible sources. The other selected games have at least fifty. The cohort includes the twelve recent segmentation anchors, related candidates across eight broad families, and contrasting games. Family labels are predeclared selection aids, not exhaustive judgments of relevance.

Thinking is set aside. Segmentation uses the existing non-thinking Qwen3.8-27B ID protocol and current frozen one-shot prompt. Whole-review vectors are pooled equally. Section vectors are token-weighted within each review, normalized, then pooled equally per review. Source IDs are identical across representations; duplicate text from different review IDs retains its frequency. Historical outputs can be reused only with matching text, native prompt, checkpoint, implementation and embedding recipe.

Original-space cosine neighbors come first. Twelve matched whole-review bootstrap draws measure source-sampling variation. Every review travels with all its sections. These draws are conditional on the selected bank, not fresh independent samples from all Steam reviews.

UMAP then fits exact cosine distances for both representations, without PCA, with the same settings and seeds 0–4. The full source bank and three predeclared bootstrap draws give forty projections. The viewer shows original-space neighbors, displayed Euclidean neighbors, top-k preservation, trustworthiness, and neighborhood recurrence across seeds. It compares local relationships, not coordinate displacement or aligned axes.

The report bundles Plotly.js 3.3.0, matching the existing map, and opens directly as a local HTML file. All projection exports retain the existing `{xs, ys, appids}` format under `maps/`. The published full-map dataset manifest is unchanged.

## Environments

The cached segmentation and embedding models run in their existing environments. CPU analysis and Plotly rendering use a separate environment:

```sh
uv venv --python ../06_review-segmentation/.venv-llm/bin/python .venv-map
uv pip sync --python .venv-map/bin/python requirements-bounded-map.lock
```

The historical bounded experiments used Python 3.12.15, NumPy 2.2.6, SciPy 1.16.3, scikit-learn 1.7.2 and umap-learn 0.5.9.post2. The current environment/lockfile now uses **umap-learn 0.6.0** for the production exporter’s parallel Adam layout. Historical maps were not regenerated. The bounded scripts use UMAP’s legacy compatibility defaults unless explicitly configured otherwise; existing experiment provenance checks still apply. See [the production map update](../../../docs/2026/77_parallel-umap-export.md). SciPy 1.15.3's arm64 wheel failed to load on this Mac; 1.16.3 passes the runtime check. All resolved versions are recorded in the lockfile and numerical results.

This machine has **96 GB of shared unified memory**. CPU and GPU allocations use the same pool. Segmentation and embedding stay on Metal; UMAP and numerical analysis use their native CPU implementations. CPU placement is not a response to a separate GPU-memory budget. The pipeline runs the two model-loading stages serially and records their timings separately.

## Run and resume

From this directory, with the existing cached models available:

```sh
../06_review-segmentation/.venv-llm/bin/python prepare_bounded_map.py \
  --output outputs/my-map-test --reviews-per-game 50

.venv-map/bin/python -u run_bounded_map.py --base outputs/my-map-test
```

Generation needs Metal access. The plan freezes the database read snapshot, source texts, source hashes, templates, cohort, eligibility counts, random draws, model identities and implementation copies. No truncation or silently reduced membership is accepted. The pipeline produces per-stage logs and `pipeline.json`; generation and projection caches can resume. Completed failed segmentations remain flagged rather than being silently replaced.

To use **all eligible stored reviews** in a new experiment, use `--reviews-per-game 0 --population-from outputs/bounded-map-v1/population.json --reuse-from outputs/bounded-map-v1`. This replays the initial frozen source population, preserving the pilot as an exact subset even if the live database has changed, and reuses its compatible completed partitions and vectors. On the frozen first-run population this is approximately 20,500 sources, rather than 3,137. The timing report distinguishes fresh and cached work, records completed stage wall times, and estimates additional segmentation model time from fresh pilot times within fixed token-length bands. Model-time totals exclude checkpoint serialization and other orchestration; these need not scale linearly. Embedding cost also depends on new section counts, lengths and repeated inputs; a simple review-count multiplier is only a rough guide.

To monitor the current run:

```sh
tail -f outputs/bounded-map-v1/segmentation.log
# Subsequent stages:
tail -f outputs/bounded-map-v1/embedding.log
tail -f outputs/bounded-map-v1/analysis.log
cat outputs/bounded-map-v1/pipeline.json
```

Individual stages are available separately:

```sh
../06_review-segmentation/.venv-llm/bin/python -u outputs/my-map-test/frozen-inputs/run_bounded_segments.py --base outputs/my-map-test
../02_embeddingdataset/.venv/bin/python -u embed_bounded_map.py --base outputs/my-map-test
.venv-map/bin/python analyze_bounded_map.py --base outputs/my-map-test
.venv-map/bin/python estimate_bounded_runtime.py --base outputs/my-map-test
.venv-map/bin/python render_bounded_map.py --base outputs/my-map-test
.venv-map/bin/python verify_bounded_map.py --base outputs/my-map-test \
  --node /Users/danielperry/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node \
  --llm-python ../06_review-segmentation/.venv-llm/bin/python \
  --embedding-python ../02_embeddingdataset/.venv/bin/python
```

Verification replays source sampling, matched bootstrap draws, pooled original-space profiles, every UMAP fit and neighbor-preservation metric, source coverage, native prompts, embedding input tokens and model checksums. Offline viewer checks exercise game, draw, seed and neighborhood controls with mocked Plotly calls. They are not a claim of browser visual QA.

For a completed full-bank run, compare source coverage before rendering:

```sh
.venv-map/bin/python compare_review_coverage.py \
  --base outputs/bounded-map-all --pilot outputs/bounded-map-v1
.venv-map/bin/python render_bounded_map.py --base outputs/bounded-map-all
```

The comparison first checks that pilot source records, partitions and vectors are unchanged. It saves 100 independent, seeded whole-review permutations per game, uses matched nested prefixes at budgets 50/100/200 (capped at available sources), and reports original-neighbor convergence to the full stored bank. It does not run new models. The generated static comparison links into the full offline map report. When present, the main verifier checks all sample memberships and ranking-overlap means and independently replays draws 0–2 at each budget.

```sh
.venv-map/bin/python -m unittest discover -s tests -v
```

The tests include coordinate-transformation invariance of neighborhood comparisons, whole-review resampling, source-balanced pooling, and an isolated synthetic end-to-end projection/viewer fixture. Synthetic vectors never enter the real experiment.

UMAP is stochastic, and matched settings do not make independently fitted geometries share coordinates. See the [UMAP reproducibility documentation](https://umap-learn.readthedocs.io/en/latest/reproducibility.html) and [parameter definitions](https://umap-learn.readthedocs.io/en/latest/parameters.html). Neighborhood preservation and stability are diagnostics; neither supplies relevance labels or proves a semantic winner.

## Incremental checkpoints for large resumptions

The original segmenter rewrote its entire aggregate JSON after every review. At approximately 13,700 reviews, that meant serializing about 260 MB per review, taking roughly 2.1 seconds before the next model call. The pilot-sized aggregate took about 0.46 seconds. This growth leaves the GPU waiting for one Python CPU core even when machine-wide CPU use looks low.

The full-review run now resumes through `run_incremental_segments.py`. It executes the **unchanged frozen inference runner**, replacing only its checkpoint storage function. Each completed review retains its immediate per-review file and adds a checksummed journal row. A compact, backward-compatible `results.json` snapshot is written every 100 reviews, after 60 seconds, or on completion/interruption. `progress.json` and the journal remain current between aggregate snapshots.

The original aggregate is preserved in `segmentation/checkpoint-writer/original-results.json`; the writer implementations and their hashes are recorded beside it and in `checkpoint_io`. Restart recovery checks membership, sequence, checksums and consistency with the aggregate, and archives an incomplete final journal line before replay. The existing model, prompt, grammar, source selection and generated review records are preserved.

After gracefully stopping an old controller/segmenter, resume the full workflow with:

```sh
.venv-map/bin/python -u run_full_review_generation.py \
  --base outputs/bounded-map-all --incremental-checkpoints
```

The controller automatically selects incremental recovery when a journal already exists. The resume wrapper refuses to run alongside another segmenter for the same output. It leaves completed review results intact and queues embedding after segmentation as before. The two-second sampling trace and isolated checkpoint benchmark identified serialization as the bottleneck; no inference or numerical-model changes were introduced.
