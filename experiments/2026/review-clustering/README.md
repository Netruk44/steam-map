
> [!IMPORTANT]
> This README was written entirely by AI. It has not been human-edited for readability.

# Review aggregation experiments

The latest follow-ups are the [cached source-influence findings](../../../docs/2026/15_cached-source-influence.md) and [pretrained segmentation feasibility review](../../../docs/2026/16_pretrained-review-segmentation.md). Review of semantic cases happens through representative evidence and discussion in chat, rather than per-case forms.

## Compare cached source weights and deletion influence

```sh
MPLCONFIGDIR=/private/tmp/steam-review-analysis-mpl \
05_review-aggregation/.venv-analysis/bin/python 05_review-aggregation/analyze_source_influence.py \
  --input 05_review-aggregation/outputs/20261024T001105Z-16894afa/experiments/review-only/extraction \
  --output 05_review-aggregation/outputs/20261024T001105Z-16894afa/experiments/source-influence \
  --token-cap 256
```

Run from the repository root. Use an existing Python environment with NumPy, SciPy and Matplotlib; no environment bootstrap or model loading is performed. The output directory must be new. The saved report already occupies the example output path.

This compares equal-review, whole-review-token and capped-token means using the same verified individual vectors. It exports weight concentration, every source's leave-one-out direction change, the heaviest-source deletion's fixed-candidate rankings, source text evidence, HTML/PNG, JSON/CSV, vectors and a provenance manifest. It requires a completed individual experiment extraction with saved generation-source token counts and rejects jointly embedded page inputs. No database is opened. Zero remaining directions are explicitly undefined. Concentration and neighborhood movement are diagnostics, not semantic accuracy or a recommendation to filter reviews; the cap is an experimental setting.

Implements step 7.1, cohort selection for step 7.2, step 7.3 pooling baselines, the step 7.4 neighbor-and-evidence report, and step 7.5 local cluster mixtures from [the investigation and next steps](../../../docs/2026/02_review-aggregation-next-steps.md). Extraction, pooling and reporting use NumPy; clustering adds SciPy. No embedding model, Torch, or projection is needed. `requirements.txt` describes dependencies for a future environment setup. There is no environment bootstrap script.

## Extract a few games

From the repository root, reuse an existing Python with NumPy:

```sh
04_querydataset/.venv/bin/python 05_review-aggregation/run.py \
  --db datasets/qwen3-4b/embedded.db \
  --appid 10 --appid 570 \
  --include-descriptions \
  --dimensions 2560
```

Use `--limit 5` instead of `--appid` to extract the first five review-covered app IDs in ascending order. This is a smoke-test selection, not a stratified pilot cohort. Without either option the limit is five; the command never defaults to extracting the whole catalog. Repeated app IDs are deduplicated and sorted.

## Sample games by review count

For 1,000 randomly selected games with more than 50 embedded reviews:

```sh
04_querydataset/.venv/bin/python 05_review-aggregation/run.py \
  --db datasets/qwen3-4b/embedded.db \
  --sample 1000 --min-reviews 51 --seed 42 \
  --include-descriptions
```

`--min-reviews` and `--max-reviews` are **inclusive**, refer to rows in `review_embeddings`, and apply together. They count the reviews available to aggregate, not chunks or Steam's total review count. For example, `--sample 150 --min-reviews 1 --max-reviews 49` selects 150 games with 1–49 embedded reviews. All embedded reviews for each chosen game are extracted; the limits choose games, not reviews within a game. Games without review embeddings are never candidates.

Sampling is uniform without replacement within a group. The default seed is 42. The same seed, group name, eligible app IDs, and NumPy version reproduce the same selection. Adding/reordering another group does not change an existing group's draws. With `--include-descriptions`, sample candidates must also have a description embedding. Requesting more games than are eligible fails with the available count; the script never silently reduces the requested size.

## Combine main, sparse, and anchor groups

[cohorts/pilot.json](cohorts/pilot.json) defines these two sample groups:

```json
{
  "groups": [
    {"name": "main", "sample": 1000, "min_reviews": 51},
    {"name": "sparse", "sample": 150, "min_reviews": 1, "max_reviews": 49}
  ]
}
```

Use it with a hand-picked anchor file:

```sh
04_querydataset/.venv/bin/python 05_review-aggregation/run.py \
  --db datasets/qwen3-4b/embedded.db \
  --cohort-config 05_review-aggregation/cohorts/pilot.json \
  --appid-file /path/to/anchors.txt \
  --seed 42 --include-descriptions
```

Only the anchor file needs manual choices (eventually 30–50 familiar games). It accepts one app ID per line, whitespace/comma-separated IDs, `#` comments, or a JSON list. For example, a small initial file could contain:

```text
# Familiar games; expand this list for manual evaluation.
10
570
```

`--appid` can also be repeated alongside `--sample` or `--cohort-config`. IDs supplied on the command line or through `--appid-file` form an `anchors` group. They are included regardless of sampled groups' count bounds, but must have the required embeddings.

You can instead define an explicit group inside a custom config: `{"name": "anchors", "appids": [10, 570]}` or `{"name": "anchors", "appids_file": "anchors.txt"}`. Paths inside a config are relative to that config's directory. Group names must be unique; put anchors in the config or use the CLI anchor options to avoid a duplicate `anchors` group. Filters for sampled groups belong inside the config, rather than in global `--min-reviews`/`--max-reviews` options.

Groups are drawn independently and may overlap. Every group keeps its requested number of distinct games; the combined cohort is their sorted union. A game appearing in multiple groups is extracted once and retains every group label in the run manifest. Thus 1,000 main + 150 sparse + 40 anchors can yield fewer than 1,190 unique games when anchors overlap the random groups.

The supplied pilot uses the strict `>50` and `<50` boundaries requested here, so games with exactly 50 reviews are in neither random group. To match the investigation's `>=50` main band instead, change `min_reviews` to `50`. Sparse currently means 1–49; use additional named groups with narrower ranges if needed. This implements review-count strata, not yet joint stratification across review score and categories or the manual evaluation checklist.

## Freeze and reuse the combined cohort

A successful extraction writes `cohort.json` containing every group's app IDs, exact review IDs per game, and source embedding hashes. Reuse it for subsequent experiments:

```sh
04_querydataset/.venv/bin/python 05_review-aggregation/run.py \
  --db datasets/qwen3-4b/embedded.db \
  --cohort 05_review-aggregation/outputs/<run>/cohort.json \
  --include-descriptions
```

Replay uses the saved membership without sampling again. It requires the same description setting and verifies review IDs and embedding hashes against the database before saving each game's cache; added/removed reviews or changed embeddings fail the run. It can read an equivalent database copy at another path. The seed is recorded for provenance and does not alter a replay. Only complete cohort files are accepted. This freezes embeddings and membership; source review text and metadata are not yet copied or validated.

## Database access

Normal SQLite read-only access holds one read transaction across the entire extraction; concurrent WAL changes are recorded in the manifest. SQLite may manage WAL/SHM sidecars during normal read access. The loader never creates tables, changes journal mode, or writes embeddings.

If normal access fails on an idle historical copy, `--immutable` is available, as in the investigation. It rejects existing WAL/SHM sidecars and detects changes in the main file or WAL file statistics during extraction. It cannot prove that no writer is active: do not use it on the refreshing source database or while another process might write to the copy.

Only use trusted database files: the existing repository stores embeddings as Python pickle blobs. Missing files are rejected without creating a database. Missing requested games/descriptions, malformed arrays, inconsistent widths, and non-finite float32 values fail the run with an app/review identifier. If `--dimensions` is omitted, the first review establishes the expected width for all reviews and requested descriptions in the run. Descriptions are optional; `--include-descriptions` requires one for every selected game.

`--embedding-model` and `--embedding-recipe` can record known provenance. These are user assertions; unspecified fields remain `null`. A directory name is not used to infer a model or recipe.

## Outputs

Each invocation creates a new directory in `05_review-aggregation/outputs/`, or at `--output <new-directory>`. Existing directories are rejected. Generated runs are ignored by Git. Inputs and outputs remain separate:

```text
outputs/<UTC timestamp>-<id>/
  manifest.json
  cohort.json
  embeddings/
    <appid>.npz
```

The manifest records configuration, seed and sampling algorithm, named group memberships, eligible population counts/hashes, sorted app IDs, source file identities and SQLite schema hash, normalization policy, dimensions, counts, software versions, implementation hashes, hashes of selected source embedding blobs, and hashes of extracted files. File statistics are a cheap snapshot identifier, not a full database content hash. Input hashes cover the selected embedding blobs and IDs, not source review text or metadata. Provenance absent from the old schema remains unknown.

Selection scans app IDs and review counts without decoding embeddings. Arrays are converted to float32 immediately after decoding each review. One game's arrays are held at a time and released after saving; the frozen cohort keeps review IDs for the selected games in memory. Stored chunks are preserved without pooling, normalization, review sampling, or review deduplication. Each NPZ contains:

| Key | Shape / type | Meaning |
| --- | --- | --- |
| `appid` | scalar int64 | Source game ID |
| `review_ids` | `(reviews,)` int64 | Sorted recommendation IDs |
| `review_chunks` | `(total_chunks, dimensions)` float32 | Concatenated chunks in review order |
| `review_chunk_offsets` | `(reviews + 1,)` int64 | Start/end boundaries for each review |
| `description_chunks` | `(chunks, dimensions)` float32 | Present only with `--include-descriptions` |

Read the cache without pickle:

```python
import numpy as np

with np.load("05_review-aggregation/outputs/<run>/embeddings/570.npz", allow_pickle=False) as game:
    index = 0
    review_id = int(game["review_ids"][index])
    start, end = game["review_chunk_offsets"][index:index + 2]
    chunks = game["review_chunks"][start:end]
```

`manifest.json` is updated after each game. Only a run with `status: "complete"` is ready to consume. Failures retain a `failed` manifest and any completed game files for inspection; this initial extractor does not resume partial runs. `cohort.json` is written only after all selected games have been extracted and validated. Large-scale batching, freezing review text/metadata, further stratification, and comparison reports belong to subsequent steps.

## Pool the baselines (step 7.3)

Use a completed extraction directory as input. From the repository root, with an existing Python environment containing NumPy:

```sh
05_review-aggregation/.venv/bin/python 05_review-aggregation/pool.py \
  --input 05_review-aggregation/outputs/20261024T001105Z-16894afa
```

This command reads the extracted caches without opening SQLite, loading a model, or running PCA/UMAP. It creates a new directory under `<input>/baselines/<UTC timestamp>-<id>/`, or at `--output <new-directory>`. It never overwrites a previous baseline run or changes the extraction manifest.

| Method | Calculation |
| --- | --- |
| `chunk_mean` | Average all review chunks and normalize the game vector, reproducing the map generator's chunk weighting |
| `equal_review_mean` | Average each review's chunks, normalize each review vector, average those vectors, then normalize the game vector |

The equal-review method prevents multi-chunk reviews from receiving extra weight. Even with one chunk per review, methods can differ when stored chunk norms differ: equal-review pooling explicitly normalizes each review. Duplicate reviews remain separate inputs. Arithmetic means and normalization use float64 working arrays; final vectors are float32. The legacy map often converts original nested lists to float64, while this pipeline starts with the existing float32 extraction, so parity is numerical rather than byte-for-byte.

Every input cache checksum, frozen review ID list, chunk boundary, dimension and finite value is checked. Invalid input or a zero mean at any normalization step fails the entire run; no games are silently dropped and no fallback vectors are substituted. Both methods use exactly the same sorted game cohort and all its frozen reviews.

```text
<input>/baselines/<UTC timestamp>-<id>/
  manifest.json
  cohort.json
  chunk_mean.npz
  equal_review_mean.npz
```

Both NPZ files have the same schema:

| Key | Shape / type | Meaning |
| --- | --- | --- |
| `appids` | `(games,)` int64 | Frozen app-ID order shared by both methods |
| `vectors` | `(games, dimensions)` float32 | Unit-length review-only game vectors |
| `review_counts` | `(games,)` int64 | Embedded reviews contributing to each vector |
| `review_chunk_counts` | `(games,)` int64 | Chunks contributing to each vector |

The copied `cohort.json` retains exact review IDs, source embedding hashes, and group memberships. The baseline manifest records input file hashes, formulas, precision/normalization policies, software and implementation versions, per-game counts, and cosine similarity between the two baselines. These similarities describe representation changes, not semantic quality. File hashes link the vector files and copied cohort to the manifest. Only a baseline run with `status: "complete"` is ready for subsequent experiments.

```python
from pathlib import Path
import numpy as np

baseline_directory = Path("05_review-aggregation/outputs/<run>/baselines/<baseline-run>")
with np.load(baseline_directory / "equal_review_mean.npz", allow_pickle=False) as baseline:
    appids = baseline["appids"]
    game_vectors = baseline["vectors"]
    review_counts = baseline["review_counts"]
```

Tests compare `chunk_mean` with the actual `pool_review_embeddings` function from the map generator. They load only that function's AST, so checking parity requires no UMAP installation and does not execute projection code. They also cover unequal review lengths, per-review normalization, sparse inputs, cache integrity and membership, zero means, and complete/failed output manifests.

## Compare neighbors and review evidence (step 7.4)

Generate a report from a completed vector run:

```sh
05_review-aggregation/.venv/bin/python 05_review-aggregation/report.py \
  --input 05_review-aggregation/outputs/20261024T001105Z-16894afa/baselines/20261024T002100Z-eca003c5
```

By default this inspects every game in the frozen `anchors` group against the entire frozen candidate cohort. Use `--anchor-group sparse` to inspect another group, or repeat `--appid` to inspect specific games already in the cohort. The default reference for changes is `equal_review_mean` when available, otherwise `chunk_mean` or the first method name; `--reference <method-name>` chooses another. The command never intersects mismatched cohorts or silently drops candidates.

The report computes exact cosine ranks in the original game-vector space using float64 arithmetic, normalizing each vector, excluding the anchor itself, and breaking computed score ties by ascending app ID. Rank changes use full candidate ranks, including for neighbors that enter or leave the displayed list. Small cohorts show up to N−1 neighbors rather than fabricating a top 10/20. Overlap measures change, not semantic quality; scores across different representations need not be calibrated alike.

The default output is `<input>/reports/<UTC timestamp>-<id>/`; `--output <new-directory>` overrides it. Outputs include:

| File | Contents |
| --- | --- |
| `index.html` | Self-contained interactive report; open directly in a browser |
| `neighbors.json` | Top-10/top-20 neighborhoods, full-rank changes for displayed neighbors, added/removed games, titles and saved review excerpts |
| `neighbors.csv` | Anchor/neighbor/method rows for the union of all top-20 lists, with full ranks and top-10/top-20 membership changes |
| `method-key.json` | Mapping from shuffled method labels to method names |
| `manifest.json` | Inputs, vector/cache fingerprints, method mapping, evidence database snapshot, parameters, software versions, output hashes and summary counts |

The HTML contains all its data, styles, and scripts; it uses no external libraries, models, APIs, or projection. Its CSV/JSON download links work while the companion files remain alongside it. Each method gets an opaque label shuffled using `--blind-seed` (default 42). Names stay hidden until **Reveal method names** is clicked; the data and method key remain inspectable, so this is practical masking for manual review rather than a controlled blind study.

Open the generated **`index.html`** in the output directory. The source file `05_review-aggregation/report.html` is a template without report data; opening it directly shows instructions rather than a comparison.

The report defaults to **Changed membership** and sorts anchors by the number of added neighbors, then total rank movement. Choose **Membership or rank changes** to include swaps within an otherwise unchanged list, or **All anchors** to inspect controls. The method menu shows a selected comparison alongside the reference, even when many variants are loaded; `--initial-method` selects its initial value. The top-10/top-20 selector recomputes the change filter. Each method shows ranked neighbors, embedded-review counts, cosine scores, full-rank changes and removed neighbors with their new ranks. If no anchors pass the filter, choose rank changes or all anchors rather than reviewing identical neighborhoods.

Expand evidence on an anchor or neighbor to see central review examples. Cluster methods also show retained cluster sizes/shares, dispersion, representative excerpts and fallback reasons; rejected cut sizes remain visible as diagnostics. The **Optional notes and judgments** form is collapsed by default. It has separate fields for mechanics, discussion subjects, and opinions, plus notes. **Save this judgment** keeps answers in browser storage when available; **Export judgments** downloads a portable JSON copy. Entries are scoped by report, anchor, neighborhood size and comparison method, and record whether method names were revealed, even if subsequently hidden. Export before closing when browser storage is unavailable.

Review examples come only from frozen review IDs: the original extracted chunk caches are checked, chunks are averaged and normalized per review, and the nearest reviews to each game vector are selected by cosine. This is a sample of central reviews, not an estimate of theme prevalence or a guarantee of agreement. Zero per-review means are omitted from evidence selection only; vector rankings are unchanged. `--representatives` controls examples per game/method (default 3) and `--excerpt-chars` limits text length (default 600). For methods with a different vector width, evidence uses a shared chunk-mean embedding and is explicitly labeled as such.

Titles and excerpts are read through a read-only SQLite connection from the embedded snapshot recorded in the cohort. `--db` explicitly selects another copy; `--immutable` is only for an idle copy with no WAL/SHM sidecars. No refreshed source descriptions/tags or external metadata are automatically substituted. The database file identity is recorded, but historical review text was not hashed at embedding/extraction time: the report saves the currently read excerpts and hashes of their full text, without asserting they match the text at embedding time. Missing text is visibly marked; missing titles fall back to app IDs.

The original extraction location is read from the vector run manifest. Use `--extraction <directory>` if those caches moved. To compare later aggregators, repeat `--input` for their completed vector runs. Each must expose a `methods` mapping and a copied frozen `cohort.json` with checksums, and each method's NPZ must have `appids`, `vectors`, and `review_counts` aligned to that cohort, as in the pooling output. Method names must be unique across inputs. This report compares cosine representations; distribution metrics for later topic profiles require their own explicit extension.

## Local cluster mixtures (step 7.5)

Use an existing Python with NumPy and SciPy. In this checkout, both are available in the query environment; no environment creation, package installation, model loading or database connection is required for clustering:

```sh
04_querydataset/.venv/bin/python 05_review-aggregation/cluster.py \
  --input 05_review-aggregation/outputs/20261024T001105Z-16894afa \
  --baseline 05_review-aggregation/outputs/20261024T001105Z-16894afa/baselines/20261024T002100Z-eca003c5
```

By default the command constructs normalized per-review means, computes cosine distances, and fits deterministic average-linkage agglomeration once per eligible game, with cuts at `--clusters 2 4 8`. `--backend spherical-kmeans` and `--backend ward` select the additional objectives described below. Frozen review-ID ordering and software versions are recorded. Average linkage and Ward have no randomized initialization; spherical k-means records every restart seed.

Every cut produces `--alphas 1 0.75 0.5 0`. For raw arithmetic cluster means `mu` and review counts `n`, the vector is `normalize(sum(n**alpha * mu))`. Centroids are **not** individually normalized. Alpha 1 is always included, even if omitted from the argument, and must reconstruct equal-review pooling to maximum absolute error <= 1e-7. With `--baseline`, every game's equal-review vector is also checked against the cached reference file. Alpha 0 is an intentionally extreme diagnostic. Duplicate reviews remain separate inputs and contribute to cluster counts.

The initial fallback policy is deliberately explicit and configurable:

| Setting | Default | Effect |
| --- | --- | --- |
| `--min-reviews` | 50 | Below this, use one cluster for every requested cut |
| `--min-cluster-size` | 3 | If the proposed cut contains a smaller cluster, reject the entire cut and use one cluster |
| `--min-silhouette` | 0.05 | Reject a cut below this mean cosine silhouette |
| `--representatives` | 3 | Save up to this many nearest review IDs per retained cluster |

Cuts also fall back when there are too few reviews to meet the requested minimum sizes or all review directions coincide. The fallback retains every review and therefore returns equal-review pooling for every alpha. Candidate counts, proposed assignments and silhouette (when calculated) are preserved so rejected cuts can be investigated. These thresholds are experimental guardrails, not validated semantic quality criteria. Silhouette, cluster size, and neighborhood change cannot establish usefulness or reliability by themselves.

Outputs go in `<input>/clusters/<timestamp>-<id>/`, or a new directory supplied through `--output`:

```text
manifest.json
cohort.json
reviews/<appid>.npz
clusters/<appid>-k<requested>.npz
vectors/local_k<requested>_a<alpha>.npz
```

Review caches contain sorted `review_ids`, normalized `vectors` (float32), and an optional float64 linkage tree. Spherical k-means does not produce a tree. Cluster caches contain `review_ids`, retained `labels`, `proposed_labels` before fallback, raw arithmetic `means` (float64), integer `counts`, and `dispersion`. New caches also save proposed raw means/counts/dispersion, assignment margins, converged restart memberships and their seeds. Dispersion is the mean squared Euclidean distance of unit review vectors to their raw centroid. The manifest retains examples, shares, centroid norms, cut/fallback and optimization diagnostics, software versions and reconstruction errors for both retained and proposed partitions. Per-method vectors retain the existing NPZ schema. The historical run used names like `local_k2_a0p5`; new outputs include the backend, e.g. `local_average_linkage_k2_a0p5`, `local_spherical_kmeans_k4_a1`, and `local_ward_k4_a1`, so different objectives can coexist without name collisions.

Review chunks are streamed one game at a time. Saved per-review vectors add approximately one float32 vector per selected review, plus small cluster and game-vector caches. Zero review/game means fail the run explicitly. Existing runs are never overwritten. Only a complete manifest is ready to consume.

Compare the cluster run with the baseline using the same report command:

```sh
04_querydataset/.venv/bin/python 05_review-aggregation/report.py \
  --input 05_review-aggregation/outputs/20261024T001105Z-16894afa/baselines/20261024T002100Z-eca003c5 \
  --input 05_review-aggregation/outputs/20261024T001105Z-16894afa/clusters/local-mixtures \
  --reference equal_review_mean --initial-method local_k2_a0p5
```

The report verifies cluster-cache hashes and memberships, saves cluster representative text alongside central examples, and shows shares and fallback reasons in expandable evidence. Change filters let manual inspection focus on affected anchors; no form completion is required.

For the first full cohort run, the default size gate retained two clusters for 138 games, four clusters for one game, and eight clusters for none; 150 sparse games fell back throughout. Most other proposed cuts contained clusters smaller than three reviews. All alpha 1 outputs exactly matched the cached float32 equal-review baseline. This is evidence of fragmentation under these settings, not evidence that those tiny groups are meaningful minority opinions. Resampling, sensitivity experiments and semantic judgments remain step 7.6.

## Inspect clusters directly

Generate a diagnostic list from an existing cluster run, including the proposed partitions that were rejected by fallback rules:

```sh
05_review-aggregation/.venv/bin/python 05_review-aggregation/cluster_diagnostics.py \
  --input 05_review-aggregation/outputs/20261024T001105Z-16894afa/clusters/local-mixtures
```

This uses NumPy and the saved normalized review vectors, final memberships and proposed memberships. It does not rerun clustering or modify the experiment. It checks cache hashes, review IDs, counts and accepted/fallback partition consistency. Diagnostic centroids and dispersion are recomputed from the saved float32 review vectors, normalized again; small numerical differences from the original float64 statistics are possible, while the assignments remain unchanged.

Open the exported **`index.html`** in `<cluster-run>/diagnostics/<timestamp>-<id>/`, or use `--output <new-directory>`. The self-contained HTML shows a searchable game list, requested cuts (2/4/8), proposed versus retained views, cluster sizes/shares, silhouette, dispersion, and the exact reason a proposal was rejected. The default list shows rejected proposals, with anchors first. Choose retained splits, not-attempted cases, all games, a cohort group, or a different sort order as needed. Within a game, smaller clusters appear first. No forms or judgments are required.

Evidence selection is labeled and deterministic:

- Clusters with at most `--all-small 8` reviews show **every member**.
- Larger clusters show `--representatives 3` centroid-nearest reviews, `--boundary-reviews 1` farthest review and `--random-reviews 2` seeded random reviews.
- A review selected more than once appears once with multiple role labels. Different review IDs with duplicate text remain separate members.
- `--seed 42` controls sampling, and `--excerpt-chars 1200` controls excerpt length. Recommendation labels are whole-review labels.

This exposes rejected tiny groups directly rather than showing only their replacement one-cluster mean. Sparse/insufficient/coincident cases that never received a cut are explicitly marked **not attempted**; their placeholder memberships are not presented as proposed clusters. Alpha values share the same assignments, so there is no separate cluster list per alpha. A full-cohort export contains evidence for 27,331 distinct review IDs, including every member of every small proposed cluster.

The export also includes `game-summary.csv` (one row per game/cut), `clusters.csv` (one row per cluster/partition), `review-evidence.csv` (sampled review excerpts with roles), and `clusters.json` (full membership review-ID lists and evidence). The HTML omits full member-ID arrays to reduce browser payload size; the JSON and original caches retain them. CSV fields that could be interpreted as spreadsheet formulas are prefixed with an apostrophe. The manifest records sampling parameters, source/cache identity, output hashes, software and read-only evidence database identity. Excerpts are saved from the embedded snapshot at export time; original embedding-time text remains unverified.

Use `--appid` repeatedly, `--group anchors`, or `--clusters 2` to generate a smaller export. As in the neighbor report, `--db` explicitly selects another embedded snapshot copy, and `--immutable` is only for an idle copy without WAL/SHM sidecars. Missing review text is marked visibly and counted.

## Analyze review embedding geometry

`geometry_analysis.py` measures within-game cosine concentration, nearest-neighbor contrast, common mean direction, centered PCA spectrum, effective dimension, the existing two-cluster separation, and review-length associations. It compares games using full samples and equal-sized seeded review subsets. It uses existing vectors/assignments and reads the embedded snapshot for review text/metadata.

The optional analysis environment adds Matplotlib to NumPy/SciPy. Create/install it only when numerical-analysis dependencies are authorized:

```sh
python3 -m venv 05_review-aggregation/.venv-analysis
05_review-aggregation/.venv-analysis/bin/python -m pip install -r 05_review-aggregation/requirements-analysis.txt
```

To reproduce the GTA V diagnostic with five comparison anchors:

```sh
05_review-aggregation/.venv-analysis/bin/python 05_review-aggregation/geometry_analysis.py \
  --input 05_review-aggregation/outputs/20261024T001105Z-16894afa/clusters/local-mixtures \
  --target-appid 3240220 \
  --compare-appid 240 --compare-appid 427520 --compare-appid 1366540 \
  --compare-appid 526870 --compare-appid 413150
```

Outputs are a new directory under `<cluster-run>/geometry/`, or `--output <new-directory>`. Open its `index.html` for figures and comparison tables. It includes PNG/SVG plots, `metrics.json`, `target-reviews.csv`, `target-geometry.npz` (distances, PC coordinates and explained-variance spectrum), and a manifest with input/output identities and software versions. Keep the PNG files alongside the HTML. `--matched-reviews` defaults to 100, `--seed` to 42, and `--null-repeats` to 100.

The mean-centering/renormalization check changes cosine geometry and is diagnostic only. Size-matched random partitions are descriptive references, not significance tests. Effective dimension is a spectral measure, not a number of semantic topics, and high cosine alone does not establish collapse or poor clusterability. Character-length associations do not establish causality or identify metadata-prefix effects. See [the GTA V findings](../../../docs/2026/03_gta-v-embedding-geometry.md) for the initial interpretation and limitations.

## Compare local clustering objectives on a fixed panel

Following [the path-forward analysis](../../../docs/2026/04_local-clustering-path-forward.md), the next inspection uses a preselected **12-game panel**, k = 2 and 4, and proposals rather than tuned game-neighbor representations. [cohorts/local-clustering-panel.json](cohorts/local-clustering-panel.json) freezes the six geometry anchors plus six main-cohort games selected before alternate fits: three accepted and three rejected average-linkage k=2 cases across review-count bands. [cohorts/local-clustering-pairs.json](cohorts/local-clustering-pairs.json) holds six small review-pair checks. Semantic relationships there are provisional; they are not gold labels or an accuracy benchmark.

The explicit backends are:

| Backend | Objective / handling |
| --- | --- |
| `average-linkage` | Original cosine average-linkage control |
| `spherical-kmeans` | Maximize summed review-to-unit-direction cosine; float64 exact Gram updates and direct original-space assignment/objective checks |
| `ward` | Ward hierarchy using **Euclidean distances on unit review vectors**, not the cosine-distance array |

Spherical k-means uses ten uniform distinct-review initializations by default (`--seed 0 --restarts 10`), a 200-iteration limit, and the highest objective among converged nonempty starts. Every restart's seed, chosen review indices, objective history, iterations and status is recorded. Empty clusters, zero directions or iteration-limited starts are discarded; if no start succeeds, the game falls back with `no_converged_restart`. There is no forced balancing, no review deletion, and no ordinary Euclidean KMeans substituted for the spherical objective. Assignment directions are normalized; aggregation centroids stay raw. A one-cluster result remains a valid conservative fallback.

For each backend, run:

```sh
05_review-aggregation/.venv-analysis/bin/python 05_review-aggregation/cluster.py \
  --input 05_review-aggregation/outputs/20261024T001105Z-16894afa \
  --baseline 05_review-aggregation/outputs/20261024T001105Z-16894afa/baselines/20261024T002100Z-eca003c5 \
  --panel 05_review-aggregation/cohorts/local-clustering-panel.json \
  --backend spherical-kmeans --clusters 2 4 --proposal-only
```

Use the other backend names to create their controls. `--panel` freezes a subset cohort in each new output and preserves the original run. `--proposal-only` saves proposals and **alpha=1 controls only**, deferring alpha tuning; both proposed and retained raw-centroid mixtures must reconstruct equal-review pooling within 1e-7. The existing conservative retention gates remain separate from the visible proposals and are not treated as semantic validation. No centering, projection, new embedding model or input recipe is introduced.

Measure spherical reliability on original proposed memberships:

```sh
05_review-aggregation/.venv-analysis/bin/python 05_review-aggregation/cluster_stability.py \
  --input 05_review-aggregation/outputs/20261024T001105Z-16894afa/experiments/local-objectives/spherical-kmeans
```

This compares converged original restarts, three independent best-of-ten refits, and five independent 80% review subsamples (configurable through `--refits`, `--subsamples`, `--fraction`, `--restarts`, `--seed`). It reconstructs the original float64 review means from frozen chunks, first verifies exact reference replay, then measures adjusted Rand agreement and independent best-Jaccard recovery for each reference cluster on shared review IDs. Absent clusters are flagged separately instead of scored as zero. Subsampling fits clusters without retention gates, so agreement cannot be inflated by ordinary-mean fallbacks. Labels, shared IDs, optimization traces and hashes are saved. No universal stability threshold or semantic-quality claim is implied.

Combine the three runs, reliability output and optional pair checklist:

```sh
05_review-aggregation/.venv-analysis/bin/python 05_review-aggregation/compare_cluster_panel.py \
  --input 05_review-aggregation/outputs/20261024T001105Z-16894afa/experiments/local-objectives/average-linkage \
  --input 05_review-aggregation/outputs/20261024T001105Z-16894afa/experiments/local-objectives/spherical-kmeans \
  --input 05_review-aggregation/outputs/20261024T001105Z-16894afa/experiments/local-objectives/ward \
  --stability 05_review-aggregation/outputs/20261024T001105Z-16894afa/experiments/local-objectives/stability \
  --pairs 05_review-aggregation/cohorts/local-clustering-pairs.json \
  --output <new-comparison-directory>
```

The exported HTML has an objective selector, cross-objective size table, original proposals, conservative retained groups, and restart/subsample agreement with per-cluster recovery. Cluster evidence now reports character-length quantiles, whole-review recommendation proportions, unique-text counts and assignment margins. Low-margin examples complement central, random and farthest-from-centroid reviews. Under linkage objectives, negative assignment margins can occur because those partitions do not optimize nearest-centroid assignments.

Exact duplicate full texts are grouped **for display only** with their multiplicity and source IDs; their original frequency remains in all numerical calculations and full membership exports. Random examples and small-cluster members remain available. Expand the optional review-pair checks to compare coassignment across objectives and repeated fits; no forms are required. Missing pair members in a subsample are excluded from its denominator. Exact duplicates are verified from full-text hashes; other semantic relationships remain provisional.

The first bounded results and limitations are recorded in [the panel results](../../../docs/2026/05_spherical-kmeans-panel-results.md). Healthier sizes, silhouette, objective value and global ARI do not establish recurring useful subjects. Following inspection, the user approved trying frequency tempering on the frozen pilot; that next experiment is below. Description mixing, new embeddings, page packing, projection and full-catalog rollout remain deferred.

## Try spherical mixture weighting on the frozen pilot

Use the original 1,208-game candidate cohort so the neighborhood results remain comparable with the earlier reports. The approved experiment uses k=2 and k=4, alpha=0.75 as the primary variant, alpha=0.5 for sensitivity, and alpha=1 as the reconstruction control:

```sh
05_review-aggregation/.venv-analysis/bin/python 05_review-aggregation/cluster.py \
  --input 05_review-aggregation/outputs/20261024T001105Z-16894afa \
  --baseline 05_review-aggregation/outputs/20261024T001105Z-16894afa/baselines/20261024T002100Z-eca003c5 \
  --backend spherical-kmeans --clusters 2 4 --alphas 1 0.75 0.5 \
  --output <new-mixture-directory>
```

This applies the same ten restarts and existing conservative gates: at least 50 reviews, at least three reviews in every cluster, and cosine silhouette at least 0.05. Rejected subdivisions retain the ordinary mean. These gates are mechanical experiment settings, not a semantic-quality classifier or a newly validated stability policy. The 12-game panel's proposed memberships reproduce exactly in the pilot run. No review is removed or deduplicated; raw arithmetic centroids preserve alpha=1 identity.

Generate the usual anchor report, initially showing k=4, alpha=0.75 against equal-review pooling:

```sh
05_review-aggregation/.venv-analysis/bin/python 05_review-aggregation/report.py \
  --input 05_review-aggregation/outputs/20261024T001105Z-16894afa/baselines/20261024T002100Z-eca003c5 \
  --input <mixture-directory> \
  --reference equal_review_mean --initial-method local_spherical_kmeans_k4_a0p75 \
  --output <new-neighbor-report-directory>
```

Measure the entire candidate cohort independently of the evidence report:

```sh
05_review-aggregation/.venv-analysis/bin/python 05_review-aggregation/mixture_impact.py \
  --input 05_review-aggregation/outputs/20261024T001105Z-16894afa/baselines/20261024T002100Z-eca003c5 \
  --input <mixture-directory> \
  --neighbor-report <neighbor-report-directory>/index.html \
  --output <new-impact-directory>
```

`mixture_impact.py` reads validated caches only: no database access, re-embedding or reclustering. It computes exact cosine neighborhoods for **every frozen game**, with self excluded and score ties broken by ascending app ID. It retains only the top 20 while ranking each query to bound memory. All candidate vectors use the compared method, matching the anchor report. Alpha=1 must match equal-review pooling within 1e-7, and fallback vectors must remain at the ordinary mean.

The self-contained `index.html`, `metrics.json`, `game-impact.csv`, and complete/failed manifest report top-10/top-20 overlap, membership changes, rank/order changes, counts of queries with two or more additions, and vector movement. Summaries distinguish all games, queries with retained subdivisions, mean fallbacks, and each frozen group with both retention subsets. Empty scopes have null averages. “Retained subdivisions” includes alpha=1 controls and means the query has multiple clusters; it does not imply a semantic approval or an actual vector change. A fallback query can gain different neighbors because other candidate vectors changed. Group membership may overlap.

The saved experiment is under `outputs/20261024T001105Z-16894afa/experiments/spherical-mixtures/`: open `neighbors/index.html` for the 59 anchors, or `impact/index.html` for cohort counts. It retains 1,048 k=2 and 847 k=4 subdivisions. At k=4, alpha=0.75 changes top-10 membership for 12 anchors; alpha=0.5 changes it for 20, including two anchors with two additions. See [the weighting results](../../../docs/2026/06_spherical-mixture-weighting.md) for denominators, controls, concrete cases and limits.

## Audit whether clusters follow review length

`cluster_length_analysis.py` checks the saved spherical memberships against full review character counts, without changing assignments or fitting another cluster model:

```sh
05_review-aggregation/.venv-analysis/bin/python 05_review-aggregation/cluster_length_analysis.py \
  --input 05_review-aggregation/outputs/20261024T001105Z-16894afa/experiments/spherical-mixtures \
  --output <new-length-audit-directory>
```

It audits the entire frozen cohort; the preselected 12-game panel plus Cities: Skylines and XCOM 2 receive detailed evidence and bounded embedding-PC measurements. `--panel` selects another evidence panel; it does not change the full-cohort numerical scope. `--seed` controls stratified folds and example sampling. As in other evidence exporters, `--db` selects a matching historical copy, and `--immutable` requires an idle copy without WAL/SHM sidecars.

The output includes HTML, metrics JSON, game/cut CSV, two PNG figures, and a complete/failed provenance manifest. Keep the figures beside `index.html`. Measurements include group-count-adjusted association with log character count and length ranks, recommended-only and English-tagged-only restrictions, exclusion of ≤30-character reviews, and three-fold held-out prediction of the fixed labels using only nearest training-cluster median log length. Balanced accuracy gives every cluster equal weight. The predictor excludes partitions containing groups with fewer than three text-available members. Proposed and retained partitions are summarized separately, so mean fallbacks cannot conceal the effect.

These are association diagnostics, not causal effects or semantic accuracy. Text is read from the embedding snapshot at analysis time; embedding-time text remains unverified. Literal short-opinion phrases identify evidence cases without classifying general review sentiment. Displayed examples include shortest positive/negative recommendations, literal phrase matches when present, near-median and longest reviews, a seeded random review and a centroid-nearest review, with roles labeled.

The saved audit is at `outputs/20261024T001105Z-16894afa/experiments/spherical-mixtures/length-audit/index.html`. Among retained partitions, median length-only balanced accuracy is 83.9% at k=2 (chance 50%) and 56.8% at k=4 (chance 25%). The length association persists among recommended reviews alone. See [the findings and limitations](../../../docs/2026/07_cluster-length-audit.md) before scaling mixture weighting to the catalog.

## Import and compare newly generated review embeddings

`import_experiment.py` reads completed `02_embeddingdataset/` **individual-review** experiment batches and exports the native extraction-cache format. It requires a recipe ID and an original frozen cohort. It preserves exactly those game/review IDs and group memberships while creating new embedding hashes for the new vectors:

```sh
05_review-aggregation/.venv-analysis/bin/python 05_review-aggregation/import_experiment.py \
  --db datasets/qwen3-4b/embedded.db \
  --recipe-id 6681f404ba0bdcd13740cb606f9d1b3925f476e02e0fef0b3df97b174ebfa17c \
  --cohort 05_review-aggregation/outputs/20261024T001105Z-16894afa/experiments/local-objectives/spherical-kmeans/cohort.json \
  --output 05_review-aggregation/outputs/review-variant-demo/extraction
```

The importer opens SQLite read-only and verifies saved template/recipe/batch/input identities, vector checksums, dimensions, finite values, exact membership, rendered source text and complete nonoverlapping source spans. It checks current evidence text against the saved generation source and exports those source snapshots as `generation-sources.json`. Multiple completed versions for a game require explicit `--batch-id` selection; it never chooses the newest version silently. Existing output directories are rejected. Grouped-page recipes are rejected because a page cannot be treated as an independent original review.

With paging disabled, a context-limited review can still have multiple embedding documents. The importer keeps all of those chunks under one review ID and records offsets. Existing pooling/clustering averages and normalizes the chunks **within each review first**, so splitting does not increase that review's vote count. The completed no-store-description recipe has 12 games, 3,383 reviews and 3,384 documents: only Satisfactory review `153423546` has two documents.

Use the imported extraction with `pool.py`, `cluster.py`, `cluster_length_analysis.py`, and the other native-cache analysis tools. For example:

```sh
05_review-aggregation/.venv-analysis/bin/python 05_review-aggregation/cluster.py \
  --input 05_review-aggregation/outputs/review-variant-demo/extraction \
  --backend spherical-kmeans --clusters 2 4 --proposal-only \
  --output 05_review-aggregation/outputs/review-variant-demo/spherical-kmeans
```

Compare cluster evidence across different embedding recipes explicitly:

```sh
05_review-aggregation/.venv-analysis/bin/python 05_review-aggregation/compare_cluster_panel.py \
  --input 05_review-aggregation/outputs/20261024T001105Z-16894afa/experiments/local-objectives/spherical-kmeans \
  --input 05_review-aggregation/outputs/review-variant-demo/spherical-kmeans \
  --embedding-variants --label Historical --label Experiment \
  --initial-backend Experiment \
  --pairs 05_review-aggregation/cohorts/local-clustering-pairs.json \
  --output 05_review-aggregation/outputs/review-variant-demo/cluster-comparison
```

This opt-in mode permits different embedding hashes but requires identical frozen game/review IDs, groups and clustering settings. It does not intersect mismatched cohorts. Default objective comparison still requires exactly identical frozen inputs. Display labels do not become output-directory paths. A single `--stability` argument cannot describe both embedding recipes; attach separate outputs with repeated `--variant-stability 'LABEL=PATH'` arguments. Each source manifest and reference partition is checked before recovery statistics are shown in the variant viewer.

Generate a matched numerical summary, automatically including a separate length audit for each run:

```sh
05_review-aggregation/.venv-analysis/bin/python 05_review-aggregation/compare_embedding_variants.py \
  --reference 05_review-aggregation/outputs/20261024T001105Z-16894afa/experiments/local-objectives/spherical-kmeans \
  --candidate 05_review-aggregation/outputs/review-variant-demo/spherical-kmeans \
  --candidate-label Experiment \
  --cluster-report 05_review-aggregation/outputs/review-variant-demo/cluster-comparison/index.html \
  --output 05_review-aggregation/outputs/review-variant-demo/comparison
```

`--reference-length` and `--candidate-length` can reuse completed matching audits. The comparison checks their source manifest and metrics checksums. It exports HTML, a scientific PNG, metrics JSON and a manifest: matched review cosines, exact within-game top-10 review-neighbor overlap, proposed-partition ARI, paired cluster/length effects and first-PC length correlation. Empty/unmeasurable scopes remain undefined, and predictor comparisons use the same measurable games in both variants. Neighbor movement and lower length association are not semantic accuracy measures.

The completed experiment and reports are under `outputs/20261024T001105Z-16894afa/experiments/no-store-description/`: open `cluster-comparison/index.html` to inspect old/new clusters or `embedding-comparison/index.html` for the summary. [The results and limitations](../../../docs/2026/08_no-store-description-comparison.md) record the verified recipe and scope. Historical prompt/model provenance remains incomplete; a causal store-description ablation needs a fresh with-description control using the same model revision, tokenizer, context, source texts and preparation policy.

### Compare matched fresh inputs and run exclusion sensitivity

`compare_embedding_variants.py --require-matched-generation` requires both extractions to have saved generation provenance with identical model/tokenizer/software identity, source text/game-field snapshots, generation mode and preparation settings. Input-preparation/template-helper fingerprints must match; experiment-runner fingerprints are recorded separately so the known progress-only change does not hide otherwise matched inputs. The report records template differences, recipe IDs and split reviews, and distinguishes this fresh pair from an unknown historical baseline. It does not claim that lower length association is semantic accuracy.

Add `--pairs cohorts/local-clustering-pairs.json` to report the fixed pair checklist with reciprocal within-game review ranks, cosine and coassignment at each k. Add repeated `--related-report 'LABEL=PATH'` arguments for linked sensitivity/reliability reports; their checksums are saved. Labels can be supplied with `--reference-label` and `--candidate-label`, including a future review-content-only arm. The candidate's saved template is displayed rather than inferred from the filename.

`subset_extraction.py` makes an explicit, new review/game subset without new model inference. For example, to remove the split Satisfactory review:

```sh
05_review-aggregation/.venv-analysis/bin/python 05_review-aggregation/subset_extraction.py \
  --input 05_review-aggregation/outputs/20261024T001105Z-16894afa/experiments/no-store-description/extraction \
  --appid 526870 --exclude-review-id 153423546 \
  --output 05_review-aggregation/outputs/satisfactory-sensitivity/extraction
```

Repeat for the other embedding arm, then refit both subsets using the same clustering settings. All chunks of an excluded review are removed, retained vectors are unchanged, source snapshots and frozen references stay aligned, and the parent checksums/exclusions are recorded. Unknown review IDs and selections that empty a game fail explicitly. Existing outputs are never overwritten. This currently supports review-only extraction caches.

The completed fresh description comparison is under `outputs/20261024T001105Z-16894afa/experiments/description-ablation/`: open `results/index.html`, `cluster-review/index.html`, `sensitivity/index.html` or `reliability/index.html`. [The matched findings](../../../docs/2026/09_fresh-description-ablation.md) show a modest k=4 length reduction, no consistent k=2 benefit, mixed fixed-pair relationships and sensitivity in Satisfactory. The earlier historical comparison should not be substituted for this matched control.

The completed **review-only** recipe is `40bb9355ce83b714139b226dedef14f70f30517677275c9d8dcb1735134495b5`. Its saved template is `\nGame Review:\n\n{content}`; no game metadata is inserted. It preserves the same 12 games and 3,383 reviews, with 3,384 documents because the same Satisfactory review remains split. Open `outputs/20261024T001105Z-16894afa/experiments/review-only/index.html` for the three-way overview, or its `cluster-review/index.html` for all three templates with separate reliability evidence. Three-way viewers now check recorded generation provenance against the first variant for every subsequent variant and record the results in `clusters.json` and the manifest. See [the verified findings and limitations](../../../docs/2026/10_review-only-embedding-comparison.md): review-only reduces median length-only predictability and improves balance, while length/style structure and unstable four-cluster fits persist. These results do not measure downstream game recommendation quality.

## Analyze grouped review pages

Use the dedicated page-aware tool for completed `review_pages` recipes. Pages retain their original source spans and are never passed off as individual reviews. It requires a matching imported individual-review baseline and one explicit recipe ID per packing seed at a single target:

```sh
MPLCONFIGDIR=/private/tmp/steam-review-analysis-mpl \
05_review-aggregation/.venv-analysis/bin/python 05_review-aggregation/analyze_review_pages.py \
  --baseline 05_review-aggregation/outputs/20261024T001105Z-16894afa/experiments/review-only/extraction \
  --recipe-id fbaa5bcd7c9169204fd349601067d89b1b5bef3cde39cf67c931f266b0516737 \
  --recipe-id ac312a32b987aed05b081fe7ba859fd82a627bf45679c593a15ceaa0c36b36ce \
  --recipe-id a71cc85d93999fadbd5032291af89f0ca6a18d1de4e27593413e1347809c59ff \
  --output 05_review-aggregation/outputs/page-analysis-demo
```

`--db` selects a matching evidence database. Existing output directories are rejected. Every recipe must match the individual control's saved template/model/tokenizer/software/source/preparation implementation; only page mode, target and ordering seed may differ. Each game/recipe needs exactly one complete batch. All rendered inputs, source coverage, saved identities, vectors and recorded token arithmetic are verified read-only. Token counts are saved generator records, not retokenized by the analysis.

The report separates two outcomes: page-level topic evidence and game-level aggregate stability. Individual vectors are pooled equally and by whole-review text tokens; pages are pooled by source-span text tokens, excluding prefix/separators. This preserves the actual weight of the final short page and provides the verbosity control required by the experiment design. Whole-review and summed span-token totals can differ at tokenization boundaries. No individual-review semantic pair scores are inferred from page membership.

Page clustering uses equal page units, k=2/4, restarts 0–9, minimum three units/group and silhouette 0.05. Every game/cut with at least 3k units is attempted; the old 50-review threshold is not applied to page counts. Three independent refits and five 80% unit subsamples are recorded by default (`--refits`, `--subsamples`, `--restarts`, `--clusters` are configurable). Across different packings, page indices cannot be compared with ARI. Source-review fractional topic allocations provide a separate descriptive label-matched overlap; no review vectors are reconstructed from pages. Pooled game vectors and panel neighbor overlap measure packing sensitivity, not recommendation accuracy.

Outputs include `index.html`, the self-contained `evidence.html`, a scientific PNG, full metrics/verification JSON, page JSON and vector caches, original source-cohort references, proposed/trial assignments, pooled game vectors/rankings and a checksum manifest. Keep the figure beside the overview. The viewer shows full selected page bodies and source spans, nearest pages, random/boundary examples, all assignments, distinct source-review counts and dominant source token shares. Several pages from one long review are explicitly visible as one source.

The completed 512-token comparison is under `outputs/20261024T001105Z-16894afa/experiments/review-pages-512/`. Read [the findings](../../../docs/2026/11_review-pages-512-comparison.md): length effects decrease and pooled directions are packing-stable, while topic clusters are less stable and can reflect source/style concentration. Run `node 05_review-aggregation/tests/check_review_pages_ui.cjs <generated-evidence.html>` for viewer-control checks without a browser or extra packages.

### Compare page targets and audited execution variants

The completed 2,048-token run is under `outputs/20261024T001105Z-16894afa/experiments/review-pages-2048/`. It has 203/205/202 pages for seeds 0/1/2 and the same 12 games/3,383 source reviews. The memory fix changed the recorded model-wrapper execution policy, so it must not be silently presented as identical generation to the earlier controls.

`analyze_review_pages.py --execution-reference-recipe ID` provides an explicit, narrow comparison mode. Supply one earlier completed page recipe per new `--recipe-id`, in the same order and with the same target/seed. Templates, model/revision/configuration, tokenizer/software and preparation must still match; only the wrapper fingerprint and recognized MPS padding/cache policy may differ. For each old complete batch, both versions' input records, source coverage and vectors are verified before exact-input parity is measured. Source/page differences or numerical parity failure abort the report. Each changed seed needs at least one complete reference batch. Reports retain the execution caveat, recipes, missing-reference cases, per-batch vector checks and comparable proposed-partition ARI in `execution-audit.json`; this opt-in does not weaken default matching or relabel any database records.

For the current 2,048-token recipes, pass new IDs `f76edfce73f5048cbb82a7a4074d1f279da5812795507ed2aaec134747d8202a`, `e618d938820fea8632530bead33db000dd11dbde32e02373b5707baa2ab767cd`, `cdd760d35b3d6f107d11b1f10d4756d8492098762002b23b231e48a58b2e2f9a`, with old execution references `9a2ea2286eba254145a650bfff978b97e071b3cef59fe95b7269722d09b2f7c1`, `5d31c705e187cdd324d8e398c5c77b749434fc1fd5a1bdbc4f49e220cce3ca55`, `29f1cd199e9f8653824af2650ed0d80a746e17268aa33f25cfb926279446bf7d` respectively. The measured overlap is 22 batches/273 identical pages with effectively identical vectors and all 22 comparable partitions unchanged.

Combine completed target analyses without new inference:

```sh
MPLCONFIGDIR=/private/tmp/steam-review-analysis-mpl \
05_review-aggregation/.venv-analysis/bin/python 05_review-aggregation/compare_review_page_targets.py \
  --input 05_review-aggregation/outputs/20261024T001105Z-16894afa/experiments/review-pages-512 \
  --input 05_review-aggregation/outputs/20261024T001105Z-16894afa/experiments/review-pages-2048 \
  --output 05_review-aggregation/outputs/page-target-demo
```

This verifies frozen source membership, shared individual-control vectors, clustering settings and input checksums, then exports matched-game diagnostics, all pooled game-vector comparisons/rankings, source-topic allocation overlaps and a self-contained combined evidence viewer. Final-page influence is separately diagnosed by excluding that page from a fixed-assignment length statistic; actual fits and pooling always retain all pages. Games without enough pages keep their text/nearest-page evidence and are not given fabricated groups. The completed combined report is `outputs/20261024T001105Z-16894afa/experiments/review-page-size-comparison/index.html`; open its `evidence.html` to switch among all six page variants and individual reviews. See [the verified findings and limitations](../../../docs/2026/13_review-pages-2048-comparison.md).

## Verify without installing packages

From the repository root:

```sh
04_querydataset/.venv/bin/python -m unittest discover -s 05_review-aggregation/tests -v
```

Tests use temporary SQLite fixtures to verify read-only behavior, chunk boundaries and dtype, filter boundaries, seeded selection, independent group draws, overlapping groups, frozen replay and input drift, invalid inputs, and complete/failed run manifests.

The clustering tests also exercise the raw-centroid identity, tempering weights, deterministic cuts, fallback reasons and cache integrity. For optional report-control checks without a browser or extra Node packages, run `node 05_review-aggregation/tests/check_report_ui.cjs <generated-index.html>`. This tests script behavior with a small DOM harness, not visual layout.

For the cluster diagnostic viewer, use `node 05_review-aggregation/tests/check_cluster_diagnostics_ui.cjs <generated-diagnostic-index.html>` to check proposed/retained switching, evidence rendering, search, sorting and scope filters. Python tests cover sampling reproducibility, full evidence for small clusters, pre-fallback membership, sparse cases, cache integrity and safe exports.
