# Steam Map

![An image of the map displaying The Talos Principle](./images/steam_map_preview.png)

# [View the live map here](https://storage.danieltperry.me/share/steam-map/)

## About
This project documents the process which turns Steam game store descriptions
and reviews into a 2D map for exploring games by similarity. The numbered
directories implement the pipeline, from collecting Steam data to exporting a
static map you can open in a browser.

This project was developed with the assistance of AI. I have written all README
documents by hand (unless it explicitly says otherwise at the top of the
document). But pretty much all of the Python source is AI generated at this
point.

I make no claim that this project follows any best practices. This repository
only documents what was tried and decided on for this dataset. It may contain
uninformed plans and unconventional approaches.

### Abridged Overview
Each numbered directory in this directory contains a processing step. The final
map was created by running each numbered step in order, one after the other.

However, the first step of the pipeline takes a month on its own. That's a long
time to wait without getting started on processing the data. So, each stage was
made with the idea of incremental refreshing in mind. Each stage will keep
track of what pending work it needs to do, and will automatically know when
additional work needs to be performed as a result of fetching new data. It
won't re-run a processing step unless its source data has been changed.

If you want the details of what each stage does, they all have a README.md of
their own which you can look at to find out more. You can also see the
[Run the processing stages](#run-the-processing-stages) section of this
document.

If you want to create a map of your own, the rest of this readme will describe
the process you could follow to reproduce the dataset and map I have published
above.

## Requirements

> [!IMPORTANT]
> This project was developed on Mac hardware using Apple Silicon, and has only
> been verified on that platform. **CUDA implementations have not yet been tested.**

**Python 3 with `uv`**: The setup scripts use `uv` to install pinned 
dependencies. Each stage has its own `.venv` and uses a specific Python
interpreter. Check each stage's README for compatibility information.

**A Steam API Key**: Steam is increasingly locking down their public APIs
behind an API key requirement. You will need to create one if you want to fetch
data from the Steam Store yourself. You can create one
[here](https://steamcommunity.com/dev/apikey).

**Network access**: Required for first-time setup to download dependencies as
well as the embedding and segmentation models. Also required to fetch data from
Steam.

## First Time Setup

### Set up environment

Each numbered directory contains a `setup.sh` script which creates a `.venv`
environment specific to that directory.

For each step you intend to run on the local machine, run its setup script:

```sh
# Example:
./01_gamedataset/setup.sh --online
```

`--online` is required to download packages from the internet. Without it, only
locally cached packages will be used by `uv`.

<!-- Suggested testing section
Run the maintained suite from the repository root with
`python3 tools/run_tests.py`. It uses the numbered stages' existing virtual
environments and runs the viewer tests with Node. Use `--stage 03` to run one
stage or repeat `--stage` to select several. Stage 03 policy tests use its
pinned Unicode runtime. Map export integration tests use the stage 08
numerical dependencies. Experiment-specific test suites run separately.
-->

### Set up a working database and start a refresh

The pipeline uses two different SQLite databases:

- **Source Database**: Holds the raw imported Steam records. This is written to
by stages 01 and 02. The other processing pipeline steps treat this database as
read-only.
- **Working Database**: A writable dataset that holds the imported Steam records
from the Source dataset alongside processed results. This provides a clean
boundary for a single processing configuration. Use a separate working database
for each model or pipeline configuration you want to keep independent.

If you don't have a Source database yet, follow the 
[stage 01 README.md](01_gamedataset/README.md) to create one. You can then
start fetching data from Steam. Which you should probably start doing
immediately. It's going to take **a few weeks** to fetch all of it (while
following Steam's rate limiting rules).

To create a Working database from the now-refreshing Source database:

```sh
DB=datasets/my-db/working.db
SOURCE=datasets/source/source.db

mkdir -p datasets/my-db

python3 tools/process_dataset.py init --db "$DB"
python3 tools/refresh_source.py --db "$DB" --source-db "$SOURCE"
```

This will update the working database with all new and modified data from the
source.

At this point the working database is ready to start processing.

If you're following along and in the middle of your first-time data fetch, you
probably won't have very much data to process at all at this point. You may
want to wait until more data comes in and do another refresh before starting
your first processing cycle.

#### Starting a Refresh

In the future, you can refresh the working database from its original source by
running the `refresh_source` script again (`--source-db` isn't required on
future refresh runs):

```sh
DB=datasets/my-db/working.db

python3 tools/refresh_source.py --db "$DB"
```

### Download required models

A few of the processing stages require sizeable model downloads. Now's a good
time to start downloading those.

#### Models Required for Complete Pipeline
> If you're running all stages of the pipeline, you'll need to download models
> for stages 04 and 06.
> 
> **Stage 04** requires the segmentation models:
> - `moe`: mlx-community/Qwen3.6-35B-A3B-4bit
>   - Used for initial segmentation attempt.
> - `27b`: mlx-community/Qwen3.8-27B-4bit
>   - Optional
>   - Used for segmentation resolution in cases where the MoE model returns no
>     segmentation points for a review.
> 
> ```sh
> ./04_review-segmentation/setup.sh --online
> 04_review-segmentation/.venv/bin/python tools/prepare_model.py --db "$DB" --model moe
> # optionally:
> 04_review-segmentation/.venv/bin/python tools/prepare_model.py --db "$DB" --model 27b
> ```
> 
> **Stage 06** requires the embedding model:
> - `embedding`: Qwen/Qwen3-Embedding-4B
> 
> ```sh
> ./06_embedding/setup.sh --online
> 06_embedding/.venv/bin/python tools/prepare_model.py --db "$DB" --model embedding
> ```

#### Models Required for Stage 03
> If you want to run stage 03 on a separate machine which won't be performing the
> full embedding process in stage 06, then you'll still need to download the 
> tokenizer and model config:
> ```sh
> ./03_review-inputs/setup.sh --online
> 03_review-inputs/.venv/bin/python tools/prepare_model.py --db "$DB" --model embedding --tokenizer-only
> ```


### Run the processing stages

Stages are numbered in gathering/processing sequence order. As a very loose
rule, stages over 10 are for 'end-user' consumable output.

Stages 01 and 02 write to the source dataset. Stages 03-08 are for processing 
the data.

Keep `DB` pointed at the same working database for each stage. Multiple stages
may be run at the same time.

Each stage keeps track of it's unprocessed work, and will resume pending work
when interrupted. Each stage will also automatically detect when data has been
refreshed from the source db.

| Stage | What it does |
| --- | --- |
| [03 - Review inputs](03_review-inputs/README.md) | Sanitizes and prepares user reviews. |
| [04 - Review segmentation](04_review-segmentation/README.md) | Segments reviews into shorter snippets for paging. |
| [05 - Paging](05_paging/README.md) | Packs inputs into pages for embedding. |
| [06 - Embeddings](06_embedding/README.md) | Embeds review pages and store descriptions. |
| [07 - Aggregation](07_aggregation/README.md) | Builds game-level representations from multiple review and store page vectors. |
| [08 - Map export](08_map-export/README.md) | Turns aggregated vectors into 2d coordinates, and exports the final static map artifact. |
| [12 - Plotly map](12_plotly-map/README.md) | Contains the static HTML, CSS, and JS resources required to display the 2D map and load various datasets. |

Refer to each stage's README document for additional details about how to run that stage and what it does and how it does that.

> [!NOTE]
> Stage 09 is reserved for additional future processing.
> 
> Stages 10 and 11 are from an earlier implementation of this project, documented
> under the [legacy/search/ directory](legacy/search/README.md).

#### Pipeline Stage Dependencies
There are two separate categories of data fetched from Steam: 
- Store Definitions and Descriptions
- User Reviews

These are the downstream stages which will need to be re-run after a data
refresh:

<!-- TODO: Update for store description pipeline unification -->
> **Store Definitions and Descriptions pipeline**:  
> 01 -> 02 -> 05 -> 06 -> 07 -> 08
> - Stage 01 using arguments `--update-type details`
> - Stage 06 using script `embed_store.py`

> **Review pipeline**:  
> 01 -> 03 -> 04 -> 05 -> 06 -> 07 -> 08
> - Stage 01 using arguments `--update-type reviews`
> - Stage 06 script using `embed_reviews.py`

```mermaid
flowchart LR
01[01_gamedataset]--Store Definitions-->02[02_gametags]
01--User Reviews-->03[03_review-inputs]
03--User Reviews-->04[04_review-segmentation]
04--User Reviews-->05[05_paging]
05--User Reviews-->06[06_embedding]
02--Store Definitions-->05
05--Store Definitions-->06
06--User Reviews-->07[07_aggregation]
06--Store Definitions-->07
07--User Reviews-->08[08_map-export]
07--Store Definitions-->08
```

### Example refresh cycle
<!-- TODO: Review/revise commands -->
These are the configurations/arguments which perform best on my own machine.

(This section is mostly for my own use, anyway.)

```sh
DB=datasets/my-db/working.db
MAP_OUTPUT=datasets/my-db/map

python3 tools/refresh_source.py --db "$DB"
# or (if venv with tqdm is manually created)
# tools/.venv/bin/python3 tools/refresh_source.py --db "$DB"
03_review-inputs/.venv/bin/python 03_review-inputs/run.py --db "$DB"
04_review-segmentation/.venv/bin/python 04_review-segmentation/run.py --db "$DB" --workers 5 --batch-size 4
04_review-segmentation/.venv/bin/python 04_review-segmentation/resolve.py --db "$DB"
05_paging/.venv/bin/python 05_paging/run.py --db "$DB" --workers 2
06_embedding/.venv/bin/python 06_embedding/embed_reviews.py --db "$DB" --batch-size 2 --max-batch-tokens 8192 --memory-gib 64 --worker-recycle-gib 32
06_embedding/.venv/bin/python 06_embedding/embed_store.py --db "$DB" --batch-size 2 --max-batch-tokens 8192 --memory-gib 64 --worker-recycle-gib 32
07_aggregation/.venv/bin/python 07_aggregation/run.py --db "$DB"
08_map-export/.venv/bin/python 08_map-export/run.py --db "$DB" --output "$MAP_OUTPUT" --neighbors 500 --repulsion 8 --deployment-bundle deploy.tar.gz --settings 08_map-export/settings.json --datasets reviews combined

python3 tools/status.py --db "$DB"
```



## Overview of other directories

### docs/
The docs directory documents the approaches and techniques considered while
developing the map. Each numbered document is a separate investigation that 
usually comes from a single AI chat message.

This directory starts with investigations done in 2026. It contains information
specific to my own home setup, such as using an Apple Silicon processor and MPS
for acceleration.

### experiments/
This directory contains artifacts produced from experimenting, but which are
not relevant to producing the final map output.

For 2025, this is mainly Jupyter notebooks produced to experiment with the
data processing pipeline. 

Starting in 2026, this becomes python scripts generated by the AI to explore a
particular facet.

### legacy/search
This directory contains an old implementation of this repository which involves
using cosine similarity to compare text to game store descriptions and game
reviews.

This part of the project was archived as part of repository cleanup, because it
depends on an old database schema which is no longer used and maintained. It
might get revisited in the future, if I can figure out a way to avoid hosting
a public embedding model myself.


<!-- README review
- The role follows the database schema, so users choose both paths. Show
  stage 01 with --new and an explicit source path, stage 02 with the same
  source path, and refresh_source.py with the initialized working database
  and --source-db. Both collectors reject working databases. To protect an
  entire source directory from processing and maintenance outputs, set
  STEAM_PROTECTED_SOURCE_DIRS locally to one or more absolute directory
  paths separated by the platform's path separator.
- Stage 12 supplies static assets and has no setup.sh or processing command.
  The Steam API key is used by stage 01 for the app list. Review and detail
  requests in stage 01 are anonymous, and stage 02 logs in anonymously.
- Show the explicit refresh_source.py handoff in both dependency paths. The
  store-text path is 01 details, refresh, then 05 through 08. Stage 02 supplies
  optional tag metadata for the viewer, and can run before refresh. The review
  path is 01 reviews, refresh, then 03 through 08. Downstream commands process
  available work when invoked again. Exports can also change with metadata or
  projection settings, and a new geometry can require a new output directory.
- The example refresh cycle and the examples below pass the current version 2
  settings.json to run.py, which exits with a CLI error. Show project.py with
  that settings file, then assemble.py with a config pointing at the output
  coordinate bundle. The checked-in assemble.json expects specific local 2025
  and 2026 bundles, so a fresh-checkout example needs its own matching config.
  Settings-file values override CLI fallbacks. This preset uses seed 42,
  20% store / 80% review, and requires both inputs for the combined map.
- Mark resolve.py as optional in the refresh example to match the optional 27b
  checkpoint. The second pass considers unresolved or failed first-pass
  results. Stage 03 registers missing default input policies on its normal
  entry point, contrary to the activation description below.
- The links to docs/2026/cleanup/implementation-status.md and relocation.md
  point to absent files. The appendix also repeats the old commands, so carry
  any still-current handoff or maintenance instructions into the main text
  before removing that appendix.
-->

<!-- TODO: Remove the entire rest of the document -->
-----------
> [!IMPORTANT]
> This README was written entirely by AI. It has not been human-edited for readability.

## Run the processing stages

Run commands from the repository root. Every processing command requires the
chosen database file explicitly. The same file holds raw records, versioned
processing evidence, approved input decisions, pages, vectors and profiles.
Stages run independently and resume available work; each uses its own environment.

```sh
DB=datasets/2026-mid-refresh/source.db
03_review-inputs/.venv/bin/python 03_review-inputs/run.py --db "$DB"
04_review-segmentation/.venv/bin/python 04_review-segmentation/run.py --db "$DB" --workers 2 --batch-size 2
04_review-segmentation/.venv/bin/python 04_review-segmentation/resolve.py --db "$DB"
05_paging/.venv/bin/python 05_paging/run.py --db "$DB" --workers 2
06_embedding/.venv/bin/python 06_embedding/embed_reviews.py --db "$DB" --batch-size 2 --max-batch-tokens 8192 --memory-gib 64 --worker-recycle-gib 32
06_embedding/.venv/bin/python 06_embedding/embed_store.py --db "$DB" --batch-size 2 --max-batch-tokens 8192 --memory-gib 64 --worker-recycle-gib 32
07_aggregation/.venv/bin/python 07_aggregation/run.py --db "$DB"
08_map-export/.venv/bin/python 08_map-export/run.py --db "$DB" --output datasets/2026-mid-refresh/map-settings --seeds 0 1 2 --neighbors 500 --repulsion 8 --deployment-bundle deploy.tar.gz --settings 08_map-export/settings.json --datasets reviews combined
python3 tools/status.py --db "$DB"
```

Input preparation applies only policies already activated for that dataset. It
loads the tokenizer when needed, without inference weights. Packing and embedding
consume available approved inputs; they do not run classifiers. Successful packing
normally prunes unreferenced cached vectors; use `--keep-unused-vectors` to retain them.
Optional resolution, manual overrides, reports, policy activation and maintenance
commands are documented in the stage READMEs.

The current mid-refresh `source.db` was rebuilt from the authoritative catalogue.
Its original raw response payloads were not retained by that catalogue; exact known
review text/IDs and metadata are preserved, with this completeness limitation
recorded in the database. The original catalogue and its recovery snapshot remain
available. [Implementation results](docs/2026/cleanup/implementation-status.md) and
[relocation index](docs/2026/cleanup/relocation.md) describe the cutover.

## Refresh from the Steam archive

`datasets/__source/source.db` stores fetched Steam records. Only deliberate Steam
ingestion writes to it. See the [collector README](01_gamedataset/README.md) for
setup and fetch commands.

Refreshing a working dataset is a separate explicit operation:

```sh
python3 tools/refresh_source.py --db "$DB" --source-db datasets/__source/source.db
# Later, use the upstream remembered by that destination:
python3 tools/refresh_source.py --db "$DB"
```

Refresh reports metadata, tag memberships, reviews scanned, and review
reconciliation on stderr. The final JSON summary stays on stdout. For a tqdm
bar with an ETA during the review scan, set up the optional tools environment
and use its interpreter:

```sh
uv venv --python python3 tools/.venv
uv pip sync --python tools/.venv/bin/python tools/requirements.txt
tools/.venv/bin/python tools/refresh_source.py --db "$DB"
```

Without tqdm or when stderr is redirected to a log, refresh prints periodic
counts and rates. The review total comes from the upstream snapshot and includes
unchanged and out-of-scope reviews because the importer still scans them.

Upstream connections use SQLite read-only/query-only access.
New/changed raw records are written into the explicitly selected destination;
missing incoming IDs are retained. Existing results survive when their inputs
remain compatible. Ordinary processing uses only its selected database and does
not follow the remembered upstream. Processing, initialization, migration, merge
and output destinations reject the protected archive and file aliases of it.

[Tag fetching](02_gametags/README.md) writes to an explicit working dataset and
cannot target the protected archive.

## Environments, models and database handoff

Each processing stage owns `requirements.txt`, `setup.sh` and `.venv/`. The locks
retain the tested package versions. See each stage README before recreating its
environment; preparation policies also pin Python Unicode/zlib identities.

```sh
./06_embedding/setup.sh --python /path/to/compatible/python --online
06_embedding/.venv/bin/python tools/prepare_model.py --db "$DB" --model embedding
# Preparation/paging need only the embedding tokenizer/config:
03_review-inputs/.venv/bin/python tools/prepare_model.py --db "$DB" --model embedding --tokenizer-only
```

Processing itself is offline and checks recorded model/tokenizer/resource hashes.
Required small custom configuration and evidence live in the DB. External resources
resolve from verified repository bytes or recorded Git objects; retain Git history.
The local segmentation backend is MLX on Apple Silicon. CUDA segmentation and a
remote-host round trip have not been validated. The embedding device remains part
of the existing recipe pin; changing it needs a separate compatibility decision.

For a **serial** handoff, finish processing on one copy before using another.
Create a consistent standalone copy rather than copying or renaming an open WAL
main file:

```sh
python3 tools/copy_dataset.py --db "$DB" --output /existing/directory/renamed.db
```

Transfer that DB plus a checkout of the code/history, prepare the chosen stage's
own environment and recorded downloadable models, then use `--db` at its new path.
No catalogue/work cache is required. `--work-dir` optionally selects regenerable
reports/resources and is bound to the dataset UUID; it never locates the DB.
Independent divergent copies are not automatically merged.

For a new writable legacy/raw dataset, explicitly initialize the additive processing
namespace first: `python3 tools/process_dataset.py init --db /path/to/chosen.db`.
Legacy embedding tables retain their bytes and provenance; they are not silently
translated into current page vectors or marked as modern completed work.

## Static map

Serve a generated export using any static HTTP host:

```sh
python3 -m http.server 8000 --directory datasets/2026-mid-refresh/map
```

The [maintained viewer](12_plotly-map/README.md) needs no Python/API/model service
at viewing time. It retains the Plotly CDN and Steam-image dependencies. Export
bundles eligible game metadata, hashed filter indexes, profiles and coordinates;
unchanged reruns reuse coordinates. Browser pins belong to the serving origin.
No deployment is part of cleanup.

For review-only, store-only and weighted combined maps in one viewer, see the
[reusable export settings](08_map-export/README.md#reusable-embedding-settings).
After generating store embeddings, export the presets with:

```sh
08_map-export/.venv/bin/python 08_map-export/run.py --db "$DB" \
  --settings 08_map-export/settings.json \
  --output datasets/2026-mid-refresh/map-variants --seeds 0 1 2 --neighbors 100
python3 -m http.server 8000 --directory datasets/2026-mid-refresh/map-variants
```

The settings file defines review-only, store-only and 50/50 combined embeddings;
edit its weights or add `--datasets store combined` to select particular presets.
Combined maps use whichever requested components are available for each game.
Use a new output directory once for a settings collection, then reuse it on later
incremental exports. The exporter consumes available vectors without loading
inference models.

## Research and historical search

[Experiments](experiments/README.md) preserve the 2025 notebooks and 2026 studies,
including unsuccessful approaches and generated evidence. [Legacy search](legacy/search/README.md)
preserves the old index/query CLI, Flask API and React UI with their historical
model/schema assumptions. Those products are retired; the supported output is the
static map. Historical commands can be replayed in an explicit compatibility
workspace rather than adding archive paths to production imports.
