
# Review Snippet Pages

This stage creates pages of text that get fed into the embedding model. It
consumes the suggested splits from stage 04 to create a collection of (roughly)
512 token pages. Review snippets are randomly shuffled before being placed into
pages. Store description pages are always created at the embedding model's
maximum context size, and are split at paragraph/sentence boundaries without
use of the segmentation step.

This stage exists to help reduce the effects of review length on the final
embedding output. Embeddings strongly encode the length of text contained
within them. This length representation can be so strong that it completely
overrides what the user wrote inside the review, causing games to be placed
near each other solely on the basis that their reviews tend to be long/short.

512 token pages were chosen because they performed the best in preliminary
evaluations.

This stage also performs cleanup of stale embeddings when pages change as a
result of changes in previous stages. When a page embedding references a page
which is no longer active, it gets removed as part of this step.

Expect this stage to take **less than an hour**.

## Setup

Follow the default setup guidance: run the provided setup shell script.

```sh
05_paging/setup.sh --online
```

## Creating the Pages

```sh
05_paging/.venv/bin/python 05_paging/run.py --db "$DB" --workers 2
```

2 workers performed best on an M5 Ultra Mac Studio. Higher workers may perform
better on a weaker CPU with over 2 cores.

### Useful Arguments

|Argument | Purpose |
|---------|---------|
|`--workers <1-8>` | Controls the number of CPU threads used to page reviews. |
|`--target <512/1024/2048/4096/8192>` | (Default: 512, for reviews only) Controls the desired page size. |
|`--keep-unused-vectors` | Don't remove unused page vectors as part of a successful run. |

#### Miscellaneous Arguments
|Argument | Purpose |
|---------|---------|
|`--source <both/reviews/store>` | (Default: `both`) Limit updating pages to either store descriptions or user reviews. |
|`--seed <NUM>` | Use the specified seed for shuffling review snippets. |
| `--work-dir <DIR>` | The working directory for processing. (Default: Next to the database in a hidden `.work` directory.) |

## Implementation Details

### Embedding Templates
This step contains the template files used to present the data to the embedding
model in the next step: `review-template.txt` and `store-template.txt`.
Modifying these files will invalidate any embedded pages already stored in the
database. The script will prompt if you want to continue with using the prior
templates or if you want to continue with removing the currently stored
vectors.

Historically, these templates used to contain additional information (such as
game title, developer, user-supplied tags, and so on). However, this additional
shared context was determined cause a lot of unwanted influence on the final
map output. Unrelated games which didn't have much of a store description were
being placed close together, because of the shared prefix they all had which
listed information in a similar format.

So now the template files are pretty bare. They might get expanded on in a
future implementation. They can also be used for experimentation of your own!
Just remember that each one needs to have the `{content}` placeholder text to
be filled in with real data.

<!-- README review
- Store pages have an 8,192-token context ceiling including template and
  special tokens. A short description fits on one shorter page. For long
  descriptions, the splitter prefers line breaks, then sentence boundaries,
  and uses a character-boundary cut if neither is suitable.
- Describe template invalidation per source. Adopting a changed review or
  store template clears only that source's vectors and profiles. An existing
  dataset keeps the recorded template if interactive confirmation is declined
  or unavailable. Keep the tokenizer-only setup guidance from the appendix.
-->

<!-- TODO: Remove everything after this point -->
<!--
--------------
> [!IMPORTANT]
> This README was written entirely by AI. It has not been human-edited for readability.

# Pack deterministic snippet pages

```sh
05_paging/.venv/bin/python 05_paging/run.py --db FILE --workers 2
05_paging/.venv/bin/python 05_paging/prune_vectors.py --db FILE
```

Packing retains the existing shuffle seed 0, soft 512-token target, source membership
and effective sanitized-token accounting. It consumes available approved decisions;
it does not classify unchecked reviews or wait for all segmentation to finish.
Parallel preparation uses independent read-only connections and rejects stale commits.
Successful/no-work packing prunes unreferenced vectors in bounded batches. Use
`--keep-unused-vectors` to retain those caches. Migration preserved every vector
before any normal maintenance resumed.

The local environment is Python 3.9.6 with the pinned embedding tokenizer packages.
Only tokenizer/config downloads are required; use `tools/prepare_model.py --db FILE
--model embedding --tokenizer-only` in this environment when needed.

## Setup and storage

Run from the repository root with this stage's own `.venv/bin/python`.
Run `./05_paging/setup.sh --online` to set up this stage.
For a new `.venv`, `uv` selects CPython 3.9.6 and downloads it if needed.
An existing `.venv` is reused. Omit `--online` for offline setup;
`--cache-dir` and `--wheel-dir` can point to prepared package caches.

`--db FILE` is required. `--work-dir DIRECTORY` is optional, regenerable and bound
to the dataset UUID. It never supplies an implicit processing destination.
The protected `datasets/__source` archive is a read-only upstream for the separate
`tools/refresh_source.py` command. Normal stages do not import it automatically.
Use `python3 tools/status.py --db FILE` to inspect committed progress.
-->