
# Review Snippet Pages
<!-- TODO: Update for store description unification -->

This stage creates pages of text that get fed into the embedding model. It
consumes the suggested splits from stage 04 to create a collection of (roughly)
512 token pages. Review snippets are randomly shuffled before being placed into
pages.

This stage exists to help reduce the effects of review length on the final
embedding output. Embeddings strongly encode the length of text contained
within them. This length representation can be so strong that it completely
overrides what the user wrote inside the review, causing games to be placed
near each other solely on the basis that their reviews tend to be long.

512 token pages were chosen because they performed the best in preliminary
evaluations.

This stage also performs cleanup of stale embeddings when pages change as a
result of changes in previous stages. When a page embedding references a page
which is no longer active, it gets removed as part of this step.

Expect this stage to take **less than an hour**.

## Setup

<!-- Path update after the stage rename: replace `05_review-paging` with
`05_paging` in the examples below. -->

Follow the default setup guidance: run the provided setup shell script.

```sh
05_review-paging/setup.sh --online
```

## Creating the Pages
<!-- Suggested update: Stage 05 now prepares both review and store pages by
default. Use `--source store` or `--source reviews` to run just one. Store
descriptions that fit remain whole; longer ones split within the model context,
preferably at paragraph or sentence boundaries. `review-template.txt` and
`store-template.txt` are editable. Stage 05 asks before switching a recorded
template and deleting that source's vectors. Compatible existing store vectors
are adopted automatically. -->

<!-- Suggested documentation: To customize the text surrounding each review
page, edit `05_review-paging/review-template.txt` and keep one `{content}`
placeholder. Stage 05 offers to use the edited template or keep the one already
recorded in the database. A second prompt shows how many review vectors a switch
will delete. Non-interactive runs keep the recorded template. The original file
matches existing vectors, so no rebuild is needed unless you change it. After a
template switch, run embedding and pooling as usual. Page bodies, segmentation,
and store-description embeddings are preserved. -->

```sh
05_review-paging/.venv/bin/python 05_review-paging/run.py --db "$DB" --workers 2
```

2 workers performed best on an M5 Ultra Mac Studio. Higher workers may perform
better on a weaker CPU with over 2 cores.

### Useful Arguments

|Argument | Purpose |
|---------|---------|
|`--workers <1-8>` | Controls the number of CPU threads used to page reviews. |
|`--target <512/1024/2048/4096/8192>` | (Default: 512) Controls the desired page size. |
|`--keep-unused-vectors` | Don't remove unused page vectors as part of a successful run. |
|`--seed <NUM>` | Use the specified seed for shuffling review snippets.

<!-- TODO: Remove everything after this point -->
--------------
> [!IMPORTANT]
> This README was written entirely by AI. It has not been human-edited for readability.

# Pack deterministic snippet pages

```sh
05_review-paging/.venv/bin/python 05_review-paging/run.py --db FILE --workers 2
05_review-paging/.venv/bin/python 05_review-paging/prune_vectors.py --db FILE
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
Run `./05_review-paging/setup.sh --online` to set up this stage.
For a new `.venv`, `uv` selects CPython 3.9.6 and downloads it if needed.
An existing `.venv` is reused. Omit `--online` for offline setup;
`--cache-dir` and `--wheel-dir` can point to prepared package caches.

`--db FILE` is required. `--work-dir DIRECTORY` is optional, regenerable and bound
to the dataset UUID. It never supplies an implicit processing destination.
The protected `datasets/__source` archive is a read-only upstream for the separate
`tools/refresh_source.py` command. Normal stages do not import it automatically.
Use `python3 tools/status.py --db FILE` to inspect committed progress.
