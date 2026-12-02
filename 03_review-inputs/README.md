
# User Review Preparation

This stage reviews and sanitizes the fetched Steam user reviews.

Steam user reviews can be off-topic a lot of the time. To the embedding model
this noise looks very similar to other noise which exists on other games. And
so this unrelated noise becomes a shared connection between these two games.
This affects the final map by causing seemingly unrelated games to be placed
near each other.

The goal of this step is to fix this issue by attempting to remove the most
problematic noise from the review set.

Expect this stage to take **less than one hour** at most.

## Setup

Follow the default setup guidance: run the provided setup shell script.

```sh
03_review-inputs/setup.sh --online
```

### Model Preparation

This stage does not need any preparation if the machine will be/has been
prepared for [Step 06](../06_embedding/README.md#setup).

If you are running this stage on a separate machine, you can download the
only required tokenizer for the model using this command:

```sh
04_review-segmentation/.venv/bin/python tools/prepare_model.py --db "$DB" \
  --model embedding
```

## Running the Preparation

```sh
03_review-inputs/.venv/bin/python 03_review-inputs/run.py --db "$DB"
```

### Useful Arguments

By default, this stage performs all its work automatically. No additional
arguments are necessary.

#### Miscellaneous Arguments

|Argument | Purpose |
|---------|---------|
|`--reports <all/quality/context>` | Generate reports about potentially problematic reviews (See [Additional Manual Investigation and Quarantining](#additional-manual-investigation-and-quarantining)) |
|`--reports` | Alias for `--reports all` |
|`--include-quarantined` | (Only used when generating reports) Include already quarantined reviews in the report output |
|`--quality-output <directory>` | (Optional, Only used when generating `quality` report) Place quality report output at the specified location. |
|`--quality-batch-size <size>` | (Default: 1000, Only used when generating `quality` report) Fetches this many rows from the database at one time to process. |

## Checks Performed

Currently, this stage performs the following checks and resolutions to the
input user reviews.

### Compression Check

Reviews at least 1024 characters long get compressed with zlib to see if they
can be compressed down to under 10% of their original length. 
Heavily-compressible reviews are marked for quarantine, and are not used.

The intent of this filter is to remove reviews which contain a short amount of
text which has been copy/pasted to fill up as much space as possible. The
length requirement is because compression of a small amount of data is not a
very reliable signal (and also because short reviews are usually not that
influential to the final embedding)

### Unicode and Non-Word Text Check

Scan the review text for non-word characters (emoji, braille images) and
compare the count of characters which could conceivably appear in a word in any
known language. Reviews which are over 75% non-word characters are marked for
quarantine. Reviews may be sanitized if they contain known text decorations
(such as stacked accents).

The intent of this filter is to remove reviews which paint a picture with
emoji, braille, or other things which an embedding model can't easily
understand (while also looking very similar to each other). This stage also
filters out binary data from reviews such as a PNG pasted into a review as
raw text.

### Token Density Check

The embedding model's tokenizer is used to compare the UTF-8 byte count of the
review to its token count. If the review token count is greater than 50% of the
review's byte count, it is marked for quarantine.

The intent of this filter is to remove unknown language the embedding model
almost certainly wasn't trained on from the embedding process, as well as to
remove reviews which contain a mix of actual text and non-review text (such as
tables of data, stack traces, and crash dumps)

## Additional Manual Investigation and Quarantining

An optional step you can take to further clean out the review dataset is to use
the argument `--report` when using the `run.py` script.

By default, this argument will produce reports for potentially problematic
reviews which have not yet been quarantined or sanitized.

`--report context` reports reviews which don't fit into the model's allotted
context size.

`--report quality` reports reviews which may contain excessive Unicode markup.

Reports are written in a `.work` directory next to the supplied database file.
For example, for a database named `working.db`, reports would be written to the
directory `.working.db.work/`

Each report generates a `.jsonl` file with the found potentially problematic
reviews. You should use the HTML viewer to review the found reviews and create
a separate `reviewed.jsonl` file to mark which reviews you want to quarantine.
Then, use `quarantine.py apply` to apply the quarantine of your selected
reviews.

To restore quarantined reviews, you can create a similar `.jsonl` file and use
`quarantine.py restore` to restore the listed reviews. To uncover reviews which
have been quarantined, you can use `run.py --report --include-quarantined` to
generate reports which include already-quarantined reviews.

<!-- README review
- Use 03_review-inputs/.venv/bin/python for prepare_model.py and include
  --model embedding with the --tokenizer-only flag, as shown in the root
  README. Stage 03 also needs a runtime matching the recorded policies.
- run.py and preflight.py register missing built-in policies automatically
  and preserve recorded identities. The appendix's statement that an
  unconfigured dataset remains unconfigured is stale for these entry points.
- Compression measures UTF-8 bytes with a 1,024-byte minimum. Token density
  also requires at least 1,024 UTF-8 bytes and measures content tokens in the
  effective review after sanitization. The non-word check requires at least
  40 non-whitespace graphemes, and drawing-dominated reviews have a separate
  rule. The implementation detects these text patterns without a PNG parser
  or a language/training-data check.
- Use --reports consistently. The quality audit writes its own directory
  with HTML and JSONL outputs, and context writes context-risks.jsonl (or
  context-risks-all.jsonl with --include-quarantined) in the work directory.
  The manual apply/restore examples should include --db, --panel and
  --reason, and the panel must identify exact versions by id and text_sha256.
-->

<!-- TODO: Remove everything after this point-->
<!--
---------------
> [!IMPORTANT]
> This README was written entirely by AI. It has not been human-edited for readability.

# Prepare approved review inputs

```sh
03_review-inputs/.venv/bin/python 03_review-inputs/run.py --db FILE
03_review-inputs/.venv/bin/python 03_review-inputs/preflight.py --db FILE
```

Preparation applies already-active compression → Unicode/sanitization → token-density
policies. It preserves raw text, exact-version checks, raw/effective span mappings,
quarantine decisions and restores. Unconfigured datasets remain unconfigured.
Token-density/context checks load the pinned tokenizer without model weights.

`activate_inputs.py --report REPORT`, `approve_compression.py --report REPORT`
and `activate_density.py` are explicit policy activation commands. `quarantine.py
apply|restore --panel JSONL --reason TEXT` applies reviewed exact-version decisions.
All require `--db FILE`. `compression_audit.py` and `audit_context.py` produce
operator reports; use their stage-specific options through `tools/process_dataset.py`.
Activations should use a completed reviewed report, rather than replaying old paths.

The current policies pin Python 3.9.6 / Unicode 13.0.0 / zlib 1.2.12 and the exact
regex/tokenizer implementations. A different runtime fails compatibility checks.
Do not resolve that by activating a different policy during an ordinary run.

## Setup and storage

Run from the repository root with this stage's own `.venv/bin/python`.
Run `./03_review-inputs/setup.sh --online` to set up this stage.
For a new `.venv`, `uv` selects CPython 3.9.6 and downloads it if needed.
An existing `.venv` is reused. Omit `--online` for offline setup;
`--cache-dir` and `--wheel-dir` can point to prepared package caches.
Setup prefers an installed Python 3.9.6 for compatibility with the recorded
zlib version. If the runtime check warns, create the environment with a matching
interpreter using `--python` before running the existing policies.

`--db FILE` is required. `--work-dir DIRECTORY` is optional, regenerable and bound
to the dataset UUID. It never supplies an implicit processing destination.
The protected `datasets/__source` archive is a read-only upstream for the separate
`tools/refresh_source.py` command. Normal stages do not import it automatically.
Use `python3 tools/status.py --db FILE` to inspect committed progress.
-->