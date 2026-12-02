
# Review Segmentation

This stage splits user reviews into multiple parts. This step makes use of a
local LLM to split the reviews at natural points within the review, keeping
related statements together as much as possible.

> [!IMPORTANT]
> This stage has only been tested on Apple Silicon using MLX models and MPS
> acceleration. 
>
> **CUDA support is not tested!**

Expect this stage to take approximately **2 weeks**.
- Processing time of this stage depends on the strength of the GPU used.
- This time estimate comes from a M5 Ultra Mac Studio 30 CPU Core/64 GPU Cores.
- You might expect a similar amount of time taken using an RTX 3090 (as an
  example only).

## Setup

Follow the default setup guidance: run the provided setup shell script.

```sh
04_review-segmentation/setup.sh --online
```

### Model Preparation

Use this to download the models before running:

```sh
04_review-segmentation/.venv/bin/python tools/prepare_model.py --db "$DB" \
  --model moe
```

You can also optionally download the `27b` model (see 
[Optional Second Pass - Qwen3.8-27B](#optional-second-pass---qwen38-27b) for
more details):
```sh
04_review-segmentation/.venv/bin/python tools/prepare_model.py --db "$DB" \
  --model 27b
```

## Running the Segmentation

Segmentation is broken into two sections, making use of two different models.
Only the first pass is required.

### First Pass - Qwen3.6-35B-A3B

```sh
04_review-segmentation/.venv/bin/python 04_review-segmentation/run.py --db "$DB" \
  --workers 5 --batch-size 4
```
> *(Worker and batch count optimized for M5 Ultra Studio)*

The first pass is performed by a lightweight mixture-of-experts model (`moe`): 
`Qwen3.6-35B-A3B`. The quantized MLX model `mlx-community/Qwen3.6-35B-A3B-4bit`
is the exact variant which is used.

### Optional Second Pass - Qwen3.8-27B

```sh
04_review-segmentation/.venv/bin/python 04_review-segmentation/resolve.py --db "$DB"
```

When the first pass produces a suspicious result (e.g. no breaks at all), it
flags the review for follow-up with a second, dense model (`27b`):
`Qwen3.8-27B`. The pipeline uses the quantized MLX model 
`mlx-community/Qwen3.8-27B-4bit`.

This stage is optional to run, reviews can be used without the resolution step.

In testing, the dense 27b model performed better at the segmentation task, but
was deemed too expensive to run on the entire dataset.

### Useful Arguments

|Argument | Purpose |
|---------|---------|
|`--workers <1-8>` | The number of threads to use while running the `moe` step. Each thread references the same model in memory. First-pass only. |
|`--batch-size <1/2/4/8/16>` | The number of reviews to process in each thread's batch. First-pass only. |
|`--memory-gib <size>` | (Default: `72`) MLX memory limit (in GiB). |

#### Miscellaneous Arguments

|Argument | Purpose |
|---------|---------|
| `--checkpoint-dir <DIR>` | Override the location of the MoE model checkpoint. |
| `--retry-errors` | Retry reviews marked `failed` by a previous run. |
| `--work-dir <DIR>` | The working directory for processing. (Default: Next to the database in a hidden `.work` directory.) |
| `--retries <NUM>` | (Default: 2) The number of times to retry using the `moe` model when it provides a suspicious result. |

#### Rarely-Used Arguments

|Argument | Purpose |
|---------|---------|
|`--save-traces` | **Warning: Large amounts of storage required!** Persist prompt tokens and decode traces to disk for debugging. |
|`--target-mode <global/length>` | (Default: `global`) Controls the method for evaluating results from segmenting model. `global` uses the pre-determined reference split rate across all reviews. `length` accounts for review token count. |
|`--relative-tolerance <NUM>` | (Default: 0.75) Tolerance for identifying suspicious segmenting results, allow a difference of `<n>` (* 100) percent from the expected split count. |
|`--absolute-tolerance <NUM>` | (Default: 2) Tolerance for identifying suspicious segmenting results, allow a difference of `n` splits from the expected amount. |
|`--execution <baseline/prefix/prefix-retry>` | (Default: `prefix`) Only used when `workers` and `batch-size` are 1 (mainly on the `27b` resolution pass). See the [Execution Settings](#execution-settings) section for more details. |

## Segmentation Checks

The results provided by the models are compared against expected values to
determine whether the results are approved are retried. Each review receives up
to `--retries` + 1 attempts with the `moe` model. If the results are still
outside of the expected range, the review is flagged for follow-up with the
`27b` model. 

Rejected results are **not** removed from the processing pipeline. They are
only marked for further (optional) revision and follow-up. If this is not done,
the results are used as-is.

On the first attempt with the `moe` model, a temperature setting of 0 is used.
On subsequent retries, a temperature of `0.7` is used, with a different seed
for each retry.

During initial development, benchmark segmentation split counts were gathered
using the larger models to determine an average expected count of splits. These
reference results are then used to compare the results from the `moe` model to
ensure that its results don't lie too far outside of the expected range.

The `--target-mode` argument can be used to control how the expected count is
calculated. With `--target-mode` set to `global`, then the expected count is 
21.6% of the review's candidate split locations. With a `length` target mode,
the target percentage is based off the review's length:

| Review length | Target % |
|----|-----|
|0-31 tokens| 8.6% |
|32-127 tokens| 29.1%|
|128-511 tokens| 27.5%|
|512+ tokens| 16.6%|

The tolerance of these checks can be modified with the `--relative-tolerance`
and `--absolute-tolerance` arguments. The script compares the number of splits
the model found with the number of splits from the reference data. If the count
is "close enough", then it is accepted without retrying.

"Close enough" uses whichever allowance is larger. For example, with default
arguments:
- `--absolute-tolerance 2` - Allow a difference of 2 splits
- `--relative-tolerance 0.75` - Allow a difference of 75% of the expected split count.

In other words:
- For an expected split count of `2`:
  - Allowed: `max(2, 0.75 * 2) = 2`
  - Counts between 0-4 are accepted.
- For an expected split count of `8`:
  - Allowed: `max(2, 0.75 * 8) = 6`
  - Counts between 2-14 are accepted.

## Execution Settings

The `--execution` argument controls what data gets cached and re-used between
embedding runs. When `workers` or `batch-size` is greater than 1, this option
is ignored, and `prefix-retry` is always used.

The `baseline` option caches nothing, and re-processes the complete prompt for
every review. 

In `prefix` mode, the shared prompt prefix is first cached and then re-used for
every review processed. Review-specific text is re-processed on every retry.

In `prefix-retry` mode, a review cache is created so that if a review needs to
be retried, it already exists in memory. Each retry generates its own answer.

`prefix` mode is the default to help speed up the `27b` resolution step. This
step is always performed serially. The retry cache is not used because this
step does not perform retries.

Testing was performed to ensure that the results are not affected by the cache.

<!-- README review
- The backend is MLX on Apple Silicon. There is no CUDA segmentation
  backend, so the RTX 3090 runtime comparison has no equivalent supported
  execution path. Keep the Apple Silicon duration tied to the tested workload.
- The serial --execution default is baseline for both passes. Prefix caching
  is an explicit option, while the first-pass worker/batch path uses the
  optimized decoder. These settings control segmentation, not embedding.
- --retries accepts 1 or 2. resolve.py is serial and requires the first
  pass's target mode and tolerances when those differ from the defaults.
  It considers unresolved or failed results. Zero splits may fall inside
  the target band. Paging uses accepted or unresolved results, while failed
  results without usable segmentation are excluded.
-->

<!-- TODO: Remove everything after this point -->
<!--
------------------
> [!IMPORTANT]
> This README was written entirely by AI. It has not been human-edited for readability.

# Segment review source text

```sh
04_review-segmentation/.venv/bin/python 04_review-segmentation/run.py --db FILE --workers 2 --batch-size 2
04_review-segmentation/.venv/bin/python 04_review-segmentation/resolve.py --db FILE
04_review-segmentation/.venv/bin/python 04_review-segmentation/apply_overrides.py --db FILE --help
```

The selected non-thinking MoE backend retains grammar constraints, target-band
retries, source offsets and shared-weight batching. Resolution is the optional
serial 27B opinion. Results are checked against the exact current source version
before commit; interrupted runs keep committed attempts.

The environment is Python 3.12.15 on Apple Silicon with MLX 0.32.4 / mlx-lm 0.32.2.
CUDA segmentation is not implemented. The locally copied standalone Python under
`.python/` is an ignored interpreter cache, not a moved virtual environment.
Pinned checkpoints are cached in `.model-cache/llm/`; an explicit
`--checkpoint-dir DIRECTORY` overrides their location without changing identity.
Prepare a missing checkpoint explicitly with `tools/prepare_model.py --db FILE
--model moe|27b --checkpoint-dir DIRECTORY` in this environment. All recorded
checkpoint files are checksum-verified before inference.

## Setup and storage

Run from the repository root with this stage's own `.venv/bin/python`.
Run `./04_review-segmentation/setup.sh --online` to set up this stage.
For a new `.venv`, `uv` selects CPython 3.12.15 and downloads it if needed.
An existing `.venv` is reused. Omit `--online` for offline setup;
`--cache-dir` and `--wheel-dir` can point to prepared package caches.

`--db FILE` is required. `--work-dir DIRECTORY` is optional, regenerable and bound
to the dataset UUID. It never supplies an implicit processing destination.
The protected `datasets/__source` archive is a read-only upstream for the separate
`tools/refresh_source.py` command. Normal stages do not import it automatically.
Use `python3 tools/status.py --db FILE` to inspect committed progress.
-->