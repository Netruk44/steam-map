
# Review Segmentation

This stage splits user reviews into multiple parts. This step makes use of a
local LLM to split the reviews at natural points within the review, keeping
related statements together as much as possible.

> [!IMPORTANT]
> This stage has only been tested on Apple Silicon using MLX models and MPS
> acceleration. 
>
> **CUDA support is not tested!**

## Setup

Follow the default setup guidance: run the provided setup shell script.

```sh
04_review-segmentation/setup.sh --online
```

## Running the Segmentation

Segmentation is broken into two sections, making use of two different models.
Only the first pass is required.

### First Pass - Qwen3.6-35B-A3B

```sh
04_review-segmentation/.venv/bin/python 04_review-segmentation/run.py --db "$DB" --workers 5 --batch-size 4
```
> *(Worker and batch count optimized for M5 Ultra Studio)*

The first pass is performed by a lightweight mixture-of-experts model (`moe`): 
`Qwen3.6-35B-A3B`. The quantized MLX model `mlx-community/Qwen3.6-35B-A3B-4bit`
is the exact variant which is used.

### Optional Second Pass - 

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

### Miscellaneous Arguments

|Argument | Purpose |
|---------|---------|
| `--checkpoint-dir <DIR>` | Override the location of the MoE model checkpoint. |
| `--retry-errors` | Retry reviews marked `failed` by a previous run. |
| `--work-dir <DIR>` | The working directory for processing. (Default: Next to the database in a hidden `.work` directory.) |
| `--retries <NUM>` | (Default: 2) The number of times to retry using the `moe` model when it provides a suspicious result. |

<!-- TODO: Remove everything after this point -->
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
