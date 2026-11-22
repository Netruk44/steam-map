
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
