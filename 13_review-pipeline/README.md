# Review dataset processing pipeline

This is the reusable full-dataset pipeline, separate from the bounded experiments. Each command processes the committed inputs currently available for its stage. Upstream steps can still be running, interrupted or incomplete. **No command launches the next stage.** Source capture reads the original database without modifying it; all new results live in a separate `pipeline.sqlite3` and map-export directory.

**Run the normal commands at any point.** Fetching, segmentation, packing and embedding need not be 100% complete before downstream work starts. For example, while embedding is running, pool the available pages and export the normal map:

```sh
DATASET_DIR=datasets/2026-mid-refresh/outputs/catalogue-v1
12_plotly-map/.venv-map/bin/python -u 13_review-pipeline/pool.py --run "$DATASET_DIR"
12_plotly-map/.venv-map/bin/python -u 13_review-pipeline/export_map.py \
  --run "$DATASET_DIR" --output "$DATASET_DIR/plotly" --seeds 0 1 2
```

Repeat these same commands as more vectors arrive. Games with partial review/page coverage are included automatically. Map placement and original-space neighbors require Steam app type `game` and exclude content descriptor IDs **3 or 4**, preserving the original embedding pipeline's explicit-content ban. Descriptors 1, 2 and 5 alone remain allowed. DLC, music/soundtracks, demos, tools and other types stay stored but are excluded from the projected bank. Apps without type metadata become eligible after a normal source refresh confirms them as games. See [incremental available-data processing](../docs/2026/58_available-data-pipeline.md).

**Growing source databases are supported.** Re-run the source-import command against the same working dataset after merging newly fetched Steam data. Unchanged reviews keep their attempts and segmentations; only added/edited reviews need segmentation. Models, templates, tokenizer and packing settings stay pinned, while source membership and text versions may change.

### Refresh after merging more Steam reviews

The fetched source and the processing catalogue are **two separate databases**:

```text
datasets/__source/source.db
  → your existing merge into datasets/2026-mid-refresh/source.db
  → sync.py imports into datasets/2026-mid-refresh/outputs/catalogue-v1/pipeline.sqlite3
  → review_inputs.py applies approved quarantine/sanitization policies
  → segment.py processes the catalogue's pending reviews
```

Merging into `datasets/2026-mid-refresh/source.db` does not update `pipeline.sqlite3`. **`segment.py --run ...` alone resumes the existing catalogue; it does not rescan the source.** A "no pending segmentation" message refers only to reviews already imported into that catalogue.

After each merge, run these commands from the repository root:

```sh
SOURCE_DB=datasets/2026-mid-refresh
DATASET_DIR=datasets/2026-mid-refresh/outputs/catalogue-v1

# Refresh the existing catalogue without loading a model:
06_review-segmentation/.venv-llm/bin/python -u 13_review-pipeline/sync.py \
  --db "$SOURCE_DB" --run "$DATASET_DIR"

# Confirm added/edited reviews and pending_segmentation_reviews:
06_review-segmentation/.venv-llm/bin/python 13_review-pipeline/status.py --run "$DATASET_DIR"

# Apply approved compression, Unicode/sanitization and token-density policies:
02_embeddingdataset/.venv/bin/python -u 13_review-pipeline/review_inputs.py --run "$DATASET_DIR"

# Process only reviews that need segmentation:
06_review-segmentation/.venv-llm/bin/python -u 13_review-pipeline/segment.py \
  --run "$DATASET_DIR" --workers 5 --batch-size 4
```

Alternatively, combine source refresh and segmentation in one command:

```sh
DATASET_DIR=datasets/2026-mid-refresh/outputs/catalogue-v1
06_review-segmentation/.venv-llm/bin/python -u 13_review-pipeline/segment.py \
  --db datasets/2026-mid-refresh --run "$DATASET_DIR" --workers 5 --batch-size 4
```

The combined command creates the working dataset if necessary, refreshes it from `datasets/2026-mid-refresh/source.db`, then segments pending reviews. It does not run input-quality preparation; use the separate sync/preparation/segmentation commands above when applying exclusions before generation. Reuse the **same** catalogue directory; do not delete it or make a new snapshot. `sync.py --run "$DATASET_DIR"` can also omit `--db` to reuse the last imported source path. Neither command merges `datasets/__source/` into the mid-refresh source for you.

Source refresh retains unchanged review attempts, selections, quarantines and cached page vectors. Added/edited reviews invalidate their game's packed pages and pooled profile, because its source membership changed. Existing map exports remain on disk until you rerun the normal export. Run `review_inputs.py` (or `preflight.py` if reports are also needed) after importing new data to update approved quarantine and sanitization decisions. Packing and embedding never run these classifiers or require every input to have a check record. If preparation is skipped, available segmented reviews are packed using current recorded decisions and raw text where no matching sanitization exists. After segmentation (and optional resolution), repeat the same packing, embedding, pooling and export commands below; they find pending work and reuse matching cached vectors. An embedding stage marked complete before the merge only describes the previous imported source version. Existing datasets created by the first pipeline version upgrade automatically, preserving completed work.

Source import captures a consistent view of the fetched source database. You can import another refresh and run downstream stages against already committed data while other stages work. Each invocation drains the work it discovers; rerun the same commands to pick up later arrivals or inputs that changed during processing. Completed attempts for unchanged reviews are reused. SQLite serializes the brief per-item/per-game writes while inference and projection run outside those write transactions.

The defaults implement the agreed policy:

- Non-thinking Qwen3.6-35B-A3B at **temperature zero**.
- Global expected split rate **0.21624278503060573**, fitted from the separate 416-review 27B calibration set.
- Retry only when cut-count error exceeds `max(2, 0.75 × expected cuts)`; use **two T=0.7 retries, seeds 0 and 1**, even after first agreement.
- Choose the actual partition closest to the target, including the original. Replace it only if the candidate reaches the expected range; otherwise retain the original and flag it **unresolved**. Equal-distance ties retain the original.
- Optional independent **27B greedy pass** over currently unresolved/failed reviews; paging can run before this pass finishes.
- Deterministic per-game **shuffle seed 0**, followed by **512-token snippet pages**, the tested soft-budget packer and fixed review-only embedding template.
- Qwen3-Embedding-4B; unit page vectors pooled by their source-token mass into unit game vectors.
- UMAP maps exported in the existing Plotly `{xs, ys, appids}` format, with the existing application bundled alongside them.

The target is an expected range, not a semantic quality guarantee. A whole review has **zero cuts and one section**. Packing uses currently accepted/unresolved source-preserving partitions. Reviews without a valid segmentation remain stored and become eligible on a later pass; they do not block other reviews or games. Reviews with no allowed candidate boundaries have only one possible partition and bypass model inference, recorded explicitly.

## Existing environments and cached models

Run commands from the **repository root**. No new venv, dependency installation or model download is performed by these scripts.

| Work | Existing Python |
| --- | --- |
| Source import/sync, status, segmentation, 27B resolution, overrides/forks | `06_review-segmentation/.venv-llm/bin/python` |
| Tokenization, packing, page embedding | `02_embeddingdataset/.venv/bin/python` |
| Pooling, cosine-neighbor inspection, UMAP/Plotly export, tests | `12_plotly-map/.venv-map/bin/python` |

The tested local segmentation backend is **MLX Metal on Apple Silicon**, using the cached pinned 4-bit checkpoints. On another Mac, pass `--checkpoint-dir /path/to/local/checkpoint` on `segment.py` and/or `resolve.py`; all pinned files are verified. This pipeline does not supply a CUDA MoE segmentation backend. Embedding supports explicit `--device mps`, `cuda` or `cpu`, with MPS as the local default. There is no automatic CPU offload/fallback. CPU and GPU share this machine's 96 GB memory; the default inference cap is 72 GiB.

The Qwen3-Embedding-4B revision must already be in the Hugging Face cache used by the embedding environment. The scripts force offline Hub access and record/check the tested tokenizer/model contract. The pinned templates, examples, calibration, engine, packer and embedding wrapper are copied into each snapshot's `assets/`; later changes in the experiment directories do not affect an existing dataset. See [configuration provenance](config/README.md).

## 1. Capture a source dataset

Choose a new directory for a new working dataset, or reuse the same directory to refresh an existing one. With no sampling flags, import **all nonblank stored reviews**, across all games. This means the stored database population, not every review available from Steam. No language, recommendation, length or review-count filter is applied. Blank/null texts are counted separately. `--db` accepts a database file or a directory containing `source.db`.

```sh
DATASET_DIR=13_review-pipeline/outputs/catalogue-v1

06_review-segmentation/.venv-llm/bin/python -u 13_review-pipeline/snapshot.py \
  --db datasets/qwen3-4b/embedded.db --output "$DATASET_DIR"
```

The source needs `appreviews(appid, recommendationid, review)`. Optional `gamelist`, `appdetails`, review-summary and tag tables supply names and Plotly metadata. Import streams review rows under one read-only SQLite transaction and commits metadata, source changes and dependency invalidations atomically per game. All original review characters, IDs and distinct source occurrences are retained, including identical texts under different IDs. Text hashes, source-import history and a digest of each completed working source version are recorded.

Refresh independently from model processing with either command:

```sh
06_review-segmentation/.venv-llm/bin/python -u 13_review-pipeline/snapshot.py \
  --db datasets/2026-mid-refresh --output "$DATASET_DIR"

# Equivalent for an existing dataset; --db may be omitted to reuse its last source:
06_review-segmentation/.venv-llm/bin/python -u 13_review-pipeline/sync.py --run "$DATASET_DIR"
```

Import always checks row content rather than assuming an unchanged filename means unchanged data. Source scans may take time on a large database, but do not invoke models. If a different source file replaces the mid-refresh copy, pass its path with `--db`; an identical review body still reuses its work.

| Incoming change | Result |
| --- | --- |
| New review ID | Add it; segment only that review; repack its game |
| Edited review text | Archive old text, attempts and selection; reset that review; repack its game |
| Unchanged review text | Keep its completed attempts, selection and second-pass decision |
| Updated store details/name/tags/summary | Refresh map metadata; keep review vectors and coordinates if profiles are unchanged |
| Review ID absent from incoming copy | Retain it; an incomplete copy is not a deletion list |
| Existing review explicitly changed to blank/null | Archive/deactivate it and repack its game |

`review_history` retains edited/deactivated versions; `source_imports` records imports and their completed source digests. The first captured source record is also preserved as `original_snapshot`. Imports do not prune absent IDs. A deliberate corpus replacement/removal policy should use a new working dataset rather than assuming missing incoming rows mean deletion.

For a bounded smoke test, use a **different** directory and explicitly limit membership:

```sh
06_review-segmentation/.venv-llm/bin/python 13_review-pipeline/snapshot.py \
  --db datasets/qwen3-4b/embedded.db --output 13_review-pipeline/outputs/my-smoke \
  --appids 620 620980 1472660 666140 --reviews-per-game 2
```

That limit selects ID-ordered prefixes for testing, not uniform research samples. Zero/default means all reviews. Explicit app/limit scope stays fixed for a working dataset; omitted flags on refresh reuse it. In a limited dataset, previously imported IDs remain retained even if they leave a later prefix. Use an unrestricted dataset for catalogue processing. An interrupted initial import or later sync resumes by rescanning into the same directory, keeping committed games. Downstream commands can process already committed games/reviews even while the import is running or interrupted. Rerun them as more source data arrives.

Before a long model run, optional preflight applies already-approved input policies, then reports Unicode input-quality candidates and tokenizer context risks:

```sh
02_embeddingdataset/.venv/bin/python -u 13_review-pipeline/preflight.py --run "$DATASET_DIR"
```

The default `--checks all` runs both reports without loading model weights. Unconfigured datasets remain report-only; explicitly activated policies apply their standing quarantines before reporting. Raw reviews are retained. `context-risks.jsonl` retains the original context-risk format. A whole review above 8,192 tokens may fit after segmentation. A source with no allowed boundaries that exceeds context, or zero content-token mass, requires an explicit source/context policy decision; neither the tested packer nor the manual override tool invents technical breaks outside the candidate policy. The tokenizer context scan restarts if interrupted; `--checks context` runs that report after approved input checks.

### Unicode input-quality candidates (report only)

Run just the cheap quality checks, including while embeddings are being generated:

```sh
02_embeddingdataset/.venv/bin/python -u 13_review-pipeline/preflight.py \
  --run "$DATASET_DIR" --checks quality
```

The quality report uses the existing embedding environment's `regex` package for Unicode grapheme clusters; the report itself does not load a tokenizer or model. Before reporting, any active token-density policy loads the tokenizer without weights and checks pending long sources. The quality report checks excessive stacked combining marks, drawing-dominated text (Braille/box/block characters), and reviews with **more than 75% non-word visible graphemes** (at least 40 visible graphemes). Unicode letters/numbers and ordinary attached accents count as word-associated; emoji flags/keycaps remain non-word. Normalization to NFC is for measurement only. The report introduces no new exclusions; only explicitly activated policies apply standing quarantines.

The default report is `$DATASET_DIR/input-quality-audit/index.html`, with grouped counts, representative extremes and threshold-adjacent sources, and paginated full raw-text evidence. `candidates.jsonl` records exact raw-text hashes, source IDs, reasons, measurements, and policy identity; `summary.json` records scope, scan status and thresholds. The report itself is read-only and candidates can later be selected for the existing explicit quarantine command. Before generating reports, preflight applies any already-approved policies and invalidates pages/profiles when those decisions change their inputs.

Results are cached in a separate `$DATASET_DIR/input-quality-cache/` SQLite database by exact text hash and policy/implementation/runtime identity. Unchanged text reuses its check across reviews and reruns; new/edited text is evaluated, and a changed policy uses a separate cache. Every invocation rebuilds the candidate report from currently committed source versions. The scan reads bounded batches and releases source reads between batches so it does not hold a long-lived WAL snapshot over embedding or imports. No dataset-level completed flag skips new reviews. `--quality-batch-size` defaults to 1000; `--quality-output` selects another dedicated report directory.

An interruption retains committed cache work and writes `candidates.partial.jsonl`, terminal progress, and a partial evidence report. Rerun the same command to reuse completed checks. As with other incremental steps, rerun after concurrent imports/edits; candidate hashes are revalidated by quarantine before application. Quality progress JSON uses the shared 60-second throttle and always records terminal status on completion/error/Ctrl-C.

The same scan also writes **sanitized embedding-input drafts**, independently of the whole-review quality ratio. A source with a raw consecutive mark run of at least eight is checked for removable marks in the standard combining-diacritic blocks U+0300–036F, U+1AB0–1AFF, U+1DC0–1DFF and U+FE20–FE2F. Once a removable long stack identifies an affected review, sanitizer v2 also cleans shorter runs carrying the same U+0334–U+0338 overlay-stroke signature. This removes residual decoration such as `Ophelì̷̧̺̆̇a` without globally stripping accents. Other codepoints, ordinary accents in unrelated runs, script-specific marks outside the target blocks, variation selectors, emoji and original whitespace remain verbatim. This is a provisional conservative rule, not global accent stripping.

`sanitized-reviews.jsonl` contains raw text/hash, sanitized text/hash, exact removed source spans, retained raw-to-sanitized offset mappings, and before/after quality metrics. `sanitization/index.html` shows original and derived text. Empty results are explicitly marked and must not be embedded. Partial draft manifests are retained on interruption. Sanitizer policy/runtime identity participates in the cache key; mixed prose with localized heavy marks can receive a draft even when no whole-review quality rule flags it.

**Generating drafts alone does not change production inputs.** The mid-refresh catalogue's reviewed policy is now explicitly approved and activated: normal packing consumes versioned sanitized text, and embedding consumes the resulting page bodies. Raw reviews and segmentation offsets remain unchanged. Policy provenance is recorded separately from the fixed encoder/page recipe; clean token counts control page budgets and pooling weights. See the approved-policy instructions below.

The default scope excludes already quarantined review versions. Add `--include-quarantined` for all stored sources, producing a separate `input-quality-audit-all/` report. The quality audit and existing context-risk report remain separate, so the previous context quarantine panel is not silently broadened. See the [rule proposal](../docs/2026/64_unicode-input-quality-preflight-proposal.md) for scope and limitations, and the [first catalogue audit](../docs/2026/65_unicode-input-quality-catalogue-audit.md) for candidate counts and representative issues. The [v2 audit and sanitized drafts](../docs/2026/66_unicode-threshold-and-sanitization-drafts.md) record the >75% refinement and source-preserving derived-text experiment.

### Report-only compression audit

To screen the whole current primary review population for extreme compression ratios:

```sh
02_embeddingdataset/.venv/bin/python -u 13_review-pipeline/compression_audit.py \
  --run "$DATASET_DIR"
```

This writes `$DATASET_DIR/compression-audit-v1/index.html`, full candidate JSONL, upper-threshold examples (including unflagged comparison text), length distributions, threshold counts and a separate measurement cache. Defaults are at least **1,024 UTF-8 bytes**, `zlib` level 1, and compressed/original ratio **below 10%**. Upper-ratio flags are disabled by default; explicit `--high` enables report-only exploration and can never enable an upper-ratio quarantine. `--minimum-bytes`, `--low`, `--high`, `--output` and `--batch-size` configure another report. Upper threshold comparisons at 65/70/75/80/85/90/95% are measured in the same pass. Audit output alone is report-only. The explicitly approved lower-tail production rule below is enabled separately; upper-ratio diagnostics are never production exclusion decisions.

The production database is read-only; no input policy, quarantine, packing, vectors or maps change. Reads end between bounded batches so live embedding/imports can continue. Exact source hashes and compressor/runtime identity bind cached measurements; reruns scan current sources and reuse unchanged bodies. Interruptions retain the measurement cache and partial evidence, and always write terminal progress. `tqdm(smoothing=0)` and the shared 60-second JSON throttle apply. Use the existing embedding environment; no model weights are loaded. See the [bounded pilot](../docs/2026/70_fast-compression-input-screening-pilot.md) and [whole-catalogue findings](../docs/2026/71_whole-catalogue-compression-audit.md). The full scan found legitimate reviews above both 70% and 75%; compression flags are not automatic exclusion decisions.

### Approved highly-compressible-review quarantine

The mid-refresh catalogue has an additional approved rule: **quarantine the whole exact raw review version when it is at least 1,024 UTF-8 bytes and `zlib` level-1 output is strictly less than 10% of that size**. This includes reviews with useful words plus excessive repetition or whitespace. There is **no upper zlib-ratio exclusion**. The separate token-density policy below addresses the PNG-like DDLC source, Bloons' object-like source and Pixel Composer's encoded text.

`preflight.py` and the explicit `review_inputs.py` preparation command apply this policy before the Unicode/sanitization and token-density policies. Reruns check new/edited long versions and reuse prior exact-version decisions. Short reviews need no compression-check row. Packing and embedding consume recorded decisions and do not classify or exclude a source merely because its check is pending. New quarantines invalidate affected games' pages/profiles. To apply approved checks without generating the full preflight reports, run:

```sh
02_embeddingdataset/.venv/bin/python -u 13_review-pipeline/review_inputs.py --run "$DATASET_DIR"
```

For another reviewed dataset, one-time approval/application uses:

```sh
02_embeddingdataset/.venv/bin/python -u 13_review-pipeline/approve_compression.py \
  --run "$DATASET_DIR" --report "$DATASET_DIR/compression-audit-v1"
```

The mid-refresh approval is already applied. Routine refreshes do not need another approval or full audit. Activation selects **only** the audit's `very_compressible` candidates, validates raw IDs/hashes and the approved rule, preserves evidence and reuses exact audited measurements. It leaves the Unicode policy and derived sanitizer records unchanged. Schema 6 adds `review_compression_checks`; `compression_policy` is recorded independently, including compressor/runtime/implementation identity. `status.py` exposes `compression_inputs` and the most recent check counts.

Quarantine retains raw sources, attempts/history, sanitizer provenance and cached vectors. Rerun normal packing, embedding, pooling and map export to rebuild affected game inputs; packing's normal cleanup can then remove obsolete vectors. `quarantine.py restore` records an explicit allow override for the exact source hash and approved policies, so a later check does not immediately reverse that restoration. Edited text is checked afresh. Forks retain this policy, check registry and overrides. See the [applied decision and validation](../docs/2026/72_approved-compressibility-quarantine.md).

### Approved token-density quarantine

The approved rule quarantines a **whole review version** when its effective text (after existing sanitization) is **at least 1,024 UTF-8 bytes** and the frozen embedding tokenizer produces **strictly more than 0.5 content tokens per UTF-8 byte**. Exactly 0.5 is retained. Counts exclude headings and special tokens and use no truncation or padding. This includes numeric tables, dumps and mixed prose/art when the complete effective review exceeds the threshold; no span extraction is attempted.

`preflight.py` and `review_inputs.py` apply already-active policies: approved lower-compression checks, Unicode/sanitization checks, then token-density checks. Tokenizer assets are loaded without embedding weights. Short sources need no token-density check; unchanged exact raw/effective hashes reuse decisions. Packing and embedding do not run these checks or wait for check records. Reruns consume available data normally, without a preview mode or another approval.

For an explicitly approved dataset, enable the rule once:

```sh
02_embeddingdataset/.venv/bin/python -u 13_review-pipeline/token_density_inputs.py \
  --run "$DATASET_DIR" --activate
```

Routine refreshes run `review_inputs.py`, or `preflight.py` when reports are wanted, after importing new data. Schema 7 stores `review_token_density_checks`; `token_density_policy` pins thresholds, tokenizer revision/hash, sanitizer policy and rule implementation. Policy mismatches fail in the preparation step with migration guidance. `status.py` exposes the active policy and latest counts. Checks tokenize before acquiring SQLite's writer lock and commit at most 100 reviews per transaction. Progress uses `tqdm(smoothing=0)`, throttled JSON updates and forced terminal writes.

Only affected games' current pages/profiles are invalidated during initial activation. Raw text, segmentation attempts, sanitizer provenance, cached vectors and existing map exports are retained. Normal packing rebuilds affected games; its normal cleanup can remove obsolete vectors. Explicit `quarantine.py restore` overrides all active input policies for that exact source version, including token density. Edited text is checked afresh. Forks preserve the policy, checks and overrides. See [tokenizer and Chinese diagnostics](../docs/2026/73_token-density-and-chinese-tokenizer-diagnosis.md) and [the approved application](../docs/2026/74_approved-token-density-quarantine.md).

### Approved production input policy

The mid-refresh catalogue now has an active policy for **drawing-dominated reviews and reviews above 75% non-word visible graphemes**. It quarantined **25,622 additional exact review versions**, bringing the total to **25,694** including earlier decisions. Mark-only candidates remain eligible for sanitization. There are **314 retained sanitized versions**, including one empty result omitted from packing. Raw text, original segmentations, decision evidence and cached vectors are retained.

After input preparation, **rerun the normal `pack.py` and then `embed.py` commands below.** Packing uses recorded quarantines and exact-version sanitized text, projects existing source boundaries into that text, omits empty sections/reviews, and records original and derived offsets/hashes. Only affected games are repacked; embedding consumes packed pages and reuses identical rendered-input vectors. Neither command runs classifiers or creates sanitization decisions. Use the documented embedding environment for preparation so the approved policy/runtime identity matches.

No segmentation pass is required just to remove marks or quarantine these sources. New reviews still need the usual segmentation stage before packing. After a source import, this command applies the standing policies **before segmentation**, avoiding generation for newly quarantined reviews:

```sh
02_embeddingdataset/.venv/bin/python -u 13_review-pipeline/review_inputs.py --run "$DATASET_DIR"
```

Use `preflight.py` instead when you also want the context/quality reports. Preparation is an explicit step; packing/embedding can still run with currently available decisions if it is skipped or incomplete. Later quarantine or sanitization changes invalidate the affected pages/profiles for the next normal packing run; retained reviews with unchanged effective text need no repacking just because their check completed. Then use normal pooling and map export to refresh the map from available vectors. Existing exports are not rewritten by quarantine/sanitization alone.

For a different dataset, approval is an explicit one-time action against its completed reviewed audit:

```sh
02_embeddingdataset/.venv/bin/python -u 13_review-pipeline/activate_inputs.py \
  --run "$DATASET_DIR" --report "$DATASET_DIR/input-quality-audit-v2"
```

The mid-refresh activation is already applied; routine refreshes do not need it again. Schema 5 adds policy, checked-version, transformation and explicit-allow records. See the [approval record and validation](../docs/2026/67_approved-input-policy-and-sanitized-packing.md).

### Explicit quarantine of reviewed inputs

Quarantine excludes an explicitly selected **review ID and exact text hash** from primary segmentation, packing, embedding and profiles. It retains the original source row, raw text, existing attempts and diagnostics. It is not a general Unicode or length filter. Status distinguishes `stored_reviews`, `primary_reviews` and `quarantined_reviews`; pending work and outcome counts refer to primary reviews.

The mid-refresh context-risk panel has been quarantined as agreed: **55 of 5,731,983 stored reviews**, leaving **5,731,928 primary reviews**. All 52 affected games retain other reviews. The [source audit](../datasets/2026-mid-refresh/outputs/catalogue-v1/context-risk-audit/index.html) includes raw text and candidate-boundary diagnostics: 30 reviews cannot fit the 8,192-token embedding limit even with every allowed boundary selected, including the 15 with no candidates. The other 25 are also Unicode-heavy inputs included in this explicit decision. This was a tokenizer-only audit; no model generation was started.

For another reviewed panel, use the preflight JSONL or a JSONL file containing `id` and `text_sha256`:

```sh
06_review-segmentation/.venv-llm/bin/python 13_review-pipeline/quarantine.py apply \
  --run "$DATASET_DIR" --panel "$DATASET_DIR/context-risks.jsonl" \
  --reason "Reviewed context-risk exclusions"
```

The entire panel is validated before applying it; stale text hashes are rejected. Exclusions/restorations and affected-game invalidation then commit in bounded 100-review transactions, with hash rechecks inside each transaction. Interrupted runs retain completed batches; rerun the same panel to finish. The expensive catalogue-wide count refresh runs after commit, outside the SQLite writer lock. The original panel, full raw texts, diagnostics, decision manifest and result are retained under `quarantine/<batch-hash>/`. Reapplying the same panel is idempotent. Only affected games lose their current pages/profiles and need rebuilding; cached page vectors remain available. Existing map exports are refreshed by the normal export stage.

An unchanged source refresh retains exclusions. If Steam review text changes, the new body is eligible automatically because its hash differs. Without an active input policy, new reviews are also eligible and are not automatically quarantined. With the approved policy above, new/edited bodies are checked on the next input-policy/packing/embedding invocation. Forks inherit exclusions, policy and transformation records. To reverse an exclusion, use `quarantine.py restore` with the same ID/hash panel and an explicit `--reason`; retained segmentation and vector work can then be reused. Under an active policy, restoration records an allow override for that exact source hash and policy, so the next check sanitizes it if needed without immediately re-quarantining it. An edited body is checked afresh.

Default preflight scans primary reviews. `preflight.py --include-quarantined` audits all retained sources into a separate `context-risks-all.jsonl`. Applied decisions keep their own copy of the original report even if a later preflight refreshes `context-risks.jsonl`. To inspect candidate/token/Unicode diagnostics for a bounded panel without loading weights:

```sh
02_embeddingdataset/.venv/bin/python 13_review-pipeline/audit_context_risks.py \
  --run "$DATASET_DIR" --panel /path/to/preserved/input.jsonl
```

After applying a quarantine, resume the normal segmentation command below. Removing this known panel does not require repeating the full tokenizer scan.

## 2. Segment reviews

If reviews have been merged into the source since the last import, first run the [catalogue refresh commands above](#refresh-after-merging-more-steam-reviews), or add `--db datasets/2026-mid-refresh` to the command below. Omitting `--db` processes only the reviews already in `pipeline.sqlite3`.

Resume with the tested **five shared-weight workers × batch size four**:

```sh
06_review-segmentation/.venv-llm/bin/python -u 13_review-pipeline/segment.py \
  --run "$DATASET_DIR" --workers 5 --batch-size 4
```

The worker threads share one evaluated model and keep private tokenizers, streams, grammar/PRNG state and bounded caches. A 128-review window is ordered by actual prompt length and fed to available workers. One main-thread SQLite writer commits each returned attempt before dispatching the worker’s next retry batch. Ctrl-C stops dispatch, drains current GPU calls and saves their returned attempts; missing retries remain resumable. Worker/batch counts can change on resume without resetting saved attempts or selections or changing the frozen semantic recipe. Execution history and new attempts record the actual counts and implementation hashes. See [production worker integration and validation](../docs/2026/53_production-segmentation-workers.md).

Supported counts: `--workers 1` through `8`, and `--batch-size 1/2/4/8/16`. Defaults remain 1×1 for backward compatibility; either count above one selects the optimized constrained batch decoder with prefix/retry caches. `--execution` controls only the serial 1×1 path. The optional 27B resolver remains serial. Changing batch size can produce the minor partition differences accepted in the experiments; completed reviews are retained.

Rerun the same command to resume. Each returned successful attempt is committed before the worker’s next GPU call, so an interruption between retries reuses completed greedy/retry output. There is no aggregate results file rewritten per review. A failed greedy generation is logged and retained as failed; other reviews can continue through downstream stages. A failed retry preserves the valid greedy partition as unresolved, with its error recorded. Runtime/device errors stop the stage. Use `--retry-errors` to retry failed reviews after addressing their cause. The command exits unsuccessfully if failed reviews remain.

A Metal command-buffer execution error stops the worker process and leaves affected unfinished reviews pending, retaining saved attempts for a fresh-process resume. It records affected source/attempt IDs in `segmentation-device-errors.jsonl`; a discarded GPU command does not create a failed or unresolved review selection. Old failure records from before this handling change remain intact and require `--retry-errors` on resume. See the [firmware-lockup investigation](../docs/2026/54_metal-gpu-recovery-investigation.md).

For serial execution with prompt-cache reuse, omit the worker/batch arguments and add `--execution prefix-retry`:

```sh
06_review-segmentation/.venv-llm/bin/python -u 13_review-pipeline/segment.py \
  --run "$DATASET_DIR" --execution prefix-retry
```

This reuses 512 tokens of the exact common prompt prefix and keeps one prepared review prompt for immediate temperature retries. Every decode branches from an independent snapshot of both attention and recurrent cache state. The prefix ends on the original 256-token prefill boundary; generated tokens never enter a reusable snapshot. A mismatching prefix falls back to processing the full prompt. Retained state is bounded to one shared prefix and one review prompt.

The original decoder is still available as `--execution baseline` (the default); `prefix` reuses only the shared prefix. These execution modes can change on resume without resetting attempts or changing the frozen model, prompts, temperatures, seeds or retry-selection policy. Optimized attempts record their execution mode and implementation hash; execution changes are separately recorded in `segmentation_execution_history` and exposed by `status.py`. The original sampler identity stays pinned. The measured comparisons cover the local MoE first pass; the optional 27B pass retains its baseline default.

Two matched trials on 64 uniformly selected completed reviews measured **3.90 reviews/s baseline, 6.78 prefix-only, and 7.14 prefix plus retry-cache**. Another 24 separately tagged long/retry diagnostics were included in the same runs. All raw outputs and selected partitions matched the baseline. These are bounded measurements from the completed source population, not a guarantee for the remaining catalogue. See [measurements and reproduction](../docs/2026/44_segmentation-prompt-cache-throughput.md).

Further [batching experiments](../docs/2026/45_segmentation-batch-throughput.md) compare sizes 2/4/8, length grouping and deferred retries using `benchmark_batches.py`. The user accepted the minor partition differences for the runtime improvement; the tested static batch decoder now also powers the production worker path above. `summarize_batches.py` produces standalone HTML source evidence, without annotation forms. The benchmark never writes production attempts or selections. The consolidated [optimization report](../docs/2026/46_segmentation-optimization-report.md) records this acceptance, measured gains and prioritized next investigations. `audit_batch_slots.py` reconstructs decoder fill from saved trials without GPU access.

The [continuous-batching and prefill follow-up](../docs/2026/47_continuous-batching-and-prefill-findings.md) compares a retained-state retry queue, continuous refill, concurrency 16, larger prefill chunks and asynchronous dispatch on a larger matched panel. Equally tuned static batches match continuous throughput; the worker experiment below builds on that tuned static batch-8 path. `benchmark_continuous.py` reproduces those comparisons; `profile_segmentation.py` and `analyze_metal_trace.py` support a bounded Instruments workload and trace analysis. These remain benchmark tools and do not automatically replace the production segmentation worker.

The subsequent [shared-weight worker experiment](../docs/2026/48_shared-weight-worker-experiment.md) compares one and two submitting threads, including equal-total-width and equal-per-worker-width controls. Two workers with batch size eight improved matched throughput by 16.2%, with unchanged observed outputs in that panel; the later tuning study below extends this comparison. `benchmark_workers.py` uses one evaluated model with private tokenizers, streams and generation caches; `summarize_workers.py` exports throughput/memory comparisons and source evidence. `check_worker_cache.py` repeats traversals with persistent worker state. All three tools leave production attempts and selections read-only; they do not resume the catalogue runner.

The [matched multi-worker Metal traces](../docs/2026/49_multi-worker-metal-trace.md) compare named submitting threads and all-device encoder coverage. `profile_workers.py` launches the small persistent-worker workload; `compare_worker_traces.py` separates identified target, unattributed and other GPU intervals, and `render_worker_traces.py` produces a standalone comparison. These captures do not measure shader occupancy or establish an optimal worker count.

The [worker/batch tuning study](../docs/2026/50_worker-and-batch-tuning.md) screens a joint grid, validates disjoint completed-review sources, and confirms finalists against the full primary catalogue. **Five shared-weight workers × batch size four** are supported by the production command above; throughput plateaus around five to seven workers. `benchmark_worker_grid.py`, `prepare_catalogue_worker_panel.py` and `check_worker_grid_cache.py` reproduce the benchmarks and pending-review sampling. `render_worker_grid.py` and `audit_worker_grid.py` export charts, source evidence and independent replay. These benchmark tools keep production results read-only; `segment.py` now supplies the bounded production queue and durable writer separately.

The [five-worker, batch-four enhanced Metal capture](../docs/2026/51_five-worker-metal-counters.md) retains named threads, CPU/kernel backtraces, shader metadata and submission ownership. `analyze_counter_capture.py` recovers missing owners through validated submission-ID joins. GPU occupancy/bandwidth/limiter options were enabled but returned no samples; the report distinguishes available scheduling evidence from those missing measurements. Production remains paused.

The [decoding/readback ablation](../docs/2026/52_constrained-decoding-throughput-ablation.md) uses `benchmark_decode_ablation.py` to compare constrained decoding, unconstrained EOS decoding and fixed-length device-token controls. `analyze_decode_ablation.py` checks matched inputs and reports physical token work separately from completed-review throughput. The experiment does not change production decoding or resume the catalogue runner.

Optional settings, frozen on first use: `--target-mode length`, `--relative-tolerance`, `--absolute-tolerance`, `--retries 1`, `--memory-gib`, and `--save-traces`. The default compact provenance saves source offsets, raw boundary JSON, prompt hashes, seeds, timings and token counts. Full prompt/token traces are large on millions of reviews; `--save-traces` opts into them. The length variant uses the frozen embedding tokenizer and calibration bins, rather than substituting segmentation-token counts.

## 3. Inspect or resolve unresolved reviews (optional)

```sh
06_review-segmentation/.venv-llm/bin/python 13_review-pipeline/status.py --run "$DATASET_DIR"

06_review-segmentation/.venv-llm/bin/python 13_review-pipeline/status.py \
  --run "$DATASET_DIR" --unresolved-jsonl "$DATASET_DIR/unresolved-sample.jsonl" --limit 50

06_review-segmentation/.venv-llm/bin/python -u 13_review-pipeline/resolve.py \
  --run "$DATASET_DIR"
```

`resolve.py` is a separate process, so the MoE weights are released before 27B loads. It only visits unprocessed unresolved/failed reviews. It generates one non-thinking greedy 27B opinion, compares it with the retained partition under the **same target settings**, and adopts an in-range alternative when warranted. It can leave a case unresolved; the 27B answer is not automatically treated as truth. Pass the same nondefault target/tolerance options used in the first pass. No temperature retries are used by this second pass. Completed second-pass reviews are tracked separately.

For a concrete human decision, prepare JSONL with `{ "id": "APPID-REVIEWID", "offsets": [123, 456], "reason": "..." }`, then use `apply_overrides.py --run ... --jsonl ...`. Offsets are Unicode code points at allowed candidate boundaries; `[]` explicitly selects one whole section. The batch is transactional and preserves decision history. This is optional tooling for decisions made through chat, not an annotation-form requirement.

## 4. Pack review snippets into pages

```sh
02_embeddingdataset/.venv/bin/python -u 13_review-pipeline/pack.py \
  --run "$DATASET_DIR" --workers 8 --token-batch-size 128
```

This loads only the embedding tokenizer. It freezes selected source offsets, shuffles snippets within each game using the tested ID/seed derivation, and packs them with the tested separator `\n\n-----\n\n`. The **512-token target sums snippet content-token counts**; separators and the `Game Review` heading are excluded from this soft target. The actual rendered input is then retokenized and must fit 8,192 tokens, with no truncation.

Every nonempty eligible snippet appears once and retains its exact original source ID/span; sanitized snippets additionally record derived coordinates and hashes. An individual snippet above 512 tokens stays intact as a flagged standalone page. A snippet/page that exceeds the hard embedding context blocks progress rather than being silently split again. Review its segmentation or make an explicit quarantine decision before continuing. Optional `--target` and `--seed` select another page configuration; they cannot change within an existing packing run.

Packing supports `--workers 1` through `8` (default one) and `--token-batch-size` (default 128 texts; one uses scalar tokenizer calls). Each CPU worker has its own tokenizer and read-only database connection; one coordinator writes a complete game per transaction. No embedding weights are loaded. At most the configured number of tasks are submitted at once. Games may finish in a different order, while their page IDs, bodies, token counts, source spans and hashes remain identical. On interruption, completed games remain saved; uncommitted work is prepared again on resume. These execution settings can change when resuming an existing dataset without changing its pinned shuffle/target recipe. They are recorded in `packing_execution_history`, exposed by `status.py`; the most recent successful invocation also records `packing_execution_totals` (summed worker durations overlap and are not stage wall time).

After a successful packing pass, **unused cached vectors are automatically deleted**. This also runs on an unchanged/no-work packing invocation, without loading the tokenizer. Cleanup waits until packing has finished so unchanged rendered pages can first reuse their old vectors. Failed/interrupted packing does not start cleanup. Add `--keep-unused-vectors` to retain the entire cache for an experiment or anticipated later reuse.

To clean the existing cache without running packing or loading a model:

```sh
02_embeddingdataset/.venv/bin/python -u 13_review-pipeline/prune_vectors.py --run "$DATASET_DIR"
```

Cleanup deletes only vectors with no current `pages.document_sha` reference, in transactions of at most 500 candidates (standalone `--batch-size` changes this). References are rechecked under the SQLite write lock, preserving shared inputs and pages committed after candidate selection. It can run alongside embedding/other stages; completed batches survive interruption. An in-flight embedding for a page invalidated concurrently can become another unused entry afterward; the next cleanup finds it. This tests current references, so a discarded cache entry that becomes useful again after a future import/reversal will need embedding again. It does not prune reviews, history, quarantine evidence, transformations, pages or profiles.

`status.py` exposes `vector_cleanup` and `last_vector_cleanup`, including deleted vector count and payload bytes. `vector_cleanup-progress.json` uses the normal throttling/final-write policy and `tqdm(smoothing=0)`. Freed SQLite space is reusable; cleanup does **not** run `VACUUM`, shrink the database file, or claim that payload bytes equal exact disk space reclaimed. See the [cleanup implementation and checks](../docs/2026/68_unused-vector-cleanup.md).

The command above uses the fastest tested configuration: eight workers and 128-text tokenizer batches. On a 642-game / 53,581-review panel, three repeated comparisons measured a median 3.96 seconds versus 11.75 seconds for the original packer, with identical pages and membership. This is a bounded CPU preparation/write measurement, not a full-catalogue timing guarantee; startup checks and the initial tokenizer load are excluded. See the [packing optimization experiment](../docs/2026/56_parallel-page-packing.md).

Unresolved reviews use their retained, valid source partition and are counted in packing provenance. Packing includes only currently available accepted/unresolved segmentations; missing/failed reviews wait for a later invocation. A game can be packed from a subset of its reviews. Each new or changed valid selection invalidates that game's pages/profile so the next normal packing pass incorporates it. Source updates, later 27B selections and manual boundary changes automatically invalidate affected games' pages/profiles. Unaffected games stay packed. Adding a review can change the game's shuffle order and page boundaries, so an affected game is repacked in full, not merely appended to. Source-dependent signatures are recorded separately from fixed recipe settings.

## 5. Embed pages

```sh
02_embeddingdataset/.venv/bin/python -u 13_review-pipeline/embed.py \
  --run "$DATASET_DIR" --batch-size 2 --max-batch-tokens 4096 --lookahead 128 \
  --inference-process isolated --worker-recycle-gib 24
```

The encoder sees only `\nGame Review:\n\n{page body}`, with no title, store description, tags or source IDs. It uses the tested pinned Qwen3-Embedding-4B wrapper, last-real-token pooling, normalization, bounded MPS padding and allocator cleanup. Identical rendered inputs share a vector; their separate page occurrences and weights remain intact. Each fully validated batch is committed atomically with per-vector checksums; used cached vectors are audited on resume. An interrupted, uncommitted batch is regenerated, while earlier committed batches are reused. Repacking first retains the content-addressed cache, so unchanged rendered inputs can reuse their vectors; successful packing then prunes entries left unreferenced, unless `--keep-unused-vectors` is set. Status distinguishes total cached vectors from pending current inputs. A cached-only pass does not load the model. Runtime/recipe/device identity changes are still rejected.

Batch size defaults to one; supported maximum counts are 1/2/4/8/16/32. The command above is a conservative starting point, not a measured optimum. Pending unique inputs are read in bounded windows, sorted by stored full-input token count, and grouped subject to the maximum batch size and soft padded-token budget. A context-valid page larger than the batch budget runs alone, without truncation. The adapter tokenizes once per batch and verifies the fresh counts, uses the frozen forward/pooling/normalization and per-forward cleanup, and writes CPU arrays without a Python-list round trip. Float32 stays fixed.

Batch size, budget and lookahead can change on resume; they are recorded separately in `embedding_execution_history` and exposed by `status.py`. Frozen embedding assets are unchanged. See [implementation and correctness checks](../docs/2026/55_batched-page-embedding.md). The small batch-one/two smoke check ran alongside live segmentation and supplies no throughput or optimal-size claim. Embedding consumes currently packed inputs while packing can still be incomplete. A per-stage lock prevents two embedding invocations; other stages can run concurrently.

The first catalogue run exposed MPS driver-memory growth beyond the short-page smoke's shape range. The CLI now defaults to `--inference-process auto`: on MPS a single spawned inference process owns the model, while the coordinator alone audits/writes SQLite. The command above explicitly uses isolation and the tested conservative 24 GiB soft driver threshold. The default threshold is `min(32 GiB, 75% of --memory-gib)`; it is configurable with `--worker-recycle-gib`. After a completed forward crosses the threshold, the worker exits before another loads. One forward may exceed the soft threshold; the hard `--memory-gib` cap remains. `--worker-max-batches 2000` also bounds the worker's forward count (zero disables that count limit). Each model initialization/forward has a configurable `--worker-timeout-seconds 600` timeout. An MPS OOM retries the same uncommitted batch once in a fresh worker, then stops if it fails again. Other errors stop immediately with committed vectors retained. CPU/CUDA retain the in-process default; `--inference-process in-process` selects the legacy diagnostic path. Existing programmatic callers without this option also retain that path.

Recycling preserves float32, the frozen tokenizer/forward/padding/pooling policy and runtime provenance. Lifecycle events and error input hashes/counts are appended to `embedding-worker-events.jsonl`; routine batches do not append events. The throttled progress JSON includes last-successful worker memory, PID, generation and forward count. Process settings are separately recorded in execution history. The real-model validation covered 61 forwards / 11 worker lifetimes and the 8,093-token longest actual page, plus a coordinator resume preserving an existing vector. It is a bounded validation rather than a full-catalogue soak. See the [MPS retention investigation and resume instructions](../docs/2026/57_mps-page-embedding-retention.md).

## 6. Pool game vectors and inspect original neighbors

```sh
12_plotly-map/.venv-map/bin/python -u 13_review-pipeline/pool.py --run "$DATASET_DIR"

12_plotly-map/.venv-map/bin/python 13_review-pipeline/neighbors.py \
  --run "$DATASET_DIR" --appid 1366540 --top 10
```

Pooling uses every embedded current page available for each game, including games with only one of many pages embedded. It weights each unit page vector by the sum of input snippet content-token counts on that page (sanitized counts when the active policy supplies derived text), then normalizes the resulting game vector. Missing page embeddings do not block the game. Per-game input signatures let reruns skip unchanged profiles and recompute profiles affected by new vectors, page weights or page membership. `profile_inputs` and exported shared metadata record embedded/current page counts and available source-token mass. This matches the primary tested page-pooling method. It does not claim to reconstruct equal-review weighting after mixed-page joint encoding. A page cache hit never removes the source frequency from pooling. The neighbor command reports original-space cosine scores among confirmed games before projection, without constructing an all-pairs distance matrix. Pooling retains all available app profiles; map export and neighbor queries apply the game-type eligibility rule independently of review/page coverage.

## 7. Generate Plotly datasets

```sh
12_plotly-map/.venv-map/bin/python -u 13_review-pipeline/export_map.py \
  --run "$DATASET_DIR" --output "$DATASET_DIR/plotly" --seeds 0 1 2

python3 -m http.server 8000 --directory "$DATASET_DIR/plotly"
# Open http://localhost:8000
```

The output includes `profiles.npy`, one `{xs,ys,appids}` JSON per seed, `data/shared.json`, per-game metadata shards, `manifest-entries.json`, exclusions and the existing Plotly HTML/JS/CSS application with its dataset selector configured for the new maps. It does not edit the original `12_plotly-map` datasets or manifest. To incorporate these into an existing deployment, use the generated map JSON and manifest entries together with the matching shared/game metadata; the standalone bundle already keeps them consistent.

Projection defaults: **UMAP 0.6**, cosine metric directly on game vectors, ten neighbors, min-dist 0.01, 500 epochs, repulsion **4**, recursive initialization and parallel Adam (`compatibility_layout=False`). Seed 0 is used if `--seeds` is omitted; `--seeds 0 1 2` gives three different perspectives. Seeds identify initialization/random choices; exact reproduction is not required. Repulsion 4 was selected in the frozen-bank comparison to retain local neighborhoods comparably to the old maps. `--repulsion 1` selects the untuned new-library setting. Neighbors are capped for small datasets. There is no PCA preprocessing or N×N distance matrix.

The exporter builds **one nearest-neighbor bank per invocation**, shares it across pending perspectives, then deletes the temporary graph files. There is no cross-run neighbor cache. Completed maps remain reusable as before. Up to **three maps run simultaneously** by default. `--map-workers`, `--threads-per-map` and `--neighbor-threads` configure execution without changing the map recipe. On the 30-core M5 Ultra, three pending maps default to **3 workers × 10 threads**, with **24 threads** for the shared neighbor search. Fewer pending maps receive more threads each. BLAS threading is limited to one per process to avoid nested CPU pools while Numba owns the thread budget.

For example:

```sh
12_plotly-map/.venv-map/bin/python -u 13_review-pipeline/export_map.py \
  --run "$DATASET_DIR" --output "$DATASET_DIR/plotly-neighbor500" \
  --neighbors 500 --seeds 0 1 2 --map-workers 3
```

Settings, software versions and profile hashes are recorded. Each perspective checkpoints as it finishes, independently of completion order. Resume uses the same output/settings; completed maps are verified and only missing maps are regenerated. An exception/Ctrl-C terminates sibling workers and removes the invocation's temporary graph files. `export-progress.json` uses the shared JSON throttle and forced terminal writes. `export-timings.json` and the manifest record neighbor-search, per-map layout, CPU and wall timings. No neighbor search occurs on a cached-only rerun.

An existing legacy UMAP export with the same requested settings is upgraded in place once: old maps and metadata are archived before the new layout is generated, even if profiles are unchanged. Other projection-setting changes still require another output directory. Historical maps are retained under `history/<prior-profile-hash>/` (with a projection-specific subdirectory for the algorithm migration). If profiles are unchanged after migration, coordinates are reused and metadata is refreshed. If game profiles/membership change, requested maps are refitted globally. Export closes the SQLite source snapshot before projection, so live embedding can continue committing. One/two-game and empty-to-populated exports remain supported. See [the full-bank performance and quality comparison](../docs/2026/77_parallel-umap-export.md).

UMAP's numerical work runs on CPU as its native implementation. All generated pipeline and UMAP progress bars use **`tqdm(smoothing=0)`**. The viewer uses HTTP `fetch`, so serve it rather than opening its HTML as `file://`. Like the existing app, it uses Plotly's CDN and external game images; it is not an offline HTML report. Games without a currently pooled profile are listed in `excluded-games.json`, distinguishing empty/quarantined populations from games whose pages or embeddings have not arrived yet. Only apps whose stored Steam type is `game` and whose descriptor list contains neither 3 nor 4 enter the profile bank before UMAP; exclusions also record other/unknown types. There is no minimum review/page coverage threshold for eligible games. See the [type-filter investigation](../docs/2026/59_game-only-map-eligibility.md).

## Resume, logs and branches

Run different normal processing stages concurrently against the same dataset; per-stage locks reject duplicate invocations of the same step. SQLite serializes short write transactions. Pooling and map export can run while the existing embedding process continues, including a process launched before this update that holds the legacy dataset lock. Export locks only its output directory. A second embedding still respects the legacy lock to avoid loading a duplicate inference process. Read-only status and evidence exports can run alongside processing. Ctrl-C leaves completed items committed; rerun the same command and arguments. Each stage has a small `*-progress.json`; `status.py` reads durable table counts. A `complete` stage status means its invocation finished processing the work it found, not that the upstream fetch or all later-arriving work is finished. Stage statuses are informational and never gate the next step. Repeating the same pooling/export commands refreshes the normal map as data accumulates. Source-version checks prevent results generated for an edited review from being committed against its new text; stale work is picked up on a rerun. Packing similarly checks the prepared game's current input signature inside its commit transaction. Recipe/model checksums remain enforced. For a terminal log, append `2>&1 | tee "$DATASET_DIR/segmentation.log"` to the corresponding command (enable shell `pipefail` if using its exit status). Progress smoothing zero reports average rate for the current invocation.

Routine progress JSON writes are throttled to **once every 60 seconds**, shared across source sync, preflight, segmentation, resolution, packing, embedding and pooling. The latest reported counters remain in memory between writes. Stage start and terminal status (completion, exception or Ctrl-C) are always written immediately; final snapshots include those latest counters and an error description when applicable. Status files still use atomic temporary-file replacement. Terminal progress bars and durable SQLite checkpoints keep their existing update/commit schedules.

Set `REVIEW_PIPELINE_PROGRESS_SECONDS` to a positive finite number of seconds before launching a command to use a different interval, for example `export REVIEW_PIPELINE_PROGRESS_SECONDS=300` for five minutes. Code and environment changes apply on the next launch; an already running process retains its loaded logging behavior.

Routine source additions/edits, 27B follow-up and human decisions do **not** require a fork. To experiment with a different pinned recipe or keep an independent branch:

```sh
06_review-segmentation/.venv-llm/bin/python 13_review-pipeline/fork_dataset.py \
  --from-run "$DATASET_DIR" --output 13_review-pipeline/outputs/catalogue-v2
```

The child copies sources, source history, attempts and decisions, but no pages/vectors/profiles. Existing 27B decisions remain recorded. Use `--through snapshot` to copy only sources/assets and run a different segmentation policy afresh. Forks consume their own source/result storage; they are not links to mutable parent results. A working dataset is a directory: retain `pipeline.sqlite3` and `assets/` together. Refresh through the source-import command rather than editing working SQLite tables or frozen recipe assets directly.

## Validation

```sh
12_plotly-map/.venv-map/bin/python -m unittest discover -s 13_review-pipeline/tests -v

# Unicode audit tests need regex, already present in the embedding environment:
02_embeddingdataset/.venv/bin/python -m unittest discover \
  -s 13_review-pipeline/tests -p test_input_quality.py -v
02_embeddingdataset/.venv/bin/python -m unittest discover \
  -s 13_review-pipeline/tests -p test_text_sanitization.py -v
02_embeddingdataset/.venv/bin/python -m unittest discover \
  -s 13_review-pipeline/tests -p test_review_inputs.py -v
02_embeddingdataset/.venv/bin/python -m unittest discover \
  -s 13_review-pipeline/tests -p test_compression_inputs.py -v
02_embeddingdataset/.venv/bin/python -m unittest discover \
  -s 13_review-pipeline/tests -p test_token_density_inputs.py -v
```

The map environment discovers **186 tests: 147 pass and 39 regex-dependent cases are skipped**. These include ten parallel-projection tests, six vector-cleanup tests, five compression-audit tests and two bounded-quarantine/count-lock tests. Projection tests cover transient graph reuse/cleanup, spawned worker isolation/termination, completed-map resume, legacy migration, metadata reuse, numerical validation and scheduling changes without invalidating geometry. All **30 focused policy tests** pass in the embedding environment: ten compression, eleven token-density and nine Unicode-input integration tests, including policy coexistence. Twenty Unicode audit tests and eight sanitization tests also have embedding-environment coverage; they are explicitly skipped when `regex` is unavailable. These cover stacked marks, drawing/emoji/keycap/flag detection, representative scripts and ordinary accents, ASCII fast-path parity, strict thresholds, exact-hash cache reuse and edits/new arrivals, policy changes, interruption/resume and failed progress, explicit quarantined scope, source/output protection, and byte-for-byte preservation of pipeline rows and metadata during an audit. Cleanup tests cover shared references, concurrently added references, atomic rollback, interruption/resume, normal packing/no-work integration, opt-out and preservation on failed packing.

Approved-input tests additionally verify that packing/embedding do not classify inputs, pending check records do not gate packing, historical transforms do not attach to edited reviews, explicit preparation later invalidates changed inputs, and retained checks preserve unchanged pages/profiles. They also cover cleaned page bodies/token weights, raw/derived provenance, exact-version invalidation, concurrent source edits, empty results, cache preservation, idempotent activation, restores and forks. A [real tokenizer-only check](outputs/production-input-policy-v1/validation.json) prepared pages for Satisfactory, Mortal Kombat 11, Factorio and Dyson Sphere Program without loading model weights or writing production pages. See [the consolidated preparation workflow](../docs/2026/75_preflight-input-preparation.md).

The existing tests use isolated synthetic databases and injected model outputs, checking interruption between retries/imports/embeddings, attempt reuse, source/span coverage, cache invalidation after additions/edits, catalogue-only resume guidance without model loading, metadata-only reuse, old-schema upgrades, cached embeddings after repacking, later 27B/manual decisions and map refresh behavior. Available-data tests cover partial source/segmentation/embedding populations through the normal commands, concurrent legacy embedding locks, per-game profile refresh and unchanged-byte reuse, source edits during inference, stale packing results, source-snapshot release before projection, map refitting/reuse, and one/two-game exports. Game-eligibility tests verify legacy descriptor-policy parity, exclusion of IDs 3/4 (including mixed/numeric-string lists), continued eligibility of other mature descriptors, filtering before projection, metadata-driven eligibility changes, preserved non-game caches, game titles containing “DLC”/“Soundtrack”, neighbor consistency and empty-to-populated map refresh. Spawned CPU-only inference worker tests cover memory/count recycling, vector transfer, bounded OOM retry, runtime changes, process death/timeouts, and durable resume after worker errors. Progress tests use a simulated clock to verify throttling, configurable intervals, fresh final counters on completion/error/Ctrl-C, and isolation between stage reporters. Quarantine tests additionally cover transactional hash validation, idempotency, primary-only processing, reversible exclusions, source edits, forks and preserved preflight evidence. Prompt-cache tests cover independent snapshots, exact-prefix fallback, bounded retry state, interruption isolation and resuming older attempts without changing the semantic recipe. Packing worker tests cover scalar/batch/thread equivalence, private tokenizer state, interruption/resume, validation failures, hard context checks and full-game transaction rollback. Batch tests cover retry schedules, seeds, bounded job counts, comparison metrics and independent per-job PRNG progression. Worker tests check exact batch membership across shards, shared weights with isolated mutable state, and wired-memory units. Trace tests cover clipping, overlapping-span unions, boundary membership and gap accounting. Tuning tests cover multiworker sharding, configuration validation, pending-review catalogue sampling with exclusions, weighted summary rates and same-pass control normalization. The bounded real-model smoke test covers **8 reviews / 4 games, 8 greedy attempts + 2 retries, 6 page embeddings and two UMAP seeds**. Its [mechanical validation](outputs/smoke-real-v1/validation.json) replays spans, native prompt hashes, boundary IDs, pooling and map contracts. A separate [bounded refresh validation](outputs/incremental-real-v2/validation.json) against `datasets/2026-mid-refresh` confirms automatic schema/export upgrades, four metadata updates and bytewise preservation of prior attempts, segmentations, page vectors, profiles and coordinates. It does not import or process the full catalogue. Programmatic map checks are not browser visual QA.
