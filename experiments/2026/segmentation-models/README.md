
> [!IMPORTANT]
> This README was written entirely by AI. It has not been human-edited for readability.

# Review segmentation experiments

For full-dataset processing, use the separate [review pipeline](../../../docs/2026/cleanup/legacy-catalogue-commands.md): resumable temperature-zero MoE segmentation, gated target-rate retries, and an optional 27B pass over unresolved reviews. The bounded experiments below remain unchanged.

The target-rate fallback replay is complete: [compare fixed and length-conditioned targets](outputs/moe-target-fallback-v1/report/index.html) and [read the findings](../../../docs/2026/43_target-rate-fallback-findings.md). Targets fitted on 416 separate 27B reviews recover useful over-/under-split alternatives while retaining temperature zero for in-range results. A gated variant preserves greedy when retries remain outside the expected band. These remain experimental policies; no production defaults change.

The higher-temperature MoE follow-up is complete: [compare all six sampled temperatures and minimum-count retry policies](outputs/moe-temperature-v2/report/index.html), with [findings](../../../docs/2026/42_higher-temperature-and-lower-count-findings.md) and the [pre-run protocol](../../../docs/2026/41_higher-temperature-moe-protocol.md). All 1,280 new outputs pass source/prompt audits. Minimum-count selection recovers Portia's 26-section alternative where median/medoid retain 116, but also chooses an under-split whole Watch_Dogs review. The exploratory fallback leaves production defaults unchanged.

The MoE low-temperature follow-up is complete: [inspect temperatures, seeds and retry selections](outputs/moe-temperature-v1/report/index.html) and [read the findings](../../../docs/2026/40_moe-temperature-and-retry-findings.md). All 1,280 outputs preserve the source. Guarded T=0.2 retries change two of 512 primary partitions with 15 extra calls, but stable over-/under-splits remain and selected changes are imperfect. Keep greedy defaults; consensus and section-count medians do not establish quality.

The current-prompt three-model comparison is complete: [inspect 9B / 27B / 35B-A3B split locations](outputs/current-prompt-models-v1/report/index.html) and [read the findings](../../../docs/2026/39_current-prompt-qwen-model-comparison.md). On 512 ordinary reviews plus 32 separate stress cases, 9B still fragments many reviews; the Qwen3.6 MoE is a promising candidate at about three times the observed primary throughput of 27B, with much closer fragmentation diagnostics but some substantial failures. All 1,632 source/prompt replays passed. Existing 27B segmentation/embedding/map defaults remain unchanged.

## Local LLM segmentation

Thinking segmentation is set aside for the next experiment: its matched 18-review follow-up changed seven partitions at about 94× the generation cost, without reliable enough benefit. The next [bounded map comparison](../../../12_plotly-map/README.md) uses non-thinking sections and whole-review controls on a broader game cohort. Existing thinking artifacts and replay commands remain historical results.

The expanded matched-source experiment is complete: [50-review game profiles and passage comparisons](outputs/profile-stability-v1/report/index.html), with [findings, controls and replay commands](../../../docs/2026/27_fifty-review-profile-stability.md). It uses 600 uniformly sampled primary review IDs, 44 separate diagnostics, nested 10/25/50 samples and matched review-level resampling. Cheap sections and whole-review controls cover the full bank; all 18 preselected thinking cases also completed. Thinking changes seven partitions at about 94× the matched segmentation cost. The report exposes useful recovered passages alongside vague fragments and weak matches, without annotation forms.

The split-text embedding experiment is complete: [review/game embedding comparison](outputs/id-validation-v1/embedding-comparison/report/index.html), with [pooling definitions, results and reproduction](../../../docs/2026/26_split-review-embedding-comparison.md). Fresh matched whole/section vectors cover all 30 reviews; 260 distinct inputs serve 382 occurrences. The viewer compares five review representations and 16 game methods, including source-balanced means and multi-vector alignments. Thinking/no-thinking pooled reviews are typically close, while splitting and pooling change game geometry substantially. Vectors, source memberships and template provenance are available in a separate experimental SQLite file and NumPy caches.

The clarified system prompt has run on a fresh, disjoint panel of 30 reviews: [thinking IDs versus cheap no-thinking IDs](outputs/id-validation-v1/report/index.html), with [selection, results and substantive cases](../../../docs/2026/25_fresh-review-id-validation.md). All 60 outputs pass source/prompt/trace audits. Thinking gives 191 sections versus 161, taking 78 minutes versus 40 seconds of recorded case time. It preserves some linked assessments and separates more subjects, but still breaks references and over-splits a connected narrative. The report keeps both candidate roles explicit without treating counts as quality scores.

The matched revision-2 control with thinking disabled is complete: [compare thinking enabled/disabled and all 28 conditions](outputs/llm-thinking-v1/no-thinking-control/index.html), with [findings and replay commands](../../../docs/2026/24_no-thinking-prompt-control.md). All 60 outputs preserve the source exactly. Recorded case time drops from 82.4 to 6.8 minutes, but copying becomes coarser and the long Loddlenaut ID output fragments into 115 sections. Thinking changes the results beyond the prompt revisions alone; quality remains mixed across individual cases.

Both revised 27B thinking runs are complete: [compare all 26 saved conditions](outputs/llm-thinking-v1/comparison/index.html), with [findings, representative cases and audit commands](../../../docs/2026/23_thinking-prompt-revisions.md). All 120 revised results preserve the source exactly. Revision 2 resolves the Stardew art reasoning failure, uses 16.4% fewer reasoning tokens than revision 1, and separates more aspects, although copy/ID list handling still disagrees. The viewer includes earlier local/cloud and BERT/BART outputs without annotation forms. No new inference is required to build or verify it.

The cloud comparison is also complete: [DeepSeek V4.1 Flash outputs and flagged copies](outputs/cloud-deepseek-v41/real-reviews-30/report/index.html), with [methods, failure rates and replay commands](../../../docs/2026/22_cloud-review-segmentation.md). It uses `opencode run` for zero/one/four-shot prompt-only copying and IDs. Of 90 copies, 72 passed exactly and 18 were rejected for whitespace changes; 89/90 ID requests passed, with one timeout. Rejected answers are retained without repair. The CLI does not expose the local token mask, so cloud copying is validated after generation.

The one-/four-shot follow-up is complete: [compare zero, one and four shots](outputs/llm-shot-experiment-v1/report/index.html), with [findings, frozen examples and replay commands](../../../docs/2026/21_few-shot-review-segmentation.md). Both models ran both methods on the same 30 reviews. One-shot 27B IDs reduce reviews left whole from 26 to nine; four-shot leaves 16 whole, while helping some difficult markup. More examples do not uniformly improve the results. All 240 new outputs preserve the original source exactly.

The Qwen3.8-27B follow-up is complete: [compare it side by side with Qwen3.5-9B](outputs/llm-qwen38-27b/comparison/index.html), with [findings and replay commands](../../../docs/2026/20_qwen38-review-segmentation-comparison.md). All 30 sources, rendered prompts, token streams, constraints and settings match. The 27B model produces 115 copy sections and 65 ID sections; copying improves some long reviews, while IDs now leave 26/30 reviews whole. All original text is preserved. This changes model version and size together, so it does not isolate the effect of extra parameters.

Both constrained LLM approaches have now run on the same frozen 30 reviews: [inspect the HTML report](outputs/llm-qwen35-9b/report/index.html) and [read the findings and local model research](../../../docs/2026/19_local-llm-review-segmentation.md). A 4-bit Qwen3.5-9B ran on this machine's M5 Ultra using MLX Metal. Copying produced 90 sections; candidate IDs produced 739. All 60 outputs preserve the original source exactly. Semantic quality is mixed: copying sometimes leaves long reviews whole, while IDs frequently select every available candidate. The report includes representative cases for discussion, without forms.

Run from this directory with `uv` on PATH:

```sh
python3 prepare_llm.py
.venv-llm/bin/python fetch_llm.py
.venv-llm/bin/python llm_segment_reviews.py --panel cohorts/real-reviews-30.json --methods copy ids --candidate-policy punctuation-lines --output outputs/my-new-llm-run
.venv-llm/bin/python report_llm_reviews.py --input outputs/my-new-llm-run/results.json --output outputs/my-new-llm-report
.venv-llm/bin/python verify_llm_reviews.py
```

`prepare_llm.py` creates a separate uv environment with Python 3.12.15 and the tested package snapshot. `fetch_llm.py` downloads the immutable model revision in `llm-model-research.json`, checks published weight hashes and records all local file identities. Inference runs offline after download and requires Metal access. It caps MLX allocations at 32 GiB, uses 256-token prefill steps, and rejects oversized inputs or incomplete output. Output directories must be new. Repeat `--case-id APPID-REVIEWID` to select particular frozen cases; `--methods copy` or `--methods ids` selects one arm.

`copy` permits only the next source token or a separator at each step. The source must round-trip exactly; tokenizer NFC normalization is disabled for both prompts and source to preserve unusual Unicode. `ids` permits only canonical JSON containing known, strictly increasing candidate IDs, then slices the original text. Its default `--candidate-policy words` marks every noninitial whitespace-delimited word start. The completed 30-review run explicitly uses the sparser `punctuation-lines` policy: word starts after punctuation or newlines. These policies and the token-copy arm have different allowable boundaries. The dense pilot and a failed Unicode-normalization run remain available as separate evidence.

Each run saves prompts, token/action traces, exact implementation snapshots, checkpoint identity, source offsets in code points and UTF-8 bytes, timings and MLX allocation peaks. `report_llm_reviews.py` replays source preservation before exporting. `verify_llm_reviews.py` audits the completed default report and checkpoint files without running inference; use `--base outputs/llm-qwen38-27b` for the new model. Optional `--node PATH` also exercises fragment navigation. `compare_llm_runs.py` requires matching controls before exporting two runs side by side; `verify_llm_comparison.py --report PATH` independently audits the comparison. No embeddings or database records are changed. To add a researched larger model, pass `fetch_llm.py --repository ... --record another-checkpoint.json`, then `llm_segment_reviews.py --checkpoint-record another-checkpoint.json ...`. Qwen3.8-27B is pinned in `llm-model-research.json` and has its own `llm-checkpoint-qwen38-27b.json`; the larger Qwen3.5 models and Qwen3.6 candidate remain untested.

### Watch a running thinking experiment

`watch_thinking_reviews.py` displays newly saved reasoning and final-output text in a separate terminal. It reads existing traces without changing the runner, its implementation identity, token choices, or output files; inference does not need to restart.

```sh
.venv-llm/bin/python -u watch_thinking_reviews.py --run outputs/llm-thinking-v1/qwen35-9b/1-shot --from-now
```

Omit `--from-now` to include text already generated for the current review. Use `--show reasoning` or `--show output` to display only one phase, or `--once` to print the latest checkpoint and exit. Reasoning and final answers have separate headers; the native thinking-close marker is excluded from the reasoning display. Incomplete UTF-8 characters are held until a later checkpoint instead of printing replacement characters.

The viewer polls every second, but text arrives in chunks at the runner's checkpoint cadence, approximately **30 seconds**, rather than per token. Lowering `--poll-seconds` does not increase the checkpoint frequency. Ctrl-C stops only the viewer. It exits automatically when the run is recorded as complete or interrupted; if an externally interrupted runner leaves its status as `running`, stop the viewer with Ctrl-C. To watch the second model, use `outputs/llm-thinking-v1/qwen38-27b/1-shot`.

## Pretrained segmentation models

The next bounded run is complete: [30 real reviews across 12 games](outputs/real-reviews-30/report/index.html), with [findings and limitations](../../../docs/2026/18_bounded-real-review-segmentation.md). BERT EDU, BART EDU and Span-ASTE were run; SegBot's earlier smoke results remain the reference. The report includes complete original texts, model outputs, technical windows and retained unsupported/uncovered material, without judgment forms.

To reproduce the three bounded runs, use a new output directory for each:

```sh
.venv-bert-edu/bin/python run_bounded_reviews.py --model bert-edu --panel cohorts/real-reviews-30.json --output outputs/a-new-bounded-run/bert-edu
.venv-bart-edu/bin/python run_bounded_reviews.py --model bart-edu --panel cohorts/real-reviews-30.json --output outputs/a-new-bounded-run/bart-edu
.venv-span-aste-modern/bin/python run_bounded_reviews.py --model span-aste --panel cohorts/real-reviews-30.json --output outputs/a-new-bounded-run/span-aste
```

`freeze_real_reviews.py` reproducibly selects the fixed 30-source inspection panel from the saved individual-review generation snapshot (seed 42); use a new output file when replaying. `report_bounded_reviews.py` takes `--panel`, `--bert`, `--bart`, and `--span` paths to their completed result JSON files, and a new `--output` directory. It verifies membership, source coverage, extraction offsets, retained uncovered text, ownership and exact saved implementation copies. The bounded adapter uses overlapping model-capacity windows and excludes clipped BART window terminals as semantic cuts. It is not a fixed-size embedding-passage policy. All original sources remain associated with their review IDs; no new embeddings or database writes occur.

`python3 verify_bounded_reviews.py` audits the saved bounded report, including deterministic selection replay and source/implementation identities. All 18 current segmentation/report tests pass; the historical smoke-only test count below remains part of that earlier experiment.

Open [the sample comparison](outputs/smoke-report/index.html) or [the runtime findings](../../../docs/2026/17_segmentation-runtime-smoke.md). All four model families produced outputs on the seven examples using **native arm64 Python 3.10.22 / PyTorch 2.8.0**, on CPU. This is a runtime feasibility experiment, not production processing or an accuracy benchmark.

Each model has its own `uv` environment. The original embedding/analysis environments are untouched.

| Environment | Purpose | Core packages | Dependency check |
| --- | --- | --- | --- |
| `.venv-segbot` | Inference-only SegBot port; original checkpoint tensors | Torch 2.8.0 / NumPy 1.26.4 | Passes |
| `.venv-bert-edu` | Original cased BERT boundary classifier | Torch 2.8.0 / Transformers 4.28.1 | Passes |
| `.venv-bart-edu` | Inference-only BART/pointer port; original checkpoint tensors | Torch 2.8.0 / Transformers 4.28.1 | Passes |
| `.venv-span-aste-modern` | Author Span-ASTE model with compatibility patch | Torch 2.8.0 / AllenNLP 2.10.1 / Transformers 4.23.1 | Three explicit dependency-bound exceptions |
| `.venv-span-aste` | Retained older runtime control | Torch 1.12.1 / AllenNLP 2.10.1 / Transformers 4.23.1 | Transformers bound exception and uv platform warning; inference succeeds |

See [environments.json](environments.json) for exact versions and unedited `uv pip check` results. Span-ASTE is an experimental compatibility environment: AllenNLP declares older Torch, torchvision and Transformers bounds. Its narrow inference path was tested; training and unrelated AllenNLP features were not. The original Python 3.6/Torch 0.4 stack was not recreated: this host is arm64, Intel execution failed, and uv found no Python 3.6 interpreter. No Rosetta or system Python installation was changed.

## Recreate the environments and assets

Run from this directory with `uv` available:

```sh
python3 prepare_environments.py
python3 fetch_sources.py
python3 fetch_checkpoints.py segbot bert-edu bart-edu span-aste
python3 fetch_tokenizers.py
.venv-segbot/bin/python -c "import nltk; nltk.download('punkt', download_dir='.nltk-data', raise_on_error=True)"
.venv-segbot/bin/python convert_legacy.py segbot
.venv-bart-edu/bin/python convert_legacy.py bart-edu
.venv-span-aste-modern/bin/python patch_span_aste.py
```

`prepare_environments.py` creates local uv-managed Python and separate venv directories, then uses `uv pip sync` with the full tested package snapshots. `--models segbot bert-edu bart-edu span-aste-modern` selects only the modern environments. The `requirements-*.lock` files are plain pinned requirements emitted by `uv pip freeze`, not uv project lockfiles. The `.in`/override files retain the attempted resolution policies; the full snapshots are the reproducible install inputs on this platform.

Sources, checkpoints, Python runtimes and caches are ignored by Git. Sources come from the recorded PyPI wheel and exact Span-ASTE commit. Asset downloads record byte counts and local SHA-256 values; tokenizer/config downloads use the checked-in immutable revision record. Checkpoint hashes are recorded locally, not presented as upstream published checksums. A subsequent download rejects changes from an existing recorded hash. `patch_span_aste.py` requires a new compatibility source directory and preserves the original source copy.

Legacy conversion is a one-time full-object checkpoint load, using the named published classes. It restores obsolete GRU cache/backend serialization fields and saves state dictionaries. Ordinary sample inference subsequently uses strict tensor-only state loading for the pointer models. BERT loads its original state dictionary directly. Conversion and source patches are explicit experimental code, not replacements for the existing embedding runner.

## Run samples

The scripts resolve assets relative to this directory and perform local, offline CPU inference. Output directories must be new; change the names when repeating a run.

```sh
.venv-segbot/bin/python run_samples.py --model segbot --output segbot-my-run
.venv-bert-edu/bin/python run_samples.py --model bert-edu --output bert-edu-my-run
.venv-bart-edu/bin/python run_samples.py --model bart-edu --output bart-edu-my-run
.venv-span-aste-modern/bin/python run_span_samples.py --output span-aste-my-run
```

[samples.json](samples.json) freezes four synthetic controls and three full original reviews from the existing panel. Each result records source text, offsets, software and checkpoint identities. The three segmentation runners preserve every original character, including whitespace, and reject oversized smoke inputs instead of truncating. BART/BERT keep the published punctuation-spacing preparation, mapped back to original offsets. SegBot keeps its NLTK/numeric-placeholder preparation. Span-ASTE processes each NLTK sentence separately, maps aspect/opinion spans to global source offsets, and retains the full review. It neither partitions nor discards uncovered text.

These are short-input smoke runners: SegBot is limited to 256 words, BERT to 256 prepared subwords, BART to its published 128-position input, and Span-ASTE to 2–128 words per sentence. Longer source handling, context preservation across windows, missing aspects and domain behavior remain untested. No 128-Qwen-token passage policy is adopted.

The saved viewer is generated by:

```sh
.venv-segbot/bin/python compare_samples.py --output outputs/a-new-report
```

Its default inputs are the four completed sample directories plus their saved compatibility controls. It validates exact sample membership and source spans, then compares outputs across runtimes. Review representative examples and recurring patterns through chat; no annotation forms are required.

## Verification

```sh
.venv-segbot/bin/python -m unittest discover -s tests -v
.venv-segbot/bin/python check_pointer_parity.py segbot
.venv-bart-edu/bin/python check_pointer_parity.py bart-edu
python3 inspect_environments.py
python3 verify_smoke.py
```

The seven source-mapping/report tests pass. The pointer checks run the published Python classes under the compatibility runtime and compare boundaries and every pointer-step score with the inference ports. They do not execute the original 2018 runtime. The sample comparison separately checks Torch 2.0 → 2.8 segmentation boundaries and Torch 1.12 → 2.8 Span-ASTE spans/polarity. [The final audit](outputs/verification.json) verifies sources, assets, outputs, exact original review text and local links. Original checkpoints, tokenizer revisions, source identity and compatibility patches remain inspectable. Earlier failed/preliminary samples and setup logs are retained and are not included as successful results in the final viewer.
