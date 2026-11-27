
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Local LLM review segmentation: first bounded experiment

Date: 2026-10-26. Both requested approaches are implemented and have processed the [same 30 frozen reviews](../../experiments/2026/segmentation-models/cohorts/real-reviews-30.json), covering 12 games. [Open the completed HTML report](../../experiments/2026/segmentation-models/outputs/llm-qwen35-9b/report/index.html). This is a source-preservation and qualitative feasibility experiment, not a semantic accuracy benchmark or an embedding run.

Follow-up: the [matched Qwen3.8-27B experiment](20_qwen38-review-segmentation-comparison.md) is now complete. Its results and the original 9B baseline remain separate; the figures below describe the first experiment.

## What is constrained

The general terminology for the first approach is **constrained decoding**, here implemented as a state-dependent token mask. Grammar-constrained generation is a related established technique; [llama.cpp documents its grammar mechanism](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md). This experiment uses a custom MLX loop because the next allowable source token changes as the source is consumed.

* **Copy:** At each generation step only the next original source token or the atomic separator `§` is legal. A separator does not advance the source cursor. No leading, trailing, repeated or whitespace-only section is allowed. Source occurrences of the separator are forced copies. Cuts must decode to exact source prefixes and suffixes; partial UTF-8 characters cannot become boundaries. The run stops only after consuming every source token in order. There is no model-selected early EOS. A marker collision can therefore suppress a potential cut immediately before a literal source marker; it cannot delete that marker.
* **Boundary IDs:** The full review is annotated with `⟦Bnumber⟧` candidates mapped to exact source offsets. Only canonical `{"boundary_ids":[...]}` output is legal, with ascending, unique, in-range integers. The model cannot return text or invent an offset. Code reconstructs all sections directly from original source slices. The empty list retains the complete review. Inputs containing the reserved candidate-marker syntax are rejected rather than ambiguously interpreted.

Both approaches save the exact prompts, token traces, model identity, implementation copies, original review identity, and code-point/UTF-8-byte offsets. An independent report replay checks that every source byte appears in order exactly once. A valid partition does not establish that its boundaries are meaningful. Cuts are code-point safe; the copy mask does not additionally enforce grapheme or word boundaries.

## Local models and runtime

[MLX-LM](https://github.com/ml-explore/mlx-lm) provides the Apple Silicon runtime used here. The test environment is separate: `.venv-llm`, Python 3.12.15, MLX 0.32.4 and MLX-LM 0.32.2, with a complete pinned package snapshot. Inference uses only a downloaded local checkpoint, greedy decoding, seed 0, thinking disabled, a declared 32,768-token context budget, 256-token prompt prefill steps, a 32 GiB MLX memory limit and a 1 GiB allocator-cache limit. These are experiment settings, not claims about the model's maximum supported context.

The actual Metal device reports **Apple M5 Ultra**, 96 GiB unified memory and approximately 77.8 GiB recommended working-set capacity. Peak MLX allocation in this panel was **5.49 GiB**. This is allocator memory, not peak total process or system memory. No cloud inference was necessary.

| Local candidate | 4-bit size, decimal GB | Status here |
| --- | ---: | --- |
| [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B), [MLX quantization](https://huggingface.co/mlx-community/Qwen3.5-9B-4bit) | 5.95 | Downloaded, verified and tested on all 30 reviews |
| [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B), [MLX quantization](https://huggingface.co/mlx-community/Qwen3.5-27B-4bit) | 16.05 | Metadata researched; runtime and quality untested |
| [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B), [MLX quantization](https://huggingface.co/mlx-community/Qwen3.5-35B-A3B-4bit) | 20.39 | Metadata researched; runtime and quality untested |
| [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), [MLX quantization](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit) | ~20.4 | Additional comparison candidate; not downloaded or tested |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), [MLX quantization](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit) | 16.05 | Downloaded, verified and tested in the matched follow-up |

The Qwen3.5 and Qwen3.8 sizes are sums of published weight-file sizes from the pinned repository metadata, saved in [llm-model-research.json](../../experiments/2026/segmentation-models/llm-model-research.json); they exclude tokenizer/configuration files and inference caches. The approximate Qwen3.6 size is the linked MLX repository's displayed size, checked on 2026-10-26, rather than a locally verified weight sum. Qwen3.6 still needs revision/file metadata added to the downloader's research record before use. None of these sizes represents total inference memory. The 35B-A3B models are mixtures of experts with approximately 3B active parameters; that does not reduce their resident weights to a 3B model. The untested larger candidates appear practical on this machine from their sizes and the available headroom; their actual peak memory, speed and segmentation quality still require measurement.

Qwen3.5-9B was selected as an inexpensive implementation pilot. There is no measured segmentation advantage justifying a preference for Qwen3.5 over newer releases; the initial shortlist omitted those releases. The official [Qwen3.6 model card](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) and [Qwen3.8 model card](https://huggingface.co/Qwen/Qwen3.8-27B) both document `enable_thinking=False`, which fits the direct constrained-output experiment. The source-preservation constraints do not require Qwen3.5. Exact chat-template, tokenizer and custom MLX-runner compatibility must still pass a smoke test for each new checkpoint. A stronger local model is a reasonable next control before considering cloud inference; newer general benchmarks alone do not establish better segmentation.

Only the 9B quantization was downloaded for the initial experiment. Its revision is `8b2b98c00a6b4d291155e4890773ca8f769aee53`; published LFS weight SHA-256 values and all local file identities were checked. The loader disables remote code. [Checkpoint identity](../../experiments/2026/segmentation-models/llm-checkpoint.json) records the exact assets. The follow-up has its own [Qwen3.8-27B checkpoint identity](../../experiments/2026/segmentation-models/llm-checkpoint-qwen38-27b.json).

## Pilot findings and controls

The initial three-review pilot exposed a weakness in the ID prompt/model combination: it often emitted initial consecutive IDs, splitting individual words. An unconstrained diagnostic produced the same selections on the two checked examples. Thus the syntax constraint alone does not explain this behavior. Those free outputs were diagnostics, never accepted as valid segmentation results.

The final panel uses a separate, explicit candidate-layout control: `punctuation-lines`, which retains word starts after `. ! ? ; : ,` or a newline, allowing intervening closing quotes/brackets. The default `words` policy and dense pilot are retained. This reduces the available cuts; it does not resolve the semantic selection problem. The two arms therefore do not search an identical boundary space.

The first full attempt stopped at the Unicode stress review. Qwen's tokenizer normally applies NFC normalization, which changed that review's original combining characters. The strict source round-trip check rejected it. The final run disables tokenizer normalization for **both the rendered prompt and source encoding**, then verifies exact round trips. No normalization of stored review text is accepted. The failed run is retained separately. The initial pilot also exposed a whitespace-only final section; the copy constraint now forbids those sections.

Artifacts under [outputs/llm-qwen35-9b](../../experiments/2026/segmentation-models/outputs/llm-qwen35-9b) preserve `pilot`, `free-ids-diagnostic.json`, the failed `real-reviews-30`, and the successful `real-reviews-30-v2`. The report includes only the successful final run; its saved code copies predate the later optional checkpoint-record CLI argument.

## Final panel results

| Measure | Constrained copy | Boundary IDs, punctuation/line candidates |
| --- | ---: | ---: |
| Complete reviews | 30 | 30 |
| Sections | 90 | 739 |
| Reviews left whole | 15 | 4 |
| Median section characters, pooled | 181 | 45 |
| Median of per-review median section characters | 189 | 41.25 |
| Sum of case seconds | 123.88 | 24.45 |
| Generated tokens | 15,721 | 2,180 |

Character lengths exclude outer whitespace for these summaries; stored section text retains it. Case time includes prompt prefill and constraint processing, excludes checkpoint loading, and is not a production throughput benchmark. ID generation has much less output to decode. All 60 arm results passed exact source reconstruction and token/prompt replay checks. **18 of 30 ID results select every available candidate from a nonempty candidate set.**

Representative cases for discussion:

* **Dyson Sphere Program, review 172016042:** Copy makes nine sections, generally retaining the full pro/con point and its qualification. IDs make 32 sections, selecting all 31 candidates and splitting list headings and dependent clauses.
* **Loddlenaut, review 150471579:** Copy makes ten sections aligned with the inventory/travel complaints and their explanations. IDs make 29 sections, again selecting every candidate.
* **Factorio, review 186258911:** Copy retains the short review whole. IDs split the opening praise from the price complaint, which is a plausible useful split. More boundaries are not uniformly worse.
* **Long Loddlenaut markup review 150560089 and GTA migration review 189414007:** Copy leaves both whole. That is evidence of under-segmentation, rather than evidence that all copy results are better.
* **Satisfactory Unicode stress review 153423546:** Copy preserves the whole source. IDs split it into three pieces, including an unhelpful combining-character-heavy middle section. Preservation here is verified mechanically; semantic understanding is not established.

The promising result is that exact preservation can be guaranteed with either mechanism. The 9B model and these prompts do not yet establish a reliable semantic chunking policy. Copying appears more useful on several ordinary mixed-opinion examples, but its long-review behavior needs improvement. One possible contributor is the uncalibrated comparison between a rare separator token and the next source token; this is a hypothesis, not a measured cause. The ID prompt's example and candidate presentation are other plausible influences, not proven explanations.

## Next comparison and reproducibility

The proposed **Qwen3.8-27B** comparison is now [complete](20_qwen38-review-segmentation-comparison.md), holding the frozen panel, prompts and boundary policies fixed and retaining Qwen3.5-9B as the baseline. **Qwen3.6-35B-A3B** remains an additional untested candidate. Changing from 9B to 27B also changes model size, so the comparison tests a practical replacement rather than isolating the effect of model generation. Review the representative cases through chat before changing the prompt; prompt changes should be a separate control, especially for ID over/under-selection. No extra per-point rating form is needed. Keep model improvements separate from any later choice of embedding passage size; these outputs have not been embedded or written to the database.

Setup and replay commands are in the [experiment README](../../experiments/2026/segmentation-models/README.md). `verify_llm_reviews.py` audits source/panel/checkpoint/implementation identities, all 60 traces, static report links and optional fragment navigation without model inference. All **30 segmentation/report tests pass**, including constrained transitions, incremental JSON-prefix validity, strict source/token replay, UTF-8 offsets and refusal of incomplete output. The environment's `uv pip check` passes. UI verification covers static content and navigation, not browser visual inspection.
