
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Qwen3.8-27B review segmentation comparison

Date: 2026-10-26. This experiment compares the local 4-bit Qwen3.8-27B checkpoint against the completed Qwen3.5-9B baseline on the same frozen 30 original reviews across 12 games. Both constrained-copy and boundary-ID arms are included. Model size and model generation both change, so this does not isolate the effect of additional parameters.

The run is complete. [Open the side-by-side comparison](../../experiments/2026/segmentation-models/outputs/llm-qwen38-27b/comparison/index.html) or [the 27B-only report](../../experiments/2026/segmentation-models/outputs/llm-qwen38-27b/report/index.html). The larger model improves some examples, especially copy segmentation of long prose, but does not consistently improve either arm. Its ID behavior shifts sharply from over-selection to leaving nearly everything whole.

## Controls and provenance

The [tokenizer preflight](../../experiments/2026/segmentation-models/outputs/llm-qwen38-27b/preflight.json) verified exact source round trips, identical source token IDs and safe-boundary counts for all 30 reviews, the same atomic separator token, and identical rendered prompt text and token IDs for all 60 arm inputs. Both tokenizers originally use NFC normalization; it is disabled at runtime to preserve original source characters. The system and method prompts have not been revised.

The panel SHA-256 remains `34a1a36f11bc39212ef8cbc211ef284ba696740ab77926d945d4a12329b8b06a`. The baseline is `outputs/llm-qwen35-9b/real-reviews-30-v2/results.json`; the candidate is `outputs/llm-qwen38-27b/real-reviews-30/results.json`. Each run saves its own exact implementation copies. The inference code differs from the original baseline snapshot only by the optional checkpoint-record CLI argument added after that run; the decoding implementation is unchanged.

The candidate is [mlx-community/Qwen3.8-27B-4bit](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit), pinned at revision `10c35caafbb80f7dc6a7a432cdd11af10a6d4818`. Its three weight files total **16,054,541,349 bytes** (16.05 decimal GB); all published LFS weight checksums and the identities of the tokenizer/configuration files were verified. [The separate checkpoint record](../../experiments/2026/segmentation-models/llm-checkpoint-qwen38-27b.json) retains those identities, and [the research record](../../experiments/2026/segmentation-models/llm-model-research.json) now includes the candidate's pinned metadata.

Both runs use the same environment: Python 3.12.15, MLX 0.32.4, MLX-LM 0.32.2, Transformers 5.21.0 and tokenizers 0.23.3. Settings remain greedy decoding, seed 0, thinking disabled, a 32,768-token context budget, 2,048-token ID output budget, 256-token prompt prefill steps, a 32 GiB MLX allocation cap and a 1 GiB allocator-cache limit. The candidate ran locally on the M5 Ultra. The ID arm retains the `punctuation-lines` candidate policy. There were no prompt, candidate, temperature or boundary-policy adjustments after inspecting the new model's outputs.

## Results

| Measure | 3.5-9B copy | 3.8-27B copy | 3.5-9B IDs | 3.8-27B IDs |
| --- | ---: | ---: | ---: | ---: |
| Complete reviews | 30 | 30 | 30 | 30 |
| Sections | 90 | 115 | 739 | 65 |
| Reviews left whole | 15 | 16 | 4 | 26 |
| Median section characters, pooled | 181 | 272 | 45 | 181 |
| Median of per-review median section characters | 189 | 222 | 41.25 | 222 |
| Sum of case seconds | 123.88 | 346.91 | 24.45 | 28.97 |
| Generated tokens | 15,721 | 15,746 | 2,180 | 241 |
| Peak MLX allocation, GiB | 5.49 | 15.19 | 5.49 | 15.19 |

Character summaries exclude outer whitespace; stored sections retain every character. Case times include prefill and constraint processing, exclude checkpoint loading, and are observations from these runs rather than a controlled throughput benchmark. Peak MLX allocation is not peak total process/system memory. The Unicode stress review alone contains 4,770 source tokens and took 104.97 seconds in the 27B copy arm, versus 36.88 seconds with 9B.

Copy boundaries changed on **16/30 reviews**. Seven received more sections and six fewer; three changed their boundary locations while retaining the same section count. Three previously whole reviews now split, while four previously split reviews now remain whole. The increase from 90 to 115 sections therefore does not represent a uniform increase in granularity.

ID boundaries changed on **25/30 reviews**, always reducing section counts. The number of reviews selecting every candidate from a nonempty set fell from **18 to 0**, but **26/30 reviews now return an empty list**. Only four reviews split: the Factorio checklist, long Satisfactory prose review, Dungeon Brewmaster review and Dyson Sphere Program pro/con review. No previously whole review becomes split in the ID arm. Eliminating the old over-selection pattern does not establish a reliable semantic boundary selector.

## Cases worth discussing

| Review | Copy sections, 9B → 27B | ID sections, 9B → 27B | Observed behavior |
| --- | ---: | ---: | --- |
| No Place Like Home, 92821404 | 1 → 21 | 150 → 1 | Copy now separates paragraphs on performance, animal care, crops, inventory and the qualified recommendation. IDs retain the entire review. |
| GTA migration complaint, 189414007 | 1 → 6 | 11 → 1 | Copy now follows the heading and paragraphs on account transfer, enforcement, transparency and recommendation. IDs retain the entire review. |
| Dyson Sphere Program, 172016042 | 9 → 1 | 32 → 9 | IDs now keep each pro/con point with its explanation, including the Early Access qualification and overall recommendation. Copy loses its earlier useful splits. |
| Counter-Strike: Source, 187343496 | 17 → 10 | 90 → 1 | Copy generally keeps topical headings with their explanatory paragraphs. IDs retain the complete multi-topic review. |
| Loddlenaut mixed assessment, 150471579 | 10 → 4 | 29 → 1 | Copy groups the opening, positive points, mixed points and negative points. This is readable, but it combines several distinct complaints in the final section. |
| Long Loddlenaut markup review, 150560089 | 1 → 1 | 115 → 1 | Both new arms leave it whole; more parameters do not solve this difficult example. |
| Factorio checklist, 194119872 | 1 → 1 | 14 → 14 | IDs retain the useful category sections. The broad prose/checklist difference suggests input layout matters. |
| Satisfactory Unicode stress review, 153423546 | 1 → 1 | 3 → 1 | Both new arms retain the whole original source without creating decorative fragments. This is a preservation result, not evidence of semantic understanding. |

These are qualitative observations of the saved sections, not ground-truth labels. Paragraph-aligned output can be useful without proving learned topic segmentation; some standalone headings remain, and a whole review can sometimes be a valid logical section. On this panel, model choice clearly changes behavior, but simply increasing size and generation does not make both mechanisms dependable. The sensible next discussion is which of the observed grouping styles fits the intended embedding units, then a separate prompt/decision-policy control. No per-point scoring form is needed.

## Reproduction

Run from `06_review-segmentation`; output directories must be new:

```sh
.venv-llm/bin/python fetch_llm.py --repository mlx-community/Qwen3.8-27B-4bit --record llm-checkpoint-qwen38-27b.json
.venv-llm/bin/python llm_segment_reviews.py --panel cohorts/real-reviews-30.json --methods copy ids --candidate-policy punctuation-lines --checkpoint-record llm-checkpoint-qwen38-27b.json --output outputs/my-qwen38-run
.venv-llm/bin/python report_llm_reviews.py --input outputs/my-qwen38-run/results.json --output outputs/my-qwen38-run/report
.venv-llm/bin/python compare_llm_runs.py --baseline outputs/llm-qwen35-9b/real-reviews-30-v2/results.json --candidate outputs/my-qwen38-run/results.json --output outputs/my-qwen38-comparison
```

`compare_llm_runs.py` independently audits both runs before comparing them. It refuses differences in source membership, templates, configuration, software, tokenizer runtime policy, actual rendered prompts/token IDs, source tokens, copy constraints, or ID candidate positions. It exports original sections side by side, retaining full sources and traces. More/fewer sections and changed boundaries are descriptive measures, not semantic accuracy scores. No new embeddings or database records are created.

For the completed artifacts:

```sh
.venv-llm/bin/python verify_llm_reviews.py --base outputs/llm-qwen38-27b
.venv-llm/bin/python verify_llm_comparison.py --report outputs/llm-qwen38-27b/comparison
.venv-bert-edu/bin/python -W error -m unittest discover -s tests
```

The independent audits verify checkpoint identities, all 60 candidate source/token replays, the matched 120 baseline/candidate arm results, identical re-exported reports, and static links. Optional `--node PATH` exercises initial-fragment and hashchange navigation for all 30 cases using a mocked DOM; no browser visual inspection is claimed. All **33 segmentation/report tests pass**, including refusal to compare changed prompts, candidate spaces or incomplete runs.
