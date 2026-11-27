
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# One-shot and four-shot review segmentation

Date: 2026-10-26. This experiment adds short synthetic demonstrations to the existing constrained-copy and boundary-ID prompts for Qwen3.5-9B and Qwen3.8-27B. It uses the same frozen 30 original reviews across 12 games and retains both zero-shot runs as baselines. No embeddings or database records are changed.

All four new local runs are complete. [Open the zero/one/four-shot comparison](../../experiments/2026/segmentation-models/outputs/llm-shot-experiment-v1/report/index.html). All 240 new outputs preserve the original source; the report independently audits all 360 baseline/new results. Prompting changes behavior substantially, but four examples do not uniformly outperform one.

## Experimental design

Each model receives **one-shot** and **four-shot** conditions, giving four new complete-panel runs and 240 new review/arm results. Including the two zero-shot baselines gives six runs and 360 review/arm results. Models and conditions run sequentially, with no concurrent GPU inference.

The [frozen example file](../../experiments/2026/segmentation-models/examples/llm-sections-v1.json) contains four hand-authored examples, in a fixed order:

1. Three distinct aspects: building tools and their explanation; music and its qualification; multiplayer failures and the resulting recommendation. Multiple sentences/newlines can belong to one section.
2. A change of opinion about combat, kept together across paragraph breaks because later sentences explain the initial impression.
3. Two markup headings, each retained with its explanation. The technical complaint stays with its qualification.
4. A short generic positive review with decorative stars, retained whole.

One-shot uses the first example. Four-shot uses all four in that order, including both splitting and no-splitting examples. These are synthetic demonstration targets, not labels for the evaluation reviews. They were fixed before running either new condition and were not tuned after inspecting results. Count, example content and order change together; their individual effects are not isolated.

The same semantic sections are used for both protocols. Copy demonstrations contain the full source plus inserted `§` markers. ID demonstrations use the existing candidate-position policy and emit only canonical JSON. Expected ID answers are `[2,4]`, `[]`, `[3]`, and `[]`; offsets are computed from exact source sections. Both tokenizers were checked to ensure the demonstrated copy outputs can actually be produced by the source-token constraint. Original source coverage and whitespace are preserved in the examples, too.

## Controls

Within each model, the checkpoint, system/method template texts, final review request, full evaluation source, candidate map, permitted copy positions and decoding settings remain fixed. The only prompt change is inserting example user/assistant turns before the evaluation user turn. Each new run snapshots the example file and prompt-building code, records its checksum and selected examples, and saves the entire rendered prompt and token stream for every review/arm.

Both models use their pinned native chat templates with thinking disabled. The semantic demonstration messages are identical across models, but **Qwen3.8 serializes historical assistant turns with additional empty, closed thinking blocks**. Qwen3.5 does not include those blocks. Thus, unlike the zero-shot model comparison, rendered few-shot prompts are not byte-identical across models. This is recorded rather than silently replacing either model's chat format. No reasoning text is generated. The principal comparisons are zero/one/four shots within each model.

Runtime settings remain greedy decoding, seed 0, 32,768-token context budget, 2,048-token ID output budget, 256-token prompt prefill, 32 GiB MLX allocation cap and 1 GiB allocator-cache limit. Tokenizer normalization remains disabled for exact Unicode preservation. Python, MLX, MLX-LM, Transformers and tokenizers versions are unchanged from the preceding runs. A larger prompt costs more input processing; case timings are observations, not a controlled throughput benchmark.

## Results

Each table entry is **sections / reviews left whole**, across all 30 reviews:

| Model and method | Zero-shot | One-shot | Four-shot |
| --- | ---: | ---: | ---: |
| Qwen3.5-9B copy | 90 / 15 | 52 / 24 | 67 / 22 |
| Qwen3.5-9B IDs | 739 / 4 | 502 / 4 | 458 / 4 |
| Qwen3.8-27B copy | 115 / 16 | 92 / 19 | 110 / 15 |
| Qwen3.8-27B IDs | 65 / 26 | 162 / 9 | 121 / 16 |

The 9B ID arm selects every candidate from a nonempty set on 18 zero-shot reviews, versus seven in either example condition. This reduces one common failure pattern but does not establish semantic accuracy. The 27B ID arm shifts away from returning empty lists: one example gives the broadest coverage of split reviews. Four examples help a difficult markup review while losing useful partitions elsewhere. Copying remains inconsistent; examples generally make 9B more conservative and do not reliably improve 27B.

Representative observations:

* **27B one-shot IDs:** Shufflepuck's long review changes from one section to eight topical paragraphs, the long No Place Like Home assessment from one to 20 sections, and Loddlenaut's mixed assessment from one to ten sections. These are useful cases to inspect before changing the policy further.
* **27B four-shot IDs:** The long Loddlenaut markup review changes from one section to eight broad sections, including the short/long answer, positives, inventory, recontamination and completion time. However, Dyson Sphere Program loses its nine useful pro/con sections and becomes one whole review; the shorter Loddlenaut assessment similarly reverts from ten one-shot sections to one. Additional examples are not a monotonic improvement.
* **9B example conditions:** Dyson Sphere Program changes from 32 ID fragments to four broad introduction/pros/cons/overall groups in both conditions. This improves broad structure but combines multiple distinct aspects within the pros and cons. The long No Place Like Home review still has 150 one-shot ID sections or 76 four-shot sections, and long Loddlenaut still has 116 or 109. Fragmentation remains concentrated in difficult long inputs.
* **9B four-shot copy:** The long Loddlenaut review splits into short/long answers, but the long answer is still 7,247 characters. Learning a heading-level partition is different from reliably separating opinions about individual aspects.

The strongest practical signal is that one-shot 27B IDs are worth reviewing as a candidate. This is a qualitative observation of the frozen panel, not a benchmark winner. Example count, content, order and native chat formatting are not separately isolated. Keep the existing examples/results frozen; any revision should be a new condition guided by the desired grouping style rather than optimizing aggregate section counts.

## Reproduction

Run from `06_review-segmentation` using the existing `.venv-llm` and downloaded checkpoints. Output directories must be new:

```sh
.venv-llm/bin/python run_llm_shot_experiment.py --output outputs/my-shot-experiment
.venv-llm/bin/python report_llm_shots.py --base outputs/my-shot-experiment --output outputs/my-shot-experiment/report
.venv-llm/bin/python verify_llm_shots.py --report outputs/my-shot-experiment/report
```

The wrapper runs both protocols for both models at one and four shots. For an individual condition:

```sh
.venv-llm/bin/python llm_segment_reviews.py --panel cohorts/real-reviews-30.json --methods copy ids --candidate-policy punctuation-lines --checkpoint-record llm-checkpoint-qwen38-27b.json --shots 4 --output outputs/my-qwen38-four-shot
```

Use `--shots 1` for one-shot, `--shots 0` for the original prompt, or `--examples-file PATH` for a separately recorded demonstration revision. Changing examples should create a new experiment, not replace this frozen file or its outputs.

`report_llm_shots.py` independently audits all six runs, reconstructs every prompt from the declared demonstration messages and unchanged final request, verifies source/token preservation, and refuses unrelated checkpoint, software, candidate or decoding changes. The static viewer displays all three shot counts side by side for each model/protocol, the demonstrations themselves, and full original reviews without annotation forms.

The [independent verification](../../experiments/2026/segmentation-models/outputs/llm-shot-experiment-v1/report/verification.json) checks all 360 source/token/prompt replays, both checkpoint identities against local/published hashes, the original evaluation snapshot, identical report re-export, and all 30 initial/changed fragment links with a mocked DOM. No browser visual inspection is claimed. The demonstration/control checks, cloud copy checks and failure-accounting tests bring the segmentation suite to **46 passing tests**.
