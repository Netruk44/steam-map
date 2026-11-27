
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Higher-temperature MoE follow-up

This follow-up extends the [low-temperature experiment](40_moe-temperature-and-retry-findings.md) to **T=0.5, 0.7 and 1.0**, with seeds **0, 1 and 2** at each temperature and a fresh greedy control. There are **1,280 new outputs** across the same 128 reviews: 18 targeted primary cases, 78 ordinary controls and 32 separate stress cases. This document records the pre-run protocol. The run and [analysis, including minimum-count retry selection](42_higher-temperature-and-lower-count-findings.md), are now complete.

The [Qwen3.6-35B-A3B model card](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), checked October 30, 2026, recommends temperature 0.7 for non-thinking mode alongside top-p 0.80, top-k 20, presence penalty 1.5 and repetition penalty 1.0. That motivates including 0.7, but this experiment tests **temperature alone**, rather than the full recommended combination. Sampling still uses categorical probabilities over grammar-allowed logits, with no top-p/top-k filters or penalties.

Exact panel membership, source bytes, saved greedy baseline, model checkpoint, templates, one-shot example, tokenizer, grammar, context/output budgets, prefill size, allocation cap and per-review seed derivation are copied from the completed low-temperature run. Thinking remains disabled. Seeds are paired across temperatures, including the earlier run; the nine new conditions are not nine independent draws. The model, dependency environments and production defaults are unchanged.

New outputs are saved under `06_review-segmentation/outputs/moe-temperature-v2`; the completed `moe-temperature-v1` directory remains unchanged. `plan.json` records parent identities and all frozen input hashes. Every new greedy control must reproduce the saved baseline token stream exactly. Generated partitions must preserve every original source character once. A repeated positive-temperature probe checks deterministic seeding before the sweep.

The planned guarded retry selectors remain medoid, count median and exact majority, with the same source-only trigger and early stopping as before. The middle-temperature protocol now retries at **T=0.7 seed 0, then seed 1** if needed; the mixed protocol uses **T=0.5 seed 0, then T=1.0 seed 1**. These are frozen before results. All temperature/seed combinations will remain available for comparison; selecting a favorable seed after seeing a particular case is not a validated retry strategy.

Analysis should compare the new temperatures with the saved 0.1/0.2/0.3 conditions, keeping targeted cases, controls and stress separate. Priorities are whether stable failures become useful alternatives, whether increased variation damages coherent controls, and whether an observed-partition selector can identify the useful alternatives. Boundary agreement, section counts and cleared flags remain diagnostics, not semantic accuracy.

The previous ten condition loops took 583.5 seconds. At that rate, another ten loops take **583.5 / 60 = 9.7 minutes**, plus model initialization, checkpoint checks and the reproducibility probe. A rough **10–15 minutes** is a starting estimate; higher temperatures may change output lengths and therefore runtime.

Preparation and launch, from the repository root:

```sh
06_review-segmentation/.venv-llm/bin/python 06_review-segmentation/run_moe_temperatures.py prepare-extension --base 06_review-segmentation/outputs/moe-temperature-v2 --source-base 06_review-segmentation/outputs/moe-temperature-v1 --temperatures 0.5 0.7 1.0
06_review-segmentation/.venv-llm/bin/python -u 06_review-segmentation/run_moe_temperatures.py run --base 06_review-segmentation/outputs/moe-temperature-v2
```

Preparation requires a new output directory and verifies the completed parent's frozen hashes. The second command can resume a compatible interrupted run. The current run was detached with stdout/stderr in `generation.log`; `launch.json` records its command, launch time and PID. Do not start a second process against the same output directory while it is active.
