
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Constrained decoding and CPU readback: bounded throughput experiment

2026-10-31. Follow-up to the [five-worker Metal trace](51_five-worker-metal-counters.md).

Removing constrained decoding did **not improve throughput with five workers × batch four**. Reducing CPU readback frequency by eightfold also produced no gain in a matched fixed-work control. This preliminary result does not support per-token host synchronization being a large remaining bottleneck in this worker configuration. It does not rule out CPU submission, graph construction, prefill, kernel granularity or other synchronization costs.

## Design

The experiment uses 128 reviews sampled with seed 7 from the existing catalogue-wide uniform panel, excluding reviews without a legal boundary candidate. Exact sources, marked prompts, one-shot demonstration, non-thinking model, prompt-token IDs, length order, worker assignment and batch membership are matched across variants. Model weights are shared; mutable generation state and streams remain private.

Every variant uses temperature zero and **no retries**, so changes in retry triggers cannot alter measured workload. The natural-output budget is capped at 256 tokens in this benchmark only. Warmup, checkpoint loading and result serialization to disk are excluded from timings. Preparation, prefill, decode and in-memory result construction are included. Private review prompt caches are cleared after warmup so every measured review starts with only the same common-prefix cache available. Each variant is run twice, reversing order in the second pass. All progress bars use `tqdm(smoothing=0)`.

`constrained` delegates to the existing `BatchGenerator.generate_jobs`; production code is not edited. The other modes retain its prompt preparation, cache snapshot and batched prefill machinery:

| Variant | Token selection | Host completion checks |
|---|---|---|
| `constrained` | Existing per-review JSON grammar | Every token; stop on grammar completion |
| `free-sync` | Full-vocabulary greedy argmax | Every token; stop on EOS |
| `free-8` | Full-vocabulary greedy argmax | Every eight tokens; remove finished rows after each chunk |
| `fixed-sync` | Full-vocabulary greedy argmax | Every token; always generate 32 tokens |
| `fixed-8` | Full-vocabulary greedy argmax | Every eight tokens; always generate 32 tokens |

In the eight-token variants, each selected token stays as an MLX device array and feeds the next forward pass without a Python token readback. The CPU still builds/submits each forward pass, and each step is asynchronously evaluated; this is not a fused model kernel or a GPU-only generation loop. Chunk-end materialization, prefill and cache management still synchronize. A “host check” counts loop decision points, not every runtime synchronization.

The fixed variants intentionally continue beyond EOS. They are synthetic controls, **not segmentation throughput**. Their role is to hold model work constant when changing the readback interval. Natural `free-8` does extra work after an EOS that occurs before a chunk ends; this excess is counted as physical model token positions.

## Five-worker results

Rates pool review counts over total measured time across both passes, rather than averaging rates.

| Natural-output variant | Reviews/s | Pass 1 | Pass 2 | Mean generated tokens/review |
|---|---:|---:|---:|---:|
| Constrained | **21.36** | 21.41 | 21.30 | 9.09 |
| Unconstrained, per-token EOS check | 20.85 | 20.89 | 20.80 | 10.09 |
| Unconstrained, eight-token EOS check | 18.90 | 18.90 | 18.90 | 10.09 |

Unconstrained per-token decoding is approximately **2.4% slower** overall. Its JSON text matches the constrained control for all 128 sources on both passes; it generates exactly one additional EOS token per review. All natural-output variants return valid boundary-ID JSON and reach their completion condition without hitting the token cap. The eight-token variant changes two partitions relative to the other variants on each pass; quality differences are not the selection criterion here.

The eight-token variant processes **13.44 physical token positions per review**, including excess tokens after EOS, versus 10.09 for unconstrained per-token decoding. Its additional work outweighs any readback saving on these short answers. Model token-position rates rise from 210.25/s to 253.95/s, but completed-review throughput falls. Token-position rates across these variable-length workloads are not an isolated measure of GPU efficiency.

### Fixed-work readback control

| Five-worker variant | Synthetic reviews/s | Physical token positions/s | Host checks, both passes |
|---|---:|---:|---:|
| 32 tokens, check every token | 12.96 | 414.77 | 2,048 |
| 32 tokens, check every eight tokens | 12.84 | 411.02 | 256 |

Both variants process exactly **8,192 model token positions** across two passes and produce identical 32-token sequences for all reviews on both passes. Host checks fall by **87.5%**, but throughput is **0.9% lower**, which is too small to support a useful gain in this bounded test. Average process CPU usage is similarly close: 2.75 versus 2.77 cores. Full model forward submission remains necessary at every step.

### Single-worker control

The same 128 sources, batches and 32-token budget were repeated with one submitting worker, again in reversed order on the second pass:

| Single-worker variant | Synthetic reviews/s | Pass 1 | Pass 2 |
|---|---:|---:|---:|
| Check every token | 8.23 | 8.21 | 8.25 |
| Check every eight tokens | 8.94 | 8.96 | 8.91 |

Again both variants process 8,192 positions and produce identical token sequences. Fewer host checks improve throughput by **8.6%**, or reduce elapsed time by **7.9%**. This demonstrates a measurable readback/scheduling cost in the single-worker configuration. Its disappearance with five workers is consistent with worker overlap hiding much of that cost; the experiment does not separately measure each driver's or GPU's wait duration.

The practical result is to retain constrained decoding for now. On the tested five-worker workload, removing it sacrifices guarantees without increasing completed-review throughput. Investigating CPU submission/graph-building or GPU kernel granularity would address different costs than eliminating grammar-related token readbacks. No change to production decoding follows from this preliminary experiment.

## Artifacts and reproduction

- [Five-worker report](../../experiments/2026/pipeline-performance/outputs/throughput-decode-ablation-v1/index.html), [summary](../../experiments/2026/pipeline-performance/outputs/throughput-decode-ablation-v1/summary.json), [manifest](../../experiments/2026/pipeline-performance/outputs/throughput-decode-ablation-v1/manifest.json), and [exact source panel](../../experiments/2026/pipeline-performance/outputs/throughput-decode-ablation-v1/panel.json).
- [Single-worker fixed-work control](../../experiments/2026/pipeline-performance/outputs/throughput-decode-ablation-single-v1/index.html).
- [20-review smoke experiment](../../experiments/2026/pipeline-performance/outputs/throughput-decode-ablation-smoke-v1/index.html), which checked mode execution and exact fixed-token output before the larger run.

```sh
DATASET_DIR=datasets/2026-mid-refresh/outputs/catalogue-v1
PANEL=13_review-pipeline/outputs/throughput-worker-catalogue-panel-v1/panel.json
OUTPUT_DIR=13_review-pipeline/outputs/my-decode-ablation

06_review-segmentation/.venv-llm/bin/python -u 13_review-pipeline/benchmark_decode_ablation.py \
  --run "$DATASET_DIR" --panel "$PANEL" --output "$OUTPUT_DIR" \
  --workers 5 --batch-size 4 --limit 128 --repeats 2 \
  --max-tokens 256 --fixed-tokens 32

06_review-segmentation/.venv-llm/bin/python 13_review-pipeline/analyze_decode_ablation.py \
  --run "$DATASET_DIR" --capture "$OUTPUT_DIR"
```

Use a fresh output directory and stop competing inference. For the single-worker control, use `--workers 1 --modes fixed-sync fixed-8` with the same remaining parameters. `analyze_decode_ablation.py` independently checks source membership/hashes, identical prompt-token hashes, valid source partitions, fixed-work token counts and exact fixed-token sequence agreement. Exact implementation copies and hashes are retained with each run.

The production segmentation runner remains paused; its decoding policy and stored attempts/selections are unchanged. Existing environments and cached checkpoints were used without installing dependencies. The 52 existing pipeline tests pass. These rates exclude retries and use a bounded sample, so they should not replace the earlier catalogue throughput estimates.
