
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Segmentation prompt-cache throughput

The local MoE segmentation decoder now has an opt-in `--execution prefix-retry` mode. It avoids repeatedly processing the shared system/example/user-instruction prefix, and avoids processing the same review prompt again during immediate retries. The baseline decoder and semantic recipe remain unchanged.

## Measurements

The live run was interrupted by the user before benchmarking. Its reported 3.88 reviews/s was consistent with a short read-only observation at 3.79 reviews/s. During that observation, approximately 99.7% of elapsed time was inside the generation wrapper, including grammar checks and CPU/GPU synchronization. Database/progress overhead was small. Prompt inspection found 518 identical leading tokens in recent inputs. The optimized cache uses **512 tokens**, ending on an original 256-token prefill boundary.

The frozen benchmark selects **64 uniformly sampled completed primary review IDs**, plus 12 long reviews (2,000–8,000 characters) and 12 retry/unresolved diagnostics, seed 0. All 88 IDs were distinct in this selection. It samples completed work, which is an early ID-ordered portion of the catalogue; it does not claim catalogue-wide representativeness. All modes use the exact same sources and agreed greedy/gated T=0.7 retry policy.

Two measured passes reverse mode order to check warmup/order effects. Startup/warmup is recorded separately. The following rates combine both passes by total reviews divided by total elapsed time for each group; diagnostic groups do not affect the uniform-sample rate.

| Source group | Baseline reviews/s | Shared prefix | Prefix + retry prompt |
| --- | ---: | ---: | ---: |
| Uniform sample | 3.904 | 6.780 | **7.139** |
| Long diagnostics | 0.888 | 1.032 | **1.165** |
| Retry diagnostics | 1.087 | 1.796 | **2.542** |
| Entire deliberately stress-enriched panel | 2.149 | 3.171 | **3.668** |

The primary speedup is **7.139 / 3.904 = 1.828×**. The uniform rate was 7.097 and 7.181 reviews/s in the two optimized passes. All modes/repeats produced identical raw boundary JSON, chosen boundary offsets, retry triggers, selected attempts and unresolved flags compared with the first baseline pass. Source reconstruction checks run on every generated result.

At the user's earlier checkpoint, 5,624,665 reviews remained. At 7.139 reviews/s that would take about 788,000 seconds = **219 hours = 9.1 days**, compared with about 403 hours at 3.88 reviews/s. This extrapolates the bounded rate; the remaining review-length/retry distribution can change it. The benchmark excludes database commits, whose observed contribution in the live run was small.

Raw evidence:

- [Frozen source panel](../../experiments/2026/pipeline-performance/outputs/throughput-cache-v1/panel.json).
- [Trial manifest and exact comparisons](../../experiments/2026/pipeline-performance/outputs/throughput-cache-v1/benchmark/manifest.json).
- [Combined rates](../../experiments/2026/pipeline-performance/outputs/throughput-cache-v1/benchmark/summary.json).
- [Repeated cache-use validation](../../experiments/2026/pipeline-performance/outputs/throughput-cache-v1/cache-reuse.json).
- [Stopped source state](../../experiments/2026/pipeline-performance/outputs/throughput-cache-v1/source-state.json).

## Cache and provenance rules

Each review receives an independent deep copy of the prepared prefix. This includes the hybrid model's recurrent state; the implementation never tries to trim a completed review back to the prefix. Copies use the same approach as the installed MLX-LM prompt cache. A one-entry review cache holds the state immediately before the last prompt token, before generating any answer. It is replaced when another prompt arrives. Thus temperature retries use the identical prepared prompt but independent generation state and the existing per-case seeds.

Prefix mismatch means a full-prompt fallback. Prefill chunks remain 256 tokens, and token masking, allowed-token order, sampling, finite-logit checks and cache evaluation follow the original decoder. The implementation does not remove allocator cleanup or add model workers. No CPU offload, package upgrade, model change or batching was introduced.

The baseline `inference.py` is unchanged, preserving the existing pinned sampler hash. Optimized attempts carry a separate execution implementation hash. Execution history is recorded independently of the fixed semantic recipe and is retained on forks. Existing attempts and final selections are reused. Synthetic tests cover cache independence, bounded replacement, prefix mismatch, interruption isolation and mixed old/new execution provenance.

The repeated-use check replays the baseline's exact greedy/retry schedules through a single persistent optimized cache, checking every raw response and offset list on every pass. Its report records live MLX allocation after each identical full-panel traversal; a bounded run can detect obvious accumulation but cannot prove the absence of every long-run leak.

All **444 model attempts across four traversals** matched the baseline. Live MLX allocation at the end of each traversal was exactly **19,663,780,114 bytes**, with zero growth between traversals. The shared-prefix and final review-prompt snapshots held 74,874,880 and 80,117,760 bytes respectively (about 148 MiB combined at that review length). This check measures bounded repeated reuse, not days of unattended processing. The full synthetic pipeline suite passes **28 tests**.

## Resume and reproduce

Resume the user's working dataset without rescanning the source database:

```sh
06_review-segmentation/.venv-llm/bin/python -u 13_review-pipeline/segment.py \
  --run datasets/2026-mid-refresh/outputs/catalogue-v1 \
  --execution prefix-retry
```

Use `--execution baseline` to return to the original decoder. The default remains baseline. Add the same optional `--db` used previously only when newly merged source data should be imported first. Both modes keep `tqdm(smoothing=0)`.

To create another bounded panel and benchmark, first stop other GPU inference. These commands hold the pipeline's writer guard while running inference, read source data without writing attempts/selections, and write only separate benchmark evidence. They require existing environments and cached weights; Metal access must be available.

```sh
BENCHMARK_DIR=13_review-pipeline/outputs/throughput-cache-v2
DATASET_DIR=datasets/2026-mid-refresh/outputs/catalogue-v1

06_review-segmentation/.venv-llm/bin/python 13_review-pipeline/benchmark_segmentation.py prepare \
  --run "$DATASET_DIR" --output "$BENCHMARK_DIR" --uniform 64 --stress 24

06_review-segmentation/.venv-llm/bin/python -u 13_review-pipeline/benchmark_segmentation.py run \
  --run "$DATASET_DIR" --panel "$BENCHMARK_DIR/panel.json" \
  --output "$BENCHMARK_DIR/benchmark" --repeats 2

06_review-segmentation/.venv-llm/bin/python -u 13_review-pipeline/check_segmentation_cache.py \
  --run "$DATASET_DIR" --panel "$BENCHMARK_DIR/panel.json" \
  --benchmark "$BENCHMARK_DIR/benchmark" --output "$BENCHMARK_DIR/cache-reuse.json" --passes 4
```

Source IDs and hashes are checked before inference. Output directories/files must be new. The measured v1 implementation files are retained under its benchmark's `implementation/`; later benchmark orchestration adds automatic implementation capture and a continuous validation/inference lock. No benchmark process resumes full-catalogue segmentation automatically.
