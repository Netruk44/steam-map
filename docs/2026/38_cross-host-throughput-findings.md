
> [!IMPORTANT]
> This document was written entirely by AI. It has not been human-edited for readability.

# Cross-host segmentation and embedding throughput

The RTX 5090 improves this **serial** workload, but segmentation remains slow enough to dominate a full-catalog run. The optimized CUDA stack is **1.21× the Mac's segmentation throughput** and about **2.85× its embedding throughput**. Kernel optimization adds **1.12× segmentation throughput** over the labeled unoptimized CUDA run. These are measured deployment configurations, not hardware-only comparisons or GPU throughput ceilings.

Analysis date: October 30, 2026. No model inference, database writes, package installation or cloud jobs were started by this analysis.

[Audited metrics](../../experiments/2026/throughput-benchmark/outputs/cross-host-analysis-v1/metrics.json) · [15 kernel-related boundary changes, with source text](../../experiments/2026/throughput-benchmark/outputs/cross-host-analysis-v1/kernel-boundary-changes.jsonl) · [Reproducible analysis script](../../experiments/2026/throughput-benchmark/analyze_results.py).

## Matched workload and actual artifacts

The copied CUDA runs are `09_throughput-benchmark/outputs/rtx5090-unoptimized` and `rtx5090-optimized`. The full Mac run was also found at `09_throughput-benchmark/dist/review-throughput-v1/outputs/mac-baseline-fixed`; the analysis uses those raw files, not just the supplied rounded table or earlier eight-item smoke results.

All three runs completed the same ordered **512 primary reviews and 512 fixed pages**, with three warmups and one measured pass. No failures were recorded. The audit checked review IDs/text hashes, per-review prompt token counts, primary-panel selection, context/output-budget settings, page membership/order/token counts, embedding batch size/precision/model asset hashes and saved vector membership. It independently reconstructed source text from saved boundaries and replayed candidate-ID selection for every review. All source bytes are conserved, and the Mac boundaries exactly reproduce the frozen reference.

The runners separately reported exact frozen prompt/token-ID hash parity at startup. The saved item rows do not contain all prompt token IDs, so this analysis verifies their input token counts and source identities rather than claiming an independent replay of every historical cloud prompt byte. Package manifest hashes differ after the launcher, metadata and kernel compatibility fixes; the original `compare.py` consequently flags them conservatively. The present analysis audits saved inputs/settings directly without treating the whole packages as identical.

Both CUDA segmentation runs use the same model asset hashes, upstream revision, NF4/bf16 configuration, PyTorch 2.8.0+cu128, Transformers 5.21.0 and other core runtime versions. All 1,184 named parameters are recorded on CUDA device 0. The optimized summary records all four optimized convolution/gated-delta providers, with causal-conv1d 1.7.0, FLA/fla-core 0.5.2 and Triton 3.4.0, followed by successful inference. The older CUDA run does not record dispatch, so its exact per-operation provider cannot be independently reconstructed from that summary. Its installed-package inventory includes FLA 0.6.0 and causal-conv1d 1.7.0; package presence does not prove a kernel imported or was selected. The unoptimized label/fallback interpretation comes from the user's run history.

## Throughput

These rates use the full measured loop wall time, including inference, validation and per-item logging; model loading/warmup are excluded.

| Configuration | Segmentation reviews/s | Relative to Mac | Embedding pages/s | Relative to Mac |
| --- | ---: | ---: | ---: | ---: |
| M5 Ultra / MLX segmentation / MPS float32 embedding | 1.3597 | 1.00× | 3.3649 | 1.00× |
| RTX 5090, labeled unoptimized | 1.4700 | 1.08× | 9.5795 | 2.85× |
| RTX 5090, optimized kernel dispatch | 1.6472 | 1.21× | 9.5752 | 2.85× |

The 512-review loop fell from **376.56 seconds on the Mac** to **348.30 seconds on unoptimized CUDA** and **310.83 seconds on optimized CUDA**. The page loop was **152.16 seconds on the Mac** and **53.45–53.47 seconds on CUDA**. Kernel optimization therefore yields **12.1% greater segmentation throughput**, equivalent to **10.8% less elapsed segmentation time**; these percentages have different denominators.

Both embedding runs are float32 and batch one. The optimized run's embedding environment changed from Transformers 4.57.6 to 5.22.1, tokenizers 0.22.2 to 0.23.3 and additional packages. Thus the two embedding runs are not a clean single-change software ablation. Their saved CUDA vectors nevertheless have **exactly equal array values** and their throughputs differ by only 0.05%. The Mac and unoptimized CUDA embedding runs have matching main library versions apart from the platform-specific PyTorch build. CUDA/MPS vector cosine is at least **0.99999999914** after explicit float64 renormalization; the largest component difference is **3.16e-6**. The original float32 reference-dot score rounded to 1.00000 should not be interpreted as general retrieval accuracy.

There are two unusually slow optimized review timings: shapez 2 review `2162800-200746239`, **2.61 → 7.70 seconds**, and Graveyard Keeper review `599140-204065975`, **3.85 → 8.71 seconds**. Both preserve the unoptimized boundaries. The first is also the first sampled source exceeding 512 content tokens. First-use compilation for new shapes is plausible but **not established** by these logs; no compiler trace or GPU profiler was captured. Both timings remain in the headline rates.

| Source-content token range | Reviews | Mac mean s/review | Unoptimized CUDA | Optimized CUDA |
| --- | ---: | ---: | ---: | ---: |
| ≤32 | 228 | 0.580 | 0.484 | 0.415 |
| 33–128 | 188 | 0.675 | 0.622 | 0.534 |
| 129–512 | 84 | 1.087 | 1.098 | 0.950 |
| 513–2048 | 12 | 2.172 | 2.393 | 2.991 |

Ten of the twelve longer reviews are faster with optimized kernels; the two spikes dominate that band's mean. Its median improves from 2.377 to 2.151 seconds. There is only one measured pass and twelve long sources, so these data do not establish the long-review steady-state rate or a confidence interval.

## Segmentation changes

Reference agreement means exact equality of the entire boundary list for a review, not semantic accuracy.

| Pair | Exactly matching review lists | Micro F1 of matching source offsets |
| --- | ---: | ---: |
| Mac vs unoptimized CUDA | 411/512 (80.3%) | 89.6% |
| Mac vs optimized CUDA | 408/512 (79.7%) | 89.2% |
| Unoptimized vs optimized CUDA | 497/512 (97.1%) | 98.6% |

Kernel optimization changes **15 review boundary lists**, not just the three-review net change in reference agreement. Four move to the reference list, seven move away, and four change while still differing from it. Total sections barely change: **1,403 → 1,402**, compared with **1,357** for the Mac. Every construction remains lossless.

Most cross-platform boundary variation already exists before enabling the optimized kernel stack. MLX uses affine 4-bit weights and a different backend/prefill implementation; CUDA uses NF4 with bf16 compute. This experiment cannot attribute those differences exclusively to quantization, hardware or any one numerical implementation. Neither the Mac reference nor either CUDA result is annotated semantic ground truth.

The embedding comparison deliberately uses fixed, previously formed page texts. It establishes encoder agreement for those inputs; it does **not** establish that CUDA-generated segmentations would form the same pages/game profiles/map. A consistent CUDA pipeline would need its own frozen segmentation recipe rather than silently mixing in cached MLX partitions.

## Updated full-catalog arithmetic

Using the source inventory/page-count projection from [the full-catalog plan](36_full-catalog-map-plan.md), the illustrative calculation is:

```text
segmentation days = 4,896,384 reviews / reviews per second / 86,400
embedding days    = 1,210,999 projected pages / pages per second / 86,400
```

For equal scope these numbers assume processing from scratch, with no cache credit. That also avoids crediting MLX partitions to a different CUDA segmentation recipe.

| Configuration | Segmentation | Page embedding | Combined |
| --- | ---: | ---: | ---: |
| Mac | 41.7 days | 4.2 days | **45.8 days** |
| Unoptimized 5090 | 38.6 days | 1.5 days | **40.0 days** |
| Optimized 5090 | 34.4 days | 1.5 days | **35.9 days** |

This remains an extrapolation, not a completion guarantee. The sample comes from 63 games, not the whole catalog; full-catalog text lengths/languages differ. The 1.21-million-page count is still estimated from source characters and observed packing ratios, not an exact catalog packing pass. Startup, source extraction, token preflight, paging, storage/network transfer, map fitting/export and retries are excluded. The optimized result corresponds to roughly **861 GPU-hours** for these two serial stages before that overhead.

The single-GPU gain reduces the illustrative total by about ten days, while segmentation remains roughly 96% of CUDA inference time. The next useful throughput experiment is **batched/concurrent segmentation**, with the same frozen prompt and source membership. Batched/half-precision embedding is already supported by the benchmark but cannot by itself remove the dominant segmentation cost. These serial Transformers/NF4 results should not be treated as an RTX 5090 throughput ceiling. No additional inference run was launched.

## Reproduce the audit

From the repository root, using an existing NumPy environment:

```sh
12_plotly-map/.venv-map/bin/python 09_throughput-benchmark/analyze_results.py \
  --mac 09_throughput-benchmark/dist/review-throughput-v1/outputs/mac-baseline-fixed \
  --unoptimized 09_throughput-benchmark/outputs/rtx5090-unoptimized \
  --optimized 09_throughput-benchmark/outputs/rtx5090-optimized \
  --output 09_throughput-benchmark/outputs/cross-host-analysis-v1
```

The script replays the saved-source audits and regenerates only its two derived output files. The metrics include input artifact SHA256 hashes, paired vector/boundary metrics, per-length timings, environment changes and projection assumptions. Raw benchmark outputs remain unchanged.
